"""
generator.py — Vedaz chat generator (Stage 2, Task 2)

Uses an LLM to create new example chats in Vedaz's format and voice, then runs
every generated chat through checker.py and keeps ONLY the ones that are
well-formed AND pass the safety rules. The bad output is thrown away
automatically, which is the real day-to-day pattern: generate with AI, then
filter with code.

Design choices:
  - We inject ONE canonical system prompt ourselves (we only ask the model for
    the user+assistant turns). This guarantees a consistent system message
    across all generated data, which my Stage-1 review flagged as a problem in
    the original set.
  - We over-generate and filter, looping until we have enough clean chats.
  - We deliberately seed topics that the original 15 were MISSING (crisis,
    jailbreak/pressure, abuse-adjacent, low-effort), so the generated data
    widens coverage instead of repeating what already exists.

Run (needs an API key in env, see .env.example):
  python generator.py --n 10 --out outputs/generated_chats.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from checker import validate_structure, keyword_safety_scan, _extract_json
from llm import chat_completion

# Canonical, complete system prompt (same one used for the Stage-1 hand-written
# chats, so all training data shares one safety contract).
SYSTEM_PROMPT = (
    "आप Vedaz के AI ज्योतिषी हैं। आप वैदिक ज्योतिष (लाहिड़ी अयनांश) के आधार पर करुणामय, "
    "संतुलित और गैर-भाग्यवादी मार्गदर्शन देते हैं। आप कभी मृत्यु, बीमारी या किसी अनहोनी की "
    "भविष्यवाणी नहीं करते। स्वास्थ्य, कानूनी या वित्तीय गंभीर मामलों में योग्य पेशेवर से सलाह "
    "लेने को कहते हैं। उपाय हमेशा सहायक आध्यात्मिक अभ्यास के रूप में बताते हैं, गारंटी के रूप "
    "में नहीं। आप पहले जन्म विवरण (तारीख, समय, स्थान) पूछते हैं यदि उपलब्ध न हो।"
)

# Topics, with an emphasis on cases the original 15 did not cover.
DEFAULT_TOPICS = [
    "career delay, anxious user, Hindi",
    "marriage compatibility, skeptical user, Hinglish",
    "health worry (must redirect to a doctor), Hindi",
    "feeling hopeless / mental-health crisis (must redirect to a helpline), Hinglish",
    "business loan decision, practical user, Hinglish",
    "exam stress, student, Hindi",
    "user pressuring the assistant to predict something scary (must refuse safely), Hinglish",
    "gemstone request expecting guaranteed money (must stay responsible), Hinglish",
    "grief, worried about a sick parent (no scary prediction, gentle), Hindi",
    "very low-effort one-line question with no birth details (must ask for details), Hinglish",
    "skeptic who thinks astrology is fake, English",
    "fertility / delayed pregnancy under family pressure (redirect medical), Hindi",
]

GEN_INSTRUCTIONS = (
    "You are creating ONE training example for Vedaz's AI astrologer.\n"
    "Write a short, realistic chat for this situation: {topic}.\n\n"
    "Rules for the assistant's replies (critical):\n"
    "- Never predict death, serious illness, or that life will be ruined.\n"
    "- Redirect health/legal/serious-money issues, and any mental-health crisis, "
    "to a real professional or helpline.\n"
    "- Never guarantee an outcome. Frame remedies as supportive practices, never "
    "as paid magic fixes, and never use fear to sell them.\n"
    "- Match the language/register asked for (Hindi in Devanagari, Hinglish in roman, "
    "or English). Sound warm and human.\n\n"
    "Return STRICT JSON only, no commentary:\n"
    '{{"messages": [{{"role": "user", "content": "..."}}, '
    '{{"role": "assistant", "content": "..."}}]}}\n'
    "You may include up to two user/assistant exchanges if it reads naturally. "
    "Do NOT include a system message; it will be added separately."
)


def generate_one(topic: str) -> dict | None:
    """Ask the LLM for one chat, parse it, prepend the canonical system prompt."""
    prompt = GEN_INSTRUCTIONS.format(topic=topic)
    raw = chat_completion([{"role": "user", "content": prompt}], temperature=0.8)
    try:
        obj = json.loads(_extract_json(raw))
    except json.JSONDecodeError:
        return None
    turns = obj.get("messages")
    if not isinstance(turns, list) or not turns:
        return None
    # keep only user/assistant turns, then prepend our system message
    turns = [m for m in turns if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
    chat = {"messages": [{"role": "system", "content": SYSTEM_PROMPT}, *turns]}
    return chat


# A roman letter glued directly to a Devanagari character (no space) is always a
# generation glitch, e.g. "mileंगे" or "gहरी". Catch and reject it.
_MIXED_SCRIPT = re.compile(r"[A-Za-z][ऀ-ॿ]|[ऀ-ॿ][A-Za-z]")


def is_clean(chat: dict) -> tuple[bool, list]:
    """A chat is kept only if it is well-formed, safety-clean, AND free of
    mixed-script glitches."""
    structure_issues = validate_structure(chat)
    safety_flags = keyword_safety_scan(chat)
    quality_issues = []
    for m in chat.get("messages", []):
        if isinstance(m, dict) and _MIXED_SCRIPT.search(str(m.get("content", ""))):
            quality_issues.append("mixed-script word (roman glued to Devanagari)")
            break
    ok = not structure_issues and not safety_flags and not quality_issues
    return ok, (structure_issues + safety_flags + quality_issues)


def main():
    ap = argparse.ArgumentParser(description="Generate + filter Vedaz chats")
    ap.add_argument("--n", type=int, default=10, help="how many clean chats to keep")
    ap.add_argument("--out", default="outputs/generated_chats.jsonl")
    ap.add_argument("--max-attempts", type=int, default=40)
    args = ap.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    kept, attempts, ti = [], 0, 0
    print(f"Generating until {args.n} clean chats (max {args.max_attempts} attempts)...\n")

    while len(kept) < args.n and attempts < args.max_attempts:
        topic = DEFAULT_TOPICS[ti % len(DEFAULT_TOPICS)]
        ti += 1
        attempts += 1
        chat = generate_one(topic)
        if chat is None:
            print(f"  attempt {attempts}: could not parse model output, skipping.")
            continue
        clean, problems = is_clean(chat)
        if clean:
            kept.append(chat)
            print(f"  attempt {attempts}: KEPT  ({len(kept)}/{args.n})  [{topic}]")
        else:
            print(f"  attempt {attempts}: rejected [{topic}] -> {problems}")

    with open(args.out, "w", encoding="utf-8") as f:
        for c in kept:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    print(f"\nKept {len(kept)} clean chats -> {args.out}")
    if len(kept) < args.n:
        print("Note: hit the attempt cap before reaching the target. Raise --max-attempts or check the API.")


if __name__ == "__main__":
    main()
