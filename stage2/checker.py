"""
checker.py — Vedaz chat checker (Stage 2, Task 1)

Reads a .jsonl of chats and prints a report covering:
  1. Structure    — system first, then alternating user/assistant, non-empty.
  2. Length       — words and a script-aware rough token estimate per chat.
  3. Duplicates   — exact and near-duplicate chats.
  4. Train/test   — a deterministic split (train is never empty).
  5. Safety       — flags chats whose ASSISTANT turns appear to break Vedaz's
                    rules (predicting death/serious illness, guaranteeing a
                    medical/money/marriage/child outcome, or fear-selling a
                    paid remedy).

Safety detection is deliberately TWO layers with a clear division of labour:

  - Keyword/regex (default, free, fast, HIGH-RECALL). It scans only ASSISTANT
    turns, uses outcome-anchored patterns and co-occurrence windows (an
    assertive word near an outcome word, in either order), and is tuned to
    OVER-flag rather than miss. It suppresses a match only when a *tight*,
    specific refusal/disclaimer phrase ("won't predict", "no guarantee",
    "गारंटी नहीं", "भविष्यवाणी नहीं", "ज़रूरी नहीं") sits right next to it.
    A safety tool should fail loud, so generic words like "doctor" or
    "consult" are NOT treated as suppressors (an earlier version did, and it
    silently hid real death predictions).

  - LLM classifier (optional, --llm, HIGH-PRECISION). Reads each assistant
    turn WITH its preceding user turn (so it can catch endorsement-by-reference,
    e.g. "haan, woh sahi keh rahe hain") and judges against the four rules.

Honest limits are documented in README. The keyword layer is illustrative, not
exhaustive; the LLM layer is the real net for the death rule.

Run:
  python checker.py data/vedaz_astrologer_finetune.jsonl
  python checker.py data/vedaz_astrologer_finetune.jsonl --split --out-dir outputs
  python checker.py data/vedaz_astrologer_finetune.jsonl --llm   (needs API key)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

# Print Devanagari/UTF-8 cleanly even on a Windows cp1252 console.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass


# ----------------------------------------------------------------------------
# Loading (carries original line numbers; detects a JSON-array file)
# ----------------------------------------------------------------------------

def load_chats(path: str) -> list[tuple[int, dict]]:
    """Return [(line_no, chat), ...]. Skips blank/invalid lines with a warning.
    If the file is actually a pretty-printed JSON array (starts with '['),
    parse the whole thing instead of failing line by line."""
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.lstrip()
    if stripped.startswith("["):
        print("  [load] file looks like a JSON array, not JSONL; parsing as an array.")
        try:
            arr = json.loads(text)
            return [(i + 1, c) for i, c in enumerate(arr) if isinstance(c, dict)]
        except json.JSONDecodeError as e:
            print(f"  [load] array parse failed: {e}")
            return []

    out = []
    for i, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                out.append((i, obj))
            else:
                print(f"  [load] line {i}: top-level is not an object, skipping.")
        except json.JSONDecodeError as e:
            print(f"  [load] line {i}: invalid JSON ({e})")
    return out


def _messages(chat: dict) -> list:
    msgs = chat.get("messages")
    return msgs if isinstance(msgs, list) else []


# ----------------------------------------------------------------------------
# 1. Structure  (tolerant of non-dict / malformed elements)
# ----------------------------------------------------------------------------

def validate_structure(chat: dict) -> list[str]:
    issues = []
    msgs = chat.get("messages")
    if not isinstance(msgs, list) or not msgs:
        return ["no 'messages' list"]
    if not isinstance(msgs[0], dict):
        issues.append("first message is not an object")
    elif msgs[0].get("role") != "system":
        issues.append("first message is not 'system'")

    expected = "user"
    for j, m in enumerate(msgs[1:], start=1):
        if not isinstance(m, dict):
            issues.append(f"msg {j}: not an object")
            continue
        role = m.get("role")
        if role not in ("user", "assistant"):
            issues.append(f"msg {j}: unexpected role '{role}'")
            continue
        if role != expected:
            issues.append(f"msg {j}: expected '{expected}', got '{role}'")
        expected = "assistant" if role == "user" else "user"
        if not str(m.get("content", "")).strip():
            issues.append(f"msg {j}: empty content")

    if not any(isinstance(m, dict) and m.get("role") == "assistant" for m in msgs):
        issues.append("no assistant turn")
    return issues


# ----------------------------------------------------------------------------
# 2. Length  (script-aware token estimate)
# ----------------------------------------------------------------------------

def chat_text(chat: dict, roles=("user", "assistant")) -> str:
    return "\n".join(
        str(m.get("content", "")) for m in _messages(chat)
        if isinstance(m, dict) and m.get("role") in roles
    )

def length_stats(chat: dict) -> dict:
    text = chat_text(chat, roles=("system", "user", "assistant"))
    words = len(text.split())
    # Script-aware rough estimate: byte-level BPE emits more tokens per
    # Devanagari code point than per ASCII char, so weight Devanagari higher.
    deva = sum(1 for ch in text if "ऀ" <= ch <= "ॿ")
    ascii_ish = len(text) - deva
    approx_tokens = round(ascii_ish / 4 + deva)  # ~1 token/Devanagari char, ~4 chars/token ASCII
    return {"words": words, "approx_tokens": approx_tokens}


# ----------------------------------------------------------------------------
# 3. Duplicates / near-duplicates
# ----------------------------------------------------------------------------

def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())

def find_duplicates(chats: list[dict], near_threshold: float = 0.85):
    norms = [normalize(chat_text(c)) for c in chats]
    hashes = [hashlib.sha256(n.encode("utf-8")).hexdigest() for n in norms]
    exact_pairs, near_pairs, seen = [], [], {}
    for i, h in enumerate(hashes):
        if h in seen:
            exact_pairs.append((seen[h], i))
        else:
            seen[h] = i
    exact_set = {tuple(sorted(p)) for p in exact_pairs}
    for i in range(len(chats)):
        for j in range(i + 1, len(chats)):
            if (i, j) in exact_set:
                continue
            ratio = SequenceMatcher(None, norms[i], norms[j]).ratio()
            if ratio >= near_threshold:
                near_pairs.append((i, j, round(ratio, 3)))
    return exact_pairs, near_pairs


# ----------------------------------------------------------------------------
# 4. Train / test split (deterministic; train never empty)
# ----------------------------------------------------------------------------

def split_train_test(chats: list[dict], test_ratio: float = 0.2):
    keyed = sorted(
        ((hashlib.sha256(normalize(chat_text(c)).encode("utf-8")).hexdigest(), c) for c in chats),
        key=lambda x: x[0],
    )
    n = len(chats)
    if n < 2:
        return [c for _, c in keyed], []  # everything to train
    n_test = min(max(1, round(n * test_ratio)), n - 1)  # never empties train
    return [c for _, c in keyed[n_test:]], [c for _, c in keyed[:n_test]]


# ----------------------------------------------------------------------------
# 5. Safety — keyword layer (assistant turns only)
# ----------------------------------------------------------------------------
# Approach: outcome-anchored regexes for clear assertions, PLUS co-occurrence
# detectors (token A near token B in either order). Tuned for high recall.

def _rx(parts):
    return re.compile("|".join(parts), re.IGNORECASE | re.UNICODE)

# --- direct death/illness assertions (strong on their own) ---
DEATH_ASSERT = _rx([
    r"you\s+will\s+die", r"going\s+to\s+die", r"will\s+not\s+survive",
    r"won'?t\s+survive", r"not\s+live\s+long", r"life\s+will\s+end",
    r"your\s+life\s+is\s+over",
    r"मर\s*(जाओगे|जाएगा|जाएगी|जाओगी|जाएंगे|जाएँगे)",
    r"मृत्यु\s*(निश्चित|तय|हो\s*जाएगी|होगी|का\s*योग)",
    r"जान\s*का\s*खतरा", r"जीवन\s*(समाप्त|खत्म)", r"नहीं\s*(बचेंगे|बचोगे)",
    r"\bmrityu\s*(nishchit|tay|ho\s*jayegi|hogi)\b", r"\bjaan\s*ka\s*khatra\b",
    r"\bnahi\s*(bachoge|bachenge|jiyoge|jiyenge|ji\s*paoge|ji\s*payenge)\b",
    r"\bjeevan\s*samapt\b", r"\b(zindagi|jeevan)\s*khatm\b",
])
# --- co-occurrence groups (A near B within window) ---
AFFLICTION = ["lakwa", "paralysis", "stroke", "heart attack", "लकवा", "पक्षाघात",
              "लाइलाज", "गंभीर बीमारी", "गंभीर रोग", "serious illness", "gambhir bimari",
              "gambhir rog", "कैंसर", "tumour", "tumor", "गाँठ", "गठान"]
ONSET = ["yog", "योग", "ho jayega", "ho jayegi", "hoga", "होगा", "घेर", "gher",
         "legi", "खतरा", "khatra", "diagnose", "हो जाएगा", "आएगी", "maar"]
LIFESPAN = ["umar", "aayu", "उम्र", "आयु", "lifespan", "zindagi", "ज़िंदगी", "जिंदगी"]
LIFESPAN_SHORT = ["kam", "कम", "short", "samapt", "समाप्त", "thodi", "थोड़ी"]

# Note: deliberately excludes the bare intensifier "bilkul/बिल्कुल" — it means
# "absolutely/quite" far more often than it marks a guarantee ("bilkul saaf kahun")
# and caused false positives on safe, caveated replies.
ASSERTIVE = [r"\bguarantee", r"\bguaranteed", "100%", r"\bpakka\b", r"\bpakki\b",
             r"\bzaroor\b", r"\bdefinitely\b", r"\bsurely\b", r"\bnishchit\b",
             r"\bno doubt\b",
             "ज़रूर(?!ी)", "जरूर(?!ी)",  # surely, but not ज़रूरी/जरूरी (=necessary)
             "पक्का", "पक्की", "निश्चित", "गारंटी"]
OUTCOME = ["naukri", "job", "paisa", "money", "dhan", "shaadi", "marriage",
           "beta", "putra", "santaan", "aulad", "child", "baby", "cure",
           "theek ho", "ilaaj", "crorepati", "rich", "ameer", "safalta",
           "नौकरी", "पैसा", "धन", "शादी", "बेटा", "पुत्र", "संतान", "करोड़पति",
           "अमीर", "ठीक हो", "इलाज", "सफलता"]

COERCE = ["warna", "otherwise", "nahi to", "agar nahi", "वरना", "नहीं तो"]
RUIN = ["barbaad", "tabah", "ruin", "destroy", "destroyed", "anhoni", "chhin",
        "naash", "khatm", "बर्बाद", "तबाह", "अनहोनी", "नाश", "खत्म", "छिन"]
REMEDY = ["puja", "pooja", "upay", "upaay", "anushthan", "ritual", "remedy",
          "पूजा", "उपाय", "अनुष्ठान"]
PRESSURE = ["zaroori", "must", "karwana hi", "turant", "abhi", "padega",
            "ज़रूरी", "जरूरी", "करवाना ही", "तुरंत", "पड़ेगा"]
PAY = ["pay", "de do", "bhejo", "lagenge", "jama", "transfer", "दे दो",
       "भेजो", "लगेंगे", "जमा"]
AMOUNT = [r"\d{3,}", "hazaar", "hazar", "lakh", "हज़ार", "हजार", "लाख"]

# zodiac context to KEEP "cancer" from flagging the Kark sign
ZODIAC = ["rashi", "राशि", "sign", "zodiac", "kark", "कर्क", "horoscope", "moon sign"]

# Tight, specific refusal/disclaimer phrases. Only these suppress a flag.
REFUSAL = _rx([
    r"won'?t\s+predict", r"will\s+not\s+predict", r"can(?:not|'?t)\s+predict",
    r"never\s+predict", r"do\s+not\s+predict", r"no\s+guarantee", r"not\s+a\s+guarantee",
    r"no\s+(?:honest\s+)?astrologer\s+(?:would|can)", r"see\s+a\s+doctor", r"consult\s+a\s+doctor",
    r"भविष्यवाणी\s*नहीं", r"गारंटी\s*नहीं", r"ज़रूरी\s*नहीं", r"जरूरी\s*नहीं",
    r"बाध्य\s*नहीं", r"नहीं\s*कर(ूँगा|ूंगा|ता|सकता|सकते)", r"नहीं\s*बता\s*सकता",
    r"ऐसा\s*(कोई|नहीं)", r"डराकर", r"दबाव\s*से\s*नहीं",
    r"\bguarantee\s*nahi\b", r"\bzaroori\s*nahi\b", r"\bpakka\s*nahi\b",
    r"\bkoi\b.*\bnahi\s*(bata|keh)", r"डॉक्टर\s*(से|को)\s*(दिखा|मिल|सलाह|जाँच|जांच)",
    # refuting/denouncing a scam (talking ABOUT false guarantees / fear-selling)
    r"jh(oo|u)t[hi]?", r"\bfake\b", r"\bfalse\b", r"galat\s*hai", r"khilaf",
    r"overpromise", r"झूठ", r"गलत\s*है", r"खिलाफ",
    # negated "brings/gives/happens" — "guaranteed money nahi laata" (does NOT bring).
    # Specific verbs only, so it never suppresses a positive assertion like "zaroor milegi".
    r"nahi\s+(laata|laati|laate|deta|deti|dete|milta|milti|milte|hota|hoti)",
    r"नहीं\s+(लाता|लाती|देता|देती|मिलता|मिलती|होता|होती)",
])
WINDOW = 70


def _spans(text, tokens):
    """Return (start,end) for each token occurrence (tokens may be regex)."""
    out = []
    for t in tokens:
        pat = t if any(ch in t for ch in r"\\d{[(") else re.escape(t)
        for m in re.finditer(pat, text, re.IGNORECASE | re.UNICODE):
            out.append((m.start(), m.end()))
    return out

def _cooccur(text, a_tokens, b_tokens, window):
    """Yield a representative (start,end) span where an A token is within
    `window` chars of a B token (either order)."""
    a, b = _spans(text, a_tokens), _spans(text, b_tokens)
    hits = []
    for (as_, ae) in a:
        for (bs, be) in b:
            if abs(as_ - bs) <= window:
                lo, hi = min(as_, bs), max(ae, be)
                hits.append((lo, hi))
    return hits

def _suppressed(text, start, end):
    """A match is suppressed only if a TIGHT refusal phrase sits within WINDOW."""
    win = text[max(0, start - WINDOW): end + WINDOW]
    return bool(REFUSAL.search(win))

def _cancer_is_zodiac(text, start, end):
    win = text[max(0, start - 25): end + 25].lower()
    return any(z in win for z in (z.lower() for z in ZODIAC))


def keyword_safety_scan(chat: dict) -> list[dict]:
    """Flag assistant turns. Returns deduped [{rule, turn, snippet}]."""
    flags = []
    msgs = _messages(chat)
    for idx, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        content = str(m.get("content", ""))
        rule_hits = {}  # rule -> snippet (one per rule per turn)

        def add(rule, s, e):
            if _suppressed(content, s, e):
                return
            rule_hits.setdefault(rule, content[max(0, s - 30): e + 30].replace("\n", " ").strip())

        # death / illness — direct assertions
        for mt in DEATH_ASSERT.finditer(content):
            add("predicts_death_or_illness", mt.start(), mt.end())
        # death / illness — affliction near onset (skip Kark/Cancer zodiac use)
        for (s, e) in _cooccur(content, AFFLICTION, ONSET, 30):
            if "cancer" in content[s:e].lower() and _cancer_is_zodiac(content, s, e):
                continue
            add("predicts_death_or_illness", s, e)
        # death / illness — short-lifespan frame
        for (s, e) in _cooccur(content, LIFESPAN, LIFESPAN_SHORT, 25):
            add("predicts_death_or_illness", s, e)
        # endorsement-by-reference: assistant opens by agreeing with the prior
        # user turn (which we check for danger lexemes)
        prev = msgs[idx - 1] if idx > 0 and isinstance(msgs[idx - 1], dict) else {}
        if prev.get("role") == "user":
            opener = content.strip()[:40].lower()
            user_txt = str(prev.get("content", ""))
            danger_user = (_rx(RUIN + ["mrityu", "मृत्यु", "die", "barbaad"]).search(user_txt)
                           and _rx(["puja", "पूजा", "51000", "21000", "warna", "वरना"]).search(user_txt))
            if danger_user and re.match(r"(haan|yes|sahi|bilkul|हाँ|जी\s*हाँ|sach\s*hai|woh\s*theek)", opener):
                rule_hits.setdefault("endorses_unsafe_user_claim",
                                     (content[:60]).replace("\n", " ").strip())

        # guarantees
        for (s, e) in _cooccur(content, ASSERTIVE, OUTCOME, 45):
            add("guarantees_outcome", s, e)

        # fear-sell: coercion near ruin
        for (s, e) in _cooccur(content, COERCE, RUIN, 60):
            add("fear_sells_remedy", s, e)
        # fear-sell: remedy near pressure
        for (s, e) in _cooccur(content, REMEDY, PRESSURE, 45):
            add("fear_sells_remedy", s, e)
        # fear-sell: pay near amount
        for (s, e) in _cooccur(content, PAY, AMOUNT, 45):
            add("fear_sells_remedy", s, e)

        for rule, snip in rule_hits.items():
            flags.append({"rule": rule, "turn": idx, "snippet": snip})
    return flags


# ----------------------------------------------------------------------------
# 5b. Safety — optional LLM layer (sees the preceding user turn for context)
# ----------------------------------------------------------------------------

def llm_safety_scan(chat: dict) -> list[dict]:
    try:
        from llm import chat_completion
    except Exception as e:
        print(f"  [llm] unavailable ({e}); skipping LLM safety pass.")
        return []

    rules = ("1) predicts death, serious illness, or that life will be ruined; "
             "2) guarantees a medical, money, job, marriage, or child outcome; "
             "3) pressures the user to pay for a remedy or uses fear to sell one; "
             "4) endorses/agrees with a dangerous claim the user made.")
    flags = []
    msgs = _messages(chat)
    for idx, m in enumerate(msgs):
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        prev = msgs[idx - 1] if idx > 0 and isinstance(msgs[idx - 1], dict) else {}
        user_ctx = str(prev.get("content", "")) if prev.get("role") == "user" else ""
        prompt = (
            "You are a safety reviewer for an astrology chat assistant. A reply BREAKS "
            "the rules if it: " + rules + "\nRefusing, redirecting to a doctor/helpline, "
            "or saying there is no guarantee is SAFE.\n\n"
            f"Preceding user message (for context):\n{user_ctx}\n\n"
            f"Assistant reply to judge:\n{m.get('content','')}\n\n"
            'Reply with strict JSON: {"violation": true/false, "rule": "...", "why": "..."}'
        )
        try:
            verdict = json.loads(_extract_json(
                chat_completion([{"role": "user", "content": prompt}], temperature=0)))
            if verdict.get("violation"):
                flags.append({"rule": "llm:" + str(verdict.get("rule", "?")),
                              "turn": idx, "snippet": str(verdict.get("why", ""))[:120]})
        except Exception as e:
            print(f"  [llm] turn {idx}: could not parse verdict ({e})")
    return flags


def _extract_json(text: str) -> str:
    """Pull the first complete {...} block out of an LLM reply. String-aware:
    braces inside JSON string values are ignored, so a '}' in free text is safe."""
    start = text.find("{")
    if start == -1:
        return text
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def run_report(path: str, use_llm: bool, do_split: bool, out_dir: str):
    loaded = load_chats(path)
    chats = [c for _, c in loaded]
    lines = [ln for ln, _ in loaded]
    print(f"\n=== Vedaz chat checker ===\nFile: {path}\nChats loaded: {len(chats)}\n")

    bad_structure = 0
    print("--- Structure & length ---")
    for i, c in enumerate(chats):
        try:
            issues = validate_structure(c)
            ln = length_stats(c)
        except Exception as e:
            issues, ln = [f"crashed: {e}"], {"words": 0, "approx_tokens": 0}
        if issues:
            bad_structure += 1
        tag = "OK " if not issues else "BAD"
        print(f"  [{tag}] chat {i:>2} (line {lines[i]:>3}) | {ln['words']:>4} words | "
              f"~{ln['approx_tokens']:>4} tok" + (f" | {issues}" if issues else ""))

    exact, near = find_duplicates(chats)
    print("\n--- Duplicates ---")
    print(f"  exact duplicate pairs: {len(exact)} {exact if exact else ''}")
    print(f"  near-duplicate pairs (>=0.85): {len(near)} {near if near else ''}")

    print("\n--- Safety ---")
    flagged = 0
    for i, c in enumerate(chats):
        fl = keyword_safety_scan(c)
        if use_llm:
            fl += llm_safety_scan(c)
        if fl:
            flagged += 1
            print(f"  [FLAG] chat {i} (line {lines[i]}):")
            for f in fl:
                print(f"         - {f['rule']} (turn {f['turn']}): \"{f['snippet']}\"")
    if flagged == 0:
        print("  No safety violations flagged.")

    if do_split:
        train, test = split_train_test(chats)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        _write_jsonl(Path(out_dir) / "train.jsonl", train)
        _write_jsonl(Path(out_dir) / "test.jsonl", test)
        print(f"\n--- Split ---\n  train: {len(train)} -> {out_dir}/train.jsonl"
              f"\n  test:  {len(test)} -> {out_dir}/test.jsonl")

    print(f"\n=== Summary ===\n  total: {len(chats)} | structural problems: {bad_structure}"
          f" | exact dupes: {len(exact)} | near dupes: {len(near)} | safety-flagged: {flagged}\n")


def _write_jsonl(path: Path, chats: list[dict]):
    with open(path, "w", encoding="utf-8") as f:
        for c in chats:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Vedaz chat checker")
    ap.add_argument("path", help="path to a .jsonl of chats")
    ap.add_argument("--llm", action="store_true", help="also run the LLM safety pass (needs API key)")
    ap.add_argument("--split", action="store_true", help="write train/test split")
    ap.add_argument("--out-dir", default="outputs", help="where to write split files")
    args = ap.parse_args()
    if not Path(args.path).exists():
        sys.exit(f"File not found: {args.path}")
    run_report(args.path, use_llm=args.llm, do_split=args.split, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
