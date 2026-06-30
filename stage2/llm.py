"""
llm.py — one small, provider-agnostic LLM helper used by generator.py,
quality_tester.py, and checker.py's optional --llm pass.

It speaks the OpenAI-compatible Chat Completions API, so the same code works
with OpenAI, Together AI, DeepSeek, Groq, or a local server, just by changing
two environment variables. No keys are ever hardcoded.

Environment variables (see .env.example):
  LLM_API_KEY   (required)  your provider API key
  LLM_BASE_URL  (optional)  e.g. https://api.together.xyz/v1  or  https://api.deepseek.com
                            leave unset for OpenAI's default endpoint
  LLM_MODEL     (optional)  e.g. gpt-4o-mini | deepseek-chat | deepseek-ai/DeepSeek-V3
"""

from __future__ import annotations

import os
import time

# Load a .env file if python-dotenv is installed (optional convenience).
try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def get_client():
    api_key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "No API key found. Set LLM_API_KEY (and optionally LLM_BASE_URL, "
            "LLM_MODEL) in your environment or a .env file."
        )
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("Install the client: pip install openai") from e

    kwargs = {"api_key": api_key}
    base_url = os.environ.get("LLM_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAI(**kwargs)


def chat_completion(messages, temperature: float = 0.7, model: str | None = None,
                    max_tokens: int = 1200, max_retries: int = 6) -> str:
    """Send a chat and return the assistant's text.

    Retries on rate-limit (429) and transient server errors with exponential
    backoff, so the scripts run cleanly on free tiers that cap requests/minute.
    """
    client = get_client()
    model = model or os.environ.get("LLM_MODEL", "gpt-4o-mini")
    delay = 5.0
    for attempt in range(max_retries + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            status = getattr(e, "status_code", None)
            transient = status == 429 or (isinstance(status, int) and status >= 500)
            if not transient or attempt == max_retries:
                raise
            print(f"  [llm] {status} (attempt {attempt + 1}); waiting {delay:.0f}s...")
            time.sleep(delay)
            delay = min(delay * 2, 60)
