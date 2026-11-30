"""The ONE place that talks to Gemini. Every agent uses ask_json().

- Reads GEMINI_API_KEY (and optionally GEMINI_MODEL) from .env
- Forces the answer into a fixed shape (a pydantic model = the "form" Gemini must fill in)
- Retries when Gemini is busy (429 / 5xx): wait 2 s, 4 s
- Counts tokens, so the app can show how much of the hackathon budget is used
"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

RETRY_CODES = {429, 500, 502, 503, 504}
TRIES = 3


class LLMError(RuntimeError):
    """A clear, user-facing message about what went wrong with Gemini."""


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.prompt_tokens + self.output_tokens


usage = Usage()   # shared counter for this app session
_client = None
_model = None


def has_key() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def _get_client():
    global _client
    if _client is None:
        if not has_key():
            raise LLMError("No Gemini API key. Add GEMINI_API_KEY=... to the .env file and restart the app.")
        from google import genai

        _client = genai.Client(api_key=os.getenv("GEMINI_API_KEY").strip())
    return _client


_backups: list[str] = []


def model_name() -> str:
    """GEMINI_MODEL from .env, or else the best 'flash' model this key can use."""
    global _model
    if _model:
        return _model
    wanted = os.getenv("GEMINI_MODEL", "").strip()
    if wanted:
        _model = wanted
        return _model
    try:
        names = [
            m.name.removeprefix("models/")
            for m in _get_client().models.list()
            if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])
        ]
    except Exception as e:  # network / key problems
        raise LLMError(f"Could not list Gemini models: {e}") from e
    skip = ("image", "tts", "audio", "live", "embedding", "thinking", "exp", "preview")
    usable = [n for n in names if n.startswith("gemini") and not any(s in n for s in skip)]
    flash = [n for n in usable if "flash" in n and "lite" not in n] or [n for n in usable if "flash" in n] or usable
    if not flash:
        raise LLMError("This API key cannot use any Gemini text model. Set GEMINI_MODEL in .env.")
    def version(n: str) -> tuple:
        # "gemini-3.8-flash" -> (3, 8); names without a number sort first
        import re
        m = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
        return (int(m.group(1)), int(m.group(2) or 0), n) if m else (-1, -1, n)

    ranked = sorted(flash, key=version, reverse=True)
    _model = ranked[0]              # highest version number, e.g. gemini-3.8-flash
    _backups[:] = ranked[1:4]       # next versions down, used when the main one is overloaded
    return _model


def ask_json(prompt: str, schema, temperature: float = 0.7):
    """Ask Gemini, get back an object of type `schema` (a pydantic model or list[...] of one)."""
    from google.genai import errors, types

    client = _get_client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
    )
    global _model
    last = None
    models = [model_name()] + [m for m in _backups if m != model_name()]
    attempt = 0
    while attempt < TRIES:
        attempt += 1
        try:
            resp = client.models.generate_content(model=models[0], contents=prompt, config=config)
        except errors.APIError as e:
            last = e
            if e.code in RETRY_CODES and len(models) > 1:
                models.pop(0)              # this model is busy: switch to the next version down
                attempt -= 1               # switching models does not use up a retry
                continue
            if e.code in RETRY_CODES and attempt < TRIES:
                time.sleep(2 * attempt)
                continue
            if e.code in (400, 401, 403):
                raise LLMError(f"Gemini refused the request ({e.code}): {e.message}. Check the API key / model name.") from e
            raise LLMError(f"Gemini error ({e.code}): {e.message}") from e
        except Exception as e:   # network down, SSL interception, DNS ...
            last = e
            if attempt < TRIES:
                time.sleep(2 * attempt)
                continue
            raise LLMError(f"Could not reach Gemini: {e}") from e

        _model = models[0]                 # remember the model that answered (shown in the sidebar)
        meta = resp.usage_metadata
        usage.calls += 1
        usage.prompt_tokens += (meta.prompt_token_count or 0) if meta else 0
        usage.output_tokens += (meta.candidates_token_count or 0) if meta else 0

        if resp.parsed is None:
            raise LLMError("Gemini's answer did not match the expected format.")
        return resp.parsed
    raise LLMError(f"Gemini failed after {TRIES} tries: {last}")
