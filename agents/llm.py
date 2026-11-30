"""The ONE place that talks to Gemini. Every agent uses ask_json().

- Reads GEMINI_API_KEY (and optionally GEMINI_MODEL) from .env
- Forces the answer into a fixed shape (a pydantic model = the "form" Gemini must fill in)
- Speed: thinking is switched off (writing an MCQ from a given passage needs no long reasoning),
  and the library's own hidden retries are switched off, so a busy model costs ~3 s, not ~30 s
- When a model is busy (429 / 5xx) or too slow (TIMEOUT_S), it moves on to the next model:
  the fast "flash-lite" models first, then the newest "flash" models, then older flash models
- Counts tokens, so the app can show how much of the hackathon budget is used
"""

import os
import time
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()

RETRY_CODES = {429, 500, 502, 503, 504}
TRIES = 3
TIMEOUT_S = 25          # give up on one model after this long and try the next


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

        from google.genai import types

        _client = genai.Client(
            api_key=os.getenv("GEMINI_API_KEY").strip(),
            http_options=types.HttpOptions(
                timeout=TIMEOUT_S * 1000,                              # milliseconds
                retry_options=types.HttpRetryOptions(attempts=1),      # no hidden retries: we switch models instead
            ),
        )
    return _client


_backups: list[str] = []
_order: list[str] = []   # every model to try, best first (fixed once chosen)
trail: list[str] = []
BUSY_COOLDOWN_S = 300    # after a model says "busy" or times out, skip it for 5 minutes
_busy_until: dict[str, float] = {}
_no_thinking_cfg: set[str] = set()   # models that reject "thinking off" (e.g. lite models without thinking)   # what happened on the last request, e.g. ["gemini-3.8-flash: 503", "gemini-3.5-flash-lite: ok"]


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
    if not usable:
        raise LLMError("This API key cannot use any Gemini text model. Set GEMINI_MODEL in .env.")

    def version(n: str) -> tuple:
        # "gemini-3.8-flash" -> (3, 8); names without a number sort first
        import re
        m = re.search(r"gemini-(\d+)(?:\.(\d+))?", n)
        return (int(m.group(1)), int(m.group(2) or 0), n) if m else (-1, -1, n)

    flash = sorted([n for n in usable if "flash" in n and "lite" not in n], key=version, reverse=True)
    lite = sorted([n for n in usable if "flash-lite" in n], key=version, reverse=True)
    # Order to try: flash-lite first (answers an 8-question quiz in ~3-10 s and was rarely busy during testing),
    # then the newest flash models (better writing, but often busy / slow on 30 Nov 2026), then older flash
    order = lite[:2] + flash[:2] + flash[2:4]
    if not order:
        order = sorted(usable, key=version, reverse=True)[:4]
    _model = order[0]
    _backups[:] = order[1:]
    _order[:] = order
    return _model


def _config(schema, temperature, thinking_off: bool):
    from google.genai import types

    return types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=schema,
        temperature=temperature,
        thinking_config=types.ThinkingConfig(thinking_budget=0) if thinking_off else None,
    )


def ask_json(prompt: str, schema, temperature: float = 0.7):
    """Ask Gemini, get back an object of type `schema` (a pydantic model or list[...] of one)."""
    from google.genai import errors, types

    client = _get_client()
    global _model
    last = None
    model_name()                                       # fills _order on first use
    all_models = list(_order) or [model_name()]        # GEMINI_MODEL in .env -> only that model
    now = time.time()
    models = [m for m in all_models if _busy_until.get(m, 0) <= now] or all_models   # skip recently-busy ones
    trail.clear()
    attempt = 0
    while attempt < TRIES:
        attempt += 1
        config = _config(schema, temperature, thinking_off="lite" not in models[0] and models[0] not in _no_thinking_cfg)
        t0 = time.time()
        try:
            resp = client.models.generate_content(model=models[0], contents=prompt, config=config)
        except errors.APIError as e:
            last = e
            trail.append(f"{models[0]}: {e.code} ({time.time() - t0:.0f}s)")
            if e.code == 400 and models[0] not in _no_thinking_cfg:
                _no_thinking_cfg.add(models[0])   # this model can't switch thinking off: ask again without that setting
                attempt -= 1
                continue
            if e.code in RETRY_CODES and len(models) > 1:
                _busy_until[models[0]] = time.time() + BUSY_COOLDOWN_S
                models.pop(0)              # this model is busy: switch to the next version down
                attempt -= 1               # switching models does not use up a retry
                continue
            if e.code in RETRY_CODES and attempt < TRIES:
                time.sleep(2 * attempt)
                continue
            if e.code in (400, 401, 403):
                raise LLMError(f"Gemini refused the request ({e.code}): {e.message}. Check the API key / model name.") from e
            raise LLMError(f"Gemini error ({e.code}): {e.message}") from e
        except Exception as e:   # too slow (timeout), network down, SSL interception, DNS ...
            last = e
            trail.append(f"{models[0]}: {type(e).__name__} ({time.time() - t0:.0f}s)")
            if "timed out" in str(e).lower() and len(models) > 1:
                _busy_until[models[0]] = time.time() + BUSY_COOLDOWN_S
                models.pop(0)              # this model is too slow right now: try the next one
                attempt -= 1
                continue
            if attempt < TRIES:
                time.sleep(2 * attempt)
                continue
            raise LLMError(f"Could not reach Gemini: {e}") from e

        trail.append(f"{models[0]}: ok ({time.time() - t0:.0f}s)")
        _model = models[0]                 # remember the model that answered (shown in the sidebar)
        meta = resp.usage_metadata
        usage.calls += 1
        usage.prompt_tokens += (meta.prompt_token_count or 0) if meta else 0
        usage.output_tokens += ((meta.candidates_token_count or 0) + (meta.thoughts_token_count or 0)) if meta else 0

        if resp.parsed is None:
            raise LLMError("Gemini's answer did not match the expected format.")
        return resp.parsed
    raise LLMError(f"Gemini failed after {TRIES} tries: {last}")
