"""Generation providers behind one interface, raced on latency.

Gemini alone is a single point of failure, and the way it fails is not a clean
error: during a free-tier congestion spike it either refuses (503) or accepts
the request and never answers (504 after two minutes). Adding a second model
from the same vendor does not help, because the congestion is the vendor's.
Groq is a different company on different hardware, so its bad minutes are not
correlated with Google's.

Latency is handled by hedging rather than by choosing. You cannot know which
provider is faster "right now" without asking one of them, and a probe is both
a wasted call and stale by the time it is read. So: send to the first provider,
and if it has not answered within HEDGE_DELAY, send to the next one as well and
take whichever replies first. A fast answer costs one call, and only the slow
tail costs two, which is the standard tied-request trade.

What is learned from real traffic is the ORDER: each provider keeps a moving
average of its own observed latency, and the chain is sorted by it. No probes,
no guessing, and it adapts within a few queries of a provider going bad.
"""
import os
import time

import httpx

from config import (GEMINI_MODEL, FALLBACK_MODELS, GROQ_API_KEY,
                    HEDGE_DELAY, REQUEST_TIMEOUT, TOTAL_BUDGET, get_llm)

GROQ_URL = "https://api.groq.com/openai/v1"
# Model ids churn, and a hardcoded one that gets retired is exactly how this
# project broke before: gemini-2.5-flash is still listed by Google yet returns
# NotFound. So name a preference by substring and resolve it against whatever
# the key can actually see, the first time generation is needed.
# Resolved in order against what the key can see. Groq retired the whole Llama
# and Mixtral chat line, so the entries that used to lead this list now match
# nothing -- which is the rot this indirection exists to absorb. The retired
# names stay at the back in case they return; no bare "llama" catch-all, since
# that matched meta-llama/llama-prompt-guard, a safety classifier rather than a
# chat model, and only the exclusion list below stopped it being chosen.
GROQ_PREFERENCE = ("gpt-oss-120b", "gpt-oss-20b", "qwen3",
                   "llama-3.3-70b", "llama-3.1-70b", "mixtral", "gemma2-9b")
_groq_model = None


def groq_available():
    return bool(GROQ_API_KEY)


def resolve_groq_model():
    """First model the key can see that matches the preference order."""
    global _groq_model
    if _groq_model or not GROQ_API_KEY:
        return _groq_model
    if os.getenv("GROQ_MODEL"):
        _groq_model = os.getenv("GROQ_MODEL")
        return _groq_model
    r = httpx.get(f"{GROQ_URL}/models", timeout=15,
                  headers={"Authorization": f"Bearer {GROQ_API_KEY}"})
    r.raise_for_status()
    ids = [m["id"] for m in r.json().get("data", [])]
    for want in GROQ_PREFERENCE:
        for mid in ids:
            # skip anything that is not a chat model
            if want in mid and not any(x in mid for x in
                                       ("whisper", "tts", "guard", "vision",
                                        "embed")):
                _groq_model = mid
                return _groq_model
    raise RuntimeError(
        f"no model matching {GROQ_PREFERENCE} among the {len(ids)} this key "
        f"can see: {', '.join(sorted(ids))}. Set GROQ_MODEL to override.")


def call_groq(prompt, timeout=REQUEST_TIMEOUT):
    model = resolve_groq_model()
    r = httpx.post(
        f"{GROQ_URL}/chat/completions", timeout=timeout,
        headers={"Authorization": f"Bearer {GROQ_API_KEY}"},
        json={"model": model, "temperature": 0,
              "messages": [{"role": "user", "content": prompt}]})
    if r.status_code != 200:
        raise RuntimeError(f"groq {r.status_code}: {r.text[:160]}")
    return r.json()["choices"][0]["message"]["content"]


def msg_text(message):
    """langchain-core 1.x returns .content as a list of blocks, not a str.

    .content is read first because .text is mid-migration from method to
    property -- touching it raises a deprecation warning on this version.
    """
    content = message.content
    if isinstance(content, str) and content:
        return content
    if isinstance(content, list):
        return "".join(b["text"] if isinstance(b, dict) and "text" in b else str(b)
                       for b in content)
    text = getattr(message, "text", None)
    return text() if callable(text) else (text or "")


def call_gemini(prompt, model, timeout=REQUEST_TIMEOUT):
    # the cached client is only reusable at the default deadline; the race
    # shortens it as the budget runs down, and that has to reach the client
    if timeout == REQUEST_TIMEOUT:
        llm = get_llm() if model == GEMINI_MODEL else get_llm(model=model)
    else:
        llm = get_llm(model=model, timeout=timeout)
    return msg_text(llm.invoke(prompt))


# --- the chain ------------------------------------------------------------
# Measured latency decides the order; the listed order only breaks ties and
# seeds providers nothing is known about yet.
_seen = {}          # label -> exponentially weighted mean seconds
ALPHA = 0.3


def record(label, seconds):
    prev = _seen.get(label)
    _seen[label] = seconds if prev is None else (ALPHA * seconds
                                                 + (1 - ALPHA) * prev)


def latencies():
    return dict(sorted(_seen.items(), key=lambda kv: kv[1]))


def chain():
    """[(label, callable, rank)] fastest-known first, unmeasured in listed order."""
    out = []
    if groq_available():
        out.append(("groq", lambda p, t=REQUEST_TIMEOUT: call_groq(p, t), 0))
    for i, m in enumerate([GEMINI_MODEL] + FALLBACK_MODELS, 1):
        out.append((m, (lambda mm: lambda p, t=REQUEST_TIMEOUT:
                        call_gemini(p, mm, t))(m), i))
    # a provider never tried sorts by its listed position, so the configured
    # order still means something until there is evidence to override it
    big = 10 ** 6
    return sorted(out, key=lambda lc: _seen.get(lc[0], big + lc[2]))


def race(prompt, hedge=None, budget=None, on_attempt=None):
    """First good answer from the chain, hedging instead of waiting in line.

    Providers are started one at a time, HEDGE_DELAY apart, and the first
    success wins. The old code ran the chain strictly in series, so a provider
    that hung cost its full timeout before the next was even tried: three
    models at 45s each is the 135 seconds of silence this replaces.
    """
    from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
    hedge = HEDGE_DELAY if hedge is None else hedge
    budget = TOTAL_BUDGET if budget is None else budget

    todo = chain()
    if not todo:
        raise RuntimeError("no generation provider configured")
    started, errors = {}, []
    t0 = time.time()
    ex = ThreadPoolExecutor(max_workers=len(todo))
    try:
        while todo or started:
            left = budget - (time.time() - t0)
            if left <= 0:
                break
            if todo:
                label, fn, _ = todo.pop(0)
                if on_attempt:
                    on_attempt(label)
                started[ex.submit(_timed, label, fn, prompt,
                                  min(REQUEST_TIMEOUT, left))] = label
            # give the newest provider a head start before adding another
            done, _ = wait(started, timeout=min(hedge, left),
                           return_when=FIRST_COMPLETED)
            for f in done:
                label = started.pop(f)
                try:
                    text, secs = f.result()
                    record(label, secs)
                    return text, label
                except Exception as exc:
                    errors.append(f"{label}: {type(exc).__name__} "
                                  f"{str(exc)[:90]}")
            if not todo and not done and not started:
                break
    finally:
        ex.shutdown(wait=False, cancel_futures=True)
    raise RuntimeError("no model available after "
                       f"{time.time() - t0:.0f}s: {' | '.join(errors)[:260]}")


def _timed(label, fn, prompt, timeout):
    t = time.time()
    out = fn(prompt, timeout)
    if not (out or "").strip():
        raise RuntimeError("empty completion")
    return out, time.time() - t
