"""Admin: is each of the four AI models working, and in what condition?

Two kinds of evidence, kept apart on purpose:
  * a LIVE CHECK - a few tiny real calls made right now (small cost, only when an admin asks);
  * RECENT HISTORY - what happened to the real answers in the latest scan runs (no AI calls).

The functions here are pure (no network) except `live_check_all`; the keys are never returned.
"""
from __future__ import annotations

import asyncio
import os
import re
import time
from datetime import datetime, timedelta

PROVIDERS = ("chatgpt", "claude", "perplexity", "gemini")
LABELS = {"chatgpt": "ChatGPT", "claude": "Claude", "perplexity": "Perplexity", "gemini": "Gemini"}
KEY_ENV = {"chatgpt": "OPENAI_API_KEY", "claude": "ANTHROPIC_API_KEY", "perplexity": "PERPLEXITY_API_KEY", "gemini": "GEMINI_API_KEY"}
TEST_QUESTION = "Name one high-street bakery chain in the UK. One short sentence."
SLOW_AFTER_SECONDS = 15.0
CALL_TIMEOUT_SECONDS = 40.0


def model_id(provider: str) -> str:
    if provider == "chatgpt":
        return (os.getenv("OPENAI_MODEL_PHASE5") or "gpt-5.4-mini").strip()
    if provider == "claude":
        return (os.getenv("ANTHROPIC_MODEL_PHASE5") or "claude-sonnet-4-5").strip()
    if provider == "perplexity":
        return (os.getenv("PERPLEXITY_MODEL_PHASE5") or "sonar-pro").strip()
    return (os.getenv("GEMINI_MODEL_PRIMARY") or os.getenv("GEMINI_MODEL") or "gemini-2.5-pro").strip()


def key_configured(provider: str) -> bool:
    return bool((os.getenv(KEY_ENV[provider]) or "").strip())


def scrub(text) -> str:
    """Error text that is safe to show: one line, no API keys."""
    out = re.sub(r"(sk-[A-Za-z0-9_\-]{6,}|sk-ant-[A-Za-z0-9_\-]{6,}|pplx-[A-Za-z0-9_\-]{6,}|AIza[0-9A-Za-z_\-]{10,})", "<key>", str(text or ""))
    return " ".join(out.split())[:300]


# ------------------------------------------------------------------ diagnosis

def classify_error(text) -> dict:
    """Turn a provider's error into a plain-English cause and the next step."""
    t = str(text or "").lower()
    if not t:
        return {"kind": "none", "cause": "", "action": ""}
    if any(w in t for w in ("401", "403", "invalid api key", "incorrect api key", "api key not valid", "permission_denied", "unauthorized", "authentication", "api_key_invalid", "forbidden")):
        return {"kind": "key", "cause": "The provider rejected our key or the project has no access.",
                "action": "Check the key is current and the project/billing is active in the provider's console."}
    if any(w in t for w in ("insufficient_quota", "out of credits", "credit balance", "billing", "exceeded your current quota", "quota")) and "rate" not in t:
        return {"kind": "quota", "cause": "The account is out of credits or over its quota.",
                "action": "Top up credits or raise the quota/billing limit with the provider."}
    if any(w in t for w in ("429", "rate limit", "rate_limit", "resource_exhausted", "too many requests")):
        return {"kind": "rate_limit", "cause": "The provider is limiting how fast we can call it.",
                "action": "Lower the number of parallel calls, or ask the provider for a higher rate limit."}
    if any(w in t for w in ("timed out", "timeout", "deadline")):
        return {"kind": "timeout", "cause": "The provider took too long to answer.",
                "action": "Usually temporary. If it keeps happening, check the provider's status page."}
    if any(w in t for w in ("500", "502", "503", "504", "overloaded", "unavailable", "internal error", "internal server")):
        return {"kind": "outage", "cause": "The provider had a server problem or is overloaded.",
                "action": "Usually temporary - retry later and check the provider's status page."}
    if any(w in t for w in ("404", "not found", "model_not_found", "does not exist", "unknown model")):
        return {"kind": "model", "cause": "The model name we use was not found.",
                "action": "The model may have been renamed or retired - update the model name in the server settings."}
    return {"kind": "other", "cause": "An unexpected error.", "action": "Share the error text with the developer."}


def live_status(configured: bool, plain: dict | None, grounded: dict | None) -> str:
    """off | down | slow | degraded | running | unchecked"""
    if not configured:
        return "off"
    if plain is None:
        return "unchecked"
    if not plain.get("ok"):
        return "down"
    if grounded is not None and not grounded.get("ok"):
        return "degraded"          # answers, but the web-search mode we rely on fails
    if float(plain.get("seconds") or 0) > SLOW_AFTER_SECONDS or (grounded and float(grounded.get("seconds") or 0) > SLOW_AFTER_SECONDS * 2):
        return "slow"
    return "running"


def overall_status(live: str, recent_fail_rate: float | None, recent_asked: int) -> str:
    """Combine the live check with how the real answers have gone lately."""
    if live in ("off", "down", "unchecked"):
        return live
    if recent_asked >= 10 and recent_fail_rate is not None:
        if recent_fail_rate > 0.25:
            return "degraded"
        if recent_fail_rate > 0.10 and live == "running":
            return "degraded"
    return live


# ------------------------------------------------------------------ history

def provider_history(jobs: list, provider: str) -> dict:
    """What happened to this model's real answers in the given jobs (newest first)."""
    answered = failed = not_run = 0
    last_error = last_error_at = None
    last_ok_at = None
    for job in jobs:
        at = job.get("updated_at") or job.get("created_at")
        for row in (job.get("results") or {}).values():
            providers = row.get("providers") if isinstance(row, dict) else None
            pdata = providers.get(provider) if isinstance(providers, dict) else None
            if not isinstance(pdata, dict):
                continue
            explicit = str(pdata.get("fetch_status") or "").strip().lower()
            state = explicit if explicit in ("ok", "failed", "not_run") else ("failed" if pdata.get("error") else "ok")
            if state == "ok":
                answered += 1
                if last_ok_at is None:
                    last_ok_at = at
            elif state == "failed":
                failed += 1
                if last_error is None:
                    last_error, last_error_at = scrub(pdata.get("error") or pdata.get("detail") or "failed"), at
            else:
                not_run += 1
    asked = answered + failed
    return {
        "answered": answered,
        "failed": failed,
        "not_run": not_run,
        "fail_rate": round(failed / asked, 4) if asked else None,
        "last_error": last_error,
        "last_error_at": _iso(last_error_at),
        "last_answer_at": _iso(last_ok_at),
        "last_error_diagnosis": classify_error(last_error) if last_error else None,
    }


def _iso(value) -> str | None:
    if isinstance(value, datetime):
        return value.isoformat() + ("Z" if value.tzinfo is None else "")
    return str(value) if value else None


def summary_line(provider: str, status: str, live: dict | None, history: dict) -> str:
    """One plain sentence for the boss."""
    name = LABELS[provider]
    if status == "off":
        return f"{name} is switched off: no key is set on this server."
    if status == "unchecked":
        return f"{name} has not been checked yet. Press 'Run live check'."
    if status == "down":
        why = classify_error((live or {}).get("plain", {}).get("error"))
        return f"{name} is NOT working right now. {why['cause']}"
    if status == "degraded":
        if live and live.get("grounded") and not live["grounded"].get("ok"):
            return f"{name} answers, but its web-search mode is failing."
        rate = history.get("fail_rate")
        return f"{name} answers, but {round((rate or 0) * 100)}% of its recent real answers failed."
    if status == "slow":
        return f"{name} is working but slow."
    return f"{name} is working normally."


# ------------------------------------------------------------------ live calls

async def _post(client, url: str, headers: dict, body: dict) -> str:
    r = await client.post(url, headers=headers, json=body)
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:220]}")
    return r.json()


async def _call(provider: str, grounded: bool) -> str:
    import httpx

    async with httpx.AsyncClient(timeout=CALL_TIMEOUT_SECONDS) as client:
        if provider == "chatgpt":
            j = await _post(client, "https://api.openai.com/v1/chat/completions", {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]},
                            {"model": model_id(provider), "messages": [{"role": "user", "content": TEST_QUESTION}], "max_completion_tokens": 200})
            return j["choices"][0]["message"]["content"] or ""
        if provider == "claude":
            j = await _post(client, "https://api.anthropic.com/v1/messages", {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                            {"model": model_id(provider), "max_tokens": 100, "messages": [{"role": "user", "content": TEST_QUESTION}]})
            return j["content"][0]["text"]
        if provider == "perplexity":
            j = await _post(client, "https://api.perplexity.ai/chat/completions", {"Authorization": "Bearer " + os.environ["PERPLEXITY_API_KEY"]},
                            {"model": model_id(provider), "messages": [{"role": "user", "content": TEST_QUESTION}], "max_tokens": 100})
            return j["choices"][0]["message"]["content"] or ""
    # gemini: the same SDK the app uses; plain, or with Google Search grounding
    from google import genai
    from google.genai import types

    def _gem() -> str:
        c = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        cfg = types.GenerateContentConfig(max_output_tokens=600, temperature=0.0, tools=[{"google_search": {}}] if grounded else None)
        return c.models.generate_content(model=model_id("gemini"), contents=TEST_QUESTION, config=cfg).text or ""

    return await asyncio.to_thread(_gem)


async def _timed(provider: str, grounded: bool) -> dict:
    started = time.perf_counter()
    try:
        text = await asyncio.wait_for(_call(provider, grounded), timeout=CALL_TIMEOUT_SECONDS + 5)
        seconds = round(time.perf_counter() - started, 2)
        if not str(text).strip():
            return {"ok": False, "seconds": seconds, "error": "The model answered with an empty reply."}
        return {"ok": True, "seconds": seconds, "reply": scrub(text)[:140]}
    except asyncio.TimeoutError:
        return {"ok": False, "seconds": round(time.perf_counter() - started, 2), "error": "Timed out waiting for the model."}
    except Exception as exc:  # noqa: BLE001 - we want whatever the provider said
        code = getattr(exc, "code", None)
        status = getattr(exc, "status", None)
        head = " ".join(str(p) for p in (exc.__class__.__name__, code, status) if p)
        return {"ok": False, "seconds": round(time.perf_counter() - started, 2), "error": scrub(f"{head}: {exc}")}


async def live_check_provider(provider: str) -> dict:
    """A plain call, and - for the two models we use with web search - a grounded one."""
    checked_at = datetime.utcnow().isoformat() + "Z"
    if not key_configured(provider):
        return {"provider": provider, "checked_at": checked_at, "configured": False, "plain": None, "grounded": None}
    plain = await _timed(provider, False)
    grounded = await _timed(provider, True) if provider == "gemini" else None
    return {"provider": provider, "checked_at": checked_at, "configured": True, "plain": plain, "grounded": grounded}


async def live_check_all() -> dict:
    results = await asyncio.gather(*(live_check_provider(p) for p in PROVIDERS))
    return {p: r for p, r in zip(PROVIDERS, results)}


def build_card(provider: str, live: dict | None, jobs: list) -> dict:
    """Everything the admin page shows for one model."""
    configured = key_configured(provider)
    plain = live.get("plain") if live else None
    grounded = live.get("grounded") if live else None
    history = provider_history(jobs, provider)
    live_state = live_status(configured, plain, grounded)
    status = overall_status(live_state, history["fail_rate"], history["answered"] + history["failed"])
    diagnosis = classify_error((plain or {}).get("error") or (grounded or {}).get("error")) if live else {"kind": "none", "cause": "", "action": ""}
    if diagnosis["kind"] == "none" and history.get("last_error_diagnosis") and status == "degraded":
        diagnosis = history["last_error_diagnosis"]
    return {
        "provider": provider,
        "label": LABELS[provider],
        "model": model_id(provider),
        "configured": configured,
        "status": status,
        "summary": summary_line(provider, status, live, history),
        "live": live,
        "history": history,
        "diagnosis": diagnosis,
    }
