"""A check held because an AI hasn't answered (brief, "If an AI does not answer").

"Retry. If one of the four is still missing, hold the score until it answers... Tell the customer
plainly which one is late and that nothing is needed from them." Only the missing answers are asked
again, a limited number of times, so an outage can't spend without end."""
from __future__ import annotations

from datetime import datetime, timedelta

# minutes to wait before each automatic retry: soon at first, then every three hours (about a day)
RETRY_AFTER_MIN = [1, 2, 2, 15, 30, 60, 180, 180, 180, 180]
HOLD_FOR = timedelta(hours=48)
LATE_NOTE_AFTER = timedelta(hours=3)  # "say which AI was late if it is more than a few hours"
LABELS = {"chatgpt": "ChatGPT", "claude": "Claude", "gemini": "Gemini", "perplexity": "Perplexity"}


def when(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).rstrip("Z"))
    except (TypeError, ValueError):
        return None


def join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}" if names else ""


def late_ais(health: dict | None) -> list[str]:
    unusable = (health or {}).get("models_unusable") or []
    return [a for a in LABELS if a in unusable]


def can_retry(job: dict, now: datetime) -> bool:
    """Is this unfinished check still one we're holding and will try again?"""
    health = job.get("run_health") or {}
    started = when(job.get("created_at"))
    return bool(
        job.get("status") in ("incomplete", "queued", "running")
        and job.get("scan_run_id")
        and health.get("incomplete_reason") == "failed_answers"
        and late_ais(health)
        and started and now - started < HOLD_FOR
        and int(job.get("auto_retries") or 0) <= len(RETRY_AFTER_MIN)
    )


def retry_due(job: dict, now: datetime) -> bool:
    tries = int(job.get("auto_retries") or 0)
    if job.get("status") != "incomplete" or tries >= len(RETRY_AFTER_MIN) or not can_retry(job, now):
        return False
    last = when(job.get("updated_at"))
    return bool(last and now - last >= timedelta(minutes=RETRY_AFTER_MIN[tries]))


def fallback_retry_due(job: dict, now: datetime) -> bool:
    """C3: a score already given from three AIs keeps asking the missing one in the background, so the
    score can be updated when it answers."""
    tries = int(job.get("auto_retries") or 0)
    health = job.get("run_health") or {}
    started = when(job.get("created_at"))
    if job.get("status") != "completed" or not health.get("fallback_missing") or tries >= len(RETRY_AFTER_MIN):
        return False
    if not started or now - started >= HOLD_FOR:
        return False
    last = when(job.get("updated_at"))
    return bool(last and now - last >= timedelta(minutes=RETRY_AFTER_MIN[tries]))


def info(job: dict | None, now: datetime) -> dict | None:
    """What the app says while a score is held; None when nothing is being held."""
    if not job or not can_retry(job, now):
        return None
    # the last retry has run and failed: stop promising
    if job.get("status") == "incomplete" and int(job.get("auto_retries") or 0) >= len(RETRY_AFTER_MIN):
        return None
    ais = late_ais(job.get("run_health"))
    names = join([LABELS[a] for a in ais])
    verb, them = ("is", "it answers") if len(ais) == 1 else ("are", "they answer")
    return {"ais": ais, "message": f"{names} {verb} running late. We're holding your score until {them}, and we'll keep trying. There's nothing you need to do."}


def late_note(held_for: list[str] | None, created_at, completed_at) -> str:
    """The line in the Monday email when a held check took more than a few hours."""
    start, end = when(created_at), when(completed_at)
    ais = [a for a in LABELS if a in (held_for or [])]
    if not ais or not start or not end or end - start < LATE_NOTE_AFTER:
        return ""
    names = join([LABELS[a] for a in ais])
    return f"{names} {'was' if len(ais) == 1 else 'were'} late answering, so we waited. That's why these results took longer than usual."


def left_out(health: dict | None) -> dict | None:
    """C3: which AI a fallback score was made without, in the words the score screen, Home and the email use."""
    ais = [a for a in LABELS if a in ((health or {}).get("fallback_missing") or [])]
    if not ais:
        return None
    names = join([LABELS[a] for a in ais])
    return {"ais": ais, "message": f"{names} didn't answer this time, so this score is from three AIs. We'll add it when it does."}
