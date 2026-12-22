"""The Home page's numbers (rebuild brief, "Home" and "Home, on a Monday").

Worked out from the same stored score history and check results as the score screen and the
Monday email, so "AI named you in N of 20" is the same number everywhere."""
from __future__ import annotations

from agents.phase5.held import left_out
from agents.phase5.scoring import provider_result_state

from datetime import datetime, timedelta

from . import monday
from .standings import named_ladder

WEEKLY_TRIGGERS = {"weekly", "run_now"}
MONDAY_VIEW_FOR = timedelta(days=7)


def _num(value):
    return round(value) if isinstance(value, (int, float)) else None


def _when(value) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value).rstrip("Z"))
    except ValueError:
        return None


def named_by_ai(check: dict) -> dict[str, int]:
    """How many questions each AI named the business in. An AI that answered none is left out."""
    counts: dict[str, int] = {}
    for result in (check.get("results") or {}).values():
        for ai, answer in ((result or {}).get("providers") or {}).items():
            if isinstance(answer, dict) and provider_result_state(answer) == "ok":
                counts[ai] = counts.get(ai, 0) + (1 if answer.get("mentioned") else 0)
    return counts


def with_owner_addresses(rows: list[dict], saved: list[dict]) -> list[dict]:
    """A row whose name the owner picked uses the owner's website for it: an address the AI
    found for the same name can be wrong (blacklock.com is not theblacklock.com)."""
    picked = {str(c.get("name") or "").strip().lower(): c.get("domain") for c in saved or []
              if isinstance(c, dict) and c.get("status") == "Chosen by you" and c.get("domain")}
    return [{**r, "domain": picked.get(str(r.get("name") or "").strip().lower(), r["domain"])} if not r["is_user"] else r
            for r in rows]


def ranking(check: dict) -> list[dict]:
    """The measured ladder, best first (at most five, the owner always among them)."""
    ladder = named_ladder(check)
    rows = [r for r in ladder.get("rows") or [] if isinstance(r, dict)]
    if not ladder.get("measured") or len(rows) < 2:
        return []
    top = rows[:5]
    me = next((r for r in rows if r.get("is_user")), None)
    if me is not None and me not in top:
        top = rows[:4] + [me]
    return [{"domain": r.get("domain") or "", "name": r.get("name"), "is_user": bool(r.get("is_user")),
             "score": r.get("score") or 0} for r in top]


def summary(history: list[dict], check: dict | None, previous_check: dict | None, finished: list[dict], now: datetime) -> dict | None:
    """None until there is a finished check with a score."""
    if not history or check is None:
        return None
    latest = history[-1]
    before = history[-2] if len(history) > 1 else None
    score = _num(latest.get("score"))
    if score is None:
        return None
    previous = previous_check if before else None
    total = len(check.get("results") or {})
    # "up from 13" is only true when all the questions are the ones asked last time
    same_questions = bool(previous) and len(monday.comparable(check, previous)) == total
    named = monday.named_count(check)
    inputs, old_inputs = latest.get("inputs") or {}, (before or {}).get("inputs") or {}
    health, old_health = _num(inputs.get("technical_score")), _num(old_inputs.get("technical_score"))
    place, old_place = monday._place(check), monday._place(previous) if previous else None
    checked_at = _when(latest.get("created_at"))
    weekly = bool(
        previous and latest.get("trigger") in WEEKLY_TRIGGERS and checked_at and now - checked_at < MONDAY_VIEW_FOR
    )
    return {
        "score": score,
        "previous_score": _num((before or {}).get("score")) if previous else None,
        "named": named,
        "named_by_most": monday.named_by_most_count(check),
        "total": total,
        "previous_named": monday.named_count(previous) if same_questions else None,
        "health": health,
        "previous_health": old_health if previous else None,
        # (places moved, only against the same competitors; None when it can't be compared)
        "previous_place": old_place[0] if place and old_place and place[2] == old_place[2] else None,
        "checked_at": latest.get("created_at"),
        "weekly": weekly,
        "by_ai": named_by_ai(check),
        "left_out": left_out(check.get("run_health")),
        "ranking": ranking(check),
        "work": monday.work_items(finished, check, previous) if weekly else [],
    }
