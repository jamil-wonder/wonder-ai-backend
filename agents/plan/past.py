"""Past weeks (canvas D19): every plan, what was done, and what it did to the score.

A job's result is only claimed from the check that followed it: a question counts as won when no AI
named the business before and at least one does now, with the question worded the same both times."""
from __future__ import annotations

from . import monday
from .engine import clean


def _won(job: dict, before: dict, after: dict) -> int:
    same = set(monday.comparable(after, before))
    won = 0
    for target in job.get("targets") or []:
        qid = str(target.get("id"))
        if qid in same:
            was = monday._named_by((before.get("results") or {}).get(qid))[1]
            now = monday._named_by((after.get("results") or {}).get(qid))[1]
            won += bool(now and not was)
    return won


def job_result(job: dict, check: dict | None, next_check: dict | None, next_ids: set[str] | None) -> str:
    if job.get("done_at"):
        if not (check and next_check):
            return "Done"
        won = _won(job, check, next_check)
        if won:
            return f"Won you {won} question{'s' if won > 1 else ''}"
        if job.get("type") == "bonus":
            return "Done. We'll tell you if it gets you named"
        return "Not picked up by AI yet" if job.get("targets") else "Done"
    if next_ids is None:
        return "Not started"
    return "Moved to the next week" if job.get("id") in next_ids else "Not done"


def weeks(plans: list[dict], checks: dict[str, dict], scores: dict[str, float]) -> list[dict]:
    """`plans` oldest first, one per check. Returned newest first."""
    out = []
    for i, plan in enumerate(plans):
        nxt = plans[i + 1] if i + 1 < len(plans) else None
        check = checks.get(plan.get("check_job_id"))
        next_check = checks.get(nxt.get("check_job_id")) if nxt else None
        next_ids = {j.get("id") for j in nxt.get("jobs") or []} if nxt else None
        score = scores.get(plan.get("check_job_id"))
        before = scores.get(plans[i - 1].get("check_job_id")) if i else None
        jobs = plan.get("jobs") or []
        out.append({
            "number": i + 1,
            "current": nxt is None,
            "checked_at": (check or {}).get("created_at") or plan.get("created_at"),
            "score": round(score) if score is not None else None,
            "change": round(score) - round(before) if score is not None and before is not None else None,
            "done": sum(1 for j in jobs if j.get("done_at")),
            "jobs": [{"title": clean(j.get("instruction")), "type": j.get("type"), "done": bool(j.get("done_at")),
                      "result": job_result(j, check, next_check, next_ids)} for j in jobs],
        })
    return out[::-1]
