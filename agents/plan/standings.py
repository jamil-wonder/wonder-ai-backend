"""You against your competitors (canvas D18).

Brief: the place is the business and its competitors "ordered by questions named in". One count for
Competitors, Home, the score screen and the Monday email, over the same stored answers. The owner's
number is the one Home already shows; a competitor counts for a question when an AI that answered
names it, or uses its website as a source (the same rule as for the owner). This is only the
comparison: the Wonderscore is worked out elsewhere and isn't changed by it."""
from __future__ import annotations

from agents.phase5.analysis import _named_in_answer
from agents.phase5.helpers import _normalize_domain
from agents.phase5.scoring import provider_result_state

from . import monday
from .engine import clean


def _answers(result) -> list[dict]:
    providers = (result or {}).get("providers") if isinstance(result, dict) else None
    return [p for p in (providers or {}).values() if isinstance(p, dict) and provider_result_state(p) == "ok"]


def named_in_text(answer: dict, row: dict) -> bool:
    """The answer's own words name this competitor."""
    return _named_in_answer(str(answer.get("llm_response") or ""), row.get("domain") or "", row.get("name"))[0]


def _counts_for(answer: dict, row: dict) -> bool:
    if named_in_text(answer, row):
        return True
    domain = _normalize_domain(str(row.get("domain") or ""))
    if not domain:
        return False
    for key in ("sources", "references", "source_urls"):
        for item in answer.get(key) or []:
            found = _normalize_domain(str((item.get("domain") if isinstance(item, dict) else item) or ""))
            if found == domain or found.endswith("." + domain):
                return True
    return False


def named_ladder(check: dict | None) -> dict:
    """{measured, rows} like the stored market ladder, ordered by questions named in. Who is
    compared comes from the stored ladder; level counts put the owner first (a shared place)."""
    ladder = (check or {}).get("market_ladder") or {}
    rows = [r for r in ladder.get("rows") or [] if isinstance(r, dict)]
    if not ladder.get("measured") or len(rows) < 2 or not any(r.get("is_user") for r in rows):
        return {"measured": False, "rows": []}
    results = [r for r in (check.get("results") or {}).values() if _answers(r)]
    total = len(results)
    if not total:
        return {"measured": False, "rows": []}
    out = []
    for row in rows:
        if row.get("is_user"):
            named = sum(1 for r in results if monday._named_by(r)[1])
        else:
            named = sum(1 for r in results if any(_counts_for(a, row) for a in _answers(r)))
        out.append({**row, "named": named, "total": total, "score": round(100 * named / total)})
    out.sort(key=lambda r: (-r["named"], not r.get("is_user"), clean(r.get("name") or r.get("domain")).lower()))
    return {"measured": True, "rows": out}


def missed_to_rivals(check: dict, rows: list[dict], jobs: list[dict]) -> list[dict]:
    """Questions no AI named the owner in, where a competitor is named in an answer. The "why" is
    only what the check recorded (where those answers came from) and the plan job that targets it."""
    rivals = [r for r in rows if not r.get("is_user")]
    results = check.get("results") or {}
    out = []
    for question in check.get("questions") or []:
        qid = str(question.get("id"))
        answered, named = monday._named_by(results.get(qid))
        if not answered or named:
            continue
        found, sources = [], []
        for rival in rivals:
            hits = [a for a in _answers(results.get(qid)) if named_in_text(a, rival)]
            if hits:
                found.append((rival, hits))
        if not found:
            continue
        found.sort(key=lambda f: -len(f[1]))
        rival, hits = found[0]
        for answer in hits:
            sources += [s for s in [*(answer.get("sources") or []), *(answer.get("references") or [])] if s not in sources]
        out.append({
            "id": qid, "text": clean(question.get("text")),
            "named": [clean(r.get("name") or r.get("domain")) for r, _ in found][:3],
            "ais": len(hits), "answered": len(answered), "raw_sources": sources,
            "job": next((i for i, j in enumerate(jobs, 1) if not j.get("done_at")
                         and any(str(t.get("id")) == qid for t in j.get("targets") or [])), None),
        })
    out.sort(key=lambda q: (q["job"] is None, -q["ais"]))
    return out
