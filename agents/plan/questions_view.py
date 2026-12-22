"""The Questions page and the one-question page (rebuild brief, "Pages after setup").

Read from the same check as Home, and counted the same way, so "AI named you in N of 20" is one
number everywhere. "Named instead" lists only competitors we know by name and can find in that
answer: it is never a guess at who else the answer meant."""
from __future__ import annotations

import re

from . import engine, monday

ANSWER_LIMIT = 6000
OUR_PLACEHOLDER = re.compile(r'^\s*(For ".{0,400}?", your brand\b|Target \S+ (was not verified|appears in returned results))', re.S)
WEB_ADDRESS = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)*\.[a-z]{2,}")


def _asked(check: dict, tracked: list[dict]) -> list[dict]:
    """The check's questions with their group (taken from the business's saved list)."""
    types = {str(q.get("id")): q.get("type") for q in tracked or [] if isinstance(q, dict)}
    out = []
    for question in check.get("questions") or []:
        qid = str(question.get("id"))
        kind = types.get(qid.lstrip("q")) or types.get(qid) or question.get("category") or "non-branded"
        out.append({"id": qid, "text": engine.clean(question.get("text")), "type": kind})
    return out


def question_list(check: dict, tracked: list[dict]) -> dict:
    rows = []
    for question in _asked(check, tracked):
        answered, named = monday._named_by((check.get("results") or {}).get(question["id"]))
        if answered:
            rows.append({**question, "answered": len(answered), "named_by": len(named)})
    total = len(rows)
    named = sum(1 for r in rows if r["named_by"])
    by_most = sum(1 for r in rows if r["named_by"] * 2 > r["answered"])
    return {"questions": rows, "named": named, "named_by_most": by_most, "total": total}


def plain_answer(text: str) -> str:
    """The answer's own words, without the markdown and footnote marks around them."""
    out = str(text or "")
    if OUR_PLACEHOLDER.match(out):
        return ""
    out = re.sub(r"\[([^\]]+)\]\((?:https?://)[^)]*\)", r"\1", out)  # links keep their words
    out = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", out)  # [1], [2, 3]
    out = re.sub(r"(\*\*|__|`)", "", out)
    out = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", out)
    out = re.sub(r"[ \t]+", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out if len(out) <= ANSWER_LIMIT else out[:ANSWER_LIMIT].rsplit(" ", 1)[0] + "…"


def sources_of(answer: dict, own: str) -> list[dict]:
    seen: list[str] = []
    for raw in [*(answer.get("sources") or []), *(answer.get("references") or [])]:
        domain = engine.host(raw)
        if domain and WEB_ADDRESS.fullmatch(domain) and domain not in seen:
            seen.append(domain)
    out = []
    for domain in seen[:6]:
        label = "Your website" if domain == own else engine.DIRECTORIES.get(domain) or engine.PUBLICATIONS.get(domain) or domain
        out.append({"domain": domain, "label": label, "yours": domain == own})
    return out


def question_detail(check: dict, tracked: list[dict], qid: str, own: str, rivals: list[str], jobs: list[dict]) -> dict | None:
    question = next((q for q in _asked(check, tracked) if q["id"] == qid), None)
    if question is None:
        return None
    providers = ((check.get("results") or {}).get(qid) or {}).get("providers") or {}
    answered, named = monday._named_by((check.get("results") or {}).get(qid))
    answers = []
    for ai in engine.AI_ORDER:
        answer = providers.get(ai)
        if not isinstance(answer, dict):
            continue
        ok = ai in answered
        text = plain_answer(answer.get("llm_response")) if ok else ""
        instead = []
        if ok and ai not in named:
            instead = [r for r in rivals if re.search(rf"(?<!\w){re.escape(r)}(?!\w)", text, re.I)]
        # counted as named because it used your website, though the answer doesn't say your name
        cited_only = ai in named and answer.get("named_in_answer") is False and bool(answer.get("cited_as_source"))
        answers.append({"ai": ai, "label": engine.AI_LABELS[ai], "answered": ok, "named": ai in named, "cited_only": cited_only, "text": text,
                        "named_instead": instead[:4], "sources": sources_of(answer, own) if ok else []})
    # "How to win this question": only jobs in the current plan that really go after it
    win = [{"number": i, "instruction": j.get("instruction"), "done": bool(j.get("done_at"))}
           for i, j in enumerate(jobs, 1) if any(str(t.get("id")) == qid for t in j.get("targets") or [])]
    return {**question, "answered": len(answered), "named_by": len(named), "answers": answers, "plan_jobs": win}


def saved_text(tracked: list[dict], qid: str) -> str:
    """The wording the next check will ask ("" when there's no saved question with that id)."""
    for q in tracked or []:
        if isinstance(q, dict) and str(q.get("id")) in (qid, qid.lstrip("q")):
            return engine.clean(q.get("query"))
    return ""


def change_question(tracked: list[dict], qid: str, text: str) -> tuple[list[dict], str]:
    """(the saved list with that one question reworded, "") or ([], why it can't be saved).
    Only the wording changes: the group stays, and there are still as many questions."""
    text = " ".join(str(text or "").split())
    if not 8 <= len(text) <= 300:
        return [], "A question needs between 8 and 300 characters."
    if not saved_text(tracked, qid):
        return [], "That question isn't one of your saved questions."
    ids = (qid, qid.lstrip("q"))
    if any(str(q.get("id")) not in ids and engine.clean(q.get("query")).lower() == text.lower() for q in tracked if isinstance(q, dict)):
        return [], "You already ask that question."
    return [{**q, "query": text} if isinstance(q, dict) and str(q.get("id")) in ids else q for q in tracked], ""
