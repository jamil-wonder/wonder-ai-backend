"""The Monday email (rebuild brief, "Emails"): where the customer stands and what to do this week.

Everything in it comes from two real checks and the saved plan. No AI writes any of it.
Rules from the brief: the subject carries the score, its movement and the plan; at most three
"what moved" lines naming the real questions; drops first; "what your work did" only when jobs
were finished, and honest when nothing has shown yet; the first week has no movement."""
from __future__ import annotations

from html import escape

from .engine import AI_LABELS, AI_ORDER, TYPE_LABELS, clean, join_words, plural

MAX_MOVES = 3


def _named_by(result) -> tuple[set[str], set[str]]:
    """(AIs that answered, AIs that named the business) for one question."""
    providers = (result or {}).get("providers") if isinstance(result, dict) else None
    answered = {k for k, v in (providers or {}).items() if isinstance(v, dict) and v.get("fetch_status", "ok") == "ok"}
    return answered, {k for k in answered if providers[k].get("mentioned")}


def _questions(job: dict | None) -> dict[str, str]:
    return {str(q.get("id")): clean(q.get("text")) for q in (job or {}).get("questions") or []}


def comparable(current: dict, previous: dict | None) -> list[str]:
    """Questions asked in both checks with the same wording (an edited question starts again)."""
    if not previous:
        return []
    now, before = _questions(current), _questions(previous)
    return [q for q in now if before.get(q) == now[q] and q in (previous.get("results") or {})]


def named_count(job: dict, ids=None) -> int:
    results = job.get("results") or {}
    return sum(1 for q in (ids if ids is not None else results) if _named_by(results.get(q))[1])


def _labels(ais: set[str]) -> str:
    return join_words([AI_LABELS[a] for a in AI_ORDER if a in ais])


def _changes(current: dict, previous: dict, qid: str) -> tuple[set[str], set[str]]:
    """(AIs that started naming you, AIs that stopped) - only AIs that answered both times."""
    asked_now, named_now = _named_by((current.get("results") or {}).get(qid))
    asked_before, named_before = _named_by((previous.get("results") or {}).get(qid))
    both = asked_now & asked_before
    return (named_now - named_before) & both, (named_before - named_now) & both


def _place(job: dict) -> tuple[int, int, frozenset] | None:
    ladder = job.get("market_ladder") or {}
    rows = [r for r in ladder.get("rows") or [] if isinstance(r, dict)]
    me = next((i for i, r in enumerate(rows) if r.get("is_user")), None)
    if not ladder.get("measured") or me is None or len(rows) < 2:
        return None
    others = frozenset(str(r.get("domain") or r.get("name")) for r in rows if not r.get("is_user"))
    return me + 1, len(rows), others


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def what_moved(current: dict, previous: dict | None) -> list[str]:
    """Up to three lines: losses first, whole questions before single AIs, then the competitor change."""
    if not previous:
        return []
    text = _questions(current)
    moves = []
    for qid in comparable(current, previous):
        gained, lost = _changes(current, previous, qid)
        was = bool(_named_by(previous["results"].get(qid))[1])
        now = bool(_named_by((current.get("results") or {}).get(qid))[1])
        if lost:
            whole = was and not now
            line = f"Lost: “{text[qid]}”. No AI names you now." if whole else f"“{text[qid]}”: {_labels(lost)} stopped naming you."
            moves.append(((0, not whole, -len(lost)), line))
        if gained:
            whole = now and not was
            line = (f"Won: “{text[qid]}”. {_labels(gained)} now name{'s' if len(gained) == 1 else ''} you." if whole
                    else f"“{text[qid]}”: {_labels(gained)} started naming you.")
            moves.append(((1, not whole, -len(gained)), line))
    lines = [line for _, line in sorted(moves, key=lambda m: m[0])]
    before, after = _place(previous), _place(current)
    competitor = ""
    # a different set of competitors isn't a movement
    if before and after and before[2] == after[2] and before[0] != after[0]:
        direction = "up" if after[0] < before[0] else "down"
        competitor = f"Against your competitors you're {_ordinal(after[0])} of {after[1]}, {direction} from {_ordinal(before[0])}."
    if competitor:
        return lines[:MAX_MOVES - 1] + [competitor]
    return lines[:MAX_MOVES]


def work_items(finished: list[dict], current: dict, previous: dict | None) -> list[dict]:
    """One {title, detail, won} per finished job. A change after a job is reported as "since you
    did it", not as proof."""
    if not previous:
        return []
    same = set(comparable(current, previous))
    items = []
    for job in finished:
        title = clean(job.get("instruction"))
        targets = [t for t in job.get("targets") or [] if t.get("id") in same]
        won = []
        for target in targets:
            gained, _ = _changes(current, previous, target["id"])
            if gained:
                won.append((target, gained))
        if won:
            target, gained = won[0]
            more = f", and on {len(won) - 1} more of its questions" if len(won) > 1 else ""
            verb = "names" if len(gained) == 1 else "name"
            items.append({"won": True, "title": f"Since you did “{title}”",
                          "detail": f"{_labels(gained)} now {verb} you for “{target['text']}”{more}."})
        elif targets:
            items.append({"won": False, "title": f"“{title}” hasn't shown a change yet",
                          "detail": "We'll keep checking."})
        else:
            items.append({"won": False, "title": f"“{title}” isn't tied to one question",
                          "detail": "So there's no single result to show. We'll keep checking."})
    return items


def work_done(finished: list[dict], current: dict, previous: dict | None) -> list[str]:
    """The same, as one line each for the email."""
    lines = []
    for item in work_items(finished, current, previous):
        if item["won"]:
            lines.append(f"{item['title']}, {item['detail']}")
        else:
            detail = item["detail"][0].lower() + item["detail"][1:] if item["detail"].startswith("So ") else item["detail"]
            lines.append(f"{item['title']}{', ' if detail.startswith('so ') else '. '}{detail}")
    return lines


def movement_words(score: float, previous_score: float | None) -> str:
    """"up 4" / "down 3" / "same as last week" / "" (first week)."""
    if previous_score is None:
        return ""
    change = round(score) - round(previous_score)
    if change == 0:
        return "same as last week"
    return f"{'up' if change > 0 else 'down'} {abs(change)}"


def subject(score: float, previous_score: float | None, jobs: int) -> str:
    moved = movement_words(score, previous_score)
    if not moved:
        head = f"Your Wonderscore is {round(score)}"
    elif moved == "same as last week":
        head = f"{round(score)}, same as last week"
    else:
        head = f"{round(score)} this week, {moved}"
    return f"{head}. Your {jobs} job{'' if jobs == 1 else 's'} for this week" if jobs else head


def score_line(score: float, previous_score: float | None, current: dict, previous: dict | None) -> str:
    moved = movement_words(score, previous_score)
    if not moved:
        first = f"Your Wonderscore is {round(score)}."
    elif moved == "same as last week":
        first = f"Your Wonderscore is {round(score)}, the same as last week."
    else:
        first = f"Your Wonderscore is {round(score)}, {moved} from last week."
    total = len(current.get("results") or {})
    now = named_count(current)
    second = f" AI names you in {now} of your {plural(total, 'question')}"
    # "up from 13" only when all the questions are the same as last time
    if previous and len(comparable(current, previous)) == total:
        before = named_count(previous)
        if before != now:
            second = f" AI now names you in {now} of your {plural(total, 'question')}, {'up' if now > before else 'down'} from {before}"
    return f"{first}{second}."


def draft_note(job: dict) -> str:
    draft = job.get("draft") or {}
    if not draft:
        return ""
    what = {"code": "The code is", "page": "The page is", "email": "The email is", "listing": "The listing text is"}.get(draft.get("kind"), "It is")
    gaps = " Fill in the parts in [square brackets]." if draft.get("fill_in") else ""
    return f"{what} written for you.{gaps}"


def build_email(
    *, name: str, business_name: str, score: float, previous_score: float | None, current: dict, previous: dict | None,
    jobs: list[dict], finished: list[dict], plan_url: str, settings_url: str,
) -> tuple[str, str, str]:
    """-> (subject, html, text)"""
    business = clean(business_name) or "your business"
    todo = [j for j in jobs if not j.get("done_at")]
    line = score_line(score, previous_score, current, previous)
    moved = what_moved(current, previous)
    worked = work_done(finished, current, previous)
    title = subject(score, previous_score, len(todo))

    text = [f"Hi {clean(name) or 'there'},", "", line]
    for heading, lines in (("What moved", moved), ("What your work did", worked)):
        if lines:
            text += ["", heading] + [f"- {l}" for l in lines]
    text += ["", "This week's plan"]
    for i, job in enumerate(todo, 1):
        note = draft_note(job)
        text += [f"{i}. {TYPE_LABELS.get(job['type'], '')}, about {job['minutes']} minutes",
                 f"   {job['instruction']}", f"   {job['why']}"] + ([f"   {note}"] if note else [])
    if not todo:
        text += ["Open your plan to see this week's jobs." if not jobs else "You've done all of this week's jobs."]
    footer = f"You're getting this because weekly emails are on for {business}."
    text += ["", f"Open my plan: {plan_url}", "", footer, f"Change or stop these emails: {settings_url}"]

    def block(heading: str, lines: list[str]) -> str:
        if not lines:
            return ""
        items = "".join(f'<p style="margin:0 0 8px 0;font-size:14px;line-height:21px;color:#23211b;">{escape(l)}</p>' for l in lines)
        return f'<h2 style="margin:22px 0 8px 0;font-size:15px;color:#15463b;">{escape(heading)}</h2>{items}'

    cards = "".join(
        f'<div style="margin:0 0 10px 0;padding:14px 16px;border:1px solid #ece3d1;border-radius:14px;background:#fdfcf8;">'
        f'<div style="font-size:12px;color:#8a8273;">{escape(TYPE_LABELS.get(j["type"], ""))} · About {int(j["minutes"])} minutes</div>'
        f'<div style="margin-top:3px;font-size:15px;line-height:21px;font-weight:700;color:#23211b;">{escape(j["instruction"])}</div>'
        f'<div style="margin-top:4px;font-size:13.5px;line-height:20px;color:#5a574e;">{escape(j["why"])}</div>'
        + (f'<div style="margin-top:6px;font-size:13px;color:#15463b;font-weight:700;">{escape(draft_note(j))}</div>' if draft_note(j) else "")
        + "</div>"
        for j in todo
    ) or f'<p style="font-size:14px;color:#23211b;">{escape(text[text.index("This week" + chr(39) + "s plan") + 1])}</p>'

    html = f"""<div style="margin:0;padding:0;background:#faf8f3;">
  <div style="font-family:Arial,Helvetica,sans-serif;max-width:560px;margin:0 auto;padding:24px 16px;color:#23211b;">
    <div style="background:#ffffff;border:1px solid #ece3d1;border-radius:20px;padding:26px 24px;">
      <div style="font-size:19px;font-weight:700;color:#15463b;">&#10022; Wonderscore</div>
      <p style="margin:18px 0 0 0;font-size:18px;line-height:27px;font-weight:700;color:#23211b;">{escape(line)}</p>
      {block("What moved", moved)}
      {block("What your work did", worked)}
      <h2 style="margin:22px 0 10px 0;font-size:15px;color:#15463b;">This week&#39;s plan</h2>
      {cards}
      <a href="{escape(plan_url)}" style="display:inline-block;margin-top:12px;padding:13px 24px;border-radius:12px;background:#15463b;color:#ffffff;font-size:15px;font-weight:700;text-decoration:none;">Open my plan</a>
    </div>
    <p style="margin:16px 0 0 0;text-align:center;font-size:12px;line-height:18px;color:#8a8273;">{escape(footer)}<br>
      <a href="{escape(settings_url)}" style="color:#15463b;">Change or stop these emails</a></p>
  </div>
</div>"""
    return title, html, "\n".join(text)
