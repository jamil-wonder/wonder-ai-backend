"""The Website page (canvas D15): "What AI can and can't find on your site".

Brief: the health total must follow visibly from what is listed beneath it. Every point of the score
belongs to exactly one line here, so 100 minus the points missing from the lines is the total.
Checklist names (canonical, sitemap, structured data) are put into plain words."""
from __future__ import annotations

from .engine import clean


def _n(parts: dict, key: str) -> int:
    value = parts.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def has_parts(scrape: dict) -> bool:
    """Older saved checks kept area percentages instead of the points; those can't be listed."""
    scores = (scrape or {}).get("scores") or {}
    return "businessName" in (scores.get("coreIdentity") or {}) and "phone" in (scores.get("contact") or {})


def score_lines(scrape: dict) -> list[dict]:
    scores = scrape.get("scores") or {}
    ident, contact = scores.get("coreIdentity") or {}, scores.get("contact") or {}
    hours, trust = scores.get("operating") or {}, scores.get("trust") or {}
    schema, tech = scores.get("schema") or {}, scores.get("technical") or {}
    lines = []

    def line(key: str, title: str, checks: list[tuple[int, int, str]]) -> None:
        """checks: (points got, points possible, what's wrong when short)."""
        lost = sum(most - got for got, most, _ in checks)
        detail = " ".join(why for got, most, why in checks if got < most and why)
        lines.append({"key": key, "title": title, "ok": lost <= 0, "points": max(0, lost), "detail": detail if lost > 0 else ""})

    line("contact", "Your name, address and phone number", [
        (_n(ident, "businessName"), 8, "We couldn't find your business name."),
        (_n(contact, "phone"), 10, "We couldn't find a phone number."),
        (_n(contact, "address"), 8, "We couldn't find an address."),
    ])
    line("email", "An email address", [(_n(contact, "email"), 7, "We couldn't find one on your site.")])
    line("description", "A short description of your business", [(_n(ident, "description"), 9, "Your home page has no description that assistants can read.")])
    line("brand", "Your logo and your site's language", [
        (_n(ident, "logo"), 4, "We couldn't find your logo."),
        (_n(ident, "language"), 4, "Your site doesn't say which language it's in."),
    ])
    visible = _n(hours, "hoursVisible")
    line("hours", "Your opening hours", [
        (visible, 8, "We couldn't find them in text on your site."),
        (_n(hours, "hoursStructured"), 7, "They aren't in the code AI reads." if visible else ""),
    ])
    line("booking", "A way to book online", [(_n(trust, "booking"), 7, "We couldn't find a booking link or form.")])
    found = len(scrape.get("socialLinks") or {})
    line("social", "Links to your social pages", [
        (_n(trust, "socialLinks"), 8, f"We found {found}. Four or more gets full marks." if found else "We couldn't find any links to them."),
    ])
    kind_known = schema.get("hasLocalBusinessType")
    line("schema", "What kind of business you are, in the code AI reads", [
        (_n(schema, "total"), 10,
         "Your site's code doesn't say what kind of business you are." if kind_known is False
         else "Your site's code is missing some of your business details."),
    ])
    line("secure", "A secure connection (https)", [(_n(tech, "ssl"), 3, "Your site doesn't use a secure connection.")])
    line("phones", "It works properly on phones", [(_n(tech, "mobile"), 2, "Your pages don't tell phones how wide to show them.")])
    line("pages", "Help for assistants to find all your pages", [
        (_n(tech, "sitemap"), 2, "We couldn't find a list of your pages (a sitemap)."),
        (_n(tech, "canonical"), 2, "Your pages don't say which address is the main one."),
        (_n(tech, "robots"), 1, "There's no robots.txt file."),
    ])
    return lines


def bots_line(scrape: dict) -> dict | None:
    """Not part of the score. Left out when the check couldn't tell."""
    access = scrape.get("aiBotAccess") or {}
    known = [(label, access.get(key)) for key, label in (("gptbot", "ChatGPT"), ("claudebot", "Claude"), ("perplexitybot", "Perplexity"))
             if isinstance(access.get(key), bool)]
    if not known:
        return None
    blocked = [label for label, allowed in known if not allowed]
    return {"key": "bots", "title": "AI assistants are allowed to read your site", "ok": not blocked, "points": 0,
            "detail": f"Your robots.txt file blocks {', '.join(blocked)}." if blocked else ""}


JOB_LINES = {"website:robots": "bots", "website:local-schema": "schema", "website:viewport": "phones", "website:sitemap": "pages"}


def view(scrape: dict | None, jobs: list[dict], coming: list[dict]) -> dict:
    scrape = scrape or {}
    total = (scrape.get("scores") or {}).get("total")
    reached = (scrape.get("fetch") or {}).get("ok", True) is not False
    if not reached or not isinstance(total, (int, float)):
        return {"health": None, "lines": [], "detailed": False}
    if not has_parts(scrape):
        return {"health": round(total), "lines": [], "detailed": False}

    lines = score_lines(scrape)
    bots = bots_line(scrape)
    if bots:
        lines.insert(1, bots)
    tags: dict[str, str] = {}
    for job in jobs or []:
        key = JOB_LINES.get(str(job.get("id")))
        if key:
            tags[key] = "ticked" if job.get("done_at") else "plan"
        elif str(job.get("id", "")).startswith("website:say-") and not job.get("done_at"):
            lines.append({"key": job["id"], "title": clean(job.get("instruction")), "ok": False, "points": 0,
                          "detail": clean(job.get("why")), "tag": "plan"})
    for item in coming or []:
        key = JOB_LINES.get(str(item.get("key")))
        if key:
            tags.setdefault(key, "coming")
    for entry in lines:
        if not entry["ok"] and not entry.get("tag"):
            entry["tag"] = tags.get(entry["key"], "")
    # what's found first, then what's holding it back, the most points first
    lines.sort(key=lambda e: (not e["ok"], 0 if e["ok"] else -e["points"]))
    return {"health": round(total), "lines": lines, "detailed": True}
