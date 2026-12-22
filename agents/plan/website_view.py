"""The Website page (canvas D15): "What AI can and can't find on your site".

Brief: the health total must follow visibly from what is listed beneath it. Every point of the score
belongs to exactly one line here, so 100 minus the points missing from the lines is the total.
Checklist names (canonical, sitemap, structured data) are put into plain words."""
from __future__ import annotations

from agents.phase5.question_profile import family_for

from .engine import clean

# C23: what is checked depends on the kind of business. A marketing agency's customers don't look for
# opening hours or a booking button, so they are not asked for and don't cost points.
HOURS_MATTER = {"hospitality", "health", "personal_care", "retail", "local_service", "automotive", "general"}
BOOKING_MATTER = {"hospitality", "health", "personal_care", "local_service", "general"}
HOURS_POINTS, BOOKING_POINTS = 15, 7


def _n(parts: dict, key: str) -> int:
    value = parts.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def has_parts(scrape: dict) -> bool:
    """Older saved checks kept area percentages instead of the points; those can't be listed."""
    scores = (scrape or {}).get("scores") or {}
    return "businessName" in (scores.get("coreIdentity") or {}) and "phone" in (scores.get("contact") or {})


def score_lines(scrape: dict, family: str = "general") -> list[dict]:
    scores = scrape.get("scores") or {}
    ident, contact = scores.get("coreIdentity") or {}, scores.get("contact") or {}
    hours, trust = scores.get("operating") or {}, scores.get("trust") or {}
    schema, tech = scores.get("schema") or {}, scores.get("technical") or {}
    lines = []

    def line(key: str, title: str, checks: list[tuple[int, int, str]], names: list[str] | None = None) -> None:
        """checks: (points got, points possible, what's wrong when short). `names` (one per check) lets a
        combined line say only the part that is missing: "Your address", not "name, address and phone"."""
        lost = sum(most - got for got, most, _ in checks)
        detail = " ".join(why for got, most, why in checks if got < most and why)
        if names and lost > 0:
            short = [n for (got, most, _), n in zip(checks, names) if got < most]
            if short:
                title = "Your " + (short[0] if len(short) == 1 else ", ".join(short[:-1]) + " and " + short[-1])
        lines.append({"key": key, "title": title, "ok": lost <= 0, "points": max(0, lost), "detail": detail if lost > 0 else ""})

    line("contact", "Your name, address and phone number", [
        (_n(ident, "businessName"), 8, "We couldn't find your business name."),
        (_n(contact, "phone"), 10, "We couldn't find a phone number."),
        (_n(contact, "address"), 8, "We couldn't find an address."),
    ], names=["name", "phone number", "address"])
    line("email", "An email address", [(_n(contact, "email"), 7, "We couldn't find one on your site.")])
    line("description", "A short description of your business", [(_n(ident, "description"), 9, "Your home page has no description that assistants can read.")])
    line("brand", "Your logo and your site's language", [
        (_n(ident, "logo"), 4, "We couldn't find your logo."),
        (_n(ident, "language"), 4, "Your site doesn't say which language it's in."),
    ])
    visible = _n(hours, "hoursVisible")
    if family in HOURS_MATTER:
        line("hours", "Your opening hours", [
            (visible, 8, "We couldn't find them in text on your site."),
            (_n(hours, "hoursStructured"), 7, "They aren't in the code AI reads." if visible else ""),
        ])
    if family in BOOKING_MATTER:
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


def adjusted_total(scrape: dict, family: str) -> float | None:
    """The health total with the checks that don't apply to this kind of business counted as full marks,
    so the lines listed still add up to 100 minus the total."""
    scores = scrape.get("scores") or {}
    total = scores.get("total")
    if not isinstance(total, (int, float)) or not has_parts(scrape):
        return total if isinstance(total, (int, float)) else None
    hours, trust = scores.get("operating") or {}, scores.get("trust") or {}
    back = 0
    if family not in HOURS_MATTER:
        back += max(0, HOURS_POINTS - _n(hours, "hoursVisible") - _n(hours, "hoursStructured"))
    if family not in BOOKING_MATTER:
        back += max(0, BOOKING_POINTS - _n(trust, "booking"))
    return min(100, total + back)


def view(scrape: dict | None, jobs: list[dict], coming: list[dict], category: str = "", sub_type: str = "") -> dict:
    scrape = scrape or {}
    family = family_for(category, sub_type)
    total = adjusted_total(scrape, family)
    reached = (scrape.get("fetch") or {}).get("ok", True) is not False
    if not reached or not isinstance(total, (int, float)):
        return {"health": None, "lines": [], "detailed": False}
    if not has_parts(scrape):
        return {"health": round(total), "lines": [], "detailed": False}

    lines = score_lines(scrape, family)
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
