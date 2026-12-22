"""This week's plan: the rules, with no AI and no network in them.

The brief's rules, which everything here serves:
- a job has a type, an instruction (starting with a verb), a time, a reason tied to what was
  actually seen, two to four steps, and a draft where one is needed. Anything less is not shown;
- website fixes come first, then content that goes after questions the AIs missed, then one
  place the AIs get their answers from;
- "could win" is only said about questions no AI named the business for;
- never a score or an area name as a job, never a job that was already ticked off, and
  unfinished jobs carry over;
- under an hour in all.
If nothing specific is known, there is no job: fewer than three is better than a made-up one."""
from __future__ import annotations

import json
import re
from collections import Counter
from urllib.parse import urlparse

MAX_JOBS = 3
MAX_MINUTES = 60
AI_LABELS = {"chatgpt": "ChatGPT", "claude": "Claude", "gemini": "Gemini", "perplexity": "Perplexity"}
AI_ORDER = ["chatgpt", "claude", "gemini", "perplexity"]
TYPE_LABELS = {"website": "Website fix", "content": "Content", "bonus": "Bonus: get mentioned"}


def clean(value) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def host(value: str) -> str:
    raw = clean(value).lower()
    if "://" in raw:
        raw = urlparse(raw).netloc
    return raw.split("/")[0].removeprefix("www.")


def join_words(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


# ----------------------------------------------------------------------------- what the check found

def find_gaps(job_doc: dict, question_types: dict[str, str], rivals: list[str]) -> list[dict]:
    """Questions where at least one AI did not name the business (questions that contain the
    business's own name are left out: a page cannot "win" those). `lost` = no AI named it."""
    gaps = []
    texts = {str(q.get("id")): clean(q.get("text")) for q in job_doc.get("questions") or []}
    for qid, result in (job_doc.get("results") or {}).items():
        kind = question_types.get(str(qid).lstrip("q")) or question_types.get(str(qid)) or ""
        if kind == "branded":
            continue
        providers = result.get("providers") if isinstance(result, dict) else None
        if not isinstance(providers, dict):
            continue
        answered = {k: v for k, v in providers.items() if isinstance(v, dict) and v.get("fetch_status", "ok") == "ok"}
        missed = [k for k in AI_ORDER if k in answered and not answered[k].get("mentioned")]
        if not missed:
            continue
        missed_text = " ".join(str(answered[k].get("llm_response") or "") for k in missed)
        named = [r for r in rivals if r and re.search(rf"(?<!\w){re.escape(r)}(?!\w)", missed_text, re.I)]
        refs: set[tuple[str, str]] = set()
        for ai in missed:
            for source in [*(answered[ai].get("references") or []), *(answered[ai].get("sources") or [])]:
                if host(source):
                    refs.add((host(source), ai))
        gaps.append({
            "id": str(qid),
            "text": texts.get(str(qid), ""),
            "group": kind,
            "missed": missed,
            "answered": len(answered),
            "lost": len(missed) == len(answered),
            "rivals": named,
            "sources": sorted(refs),
        })
    # lost questions first, then those a competitor is winning, then the ones most AIs miss
    gaps.sort(key=lambda g: (not g["lost"], not g["rivals"], -len(g["missed"]), int(re.sub(r"\D", "", g["id"]) or 0)))
    return gaps


def count_lost(job_doc: dict) -> int:
    """Questions (all of them) where no AI named the business - the score screen's number."""
    total = 0
    for result in (job_doc.get("results") or {}).values():
        providers = (result or {}).get("providers") or {}
        answered = [p for p in providers.values() if isinstance(p, dict) and p.get("fetch_status", "ok") == "ok"]
        if answered and not any(p.get("mentioned") for p in answered):
            total += 1
    return total


def targets_of(gaps: list[dict]) -> list[dict]:
    return [{"id": g["id"], "text": g["text"], "lost": g["lost"], "missed_by": [AI_LABELS[a] for a in g["missed"]]} for g in gaps]


def impact_line(targets: list[dict], total_lost: int) -> str:
    """Only claims what the targets support."""
    if not targets:
        return ""
    lost = sum(1 for t in targets if t["lost"])
    if lost:
        return f"Could win you {lost} of the {plural(total_lost, 'question')} you're missing."
    ais = [AI_LABELS[a] for a in AI_ORDER if any(AI_LABELS[a] in t["missed_by"] for t in targets)]
    return f"Goes after {plural(len(targets), 'question')} where {join_words(ais)} didn't name you."


def content_why(chosen: list[dict]) -> str:
    """The reason, built from the answers themselves - never written by AI."""
    lost = [g for g in chosen if g["lost"]]
    first = (lost or chosen)[0]
    if lost:
        text = f"No AI named you for “{first['text']}”"
        text += f" and {len(lost) - 1} more like it." if len(lost) > 1 else "."
    else:
        ais = join_words([AI_LABELS[a] for a in first["missed"]])
        text = f"{ais} didn't name you for “{first['text']}”"
        text += f" and on {len(chosen) - 1} more like it." if len(chosen) > 1 else "."
    rivals = Counter(r for g in chosen for r in g["rivals"])
    if rivals:
        top = [name for name, _ in rivals.most_common(2)]
        text += f" {join_words(top)} {'were' if len(top) > 1 else 'was'} named instead."
    return text


# ----------------------------------------------------------------------------- website fixes

LOCAL_SCHEMA_TYPES = {
    "restaurant & food": "Restaurant", "restaurant": "Restaurant", "cafe": "CafeOrCoffeeShop", "bakery": "Bakery",
    "bar & pub": "BarOrPub", "hotel & accommodation": "Hotel", "hotel": "Hotel", "retail & shopping": "Store",
    "retail": "Store", "health & wellness": "HealthAndBeautyBusiness", "beauty & personal care": "BeautySalon",
    "fitness": "ExerciseGym", "automotive": "AutomotiveBusiness", "real estate": "RealEstateAgent",
}


def is_online(location: str) -> bool:
    return clean(location).lower() in {"online / everywhere", "online", "everywhere", "worldwide", ""}


def _street_of(entry: dict) -> str:
    """"Soho · 25 Broadwick St, W1F 0DF" -> "25 Broadwick St" ("" when unsure)."""
    for part in re.split(r"\s*[,·|]\s*", clean(entry.get("address"))):
        if re.match(r"^\d+[A-Za-z]?\s+[A-Za-z]", part) or re.search(r"\b(street|st|road|rd|lane|court|place|square|avenue|row|way)\b\.?$", part, re.I):
            return part
    return ""


def schema_draft(business: dict, scrape: dict, schema_type: str) -> dict:
    """The exact code to paste. Only what the site itself publishes is filled in."""
    name = clean(business.get("businessName"))
    url = clean(business.get("url"))
    places = [l for l in scrape.get("locations") or [] if isinstance(l, dict)] or [{}]
    phones = [clean(p) for p in scrape.get("phones") or [] if clean(p)]
    blocks = []
    for place in places[:5]:
        several = len(places) > 1
        address = {
            "@type": "PostalAddress",
            "streetAddress": _street_of(place) or "[STREET ADDRESS]",
            "addressLocality": clean(place.get("city")) or "[TOWN OR CITY]",
            "postalCode": clean(place.get("postalCode")) or "[POSTCODE]",
        }
        if clean(place.get("country")):
            address["addressCountry"] = "GB" if clean(place.get("country")) == "UK" else clean(place.get("country"))
        label = clean(place.get("area"))
        blocks.append({
            "@context": "https://schema.org",
            "@type": schema_type,
            "name": f"{name} {label}".strip() if several and label else name,
            "url": url,
            # with several branches we can't tell which number belongs to which
            "telephone": phones[0] if len(phones) == 1 and not several else "[PHONE NUMBER]",
            "address": address,
            "openingHours": "[OPENING HOURS, for example Mo-Sa 12:00-22:00]",
        })
    body = json.dumps(blocks if len(blocks) > 1 else blocks[0], indent=2, ensure_ascii=False)
    return {"kind": "code", "title": "Code to add to your home page", "body": f'<script type="application/ld+json">\n{body}\n</script>'}


def placeholders(text: str) -> list[str]:
    found: list[str] = []
    # [LIKE THIS] - the "[" that opens a JSON list is not a gap to fill
    for match in re.findall(r"\[([A-Z][^\[\]\n{}\"]{1,70})\]", text or ""):
        if match not in found:
            found.append(match)
    return found


def _job(kind: str, key: str, instruction: str, minutes: int, why: str, steps: list[str], targets=None, draft=None) -> dict:
    if draft:
        draft = {**draft, "fill_in": placeholders(draft.get("body", ""))}
    return {
        "id": f"{kind}:{key}", "type": kind, "instruction": instruction, "minutes": minutes, "why": why,
        "steps": steps, "targets": targets or [], "draft": draft, "done_at": None,
    }


# words a page can leave out and still plainly say the thing
_FILLER = {
    "and", "the", "for", "with", "dining", "services", "service", "support", "integration", "integrations", "setup",
    "management", "solution", "solutions", "options", "online",
}


def mostly_english(text: str) -> bool:
    """A page in another script can't be checked for English wording."""
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.9


def mentions(page_text: str, phrase: str) -> bool:
    """Every meaningful word of the phrase appears (plural or not; "e-commerce" is "ecommerce")."""
    words = [w for w in re.findall(r"[a-z0-9]+", phrase.lower().replace("-", "")) if len(w) > 2 and w not in _FILLER]
    text = page_text.lower().replace("-", "")
    return all(re.search(rf"\b{re.escape(w.rstrip('s'))}", text) for w in words) if words else True


# words that describe a kind of offer rather than name it: "Yoga sessions" is said by "Yoga"
_GENERIC_OFFER = {"session", "service", "dining", "support", "preparation", "sale", "care", "general", "routine", "local",
                  "online", "special", "professional", "appointment", "treatment", "stay", "break", "meal", "option",
                  "experience", "package", "solution", "help", "advice", "provider", "quality", "expert", "friendly"}


def says_offer(page_text: str, phrase: str) -> bool:
    """The home page already says this offer, in its own words: every word that names it appears
    ("Yoga sessions" is said by "Wellness and Yoga"), or its own name does ("Restaurant dining at
    Harry's" is said by "Harry's, our French brasserie")."""
    plain = phrase.replace("-", "").replace("’", "").replace("'", "")
    text = page_text.lower().replace("-", "").replace("’", "").replace("'", "")

    def on_page(word: str) -> bool:
        return bool(re.search(r"\b" + re.escape(word.lower().rstrip("s")), text))

    words = [w for w in re.findall(r"[A-Za-z0-9]+", plain) if len(w) > 2 and w.lower() not in _FILLER]
    owners = [w for w in re.findall(r"[A-Za-z0-9]+(?=[’']s\b)", phrase) if w[0].isupper()]
    names = list(dict.fromkeys(owners + [w for w in words[1:] if w[0].isupper()]))
    if names and all(on_page(w) for w in names):
        return True
    key = [w for w in words if w.lower().rstrip("s") not in _GENERIC_OFFER] or words
    return all(on_page(w) for w in key)


def website_fixes(business: dict, scrape: dict, live: dict, gaps: list[dict]) -> list[dict]:
    """`live` is what was just re-read from the site: {"bot_access": {...} | None, "page_text": str | None}.
    A check that could not be made produces no job."""
    jobs: list[dict] = []
    name = clean(business.get("businessName")) or "your business"
    location = clean(business.get("location"))
    scrape = scrape or {}
    fetched = (scrape.get("fetch") or {}).get("ok", True) is not False

    blocked = [label for key, label in (("gptbot", "GPTBot (ChatGPT)"), ("claudebot", "ClaudeBot (Claude)"), ("perplexitybot", "PerplexityBot (Perplexity)"))
               if (live.get("bot_access") or {}).get(key) is False]
    if blocked:
        jobs.append(_job(
            "website", "robots", "Let the AI assistants read your website", 10,
            f"Your robots.txt file tells {join_words(blocked)} not to read your site, so they can't learn about you from it.",
            ["Open your site's robots.txt file (your web person or SEO plugin can)",
             "Remove the “Disallow: /” line that applies to these assistants",
             "Save it, then open yourwebsite/robots.txt to check the line has gone"],
        ))

    schema_info = ((scrape.get("scores") or {}).get("schema") or {})
    schema_type = LOCAL_SCHEMA_TYPES.get(clean(business.get("category")).lower())
    if fetched and schema_type and not is_online(location) and schema_info.get("hasLocalBusinessType") is False:
        article = "an" if schema_type[0] in "AEIOU" else "a"
        words = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", schema_type).lower()
        jobs.append(_job(
            "website", "local-schema", f"Add {words} details to your home page in the code AI reads", 20,
            f"Your site doesn't state in its code that you are {article} {words}, or where you are. AI assistants use that to place a business.",
            ["Open the code draft and fill in anything in [square brackets]",
             "Paste it into your home page's HTML (most site builders have a “custom code” or header box)",
             "Test the page at validator.schema.org and fix anything it flags"],
            draft=schema_draft(business, scrape, schema_type),
        ))

    text = clean(live.get("page_text"))
    if len(text) > 600 and mostly_english(text):  # too little text means we didn't really read the page
        services = [clean(s) for s in business.get("services") or [] if clean(s)]
        # "Tacos and small plates" is only unsaid if neither half is on the page
        missing = [s for s in services if not any(says_offer(text, part) for part in re.split(r"\s+(?:and|&)\s+|\s*,\s*", s) if part)]
        for service in missing[:2]:
            words = {w.rstrip("s") for w in re.findall(r"[a-z]+", service.lower()) if len(w) > 3}
            about = [g for g in gaps if words and all(w in g["text"].lower() for w in words)]
            jobs.append(_job(
                "website", f"say-{re.sub(r'[^a-z0-9]+', '-', service.lower()).strip('-')}",
                f"Say “{service}” on your home page", 15,
                f"You told us people should find you for “{service}”, but your home page doesn't say it.",
                ["Open your home page in your website editor",
                 f"Add a heading or a short paragraph about your {service}",
                 "Publish the page"],
                targets=targets_of(about),
            ))

    if fetched and scrape.get("hasMobileMeta") is False:
        jobs.append(_job(
            "website", "viewport", "Make your website fit phone screens", 15,
            f"{name}'s pages don't tell phones how wide to show them.",
            ["Ask your web person, or open your theme's header settings",
             'Add <meta name="viewport" content="width=device-width, initial-scale=1"> inside <head>',
             "Check the home page on your phone"],
        ))
    if fetched and scrape.get("sitemapFound") is False and live.get("sitemap_found") is False:
        jobs.append(_job(
            "website", "sitemap", "Add a sitemap to your website", 15,
            "We couldn't find a sitemap, the list of your pages that helps assistants and search engines find them all.",
            ["Turn on the sitemap in your site builder or SEO plugin",
             "Open yourwebsite/sitemap.xml to check it loads",
             "Add the line “Sitemap: https://yourwebsite/sitemap.xml” to robots.txt"],
        ))
    return jobs


# ----------------------------------------------------------------------------- content and bonus

def same_subject(one: str, other: str) -> bool:
    """Two page jobs on mostly the same words would be one page written twice."""
    def words(text: str) -> set[str]:
        found = re.findall(r"[a-z0-9]+", text.lower().replace("-", ""))
        return {w.rstrip("s") for w in found if len(w) > 2 and w not in {"add", "page", "about", "and", "the", "for", "with", "your", "website"}}

    a, b = words(one), words(other)
    return bool(a and b) and len(a & b) / min(len(a), len(b)) >= 0.5


def proper_case(topic: str, sources: list[str]) -> str:
    """Gives names their capitals back ("bangladeshi" -> "Bangladeshi", "ecommerce" stays): a word
    takes a capital only if the sources always write it with one in the middle of a sentence."""
    seen: dict[str, set[str]] = {}
    for text in sources:
        for sentence in re.split(r"(?<=[.!?:])\s+|\n+", str(text or "")):
            for word in re.findall(r"[A-Za-z][A-Za-z'’-]*", sentence)[1:]:
                seen.setdefault(word.lower(), set()).add(word)

    def fix(match: re.Match) -> str:
        word = match.group(0)
        forms = seen.get(word.lower()) or set()
        return next(iter(forms)) if len(forms) == 1 and word.islower() and not next(iter(forms)).islower() else word

    return re.sub(r"[A-Za-z][A-Za-z'’-]*", fix, topic)


def page_title(topic: str) -> str:
    """Reads correctly whatever the topic is ("about bangladeshi ecommerce platform" did not)."""
    return f"Add a “{topic[:1].upper()}{topic[1:]}” page to your website"


def retitled(job: dict, sources: list[str]) -> dict:
    """Plans saved with the old "Add a page about x" wording are shown in the new one."""
    old = "Add a page about "
    text = str(job.get("instruction") or "")
    if job.get("type") != "content" or not text.startswith(old):
        return job
    known = [*sources, *(t.get("text") for t in job.get("targets") or [])]
    return {**job, "instruction": page_title(proper_case(text[len(old):], known))}


def content_job(chosen: list[dict], topic: str, draft: dict, total_lost: int, social: str = "") -> dict | None:
    topic = clean(topic).strip(" .\"'").rstrip("?")
    if not chosen or not topic or len(topic) > 80 or len(clean(draft.get("body"))) < 200:
        return None
    topic = re.sub(r"^(a|an|the)\s+|\s+page$", "", topic, flags=re.I)
    key = "+".join(sorted((g["id"] for g in chosen), key=lambda v: int(re.sub(r"\D", "", v) or 0)))
    job = _job(
        "content", key, page_title(proper_case(topic, [g["text"] for g in chosen])), 25, content_why(chosen),
        ["Open the draft and fill in anything in [square brackets]",
         "Add it to your website as a new page",
         "Link to it from your home page or menu"],
        targets=targets_of(chosen), draft={**draft, "kind": "page"},
    )
    # a short post to go with the page; no "could win" is ever claimed for it
    if len(clean(social)) >= 40:
        job["social"] = {"title": f"{topic[:1].upper()}{topic[1:]} post", "body": social.strip(), "fill_in": placeholders(social)}
    return job


# Places that list or write about other businesses, with how a business gets in
DIRECTORIES = {
    "tripadvisor.co.uk": "Tripadvisor", "tripadvisor.com": "Tripadvisor", "opentable.co.uk": "OpenTable", "opentable.com": "OpenTable",
    "thefork.com": "TheFork", "thefork.co.uk": "TheFork", "squaremeal.co.uk": "SquareMeal", "designmynight.com": "DesignMyNight",
    "yelp.com": "Yelp", "yelp.co.uk": "Yelp", "quandoo.co.uk": "Quandoo", "booking.com": "Booking.com", "trustpilot.com": "Trustpilot",
    "yell.com": "Yell", "checkatrade.com": "Checkatrade", "treatwell.co.uk": "Treatwell", "clutch.co": "Clutch", "g2.com": "G2",
    "capterra.com": "Capterra", "capterra.co.uk": "Capterra", "getapp.com": "GetApp", "producthunt.com": "Product Hunt",
}
PUBLICATIONS = {
    "timeout.com": "Time Out", "theinfatuation.com": "The Infatuation", "olivemagazine.com": "olive magazine",
    "theguardian.com": "The Guardian", "standard.co.uk": "the Evening Standard", "thenudge.com": "The Nudge",
    "hot-dinners.com": "Hot Dinners", "london.eater.com": "Eater London", "eater.com": "Eater", "cntraveller.com": "Condé Nast Traveller",
    "countryandtownhouse.com": "Country & Town House", "visitlondon.com": "Visit London", "londonist.com": "Londonist",
    "techradar.com": "TechRadar",
}


# National papers and magazines quote AIs' favourite sources, but a small business can't
# realistically "get into" them (brief: a source it could realistically get into).
OUT_OF_REACH = {"theguardian.com", "cntraveller.com", "telegraph.co.uk", "thetimes.co.uk", "independent.co.uk",
                "bbc.co.uk", "ft.com", "nytimes.com", "forbes.com", "techradar.com"}


def pick_sources(gaps: list[dict], skip_domains: set[str]) -> list[dict]:
    """Directories and publications the AIs used in answers that did not name the business,
    most used first. A source seen only once is noise."""
    seen: dict[str, list[tuple[dict, str]]] = {}
    for gap in gaps:
        for domain, ai in gap["sources"]:
            if domain in skip_domains or domain in OUT_OF_REACH:
                continue
            if domain in DIRECTORIES or domain in PUBLICATIONS:
                seen.setdefault(domain, []).append((gap, ai))
    ranked = []
    for domain, uses in seen.items():
        if len(uses) < 2:
            continue
        kind = "directory" if domain in DIRECTORIES else "publication"
        questions = list({g["id"]: g for g, _ in uses}.values())
        ranked.append({
            "domain": domain, "kind": kind, "name": DIRECTORIES.get(domain) or PUBLICATIONS[domain],
            "answers": len(uses), "gaps": questions, "ais": [AI_LABELS[a] for a in AI_ORDER if any(a == x for _, x in uses)],
        })
    # a listing the owner controls comes before asking a guide to write about them
    ranked.sort(key=lambda s: (s["kind"] != "directory", -sum(g["lost"] for g in s["gaps"]), -s["answers"], s["domain"]))
    return ranked


def bonus_title(source: dict, business_name: str) -> str:
    if source["kind"] == "directory":
        return f"Check your {source['name']} listing is complete"
    return f"Ask {source['name']} to include {business_name}"


def coming_up(jobs: list[dict], website: list[dict], gaps: list[dict], sources: list[dict], done_ids: set[str],
              business_name: str) -> list[dict]:
    """The next two likely jobs ("Coming up next week"): real candidates that didn't make this
    week. Only a title is needed here; the job itself is written if and when it is started."""
    taken = {j["id"] for j in jobs} | done_ids
    items = []
    spare = next((j for j in website if j["id"] not in taken), None)
    if spare:
        items.append({"key": spare["id"], "type": "website", "title": spare["instruction"]})
    used = {t["id"] for j in jobs for t in j.get("targets") or [] if j["type"] == "content"}
    left = [g for g in gaps if g["id"] not in used]
    if left:
        items.append({"key": f"content:{left[0]['id']}", "type": "content",
                      "title": f"A page answering “{left[0]['text']}”", "questions": [g["id"] for g in left[:8]]})
    source = next((s for s in sources if f"bonus:{s['domain']}" not in taken), None)
    if source:
        items.append({"key": f"bonus:{source['domain']}", "type": "bonus", "title": bonus_title(source, business_name)})
    return items[:2]


def bonus_job(source: dict, business_name: str, draft: dict) -> dict | None:
    if len(clean(draft.get("body"))) < 120:
        return None
    why = (f"{join_words(source['ais'])} used {source['name']} in {plural(source['answers'], 'answer')} "
           f"that didn't name you.")
    if source["kind"] == "directory":
        return _job(
            "bonus", source["domain"], f"Check your {source['name']} listing is complete", 10, why,
            [f"Find {business_name} on {source['name']} (or add it if it isn't there)",
             "Compare it with the draft and fill in anything in [square brackets]",
             "Update the description, address, opening hours and website link"],
            targets=targets_of(source["gaps"]), draft={**draft, "kind": "listing"},
        )
    return _job(
        "bonus", source["domain"], f"Ask {source['name']} to include {business_name}", 10, why,
        [f"Find the right editor or writer's email on {source['domain']}",
         "Fill in anything in [square brackets] in the email draft",
         "Send it from your business email address"],
        targets=targets_of(source["gaps"]), draft={**draft, "kind": "email"},
    )


# ----------------------------------------------------------------------------- putting the week together

def is_ready(job: dict) -> bool:
    """The brief's list: a job missing any of these must not be shown."""
    if job.get("type") not in TYPE_LABELS:
        return False
    if not (clean(job.get("instruction")) and clean(job.get("why")) and 0 < int(job.get("minutes") or 0) <= MAX_MINUTES):
        return False
    if not 2 <= len(job.get("steps") or []) <= 4:
        return False
    if job["type"] in ("content", "bonus") and not clean((job.get("draft") or {}).get("body")):
        return False
    return True


def carried_over(previous: list[dict], current_website: list[dict]) -> list[dict]:
    """Unfinished jobs come back. A website fix comes back only while the site still needs it."""
    still_needed = {j["id"] for j in current_website}
    return [j for j in previous or [] if not j.get("done_at") and is_ready(j) and (j["type"] != "website" or j["id"] in still_needed)]


def assemble(carried: list[dict], website: list[dict], content: list[dict], bonus: list[dict], done_ids: set[str]) -> list[dict]:
    """Carried jobs first; then one of each type; then spare slots with whatever else is real."""
    picked: list[dict] = []

    def add(job: dict) -> bool:
        if len(picked) >= MAX_JOBS or not is_ready(job) or job["id"] in done_ids:
            return False
        if any(p["id"] == job["id"] for p in picked):
            return False
        # two content jobs must not chase the same question
        if job["type"] == "content":
            taken = {t["id"] for p in picked if p["type"] == "content" for t in p["targets"]}
            if taken & {t["id"] for t in job["targets"]}:
                return False
        if sum(p["minutes"] for p in picked) + job["minutes"] > MAX_MINUTES:
            return False
        picked.append(job)
        return True

    for job in carried:
        add(job)
    for pool, kind in ((website, "website"), (content, "content"), (bonus, "bonus")):
        if not any(p["type"] == kind for p in picked):
            any(add(job) for job in pool)
    for job in [*website, *content]:
        add(job)

    def effect(job: dict) -> tuple:
        # a page written for a question goes after it more directly than a listing does
        return (job["type"] != "website", -sum(t["lost"] for t in job["targets"]), job["type"] == "bonus",
                -sum(len(t["missed_by"]) for t in job["targets"]))

    return sorted(picked, key=effect)
