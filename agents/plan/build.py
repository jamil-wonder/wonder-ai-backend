"""Builds a week's jobs from a finished check: re-reads the site, applies the rules in engine.py,
and has AI write the drafts. `ask(prompt, timeout_sec=...)` is the JSON AI call."""
from __future__ import annotations

import asyncio
import json
import re

import httpx

from agents.phase5.competitor_check import page_summary
from scraping.scraper import _parse_robots_txt_bot_access

from . import drafts, engine

PAGE_LIMIT = 60000


async def read_site(url: str) -> dict:
    """What is true on the site right now. Anything that can't be read stays None (= no job)."""
    live = {"bot_access": None, "page_text": None, "sitemap_found": None}
    base = url if url.startswith("http") else f"https://{url}"
    origin = "/".join(base.split("/")[:3])
    headers = {"User-Agent": "Mozilla/5.0 (compatible; WonderscoreBot/1.0)"}
    async with httpx.AsyncClient(follow_redirects=True, timeout=12.0, headers=headers) as client:
        try:
            robots = await client.get(f"{origin}/robots.txt")
            if robots.status_code == 200 and "<html" not in robots.text[:500].lower():
                live["bot_access"] = _parse_robots_txt_bot_access(robots.text)
        except Exception:
            pass
        try:
            home = await client.get(base)
            if home.status_code < 400:
                live["page_text"] = _visible_text(home.text)
        except Exception:
            pass
        try:
            live["sitemap_found"] = (await client.get(f"{origin}/sitemap.xml")).status_code < 400
        except Exception:
            pass
    return live


def _visible_text(markup: str) -> str:
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(markup or "", "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    head = page_summary(markup).split("Page text:")[0]
    return f"{head} {soup.get_text(' ', strip=True)}"[:PAGE_LIMIT]


async def _ask_json(ask, prompt: str) -> dict:
    try:
        reply = await ask(prompt, timeout_sec=drafts.DRAFT_TIMEOUT_SEC)
    except Exception as error:
        print(f"[Plan] draft failed: {type(error).__name__}: {error}")
        return {}
    if not isinstance(reply, dict):
        return {}
    if "body" not in reply and "question_ids" not in reply:
        try:
            return json.loads(str(reply.get("_meta_response_text") or ""))
        except Exception:
            return {}
    return reply


async def _content(ask, business, facts, candidates, total_lost, planned: str = "") -> dict | None:
    if not candidates:
        return None
    for attempt in (1, 2):
        reply = await _ask_json(ask, drafts.content_prompt(business, facts, candidates, planned))
        # the writer may give ids as "q8" or "8"
        ids = {re.sub(r"\D", "", str(i)) for i in reply.get("question_ids") or []} - {""}
        chosen = [g for g in candidates if re.sub(r"\D", "", g["id"]) in ids][:5]
        draft = {"title": drafts.guard(str(reply.get("title") or ""), facts), "body": drafts.guard(str(reply.get("body") or ""), facts)}
        social = drafts.guard(str(reply.get("social") or ""), facts)
        job = engine.content_job(chosen, str(reply.get("topic") or ""), draft, total_lost, social) if chosen else None
        if job:
            return job
        print(f"[Plan] content draft not usable (attempt {attempt}): keys={sorted(reply)} questions={len(chosen)} "
              f"topic={str(reply.get('topic'))[:90]!r} body_chars={len(draft['body'])}")
    return None


async def _bonus(ask, business, facts, source) -> dict | None:
    reply = await _ask_json(ask, drafts.bonus_prompt(business, facts, source))
    draft = {"title": drafts.guard(str(reply.get("title") or ""), facts), "body": drafts.guard(str(reply.get("body") or ""), facts)}
    job = engine.bonus_job(source, str(business.get("businessName") or "your business"), draft)
    if not job:
        print(f"[Plan] bonus draft not usable: source={source['domain']} body_chars={len(draft['body'])}")
    return job


def rival_names(business: dict, job_doc: dict) -> tuple[list[str], set[str]]:
    """Competitors' names (to see who was named instead) and their websites (never a "get mentioned" target)."""
    names: list[str] = []
    domains: set[str] = set()
    ladder = (job_doc.get("market_ladder") or {}).get("rows") or []
    for item in [*(business.get("systemCompetitors") or []), *(job_doc.get("deep_competitors") or []), *ladder]:
        if not isinstance(item, dict) or item.get("is_user") or item.get("confidence") == "target":
            continue
        name, domain = engine.clean(item.get("name")), engine.host(item.get("domain") or "")
        if domain:
            domains.add(domain)
        if len(name) > 2 and "." not in name and name.lower() not in [n.lower() for n in names]:
            names.append(name)
    domains |= {engine.host(c) for c in business.get("competitors") or [] if "." in str(c)}
    return names, domains


async def _evidence(business: dict, job_doc: dict, done_ids: set[str], site):
    """(website fixes, gaps, "get mentioned" sources) - what this week's jobs can be made from."""
    scrape = business.get("latest_scrape_result") or {}
    types = {str(q.get("id")): q.get("type") for q in business.get("trackedQuestions") or [] if isinstance(q, dict)}
    names, rival_domains = rival_names(business, job_doc)
    own = engine.host(business.get("url") or "")
    gaps = engine.find_gaps(job_doc, types, [n for n in names if n.lower() != engine.clean(business.get("businessName")).lower()])
    live = site if site is not None else await read_site(str(business.get("url") or ""))
    website = engine.website_fixes(business, scrape, live, gaps)
    sources = [s for s in engine.pick_sources(gaps, rival_domains | {own}) if f"bonus:{s['domain']}" not in done_ids]
    return website, gaps, sources


async def build_jobs(business: dict, job_doc: dict, previous: list[dict], done_ids: set[str], done_questions: set[str], ask, site=None) -> dict:
    """-> {"jobs", "total_lost", "coming"}. Never invents: a part that can't be made is simply absent."""
    website, gaps, sources = await _evidence(business, job_doc, done_ids, site)
    total_lost = engine.count_lost(job_doc)
    carried = engine.carried_over(previous, website)
    # a question a ticked-off page already went after is not written about again
    open_gaps = [g for g in gaps if g["id"] not in done_questions]
    facts = drafts.draft_facts(business)

    have = {j["type"] for j in carried}
    content_task = _content(ask, business, facts, open_gaps[:12], total_lost) if "content" not in have else None
    bonus_task = _bonus(ask, business, facts, sources[0]) if sources and "bonus" not in have else None
    made = await asyncio.gather(*[t for t in (content_task, bonus_task) if t])
    content = [j for j in made if j and j["type"] == "content"]
    bonus = [j for j in made if j and j["type"] == "bonus"]

    jobs = engine.assemble(carried, website, content, bonus, done_ids)
    # still short: a second page, about different questions
    if len(jobs) < engine.MAX_JOBS and content:
        used = {t["id"] for t in content[0]["targets"]}
        first = content[0]["instruction"]
        second = await _content(ask, business, facts, [g for g in open_gaps if g["id"] not in used][:12], total_lost, first)
        if second and not engine.same_subject(first, second["instruction"]):
            jobs = engine.assemble(carried, website, content + [second], bonus, done_ids)
    for job in jobs:
        job["impact"] = engine.impact_line(job["targets"], total_lost)
    coming = engine.coming_up(jobs, website, open_gaps, sources, done_ids, str(business.get("businessName") or "your business"))
    return {"jobs": jobs, "total_lost": total_lost, "coming": coming}


async def build_next(business: dict, job_doc: dict, item: dict, jobs: list[dict], done_ids: set[str], ask, site=None) -> dict | None:
    """Writes one "coming up" job when the owner starts it early. None if it can't be made."""
    website, gaps, sources = await _evidence(business, job_doc, done_ids, site)
    total_lost = engine.count_lost(job_doc)
    facts = drafts.draft_facts(business)
    job = None
    if item.get("type") == "website":
        job = next((j for j in website if j["id"] == item.get("key")), None)
    elif item.get("type") == "bonus":
        source = next((s for s in sources if f"bonus:{s['domain']}" == item.get("key")), None)
        job = await _bonus(ask, business, facts, source) if source else None
    elif item.get("type") == "content":
        wanted = set(item.get("questions") or [])
        planned = "; ".join(j["instruction"] for j in jobs if j["type"] == "content")
        job = await _content(ask, business, facts, [g for g in gaps if g["id"] in wanted], total_lost, planned)
    if not job or not engine.is_ready(job) or any(j["id"] == job["id"] for j in jobs):
        return None
    return {**job, "impact": engine.impact_line(job["targets"], total_lost), "ahead": True}
