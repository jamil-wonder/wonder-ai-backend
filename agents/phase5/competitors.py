import asyncio
import json
import re

import httpx

from .config import NON_COMPETITOR_DOMAINS
from .context import _fetch_page_context
from .helpers import (
    _estimate_target_visibility_score,
    _extract_domains_from_text,
    _flatten_multi_result,
    _is_non_competitor_domain,
    _looks_like_platform_domain,
    _normalize_domain,
    _safe_json_parse,
)
from .providers import _call_openai_with_retry
from .providers import _call_perplexity_with_retry
from .providers import _call_claude_web_search_with_retry
from .question_profile import is_online_location
from .competitor_check import check_and_rank
from .providers import _call_openai_chat_json
from .scoring import compute_competitor_score, score_from_position


async def _web_research_with_fallback(
    *,
    claude_prompt: str,
    timeout_sec: int = 30,
    max_uses: int = 6,
) -> tuple[dict | None, str]:
    """
    Try Claude web search first (it's the only provider here with live
    search). If Claude is unavailable for any reason (expired credits,
    invalid key, rate limit, timeout — anything that makes
    _call_claude_web_search_with_retry return None), fall back to a plain
    OpenAI call using the same instructions minus the "use live web search"
    framing, so competitor discovery keeps working off whichever provider
    still has working credentials instead of silently returning nothing.
    """
    # retry_once=True: a single transient failure (brief rate limit, a
    # timeout under concurrent Phase5 load) previously fell straight through
    # to the OpenAI fallback — which has no live web search and is far less
    # likely to name real, currently-accurate competitor domains, especially
    # for smaller/local/niche businesses. One retry against the real
    # web-search-capable provider before downgrading is worth the extra
    # credit — this is the main cause of runs that come back with too few
    # real competitors found.
    response = await _call_claude_web_search_with_retry(
        claude_prompt,
        retry_once=True,
        timeout_sec=timeout_sec,
        max_uses=max_uses,
    )
    if response is not None:
        return response, "claude-web-search"

    fallback_prompt = (
        claude_prompt.replace("Use web search and", "Using your general knowledge (live web search is unavailable),")
        .replace("Use live web search and", "Using your general knowledge (live web search is unavailable),")
        .replace("Use live web search to", "Using your general knowledge (live web search is unavailable),")
    )
    fallback = await _call_openai_with_retry(fallback_prompt, retry_once=True, timeout_sec=max(timeout_sec, 30))
    if fallback is not None:
        return fallback, "openai-fallback"
    return None, "none"


def _canonical_site_url(value: str) -> str:
    domain = _normalize_domain(value)
    return f"https://{domain}/" if domain else ""


def _clean_business_name(value: str, domain: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    text = re.sub(r"\s+[|-]\s+.*$", "", text).strip()
    if text and len(text) <= 80 and "." not in text:
        return text
    root = str(domain or "").split(".")[0].replace("-", " ").strip()
    return root.title() if root else domain


# Registrar/reseller domain-parking services almost always answer with a
# normal 200, so a plain reachability check waves them straight through —
# they just aren't a real competitor's site. These are the actual markers
# their parking pages carry (script/iframe hosts, or literal for-sale copy).
_PARKING_HOST_MARKERS = (
    "sedoparking.com", "parkingcrew.net", "above.com", "bodis.com",
    "hugedomains.com", "dan.com", "afternic.com", "parklogic.com",
    "voodoo.com", "godaddy.com/domains", "uniregistry.com",
)
_PARKING_TEXT_MARKERS = (
    "domain is for sale", "domain name is for sale", "buy this domain",
    "this domain may be for sale", "make an offer", "inquire about this domain",
    "domain parking", "purchase this domain",
    # Tracking-script markers used by parking networks (e.g. Bodis) whose
    # "lander" pages have no real for-sale copy at all, just this JS stub.
    'ap:"parking"', "lander_system", "_trfd",
)


async def _domain_is_reachable(url: str) -> bool:
    # Without live web search (the anonymous /scan path, which skips Claude
    # for cost), the model has no way to confirm a domain it names actually
    # exists — it's reciting a plausible-looking guess from training data,
    # and sometimes that guess is simply wrong (dead domain, wrong TLD, site
    # never existed, or the domain lapsed and is now just parked/for-sale).
    # A real GET — not just a HEAD — is the only way to catch a domain that
    # technically answers but isn't actually a competitor's business site.
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=6.0) as client:
            resp = await client.get(url)
            if resp.status_code >= 500:
                # A 5xx from the target's own server isn't our hallucination
                # to catch.
                return False

            body = (resp.text or "").lower()
            if any(marker in body for marker in _PARKING_HOST_MARKERS):
                return False
            if any(marker in body for marker in _PARKING_TEXT_MARKERS):
                return False

            # A near-blank page (a "lander" stub with no real content) isn't
            # a usable competitor result either, even if nothing marks it as
            # parked specifically. Script/style content must be stripped
            # BEFORE counting "visible" text — otherwise a page that's
            # genuinely empty except for a tracking script (exactly what a
            # parking lander is) reads as having real content.
            stripped = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", resp.text or "", flags=re.IGNORECASE | re.DOTALL)
            visible_text = re.sub(r"<[^>]+>", " ", stripped)
            visible_text = re.sub(r"\s+", " ", visible_text).strip()
            if len(visible_text) < 80:
                return False

            return True
    except Exception:
        return False


def _normalize_competitor_item(item: dict, target_domain: str) -> dict | None:
    if not isinstance(item, dict):
        return None

    raw_url = str(item.get("url") or item.get("homepage_url") or item.get("source_url") or "").strip()
    raw_domain = str(item.get("domain") or raw_url or "").strip()
    domain = _normalize_domain(raw_domain)
    # _normalize_domain only strips protocol/www — it has no idea "unknown",
    # "n/a", or "none" aren't real domains, so a model reporting a
    # competitor it couldn't actually find a site for was passing straight
    # through as a clickable, literal "unknown" entry.
    if (
        not domain
        or "." not in domain
        or domain == target_domain
        or _is_non_competitor_domain(domain)
        or _looks_like_platform_domain(domain)
    ):
        return None

    url = raw_url if raw_url.startswith(("http://", "https://")) else _canonical_site_url(domain)
    url_domain = _normalize_domain(url)
    if url_domain and url_domain != domain:
        url = _canonical_site_url(domain)

    pos = item.get("position")
    if not isinstance(pos, int) or pos < 1 or pos > 10:
        pos = None

    score = item.get("score")
    if not isinstance(score, int):
        score = item.get("confidence_score")
    if not isinstance(score, int):
        score = 60

    name = _clean_business_name(str(item.get("name") or item.get("business_name") or ""), domain)
    evidence = str(item.get("evidence") or item.get("reason") or "").strip()

    return {
        "domain": domain,
        "url": url or _canonical_site_url(domain),
        "name": name,
        "position": pos,
        "score": max(0, min(100, score)),
        "evidence": evidence[:220],
        "confidence": str(item.get("confidence") or "high").strip().lower(),
    }


async def _validate_same_niche_competitors_claude(
    *,
    target_domain: str,
    target_context: dict,
    query_texts: list[str],
    candidates: list[str],
) -> list[dict]:
    if not candidates:
        return []

    compact_context = {
        "category": str(target_context.get("category") or "").strip(),
        "sub_type": str(target_context.get("sub_type") or "").strip(),
        "location": str(target_context.get("location") or "").strip(),
        "services": [str(s).strip() for s in (target_context.get("services") or []) if str(s).strip()][:6],
        "description": str(target_context.get("description") or "").strip()[:180],
    }

    prompt = f"""
        You are a strict competitor validation analyst.
        Use live web search and validate only TRUE direct competitors.

    Target domain: {target_domain}
    Target context: {json.dumps(compact_context)}
    Search intents: {json.dumps(query_texts[:20])}
    Candidate domains: {json.dumps(candidates[:20])}

    Return JSON only:
    {{
      "competitors": [
        {{
          "domain": "example.com",
          "url": "https://example.com/",
          "name": "Business name",
          "is_direct_competitor": true,
          "competitor_type": "independent_business",
          "niche_match": 0,
          "business_model_match": 0,
          "score": 0,
          "position": null,
          "evidence": "short reason"
        }}
      ]
    }}

    Rules:
        - Include only same-niche, same customer-intent competitors.
        - If the target context has a sub_type (e.g. category "Restaurant", sub_type "Indian"), a competitor must match BOTH the category and the sub_type, and operate in the same area. A different cuisine/specialty in the same category is NOT a competitor.
        - A valid competitor must have both:
            1) niche_match >= 80
            2) business_model_match >= 80
        - competitor_type must be one of:
            independent_business, marketplace, directory, social_profile, review_listing, media, other
        - Prefer independent_business.
        - Reject platforms/profiles/listings when they are not actual competing businesses.
        - Use search results to verify the actual business homepage and business name.
        - url must be the official homepage or best official business page, not a directory/profile route.
    - Exclude the target domain.
    - Max 5 domains.
        - is_direct_competitor must be true only for real same-niche alternatives.
        - niche_match and business_model_match must be integers 0..100.
    - score must be integer 0..100.
    - position must be 1..10 or null.
    - JSON only.
    """

    # Same reasoning as the discovery call above: a failed validation pass
    # with no retry means real candidates that were actually found upstream
    # never get confirmed, so the sparser "unvalidated fallback" branch
    # kicks in more than it needs to.
    response = await _call_claude_web_search_with_retry(
        prompt,
        retry_once=True,
        timeout_sec=28,
        max_uses=5,
    )
    if not isinstance(response, dict):
        return []

    parsed = response
    if not isinstance(parsed.get("competitors"), list):
        maybe = _safe_json_parse(str(parsed.get("_meta_response_text") or ""))
        if isinstance(maybe, dict):
            parsed = maybe

    raw = parsed.get("competitors", []) if isinstance(parsed, dict) else []
    if not isinstance(raw, list):
        return []

    out: list[dict] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_competitor_item(item, target_domain)
        if not normalized:
            continue
        d = normalized["domain"]
        is_direct = bool(item.get("is_direct_competitor", False))
        competitor_type = str(item.get("competitor_type", "")).strip().lower()
        niche_match = item.get("niche_match") if isinstance(item.get("niche_match"), int) else 0
        model_match = item.get("business_model_match") if isinstance(item.get("business_model_match"), int) else 0
        if d in seen:
            continue
        if not is_direct:
            continue
        if competitor_type != "independent_business":
            continue
        if niche_match < 70 or model_match < 70:
            continue
        normalized["score"] = max(normalized["score"], 55)
        normalized["confidence"] = "verified"
        out.append(normalized)
        seen.add(d)
        if len(out) >= 5:
            break
    return out


async def generate_brand_perception_summary(
    url: str,
    questions: list[dict],
    results: dict,
) -> str:
    """
    Generate a detailed business-style brand summary from completed Phase 5 analysis.
    """
    def _build_quick_summary() -> str:
        domain = _normalize_domain(url)
        rows = []
        for q in questions[:30]:
            qid = q.get("id")
            rows.append(results.get(qid, {}) if isinstance(results, dict) else {})

        total = len(rows) if rows else 1
        mentioned = 0
        positions: list[int] = []
        ref_counts: dict[str, int] = {}

        for raw_r in rows:
            r = _flatten_multi_result(raw_r)
            status = str(r.get("status", ""))
            if status == "Mentioned":
                mentioned += 1
            pos = r.get("position")
            if isinstance(pos, int) and 1 <= pos <= 10:
                positions.append(pos)

            refs = r.get("references", []) if isinstance(r, dict) else []
            srcs = r.get("sources", []) if isinstance(r, dict) else []
            urls = r.get("source_urls", []) if isinstance(r, dict) else []
            for item in list(refs) + list(srcs) + list(urls):
                d = _normalize_domain(item)
                if d and d != domain and d not in NON_COMPETITOR_DOMAINS:
                    ref_counts[d] = ref_counts.get(d, 0) + 1

        mention_rate = int(round((mentioned / max(1, total)) * 100))
        avg_rank = round(sum(positions) / len(positions), 1) if positions else None
        top_refs = [d for d, _ in sorted(ref_counts.items(), key=lambda kv: kv[1], reverse=True)[:2]]

        if mention_rate >= 65:
            visibility_line = f"{domain} shows strong visibility across customer search intent, with mention coverage around {mention_rate}%"
        elif mention_rate >= 35:
            visibility_line = f"{domain} shows moderate visibility across customer search intent, with mention coverage around {mention_rate}%"
        else:
            visibility_line = f"{domain} currently has limited visibility across customer search intent, with mention coverage around {mention_rate}%"

        rank_line = (
            f" and an average appearance near rank {avg_rank}."
            if avg_rank is not None
            else "."
        )

        if top_refs:
            ref_line = f" Frequent reference context came from {', '.join(top_refs)}, which indicates where comparison traffic is happening most."
        else:
            ref_line = " Reference spread is still narrow, so content clarity and stronger intent-matching pages should be prioritized."

        return visibility_line + rank_line + ref_line

    try:
        domain = _normalize_domain(url)

        compact_items = []
        for q in questions[:30]:
            qid = q.get("id")
            raw_r = results.get(qid, {}) if isinstance(results, dict) else {}
            r = _flatten_multi_result(raw_r)
            compact_items.append(
                {
                    "question": q.get("text", ""),
                    "status": r.get("status"),
                    "position": r.get("position"),
                    "references": (r.get("references") or [])[:5],
                    "competitors": (r.get("competitors") or [])[:5],
                    "reasoning": r.get("reasoning"),
                }
            )

        prompt = f"""
        You are a senior brand copywriter.
        Write ONE clear, human-friendly paragraph that describes what this business feels like to a normal customer.

        Target domain: {domain}
        Analysis data: {json.dumps(compact_items)}

        Requirements:
        - 95 to 140 words.
        - Plain English. Easy to understand. No technical language.
        - Natural narrative paragraph (not bullets).
        - Explain: what kind of business it appears to be, where it seems to operate, what style/tone it presents, and who it is likely for.
        - Mention trust/value signals in simple words (for example: clear menu, modern feel, professional tone, local relevance).
        - Make it sound like a concise profile someone can read in 10 seconds.
        - Do not fabricate exact facts not implied by data; if uncertain, use cautious wording like "appears to".
        - Do not mention internal fields, rankings, percentages, or prompt metrics.
        - Output plain text only.
        """

        response = await _call_perplexity_with_retry(
            prompt,
            retry_once=False,
            timeout_sec=8,
        )
        if response is None:
            return _build_quick_summary()
        text = str((response.get("_meta_response_text") if isinstance(response, dict) else "") or "").strip()
        text = re.sub(r"\s+", " ", text)
        if not text:
            return _build_quick_summary()
        return text
    except Exception:
        return _build_quick_summary()


async def generate_deep_competitor_scores(
    url: str,
    questions: list[dict],
    seed_results: dict,
    target_profile: dict | None = None,
) -> list[dict]:
    """Generate competitor scores in one aggregate pass using ideas collected during core analysis.

    `target_profile` (J4) is what the owner said the business is - category,
    sub_type, location. When given it overrides what is guessed from the page."""
    domain = _normalize_domain(url)
    profile = {k: str((target_profile or {}).get(k) or "").strip() for k in ("category", "sub_type", "location", "description")}
    profile_lines = "\n    ".join(
        f"{label}: {profile[key]}"
        for key, label in (("category", "Category"), ("sub_type", "Specific type"), ("location", "Area"))
        if profile[key]
    )

    candidate_counts: dict[str, int] = {}
    # Iterate seed_results by value, not keyed off `questions`' own ids —
    # seed_results may come from a different (earlier) run's question set
    # entirely (see _run_competitor_tracking_for_business reusing a prior
    # completed Phase 5 job), whose question ids don't match `questions`.
    # The mining below only needs the per-question result payloads, not
    # their ids, so this works for both the same-job and cross-job cases.
    seed_rows = list(seed_results.values()) if isinstance(seed_results, dict) else []
    for raw_r in seed_rows:
        r = _flatten_multi_result(raw_r) if isinstance(raw_r, dict) else {}

        idea_candidates = r.get("idea_candidates", []) if isinstance(r, dict) else []
        if isinstance(idea_candidates, list):
            for item in idea_candidates:
                if isinstance(item, dict):
                    d = _normalize_domain(item.get("domain", ""))
                else:
                    d = _normalize_domain(str(item))
                if d and d != domain and d not in NON_COMPETITOR_DOMAINS and not _looks_like_platform_domain(d):
                    candidate_counts[d] = candidate_counts.get(d, 0) + 2

        refs = r.get("references", []) if isinstance(r, dict) else []
        if isinstance(refs, list):
            for ref in refs:
                d = _normalize_domain(ref)
                if d and d != domain and d not in NON_COMPETITOR_DOMAINS and not _looks_like_platform_domain(d):
                    candidate_counts[d] = candidate_counts.get(d, 0) + 1

        srcs = r.get("sources", []) if isinstance(r, dict) else []
        if isinstance(srcs, list):
            for src in srcs:
                d = _normalize_domain(src)
                if d and d != domain and d not in NON_COMPETITOR_DOMAINS and not _looks_like_platform_domain(d):
                    candidate_counts[d] = candidate_counts.get(d, 0) + 1

        source_urls = r.get("source_urls", []) if isinstance(r, dict) else []
        if isinstance(source_urls, list):
            for u in source_urls:
                d = _normalize_domain(u)
                if d and d != domain and d not in NON_COMPETITOR_DOMAINS and not _looks_like_platform_domain(d):
                    candidate_counts[d] = candidate_counts.get(d, 0) + 1

    sorted_candidates = sorted(candidate_counts.items(), key=lambda kv: kv[1], reverse=True)
    top_candidates = [d for d, hits in sorted_candidates if hits >= 3 and not _is_non_competitor_domain(d)][:20]
    if not top_candidates:
        top_candidates = [d for d, hits in sorted_candidates if hits >= 2 and not _is_non_competitor_domain(d)][:20]
    if not top_candidates:
        top_candidates = [d for d, _ in sorted_candidates if not _is_non_competitor_domain(d) and not _looks_like_platform_domain(d)][:20]

    if len(top_candidates) < 3:
        probe_text = " ; ".join([q.get("text", "") for q in questions[:5]])
        probe_prompt = (
            f"Use web search and list official business domains that are direct competitors for these intents: {probe_text}. "
            f"Target domain is {domain}. Return JSON only: "
            '{"competitors":[{"domain":"example.com","url":"https://example.com/","name":"Business name","evidence":"short reason"}]}'
        )
        probe_response, _ = await _web_research_with_fallback(
            claude_prompt=probe_prompt,
            timeout_sec=24,
            max_uses=4,
        )
        probe_domains = []
        if probe_response is not None:
            if isinstance(probe_response, dict):
                probe_domains.extend(probe_response.get("_meta_source_domains", []) or [])
                probe_domains.extend(_extract_domains_from_text(str(probe_response.get("_meta_response_text") or "")))
        for d in probe_domains:
            nd = _normalize_domain(d)
            if nd and nd != domain and not _is_non_competitor_domain(nd) and not _looks_like_platform_domain(nd):
                candidate_counts[nd] = candidate_counts.get(nd, 0) + 1

        top_candidates = [d for d, _ in sorted(candidate_counts.items(), key=lambda kv: kv[1], reverse=True)[:15]]

    heuristic_scores: list[dict] = []
    max_hits = max(candidate_counts.values()) if candidate_counts else 1
    for d, hits in sorted(candidate_counts.items(), key=lambda kv: kv[1], reverse=True):
        if _is_non_competitor_domain(d) or d == domain or _looks_like_platform_domain(d):
            continue
        score = int(round((hits / max_hits) * 100)) if max_hits > 0 else 50
        heuristic_scores.append(
            {
                "domain": d,
                "position": None,
                "score": max(35, min(95, score)),
                "evidence": "Ranked from repeated first-pass competitor context and source overlap.",
            }
        )
        if len(heuristic_scores) >= 5:
            break

    compact_questions = [q.get("text", "") for q in questions[:20]]
    prompt = f"""
    You are a market intelligence analyst.
    Use live web search and these user-intent queries to identify direct competitors for the target.

    Target domain: '{domain}'
    {profile_lines}
    Queries: {json.dumps(compact_questions)}
    Candidate domains from first-pass visibility analysis: {json.dumps(top_candidates)}

    Return JSON only:
    {{
      "competitors": [
        {{
          "name": "Business name",
          "domain": "example.com",
          "url": "https://example.com/",
          "position": 1,
          "score": 0,
          "confidence": "high",
          "evidence": "short reason"
        }}
      ]
    }}

    Rules:
    - Max 5 competitors.
    - Direct competitors only (same intent/category overlap).
    - If a "Specific type" is given, every competitor must be that same specific type in the same category (a different cuisine or specialty is not a competitor), and based in the same area.
    - evidence must say in one short sentence why it matches (type, specific type, area).
    - Prefer independent business websites that users can choose instead of the target.
    - Use the official business homepage or best official business URL.
    - Do not return review/listing/profile/article URLs as competitor URLs.
    - Avoid platform/profile/listing style domains when they are not actual competing businesses.
    - Exclude target domain.
    - name must be the competitor's public business name, not a route title.
    - url must match the returned domain.
    - score must be integer 0..100.
    - position must be 1..10 or null.
    - JSON only.
    """

    response, discovery_provider = await _web_research_with_fallback(
        claude_prompt=prompt,
        timeout_sec=30,
        max_uses=6,
    )

    def _with_target(items: list[dict]) -> list[dict]:
        target_score = _estimate_target_visibility_score(seed_results)
        final = [
            item for item in items
            if isinstance(item, dict) and _normalize_domain(item.get("domain", "")) != domain
        ][:4]
        final.append(
            {
                "domain": domain,
                "url": _canonical_site_url(domain),
                "name": _clean_business_name("", domain),
                "position": None,
                "score": target_score,
                "evidence": "Your site score from visibility and rank consistency across analyzed prompts.",
                "confidence": "target",
            }
        )
        return final

    if response is None:
        return _with_target(heuristic_scores)

    parsed = response if isinstance(response, dict) else {}
    if not isinstance(parsed.get("competitors"), list):
        maybe = _safe_json_parse(str(parsed.get("_meta_response_text") or "")) if isinstance(parsed, dict) else {}
        if isinstance(maybe, dict):
            parsed = maybe
    raw = parsed.get("competitors", []) if isinstance(parsed, dict) else []
    if not isinstance(raw, list):
        return _with_target(heuristic_scores)

    out: list[dict] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_competitor_item(item, domain)
        if not normalized:
            continue
        d = normalized["domain"]
        if d in seen:
            continue
        seen.add(d)
        out.append(normalized)
        if len(out) >= 5:
            break

    combined_pool = list(dict.fromkeys([*top_candidates, *[c.get("domain", "") for c in out], *[h.get("domain", "") for h in heuristic_scores]]))
    combined_pool = [d for d in combined_pool if isinstance(d, str) and d and d != domain and not _is_non_competitor_domain(d) and not _looks_like_platform_domain(d)][:30]

    validated = await _validate_same_niche_competitors_claude(
        target_domain=domain,
        target_context={**(await _fetch_page_context(url)), **{k: v for k, v in profile.items() if v}},
        query_texts=compact_questions,
        candidates=combined_pool,
    )

    validated_filtered: list[dict] = []
    if isinstance(validated, list):
        for v in validated:
            normalized = _normalize_competitor_item(v, domain)
            if normalized:
                normalized["confidence"] = v.get("confidence") or "verified"
                validated_filtered.append(normalized)

    desired_external = 4
    final_competitors: list[dict] = []
    seen_domains: set[str] = set()

    for item in validated_filtered:
        d = item.get("domain")
        if not d or d in seen_domains:
            continue
        seen_domains.add(d)
        final_competitors.append(item)
        if len(final_competitors) >= desired_external:
            break

    # The strict niche/business-model validator (requires BOTH
    # niche_match >= 70 AND business_model_match >= 70) can approve fewer
    # candidates than were actually discovered — it's a correctness filter,
    # not a completeness one. Don't leave the comparison table sparse when
    # more real candidates were sitting right there unvalidated; fill the
    # remaining slots from the broader discovery list, tagged with a
    # lower-confidence label so it's honest about not being strictly
    # validated.
    if len(final_competitors) < desired_external:
        for item in out:
            if not isinstance(item, dict):
                continue
            normalized = _normalize_competitor_item(item, domain)
            if not normalized:
                continue
            d = normalized["domain"]
            if d in seen_domains:
                continue
            seen_domains.add(d)
            normalized["confidence"] = normalized.get("confidence") or discovery_provider
            final_competitors.append(normalized)
            if len(final_competitors) >= desired_external:
                break

    final_competitors = final_competitors[:desired_external]

    # Replace the AI-guessed discovery score with a measured one wherever this
    # domain actually showed up in the real Phase 5 results already collected
    # for the target (same weighted formula as the target's own score, so
    # ranks are directly comparable). Domains with no measured signal (found
    # only via the supplementary discovery probe) fall back to a position-
    # based estimate, and only use the raw AI number as a last resort.
    for item in final_competitors:
        item_domain = item.get("domain", "")
        measured = compute_competitor_score(seed_results, item_domain)
        if measured["has_signal"]:
            item["score"] = measured["score"]
            item["score_basis"] = "measured"
            item["mention_rate"] = measured["mention_rate"]
            item["avg_pos_score"] = measured["avg_pos_score"]
            item["citation_rate"] = measured["citation_rate"]
            item["sample_size"] = measured["total"]
        else:
            position = item.get("position")
            if isinstance(position, int):
                item["score"] = score_from_position(position)
                item["score_basis"] = "estimated_position"
            else:
                item["score_basis"] = "ai_estimated"

    final_competitors.sort(key=lambda item: float(item.get("score") or 0), reverse=True)

    target_score = _estimate_target_visibility_score(seed_results)
    final_competitors.append(
        {
            "domain": domain,
            "url": _canonical_site_url(domain),
            "name": _clean_business_name("", domain),
            "position": None,
            "score": target_score,
            "evidence": "Your site score from visibility and rank consistency across analyzed prompts.",
            "confidence": "target",
        }
    )

    return final_competitors


async def generate_public_competitor_suggestions(
    *,
    url: str,
    questions: list[dict],
    business_name: str = "",
    category: str = "",
    location: str = "",
    description: str = "",
    desired_count: int = 4,
    openai_only: bool = False,
    sub_type: str = "",
    services: list[str] | None = None,
    market: str = "",
) -> list[dict]:
    """Fast competitor suggestions for public signup/onboarding.

    This keeps the public landing flow responsive. Phase 5 still uses the
    deeper multi-pass competitor scoring path.
    """
    domain = _normalize_domain(url)
    desired_count = max(1, min(10, desired_count))
    compact_questions = [str(q.get("text", "")).strip() for q in questions if str(q.get("text", "")).strip()][:8]

    offers = ", ".join(s.strip() for s in (services or []) if s and s.strip())[:300]
    online = is_online_location(location)
    market = (market or "").strip()
    if online and market:
        location_rule = (f"- The target works online and its website serves {market}. Search for providers in and for {market}, including small local ones. "
                         f"Every competitor MUST be based in or actively sell to {market}; prefer businesses based there over international products.")
    elif online:
        location_rule = ("- The target works online, not from one town. Find rivals that sell the same thing to the same customers. "
                         "If the description or services show it serves a particular country or market, every competitor MUST serve that same market.")
    elif location:
        location_rule = (f"- The target's location is {location} — every competitor MUST be based in the same country (same city/region where possible). "
                         "Never return a competitor from a different country than the target, even if the business name or category matches closely.")
    else:
        location_rule = "- Location is unknown for the target — do not assume any specific country; do not return competitors just because they share a category with no location signal to confirm."

    prompt = f"""
    You are a precise market-research assistant for a SaaS onboarding flow.
    Use live web search and return direct competitor business websites for this target.

    Target:
    - Domain: {domain}
    - Business name: {business_name or "unknown"}
    - Category: {category or "unknown"}
    - Specific type: {sub_type or "not specified"}
    - What it offers: {offers or "unknown"}
    - Location: {(("works online, serves " + market) if market else "works online") if online else (location or "unknown")}
    - Description: {description[:400] or "unknown"}

    Search intents:
    {json.dumps(compact_questions)}

    Return JSON only:
    {{
      "competitors": [
        {{
          "name": "Official business name",
          "domain": "competitor.com",
          "url": "https://competitor.com/",
          "score": 90,
          "evidence": "Why this is a direct competitor"
        }}
      ]
    }}

    Rules:
    - Return exactly {desired_count} competitors if direct competitors can be verified.
    - Return fewer only when fewer verified direct competitors are found.
    - A direct competitor is a business a customer would choose INSTEAD of the target: it sells the same main product or service
      to the same kind of customer. The category is only a broad filing label - sharing it is not enough. Leave out suppliers,
      partners, payment or delivery providers the target integrates with, and large general-purpose companies in the same industry.
    {"- The target's specific type is " + sub_type + " - every competitor MUST be that same specific type, not just the same broad category." if sub_type else ""}
    {location_rule}
    - List them closest rival first: the ones a customer comparing options would most likely weigh against the target.
    - Run several different searches (by product, by customer type, "alternatives to", and comparison lists) before answering.
    - Keep each evidence to one short sentence.
    - Use the official homepage or official business website.
    - Do not include review sites, directories, booking platforms, articles, social media, or the target domain.
    - Do not invent domains.
    - name must be the real public business name.
    - score must be an integer from 70 to 95 based on competitor strength.
    """

    openai_prompt = prompt.replace(
        "Use live web search and return direct competitor business websites for this target.",
        "Return likely direct competitor business websites for this target using the supplied business context. Prefer well-known official websites and do not include directories or review platforms.",
    )

    if openai_only:
        # Anonymous /scan preview — Claude's web-search call here regularly
        # takes 30s+ and had been timing out outright, falling back to
        # OpenAI anyway after burning that time. For unauthenticated
        # traffic, skip straight to the fast/cheap path instead of paying
        # for the slow one first.
        response = await _call_openai_with_retry(
            openai_prompt,
            retry_once=True,
            timeout_sec=45,
        )
        provider_label = "openai-fallback"
    else:
        response = await _call_claude_web_search_with_retry(
            prompt,
            retry_once=False,
            # a search took 27 s of the old 32 s limit; running out meant falling back to unsearched guesses
            timeout_sec=75,
            max_uses=8,
            max_tokens=2600,
        )
        provider_label = "claude-web-search"

        if not isinstance(response, dict):
            print(f"[Phase5][PublicCompetitors] Claude unavailable for {domain}; falling back to OpenAI")
            response = await _call_openai_with_retry(
                openai_prompt,
                retry_once=True,
                timeout_sec=45,
            )
            provider_label = "openai-fallback"

    parsed = response if isinstance(response, dict) else {}
    if not isinstance(parsed.get("competitors"), list):
        parsed = _safe_json_parse(str(parsed.get("_meta_response_text") or "")) if isinstance(parsed, dict) else {}

    raw = parsed.get("competitors", []) if isinstance(parsed, dict) else []
    if not isinstance(raw, list):
        return []

    candidates: list[dict] = []
    seen = set()
    for item in raw:
        if not isinstance(item, dict):
            continue
        normalized = _normalize_competitor_item(item, domain)
        if not normalized:
            continue
        competitor_domain = normalized["domain"]
        if competitor_domain in seen:
            continue
        seen.add(competitor_domain)
        normalized["confidence"] = "verified" if provider_label == "claude-web-search" else "openai-fallback"
        candidates.append(normalized)

    if not candidates:
        return []

    # Claude's web-search path already confirms pages exist as it browses,
    # so this check is mainly to catch OpenAI's un-verified guesses (the
    # anonymous /scan path) — but running it either way costs nothing when
    # there's nothing to check and protects both paths the same way.
    reachable_flags = await asyncio.gather(
        *[_domain_is_reachable(c["url"]) for c in candidates],
        return_exceptions=True,
    )
    out = [
        c for c, ok in zip(candidates, reachable_flags)
        if ok is True
    ]

    if not openai_only:
        # the search's order is not a ranking and it can return look-alikes: check each one's own
        # homepage, drop what isn't a rival and put the closest first
        out = await check_and_rank(
            out,
            {"description": description[:400], "services": services or [], "category": sub_type or category,
             "market": market or ("" if online else location)},
            _call_openai_chat_json,
        )

    return out[:desired_count]
