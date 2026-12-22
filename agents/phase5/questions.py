import asyncio
import json
import re

from .config import PHASE5_QUESTION_GEN_TIMEOUT_SEC
from .context import _fetch_page_context
from .helpers import (
    _extract_brand_terms,
    _is_branded_question,
    _is_low_quality_query,
    _normalize_domain,
    _safe_json_parse,
)
from .providers import Phase5RateLimitError, _call_openai_chat_json, _call_perplexity_with_retry
from .question_profile import is_online_location, natural_terms, question_profile, uses_location, violates_profile


_SAME_WORDS_IGNORE = {
    "the", "and", "for", "with", "that", "this", "what", "which", "where", "who", "how", "are", "there", "does", "can",
    "best", "good", "any", "some", "from", "into", "your", "you", "our", "its", "near", "about", "most", "options",
}


def _content_words(text: str, ignore: set[str]) -> set[str]:
    words = re.findall(r"[a-z0-9]+", str(text or "").lower().replace("’", "").replace("'", ""))
    return {w.rstrip("s") for w in words if len(w) > 2 and w not in _SAME_WORDS_IGNORE and w not in ignore}


def near_duplicate(text: str, accepted: list[str], ignore: set[str]) -> bool:
    """Two questions on the same words are one question asked twice: it wastes one of the 20.
    The business's name and place are left out, since every local question shares them."""
    mine = _content_words(text, ignore)
    if len(mine) < 4:
        return False
    for other in accepted:
        theirs = _content_words(other, ignore)
        if len(theirs) >= 4 and len(mine & theirs) / min(len(mine), len(theirs)) >= 0.8:
            return True
    return False


def _clean_question(value: str) -> str:
    text = re.sub(r"\s+", " ", str(value or "").strip())
    text = re.sub(r"^[\-\*\d\.\)\s]+", "", text).strip()
    # nobody asks about "London, UK steakhouses": the writer sometimes adds the country back
    text = re.sub(r"(?<=[A-Za-z]),\s*(?:UK|United Kingdom)\b,?(?=\s|[?.]|$)", "", text)
    if text and text[0].isalpha():
        text = text[0].upper() + text[1:]
    return text if not text or text.endswith("?") else f"{text}?"


def _text(value) -> str:
    return re.sub(r"\s+", " ", str(value or "").strip())


def _merge_context(page_context: dict, business_context: dict | None) -> dict:
    ctx = dict(page_context or {})
    supplied = business_context or {}

    field_map = {
        "name": ["name", "businessName", "business_name"],
        "category": ["category", "businessType", "business_type"],
        "location": ["location", "address", "city"],
        "description": ["description", "businessDescription", "aiDescription"],
    }
    for target, keys in field_map.items():
        for key in keys:
            value = _text(supplied.get(key))
            if value:
                ctx[target] = value
                break

    for target, keys in {"sub_type": ["sub_type", "subType"], "audience": ["target_audience", "targetAudience", "audience"]}.items():
        for key in keys:
            value = _text(supplied.get(key))
            if value:
                ctx[target] = value
                break

    services = supplied.get("services")
    if isinstance(services, list) and services:
        ctx["services"] = [_text(item) for item in services if _text(item)]

    return ctx


def _location_aliases(location: str) -> set[str]:
    raw = _text(location).lower()
    if not raw:
        return set()

    # The full location string and its comma/slash-separated parts are kept
    # regardless of length — a real place name that happens to be short
    # ("Rye", "UK", "NYC") must not be filtered out here, or every local SEO
    # question for that business silently fails its location check forever.
    aliases = {raw}
    parts = [p.strip() for p in re.split(r"[,/|-]", raw) if p.strip()]
    aliases.update(parts)
    # Extra single-word tokens pulled out of a longer phrase (so "London,
    # UK" also matches on just "London") do keep a length floor — those are
    # substrings extracted from something bigger, not the deliberate name
    # itself, so a short one here is more likely noise ("of", "in", "at").
    words = [w for w in re.findall(r"[a-z0-9]+", raw) if len(w) >= 4]
    aliases.update(words)
    return {alias for alias in aliases if alias}


# L2: claims that sound like facts about a business. A question may only use one if the owner's own
# profile (name, description, services, audience) already says it - never an invented detail.
_CLAIM_WORDS = [
    "michelin", "award-winning", "award winning", "awarded", "five-star", "five star", "5-star", "luxury",
    "family-run", "family run", "family-owned", "family owned", "certified", "accredited", "iso 9001",
    "world-class", "world class", "celebrity", "historic", "century-old", "since 19", "since 20", "rooftop",
    "organic", "vegan", "halal", "gluten-free", "pet-friendly", "wheelchair",
]


# C4 (boss, 16 Dec): a question has to be one whose answer NAMES businesses. Questions about prices,
# process or how something works in general get a general answer that names nobody, so they can never be won.
_UNNAMEABLE = re.compile(
    r"\b(how much|what (?:do|does|would|will) .{0,60}\b(?:charge|cost)s?|(?:cost|price|pricing|fees?|rates?)\b.{0,20}\b(?:of|for|to)\b|"
    r"how (?:do|does|can|should) .{0,60}\b(?:run|work|works|plan|approach|manage)\b|what is the (?:average|typical)|"
    r"how long does|what does .{0,40} involve)",
    re.I,
)


def unnameable_question(text: str) -> bool:
    """True for a question about prices, process or how things work - one that can't be answered with a business name."""
    return bool(_UNNAMEABLE.search(_text(text)))


def invented_claim(text: str, support_text: str) -> str | None:
    """The first claim word in `text` that the profile text does not contain, else None."""
    low, support = _text(text).lower(), _text(support_text).lower()
    for word in _CLAIM_WORDS:
        if word in low and word not in support:
            return word
    return None


def verbatim_category_label(text: str, category: str, services: list[str]) -> bool:
    """L2: our filing label ("Professional Services", "Restaurant & Food") pasted into a question as if
    customers said it. A single plain word ("restaurant") is fine; a multi-word or "&" label is not,
    unless the business itself uses that phrase as one of its services."""
    label = _text(category).lower()
    if not label or (len(label.split()) < 2 and "&" not in label):
        return False
    if label in {_text(item).lower() for item in services}:
        return False
    return label in _text(text).lower()


_HOME_COUNTRY = re.compile(r"(?:\s*,\s*(?:UK|U\.K\.|United Kingdom|GB))+\s*$", re.I)


def spoken_place(location: str) -> str:
    """The place as a customer would say it: "London, UK" -> "London". Only the home-market
    country is dropped - elsewhere it is part of telling places apart ("Paris, France")."""
    return _HOME_COUNTRY.sub("", _text(location)) or _text(location)


def spread_local_over_locations(local_items: list[str], primary: str, extras: list[str]) -> list[str]:
    """G4: a business that tracks several locations gets its local questions split across them.
    Question i goes to location i of [primary, *extras] (round robin); a question generated for the
    primary location is re-pointed by swapping the place name, so every question still names exactly one place."""
    places = [p for p in [_text(primary), *[_text(e) for e in extras]] if p]
    if len(places) < 2 or not _text(primary):
        return list(local_items)
    out = []
    for i, text in enumerate(local_items):
        target = places[i % len(places)]
        if target.lower() == _text(primary).lower():
            out.append(text)
            continue
        swapped = re.sub(re.escape(_text(primary)), target, text, flags=re.I)
        if swapped == text:
            # the question named the place by a short alias (e.g. just the city): swap that instead
            for alias in sorted(_location_aliases(primary), key=len, reverse=True):
                swapped = re.sub(rf"\b{re.escape(alias)}\b", target, text, count=1, flags=re.I)
                if swapped != text:
                    break
        out.append(swapped)
    return out


def _includes_location(text: str, location: str) -> bool:
    raw = _text(text).lower()
    if not raw:
        return False
    # Word-boundary match, not a bare substring check — otherwise a short
    # real alias like "uk" would also match inside unrelated words like
    # "truck" or "look".
    return any(re.search(rf"\b{re.escape(alias)}\b", raw) for alias in _location_aliases(location))


def _includes_brand(text: str, brand_name: str) -> bool:
    raw = _text(text).lower()
    brand = _text(brand_name).lower()
    if not raw or not brand:
        return False
    return brand in raw


def _includes_category_or_service(text: str, category: str, services: list[str]) -> bool:
    raw = _text(text).lower()
    category_tokens = [
        token
        for token in re.findall(r"[a-z0-9]+", _text(category).lower())
        if len(token) >= 4 and token not in {"best", "near", "with"}
    ]
    service_tokens = [
        token
        for service in services
        for token in re.findall(r"[a-z0-9]+", service.lower())
        if len(token) >= 4
    ]
    terms = list(dict.fromkeys([*category_tokens, *service_tokens]))
    return any(term in raw for term in terms)


def _matches_best_in_location_pattern(text: str, category: str, location: str, services: list[str]) -> bool:
    """Detects the classic "Best <category> in <location>?" local-search
    shape (e.g. "Best restaurant in Belgravia?"). Structural, not just a
    keyword check — the category term must appear before " in " and the
    location must appear after it, so "Best in class {category}, {location}
    reviews?" doesn't false-positive just because both words are present
    somewhere in the sentence."""
    raw = _text(text).lower()
    if not raw.startswith("best "):
        return False
    if " in " not in raw:
        return False
    in_idx = raw.find(" in ")
    before_in = raw[:in_idx]
    after_in = raw[in_idx + 4:]
    return _includes_category_or_service(before_in, category, services) and _includes_location(after_in, location)


def _normalize_question_counts(question_counts: dict | None) -> dict[str, int]:
    source = question_counts if isinstance(question_counts, dict) else {}
    def _safe_count(key: str, default: int) -> int:
        try:
            return max(0, int(source.get(key, default) or 0))
        except Exception:
            return default
    counts = {
        "branded": _safe_count("branded", 5),
        "nonBranded": _safe_count("nonBranded", 5),
        "localSeo": _safe_count("localSeo", 5),
        "broadSeo": _safe_count("broadSeo", 5),
    }
    total = sum(counts.values())
    if total <= 0:
        return {"branded": 5, "nonBranded": 5, "localSeo": 5, "broadSeo": 5}
    if total > 20:
        overflow = total - 20
        for key in ["broadSeo", "localSeo", "nonBranded", "branded"]:
            remove = min(counts[key], overflow)
            counts[key] -= remove
            overflow -= remove
            if overflow <= 0:
                break
    elif total < 20:
        return {"branded": 5, "nonBranded": 5, "localSeo": 5, "broadSeo": 5}
    return counts


def _extract_query_groups(response: dict | None) -> tuple[list[str], list[str], list[str], list[str]]:
    if not isinstance(response, dict):
        return [], [], [], []

    parsed = response
    if not any(isinstance(parsed.get(key), list) for key in ["branded_queries", "non_branded_queries", "local_seo_queries", "broad_seo_queries", "queries"]):
        maybe = _safe_json_parse(str(parsed.get("_meta_response_text") or ""))
        if isinstance(maybe, dict):
            parsed = maybe

    branded = parsed.get("branded_queries")
    non_branded = parsed.get("non_branded_queries")
    local_seo = parsed.get("local_seo_queries") or parsed.get("local_queries")
    broad_seo = parsed.get("broad_seo_queries") or parsed.get("broad_queries")
    if isinstance(branded, list) or isinstance(non_branded, list) or isinstance(local_seo, list) or isinstance(broad_seo, list):
        return (
            [str(item) for item in branded or []],
            [str(item) for item in non_branded or []],
            [str(item) for item in local_seo or []],
            [str(item) for item in broad_seo or []],
        )

    queries = parsed.get("queries")
    if isinstance(queries, list):
        values = [str(item) for item in queries]
        return values[:5], [], values[5:], []

    response_text = str(response.get("_meta_response_text") or "")
    lines = [
        line.strip("- *1234567890. ")
        for line in response_text.split("\n")
        if len(line.strip()) > 10 and "?" in line
    ]
    return lines[:5], [], lines[5:], []


async def generate_preview_questions(
    url: str,
    business_context: dict | None = None,
) -> list[dict]:
    """One real, un-retried AI call producing up to 3 sample questions (one
    branded, one non-branded, one local-SEO) for the anonymous /scan "full
    results" preview. `generate_brand_questions` is deliberately NOT reused
    here — it's tuned for the authenticated locked-20 flow and retries up to
    6 times until it hits an exact 20-question quality bar, which is the
    right trade-off when the result is a durable weekly baseline but is a
    2-3 minute wait for a public preview that only ever samples 3 of them.
    A single honest pass is the correct trade for this surface: real
    content, just not exhaustively re-tried."""
    page_ctx = await _fetch_page_context(url)
    ctx = _merge_context(page_ctx, business_context)

    brand_name = _text(ctx.get("name"))
    category = _text(ctx.get("category"))
    location = spoken_place(ctx.get("location"))
    description = _text(ctx.get("description"))
    services = ctx.get("services") if isinstance(ctx.get("services"), list) else []
    services = [_text(item) for item in services if _text(item)][:8]

    if not brand_name or not category:
        return []

    prompt = f"""
    Business name: {brand_name}
    Category: {category}
    Location: {location or "unknown"}
    Description: {description or "no description available"}
    Services: {", ".join(services) if services else "unknown"}

    Write 3 real questions a customer might ask an AI assistant (like ChatGPT or Perplexity) while
    looking for a business like this one:
    1. "branded" — mentions "{brand_name}" by name.
    2. "nonBranded" — a category/service search that does NOT name this business, e.g. "Which {category} is best for X?".
    3. "localSeo" — a "Best {category} in {location or '[location]'}?" style local-search question.

    Return JSON only, this exact shape:
    {{"branded": "...", "nonBranded": "...", "localSeo": "..."}}

    Rules:
    - Every question must be realistic, specific to this real business's category/location, and end with "?".
    - Ask about what customers of this kind of business really care about; never use venue wording (book, table, stay, visit, menu) unless it is a restaurant, hotel or similar venue.
    - Never mention the business name in nonBranded or localSeo.
    - JSON only, no markdown.
    """
    try:
        parsed = await _call_openai_chat_json(prompt, timeout_sec=PHASE5_QUESTION_GEN_TIMEOUT_SEC)
    except Exception as e:
        print(f"[Phase5] preview question-gen failed: {e}")
        return []

    if not isinstance(parsed, dict):
        return []

    out: list[dict] = []
    for key, type_key, label in [
        ("branded", "branded", "Branded"),
        ("nonBranded", "non-branded", "Non-Branded"),
        ("localSeo", "local-seo", "Local SEO"),
    ]:
        text = _clean_question(parsed.get(key))
        if text and not _is_low_quality_query(text) and not violates_profile(text, question_profile(category, ctx.get("sub_type"))):
            out.append({"text": text, "type": type_key, "label": label})
    return out


async def generate_brand_questions(
    url: str,
    business_context: dict | None = None,
    question_counts: dict | None = None,
    return_groups: bool = False,
) -> list[str] | dict[str, list[str]]:
    """
    Generate advanced Phase 5 questions using the saved business mix.
    """
    counts = _normalize_question_counts(question_counts)
    branded_target = counts["branded"]
    non_branded_target = counts["nonBranded"]
    local_seo_target = counts["localSeo"]
    broad_seo_target = counts["broadSeo"]
    candidate_counts = {
        "branded": branded_target + (3 if branded_target else 0),
        "nonBranded": non_branded_target + (3 if non_branded_target else 0),
        "localSeo": local_seo_target + (3 if local_seo_target else 0),
        "broadSeo": broad_seo_target + (3 if broad_seo_target else 0),
    }
    # Real user local-intent searches skew heavily toward the classic
    # "Best <category> in <location>?" shape (see _matches_best_in_location_
    # pattern below) — at 5 local SEO questions that's 2, at 10 it's 4. This
    # is a floor enforced by re-prompting the AI for real candidates that
    # match it (see the retry loop), never by splicing in a templated string.
    local_pattern_min_wanted = max(1, round(local_seo_target * 0.4)) if local_seo_target > 0 else 0
    page_ctx = await _fetch_page_context(url)
    ctx = _merge_context(page_ctx, business_context)

    brand_name = _text(ctx.get("name"))
    category = _text(ctx.get("category"))
    location = spoken_place(ctx.get("location"))
    description = _text(ctx.get("description"))
    services = ctx.get("services") if isinstance(ctx.get("services"), list) else []
    services = [_text(item) for item in services if _text(item)][:10]
    sub_type = _text(ctx.get("sub_type"))
    audience = _text(ctx.get("audience"))
    # L2: what this kind of business's customers ask - and whether a place belongs in it
    profile = question_profile(category, sub_type)
    use_loc = uses_location(profile, location)
    # services plus everyday words for this kind of business, for the on-topic checks below
    match_services = services + natural_terms(profile, sub_type)
    support_text = " ".join([
        _text(ctx.get("name")), _text(ctx.get("description")), _text(ctx.get("sub_type")),
        _text(ctx.get("audience")), " ".join(services),
    ])

    def _bad_wording(text: str) -> bool:
        return unnameable_question(text) or verbatim_category_label(text, category, services) or invented_claim(text, support_text) is not None

    avoid_questions = ctx.get("avoidQuestions") if isinstance(ctx.get("avoidQuestions"), list) else []
    avoid_questions = [_clean_question(item) for item in avoid_questions if _text(item)][:30]

    missing = []
    if not brand_name:
        missing.append("business name")
    if not category:
        missing.append("category")
    if not location and profile["location_mode"] == "required" and not is_online_location(location):
        missing.append("location")
    if missing:
        raise ValueError(
            "Question generation needs saved business context before it can create useful prompts. "
            f"Missing: {', '.join(missing)}."
        )

    local_pattern_min = local_pattern_min_wanted if use_loc else 0
    domain = _normalize_domain(url)
    if use_loc:
        location_line = f"Primary location to use in every local query: {location}"
    elif location:
        location_line = f"Based in: {location} (use it only if it fits a question naturally)"
    else:
        location_line = "Location: not a factor for this business - do not put a place name in the questions"
    context_block = "\n".join(
        [
            f"Business name: {brand_name}",
            f"Website domain: {domain}",
            f"Business category: {category}" + (f" (specifically: {sub_type})" if sub_type else ""),
            f"Kind of business: {profile['label']}",
            location_line,
            f"Who it serves: {audience}" if audience else "",
            f"Description: {description[:400]}" if description else "",
            f"Services / offers: {', '.join(services)}" if services else "",
        ]
    ).strip()
    intent_text = "; ".join(profile["intents"])
    # brief: every question must be one a business can win. A local business can't win a question
    # that names no place ("which boutique hotels...?" is answered with hotels anywhere), so
    # whenever the questions use a place, the "about what you do" ones name it too
    place_bound = use_loc
    non_branded_place_rule = (
        f'Every question MUST name the city or area: "{location}" (someone choosing this kind of business is choosing it in a place).'
        if place_bound else "They do NOT have to include a place."
    )
    wording_rule = (
        ""
        if profile.get("hospitality_words_ok")
        else "- This is NOT a hospitality or venue business. Never use the words book, booking, reserve, reservation, table, stay, visit, check-in or menu, and never write about visiting, booking a table or staying at it.\n"
    )
    visitors = use_loc and profile["family"] == "hospitality" and re.search(r"hotel|hospitality|travel|tourism|lodging|resort|hostel|b&b|bed and breakfast|venue|events|entertainment", f"{category} {sub_type}", re.I)
    if use_loc:
        local_rules = f"""- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
- Every question MUST include the same business location: "{location}".
- Every question must be specific to this category: "{category}".
- Use service/details from the context when available.
- Cover these intents: {intent_text}.
- Do not use placeholder words such as "business", "company", or "place".
- Avoid repeated wording patterns.
- At least {local_pattern_min} of the {candidate_counts["localSeo"]} local_seo_queries MUST use the classic, high-volume real-search shape "Best <category> in <location>?" - questions shaped like "Best {category} in {location}?", using the exact location "{location}" every time and a natural real-world variant of the category or a specific service each time (do not repeat the identical sentence). Example shape only (do not reuse this exact wording): "{profile['example']}"
- The remaining local_seo_queries should use other natural local-intent phrasings rather than all following the same "Best X in Y" shape."""
        confirmed_towns = [t for t in (business_context.get("extraLocations") if isinstance(business_context, dict) else []) or [] if _text(t)]
        if confirmed_towns:
            area_rule = f'- Use ONLY these towns/areas the owner confirmed: {", ".join(_text(t) for t in confirmed_towns)}. Do not name any other place.'
        else:
            area_rule = (
                f'- Use the WIDER area around "{location}" - the metropolitan area, county or region it belongs to (for example for London: "London" or "South East England"). '
                "Do NOT name individual districts, boroughs or neighbourhoods; a business is not expected to be found in them."
            )
        broad_rules = f"""- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
{area_rule}
- The goal is to see if the AI engine recommends "{brand_name}" to people searching across this wider area.
- Do NOT use the exact string "{location}" in these questions.
- Every question must be specific to this category: "{category}" or the listed services (in everyday words, not the label).
- Avoid repeated wording patterns."""
        if visitors:
            # travellers do not live next door: they plan a trip to the place from somewhere else
            broad_rules = f"""- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
- These are written by VISITORS planning a trip to the area around "{location}" from somewhere else (another city or country): where to stay or what to book for a weekend, a first visit, a family trip, a special occasion, a business trip.
- Name the wider destination (the city or the well-known district of "{location}") - not nearby neighbourhoods.
- Every question must be specific to this category: "{category}" or the listed services.
- Avoid repeated wording patterns."""
    else:
        place_note = f" It is based in {location}, but a place name is not required." if location else ""
        local_rules = f"""- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
- These are specific, market-focused discovery questions: a particular need, audience, or use case this kind of business serves.{place_note}
- Every question must be specific to this category: "{category}" or the listed services.
- Cover these intents: {intent_text}.
- Do not use placeholder words such as "business", "company", or "place".
- Avoid repeated wording patterns. Example shape only (do not reuse this exact wording): "{profile['example']}" """
        broad_rules = f"""- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
- These are wider comparison and alternative-seeking questions: "alternatives to ...", "which option is best for [audience or use case]", "what is the difference between ...", for the services in this category.
- Do NOT put any place name in these questions.
- Every question must be specific to this category: "{category}" or the listed services.
- Avoid repeated wording patterns."""
    avoid_block = "\n".join([f"- {item}" for item in avoid_questions[:20]])

    base_prompt = f"""
You are a senior SEO search-intent strategist for AI answer engines.

Business context:
{context_block}

Generate a candidate pool of search questions for testing AI visibility.
The system will validate and keep the best {sum(counts.values())} questions.

Required structure:
- branded_queries: exactly {candidate_counts["branded"]} candidate questions.
- non_branded_queries: exactly {candidate_counts["nonBranded"]} candidate questions.
- local_seo_queries: exactly {candidate_counts["localSeo"]} candidate questions.
- broad_seo_queries: exactly {candidate_counts["broadSeo"]} candidate questions.

Important quality rules:
- Do not write thin generic prompts that could apply to any business.
- Do not write broken prompts such as "Best options for <business name>?".
- Every question must be one whose answer NAMES businesses ("who", "which", "recommend", "best"). NEVER ask about prices, fees, costs, how something works or how an industry runs campaigns - those get a general answer that names nobody.
- Write the way people really type into an AI: lowercase, first person, conversational, often with a detail about their own situation. Good: "who's good at marketing for restaurants in london", "we run two hotels in kent, who could do our social media and seo". Bad: "Which hospitality marketing agencies in London specialise in restaurants, hotels and bars?".
- Do not write general advice prompts such as "What should I look for...", "How do I compare...", "How do I check...", or "What is the best way to...".
- Every question must carry a real buyer intent for THIS kind of business. The intents that matter here: {intent_text}.
{wording_rule}- Prefer natural full questions a real customer would type into Google, ChatGPT, Claude, or Perplexity.
- Use the services and the audience given above rather than generic wording.
- The category label above is only our own filing label. Write the way customers talk: use the everyday name of what the business is or offers (for example "solicitors", "dentists", "online store builder"), and NEVER paste the category label itself into a question (for example never write "professional services for bars").
- Do not invent facts. Only use details that appear in the description, services or audience above. Never add awards, stars, ratings, certifications, prices, "luxury", "family-run" or similar claims that the profile does not state.
- If previous questions are provided below, do not repeat them and do not create near-duplicates with only tiny wording changes.

Previous questions to avoid:
{avoid_block if avoid_block else "- None"}

Rules for branded_queries:
- Each question MUST include the exact business name: "{brand_name}".
- Each question must also use the real category{" or location" if use_loc else ""} context.
- Make them useful for checking what AI knows about the brand: {intent_text}.
- They must be SEO-friendly questions a real customer could ask.

Rules for non_branded_queries:
- Do NOT include "{brand_name}", "{domain}", the website URL, or any obvious brand variant.
- These are category/service discovery prompts. {non_branded_place_rule}
- Every question must be specific to this category: "{category}" or the listed services.
- Cover these intents: {intent_text}.
- Write prompts that could surface recommended providers, competitors, or ranked options.
- Prefer patterns like "Which [category]...", "What [category] options...", "Are there [category]...".
- Do NOT write advice/how-to prompts that only teach the user how to choose, compare, or check a provider.
- Avoid repeated wording patterns.

Rules for local_seo_queries:
{local_rules}

Rules for broad_seo_queries:
{broad_rules}

Return ONLY valid JSON:
{{
  "branded_queries": ["...", "... exactly {candidate_counts["branded"]}"],
  "non_branded_queries": ["...", "... exactly {candidate_counts["nonBranded"]}"],
  "local_seo_queries": ["...", "... exactly {candidate_counts["localSeo"]}"],
  "broad_seo_queries": ["...", "... exactly {candidate_counts["broadSeo"]}"]
}}
"""

    blocked_tokens, blocked_phrases, blocked_domain = _extract_brand_terms(url, ctx)
    blocked_tokens.add(_normalize_domain(brand_name))

    targets = {"branded": branded_target, "nonBranded": non_branded_target, "localSeo": local_seo_target, "broadSeo": broad_seo_target}
    total_target = sum(targets.values())

    def _valid(group: str, text: str) -> bool:
        """The same per-group checks as always - one place, so a top-up attempt is held to the same rules."""
        if _is_low_quality_query(re.sub(re.escape(brand_name), "", text, flags=re.IGNORECASE) if group == "branded" else text):
            return False
        if violates_profile(text, profile) or _bad_wording(text):
            return False
        if group == "branded":
            if not _includes_brand(text, brand_name):
                return False
            return bool(use_loc and _includes_location(text, location)) or _includes_category_or_service(text, category, match_services)
        if _is_branded_question(text, blocked_tokens, blocked_phrases, blocked_domain):
            return False
        if not _includes_category_or_service(text, category, match_services):
            return False
        if group == "nonBranded" and place_bound and not _includes_location(text, location):
            return False
        if group == "localSeo" and use_loc and not _includes_location(text, location):
            return False
        return True

    # Phase 1 fix 1 (brief, 29 Nov): every valid question from EVERY attempt is kept, per group,
    # so a later attempt only has to supply what is still missing. Before, each attempt was judged
    # on its own and the best single attempt per group won - a group one short on every attempt
    # stayed one short and the customer got 19 and was told to write one themselves.
    pools: dict[str, list[str]] = {g: [] for g in targets}
    seen: set[str] = set()
    same_ignore = _content_words(f"{brand_name} {location}", set())

    def _absorb(raw_groups: dict[str, list]) -> None:
        for group, raw_items in raw_groups.items():
            for item in raw_items:
                text = _clean_question(item)
                key = text.lower().rstrip("?.!")
                if len(text) < 12 or key in seen or not _valid(group, text):
                    continue
                if near_duplicate(text, [t for g in pools for t in pools[g]], same_ignore):
                    continue
                seen.add(key)
                pools[group].append(text)

    def _pick_local(candidates: list[str]) -> list[str]:
        # "Best <category> in <location>?" candidates first, up to the quota, then any other valid ones
        picked = [t for t in candidates if _matches_best_in_location_pattern(t, category, location, match_services)][:local_pattern_min]
        for t in candidates:
            if len(picked) >= local_seo_target:
                break
            if t not in picked:
                picked.append(t)
        return picked

    def _local_pattern_count() -> int:
        return sum(1 for t in pools["localSeo"] if _matches_best_in_location_pattern(t, category, location, match_services))

    def _shortfall() -> dict[str, int]:
        return {g: max(0, targets[g] - len(pools[g])) for g in targets}

    def _complete() -> bool:
        return not any(_shortfall().values()) and _local_pattern_count() >= local_pattern_min

    def _format_result(
        branded_items: list[str],
        non_branded_items: list[str],
        local_seo_items: list[str],
        broad_seo_items: list[str],
    ) -> list[str] | dict[str, list[str]]:
        groups = {
            "branded": branded_items,
            "nonBranded": non_branded_items,
            "localSeo": local_seo_items,
            "broadSeo": broad_seo_items,
        }
        extras = business_context.get("extraLocations") if isinstance(business_context, dict) else None
        extras = [spoken_place(e) for e in extras] if isinstance(extras, list) else extras
        if use_loc and isinstance(extras, list) and extras:
            local_seo_items = spread_local_over_locations(local_seo_items, location, extras)
            groups["localSeo"] = local_seo_items
        flat = [*branded_items, *non_branded_items, *local_seo_items, *broad_seo_items]
        if return_groups:
            return {"questions": flat, "questionGroups": groups}
        return flat

    group_names = {"branded": "branded", "nonBranded": "non-branded", "localSeo": "local SEO", "broadSeo": "broad SEO"}
    perplexity_attempts = 3
    openai_attempts = 3
    quality_attempts = perplexity_attempts + openai_attempts

    for attempt in range(1, quality_attempts + 1):
        provider_name = "perplexity" if attempt <= perplexity_attempts else "openai"
        prompt = base_prompt
        if attempt > 1:
            short = _shortfall()
            still_needed = ", ".join(f"{n} more {group_names[g]}" for g, n in short.items() if n) or "none"
            accepted = "\n".join(f"- {t}" for g in targets for t in pools[g])
            prompt += (
                "\n\nSome questions are already accepted (listed below) - do not repeat or lightly reword them. "
                f"Still needed: {still_needed}. Return a fresh candidate pool in the same JSON shape, "
                "putting most of your effort into the groups that are still short.\n"
                f"Already accepted:\n{accepted if accepted else '- none'}\n"
                + (
                    f"Keep the exact location \"{location}\" in every local SEO question. "
                    f"At least {local_pattern_min} accepted local SEO questions must be the classic "
                    f"\"Best {category} in {location}?\" shape (real category/service wording, exact location); "
                    f"{_local_pattern_count()} are so far."
                    if use_loc else
                    "Keep every question specific to this kind of business and its services, with no place names."
                )
            )

        if provider_name == "openai":
            prompt += (
                "\n\nUse OpenAI fallback mode: prioritize valid branded questions first. "
                f"Every branded question must contain this exact business name: {brand_name}. "
                "Return only the JSON object."
            )
            try:
                response = await _call_openai_chat_json(
                    prompt,
                    timeout_sec=PHASE5_QUESTION_GEN_TIMEOUT_SEC,
                )
            except Exception as e:
                print(f"[Phase5] OpenAI question-gen fallback unavailable: {type(e).__name__}: {e}")
                response = None
        else:
            try:
                response = await _call_perplexity_with_retry(
                    prompt,
                    retry_once=True,
                    timeout_sec=PHASE5_QUESTION_GEN_TIMEOUT_SEC,
                )
            except Phase5RateLimitError:
                # several setups at once can hit Perplexity's limit: wait and try again, then
                # the later attempts fall back to OpenAI, instead of the setup stopping
                print(f"[Phase5] question-gen rate limited on attempt {attempt}; waiting before the next try")
                await asyncio.sleep(6 * attempt)
                response = None
        if response is None:
            await asyncio.sleep(0.3)
            continue

        raw_branded, raw_non_branded, raw_local_seo, raw_broad_seo = _extract_query_groups(response)
        _absorb({"branded": raw_branded, "nonBranded": raw_non_branded, "localSeo": raw_local_seo, "broadSeo": raw_broad_seo})

        # The "Best X in Y" quota is a preference, not a requirement: once every group is full it gets at
        # most one more try. Seen live (30 Nov): all groups full on attempt 3, then 3 more calls (~1 min)
        # spent chasing a pattern that never matched.
        if _complete() or (not any(_shortfall().values()) and attempt >= 2):
            return _format_result(
                pools["branded"][:branded_target],
                pools["nonBranded"][:non_branded_target],
                _pick_local(pools["localSeo"]),
                pools["broadSeo"][:broad_seo_target],
            )

        short = _shortfall()
        print(
            "[Phase5] advanced question-gen retry "
            f"provider={provider_name} attempt={attempt}/{quality_attempts} "
            + " ".join(f"{g}={len(pools[g])}/{targets[g]}" for g in targets)
            + f" (local pattern {_local_pattern_count()}/{local_pattern_min}) short={short}"
        )

    # No templated fill-ins - every question comes from the AI reasoning about this business.
    # If a group still came up short after every attempt, the set is completed from the other
    # groups' spare VALID questions (each keeps its real group), so the customer always gets
    # exactly the number asked for. Only when there are not enough valid questions at all does
    # this fail - with an error the screen turns into "try again", never a short list.
    final = {
        "branded": pools["branded"][:branded_target],
        "nonBranded": pools["nonBranded"][:non_branded_target],
        "localSeo": _pick_local(pools["localSeo"]),
        "broadSeo": pools["broadSeo"][:broad_seo_target],
    }
    missing = total_target - sum(len(v) for v in final.values())
    if missing > 0:
        for group in ("nonBranded", "localSeo", "broadSeo", "branded"):
            spare = [t for t in pools[group] if t not in final[group]]
            while spare and missing > 0:
                final[group].append(spare.pop(0))
                missing -= 1
    if missing > 0:
        raise ValueError(
            f"Question generation could only write {total_target - missing} usable questions out of {total_target}. "
            "Please try again in a minute."
        )
    print(
        "[Phase5] advanced question-gen completed after all attempts "
        + " ".join(f"{g}={len(final[g])}/{targets[g]}" for g in targets)
    )
    return _format_result(final["branded"], final["nonBranded"], final["localSeo"], final["broadSeo"])


def accept_rewrite(original: str, rewritten: str, brand_name: str, location: str, branded: bool) -> str | None:
    """J8: a "more human" rewrite is only taken if it keeps what made the question valid:
    still a question, still names the brand (branded) or still does not (non-branded), and keeps the place if it had one."""
    if not str(rewritten or "").strip().endswith("?"):
        return None
    text = _clean_question(rewritten)
    if not text or len(text) > 220:
        return None
    has_brand = bool(brand_name) and brand_name.lower() in text.lower()
    if branded and brand_name and not has_brand:
        return None
    if not branded and has_brand:
        return None
    if location and _includes_location(original, location) and not _includes_location(text, location):
        return None
    return text


async def rewrite_question_human(
    question: str,
    brand_name: str = "",
    category: str = "",
    location: str = "",
    branded: bool = False,
) -> str | None:
    """J8: rewrite one tracked question the way a real customer would type it. None when the AI is unavailable
    or its rewrite breaks the rules above - the caller then keeps the original."""
    original = _text(question)
    if not original:
        return None
    prompt = f"""
    Rewrite this question so it sounds like a real person typing it into ChatGPT or Google - natural, casual, specific - without changing what is being asked.

    Question: "{original}"
    Business: {brand_name or "unknown"} ({category or "unknown category"}){f", based in {location}" if location else ""}

    Rules:
    - Keep it a single question that ends with "?".
    - {"Keep the business name " + repr(brand_name) + " in it." if branded and brand_name else "Do NOT mention the business name."}
    {f"- Keep the place name: {location}." if location and _includes_location(original, location) else ""}
    - No marketing words, no quotes, no list.
    Return JSON only: {{"question": "..."}}
    """
    try:
        parsed = await _call_openai_chat_json(prompt, timeout_sec=PHASE5_QUESTION_GEN_TIMEOUT_SEC)
    except Exception as e:
        print(f"[Phase5] question rewrite failed: {e}")
        return None
    if not isinstance(parsed, dict):
        return None
    return accept_rewrite(original, str(parsed.get("question") or ""), _text(brand_name), _text(location), branded)


async def suggest_extra_questions(
    business_context: dict,
    existing: list[str],
    count: int = 6,
) -> list[dict]:
    """J8: a few more candidate questions in ONE quick AI call (no retries), for the owner to swap in.
    Same rules as the main set: no brand in non-branded ones, brand in branded ones, no pasted category label,
    no invented claims, no repeats of what they already have. Returns [{"text", "type", "label"}]."""
    ctx = business_context or {}
    brand = _text(ctx.get("name"))
    category = _text(ctx.get("category"))
    location = spoken_place(ctx.get("location"))
    description = _text(ctx.get("description"))
    services = [_text(x) for x in (ctx.get("services") or []) if _text(x)][:8] if isinstance(ctx.get("services"), list) else []
    if not brand or not category:
        return []
    profile = question_profile(category, ctx.get("sub_type"))
    use_loc = uses_location(profile, location)
    match_services = services + natural_terms(profile, ctx.get("sub_type"))
    support_text = " ".join([brand, description, _text(ctx.get("sub_type")), _text(ctx.get("target_audience")), " ".join(services)])
    have = {_text(x).lower().rstrip("?.!") for x in existing}

    place_line = f", based in {location}" if use_loc and location else ""
    if use_loc and location:
        last_group = f'2 "localSeo" (naming {location})'
    else:
        last_group = '2 more "nonBranded"'
    existing_lines = chr(10).join("- " + _text(x) for x in existing[:25])
    prompt = f"""
    Business: {brand} ({category}){place_line}
    Description: {description or "none"}
    Services: {", ".join(services) or "unknown"}

    Suggest {count} MORE questions a real customer might ask an AI assistant. Mix: 2 "branded" (name {brand}), 2 "nonBranded" (no business name), {last_group}.
    Rules: each ends with "?"; natural everyday wording - never paste the category label "{category}"; use only facts in the description/services above (no awards, stars, ratings, "luxury", prices); every question must name businesses in its answer (never about prices or how things work); write like people type: lowercase, first person, conversational; do not repeat or lightly reword these:
    {existing_lines}
    Return JSON only: {{"questions": [{{"type": "branded|nonBranded|localSeo", "text": "..."}}]}}
    """
    try:
        parsed = await _call_openai_chat_json(prompt, timeout_sec=PHASE5_QUESTION_GEN_TIMEOUT_SEC)
    except Exception as e:
        print(f"[Phase5] suggest-more failed: {e}")
        return []
    rows = parsed.get("questions") if isinstance(parsed, dict) else None
    out: list[dict] = []
    types = {"branded": ("branded", "Branded"), "nonbranded": ("non-branded", "Non-Branded"), "localseo": ("local-seo", "Local SEO")}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        kind = types.get(_text(row.get("type")).lower().replace("-", "").replace("_", ""))
        text = _clean_question(row.get("text"))
        key = text.lower().rstrip("?.!")
        if not kind or len(text) < 12 or key in have:
            continue
        if _is_low_quality_query(text) or violates_profile(text, profile):
            continue
        if verbatim_category_label(text, category, services) or invented_claim(text, support_text):
            continue
        has_brand = brand.lower() in text.lower()
        if (kind[0] == "branded") != has_brand:
            continue
        if kind[0] == "local-seo" and use_loc and not _includes_location(text, location):
            continue
        if not _includes_category_or_service(text, category, match_services) and not (use_loc and _includes_location(text, location)):
            continue
        have.add(key)
        out.append({"text": text, "type": kind[0], "label": kind[1]})
    return out[:count]
