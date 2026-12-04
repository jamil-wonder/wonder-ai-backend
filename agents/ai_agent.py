import os
import json
from blog_dates import date_prompt_block, fix_blog_dates
from blog_claims import CLAIM_RULES, facts_prompt_block, vet_blog
from blog_language import DEFAULT_LOCALE, language_prompt_block, localize_spelling
from blog_structure import fix_structure, structure_feedback, structure_problems, structure_prompt_block
from blog_keywords import MAX_RETRIES as KEYWORD_RETRIES, clean_keyword_list, retry_feedback, topics_prompt_block, violations as keyword_violations
import re
import asyncio
import base64
import httpx
from google import genai
from google.genai import types
from dotenv import load_dotenv
from utils.gemini_utils import generate_with_fallback

load_dotenv()

client = genai.Client()


def _perplexity_model_name() -> str:
    return (os.getenv("PERPLEXITY_MODEL_PHASE1") or os.getenv("PERPLEXITY_MODEL_PHASE5") or "sonar-pro").strip()


def _perplexity_api_key() -> str:
    api_key = (os.getenv("PERPLEXITY_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("PERPLEXITY_API_KEY is not configured")
    return api_key


async def _perplexity_response_json(
    *,
    prompt: str,
    timeout_seconds: int = 90,
) -> tuple[dict, str]:
    api_key = _perplexity_api_key()
    model = _perplexity_model_name()
    preset = (os.getenv("PERPLEXITY_PRESET_PHASE1") or os.getenv("PERPLEXITY_PRESET_PHASE5") or "fast-search").strip()

    payload: dict = {"input": prompt}
    if preset:
        payload["preset"] = preset
    else:
        payload["model"] = model

    async with httpx.AsyncClient(timeout=timeout_seconds) as http:
        res = await http.post(
            "https://api.perplexity.ai/v1/responses",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        res.raise_for_status()
        data = res.json()

    text = ""
    if isinstance(data, dict):
        text = str(data.get("output_text") or "")
        if not text:
            output = data.get("output")
            if isinstance(output, list):
                parts: list[str] = []
                for item in output:
                    if isinstance(item, dict):
                        content = item.get("content")
                        if isinstance(content, list):
                            for c in content:
                                if isinstance(c, dict):
                                    t = c.get("text")
                                    if isinstance(t, str) and t.strip():
                                        parts.append(t)
                        elif isinstance(content, str) and content.strip():
                            parts.append(content)
                text = "\n".join(parts).strip()

    parsed = _safe_json_parse(text)
    return (parsed if isinstance(parsed, dict) else {}), "Perplexity"


def _openai_model_name() -> str:
    model = (os.getenv("OPENAI_MODEL_PHASE1") or os.getenv("OPENAI_MODEL_PHASE5") or "").strip()
    if not model:
        raise RuntimeError("OPENAI_MODEL_PHASE1/OPENAI_MODEL_PHASE5 is not configured")
    return model


def _openai_api_key() -> str:
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not configured")
    return api_key


def _anthropic_model_name() -> str:
    return (os.getenv("ANTHROPIC_MODEL_PHASE5") or "claude-sonnet-4-6").strip()


def _anthropic_api_key() -> str:
    api_key = (os.getenv("ANTHROPIC_API_KEY") or "").strip()
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not configured")
    return api_key


async def _openai_chat_json(
    *,
    prompt: str,
    timeout_seconds: int = 60,
    temperature: float = 0.1,
    max_tokens: int = 2500,
) -> tuple[dict, str]:
    api_key = _openai_api_key()
    model = _openai_model_name()
    model_lower = model.lower()
    is_gpt5_family = model_lower.startswith("gpt-5")

    chat_payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": "Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
    }
    responses_payload = {
        "model": model,
        "input": prompt,
        "max_output_tokens": max_tokens,
    }

    async with httpx.AsyncClient(timeout=timeout_seconds) as http:
        if is_gpt5_family:
            res = await http.post(
                "https://api.openai.com/v1/responses",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=responses_payload,
            )
        else:
            res = await http.post(
                "https://api.openai.com/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=chat_payload,
            )
        res.raise_for_status()
        data = res.json()

    if is_gpt5_family:
        content = str(data.get("output_text") or "")
        if not content:
            output = data.get("output")
            if isinstance(output, list):
                parts: list[str] = []
                for item in output:
                    if not isinstance(item, dict):
                        continue
                    block = item.get("content")
                    if isinstance(block, list):
                        for c in block:
                            if isinstance(c, dict):
                                t = c.get("text")
                                if isinstance(t, str) and t.strip():
                                    parts.append(t)
                    elif isinstance(block, str) and block.strip():
                        parts.append(block)
                content = "\n".join(parts).strip()
    else:
        content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()

    parsed = _safe_json_parse(content)
    return (parsed if isinstance(parsed, dict) else {}), model


async def _anthropic_chat_json(
    *,
    prompt: str,
    timeout_seconds: int = 80,
    max_tokens: int = 4500,
) -> tuple[dict, str]:
    api_key = _anthropic_api_key()
    model = _anthropic_model_name()
    anthropic_version = (os.getenv("ANTHROPIC_VERSION") or "2023-06-01").strip()

    async with httpx.AsyncClient(timeout=timeout_seconds) as http:
        res = await http.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": anthropic_version,
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "max_tokens": max_tokens,
                "system": "Return valid JSON only.",
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        res.raise_for_status()
        data = res.json()

    parts: list[str] = []
    for item in data.get("content") or []:
        if isinstance(item, dict) and item.get("type") == "text":
            text = item.get("text")
            if isinstance(text, str) and text.strip():
                parts.append(text)
    parsed = _safe_json_parse("\n".join(parts))
    return (parsed if isinstance(parsed, dict) else {}), model


async def _blog_model_json(
    *,
    provider: str,
    prompt: str,
    timeout_seconds: int = 100,
    max_tokens: int = 4500,
) -> tuple[dict, str, str]:
    normalized = (provider or "chatgpt").strip().lower()
    if normalized in {"chatgpt", "openai", "gpt"}:
        parsed, model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=timeout_seconds,
            temperature=0.35,
            max_tokens=max_tokens,
        )
        return parsed, model, "openai"
    if normalized == "perplexity":
        try:
            parsed, model = await _perplexity_response_json(
                prompt=prompt,
                timeout_seconds=timeout_seconds,
            )
            return parsed, model, "perplexity"
        except Exception as exc:
            print(f"[Blog AI] Perplexity failed; falling back to OpenAI: {type(exc).__name__}")
            parsed, model = await _openai_chat_json(
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                temperature=0.35,
                max_tokens=max_tokens,
            )
            return parsed, model, "openai-fallback"
    if normalized in {"claude", "anthropic"}:
        try:
            parsed, model = await _anthropic_chat_json(
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                max_tokens=max_tokens,
            )
            return parsed, model, "anthropic"
        except Exception as exc:
            print(f"[Blog AI] Anthropic failed; falling back to OpenAI: {type(exc).__name__}")
            parsed, model = await _openai_chat_json(
                prompt=prompt,
                timeout_seconds=timeout_seconds,
                temperature=0.35,
                max_tokens=max_tokens,
            )
            return parsed, model, "openai-fallback"
    raise ValueError("Unsupported blog model. Choose chatgpt, perplexity, or claude.")


async def get_phase1_perplexity_contact_extraction(
    url: str,
    business_name: str,
    page_text_excerpt: str,
    current_data: dict,
) -> dict:
    compact_text = re.sub(r"\s+", " ", page_text_excerpt or "").strip()[:16000]
    seed = {
        "emails": current_data.get("emails", [])[:8],
        "phones": current_data.get("phones", [])[:8],
        "addresses": current_data.get("addresses", [])[:6],
        "openingHours": current_data.get("openingHours", [])[:8],
        "socialLinks": current_data.get("socialLinks", {}),
        "logoUrls": current_data.get("logoUrls", [])[:4],
    }

    prompt = f"""
    You are a business data extractor.
    Use URL + provided text excerpt + existing extracted fields to find missing business contact details.

    URL: {url}
    Business name: {business_name}
    Current extracted data: {json.dumps(seed)}

    Visible page text excerpt:
    {compact_text}

    Return strict JSON only:
    {{
      "emails": ["contact@example.com"],
      "phones": ["+44 20 7946 0958"],
      "addresses": ["221B Baker Street, London NW1 6XE"],
      "openingHours": ["Mon-Fri: 09:00-18:00"],
      "socialLinks": {{"instagram": "https://instagram.com/example"}},
      "hasBookingPath": false,
      "confidence": {{
        "emails": 0,
        "phones": 0,
        "addresses": 0,
        "openingHours": 0,
        "socialLinks": 0,
        "bookingPath": 0
      }}
    }}

    Rules:
    - Do not invent facts.
    - Prefer values visible in the text excerpt or clearly tied to the URL/business.
    - confidence values must be integers 0..100.
    - JSON only.
    """

    try:
        parsed, model = await _perplexity_response_json(prompt=prompt, timeout_seconds=90)
        if not isinstance(parsed, dict):
            parsed = {}
        return {
            "emails": parsed.get("emails", []) if isinstance(parsed.get("emails"), list) else [],
            "phones": parsed.get("phones", []) if isinstance(parsed.get("phones"), list) else [],
            "addresses": parsed.get("addresses", []) if isinstance(parsed.get("addresses"), list) else [],
            "openingHours": parsed.get("openingHours", []) if isinstance(parsed.get("openingHours"), list) else [],
            "socialLinks": parsed.get("socialLinks", {}) if isinstance(parsed.get("socialLinks"), dict) else {},
            "hasBookingPath": bool(parsed.get("hasBookingPath", False)),
            "confidence": parsed.get("confidence", {}) if isinstance(parsed.get("confidence"), dict) else {},
            "modelUsed": model,
        }
    except Exception as e:
        print(f"Error in phase1 Perplexity contact extraction: {e}")
        return {
            "emails": [],
            "phones": [],
            "addresses": [],
            "openingHours": [],
            "socialLinks": {},
            "hasBookingPath": False,
            "confidence": {},
            "modelUsed": "Perplexity",
        }


async def get_phase1_deep_analyzer(
    url: str,
    business_name: str,
    page_text_excerpt: str,
    current_data: dict,
) -> dict:
    compact_text = re.sub(r"\s+", " ", page_text_excerpt or "").strip()[:16000]
    seed = {
        "emails": current_data.get("emails", [])[:8],
        "phones": current_data.get("phones", [])[:8],
        "addresses": current_data.get("addresses", [])[:6],
        "openingHours": current_data.get("openingHours", [])[:8],
        "socialLinks": current_data.get("socialLinks", {}),
    }

    prompt = f"""
    You are a website quality analyst.
    Based on URL, business name, current extracted fields and page text, give short practical improvement suggestions.

    URL: {url}
    Business name: {business_name}
    Current extracted data: {json.dumps(seed)}
    Visible page text excerpt:
    {compact_text}

    Return strict JSON only:
    {{
      "suggestions": {{
        "Business name": "...",
        "Description": "...",
        "Logo": "...",
        "Language": "...",
        "Phone": "...",
        "Email": "...",
        "Address": "...",
        "Hours visible": "...",
        "Hours in schema": "...",
        "Social links": "...",
        "Booking path": "...",
        "Schema present": "...",
        "Correct type": "...",
        "Key fields": "...",
        "HTTPS": "...",
        "Mobile": "...",
        "Canonical": "...",
        "Sitemap": "...",
        "Robots": "..."
      }}
    }}

    Rules:
    - Keep each suggestion concise (max 150 chars).
    - JSON only.
    """

    try:
        parsed, model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=180,
            temperature=0.1,
            max_tokens=2500,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        return {
            "suggestions": parsed.get("suggestions", {}) if isinstance(parsed.get("suggestions"), dict) else {},
            "modelUsed": model,
        }
    except Exception as e:
        print(f"Error in phase1 deep analyzer: {e}")
        return {
            "suggestions": {},
        }


async def _openai_vision_json(
    *,
    prompt: str,
    image_bytes: bytes,
    timeout_seconds: int = 60,
    max_tokens: int = 1800,
) -> tuple[dict, str]:
    api_key = _openai_api_key()
    model = _openai_model_name()
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            }
        ],
    }
    async with httpx.AsyncClient(timeout=timeout_seconds) as http:
        res = await http.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        res.raise_for_status()
        data = res.json()
    content = (((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    parsed = _safe_json_parse(content)
    return (parsed if isinstance(parsed, dict) else {}), model


async def _generate_with_fallback_async(*, contents, config=None):
    # Google SDK call is synchronous; run in a worker thread to keep FastAPI event loop responsive.
    return await asyncio.to_thread(
        generate_with_fallback,
        client,
        contents=contents,
        config=config,
    )


def _model_used(response) -> str:
    model = getattr(response, "_model_used", None) if response is not None else None
    return model if isinstance(model, str) and model.strip() else "unknown"


def _strip_numeric_citations(text: str) -> str:
    # Removes citation markers like [1], [6], [10], including chained forms like [1][6].
    cleaned = re.sub(r"\[(\d{1,3}(\s*,\s*\d{1,3})*)\]", "", str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def _normalize_insight_payload(payload: dict, model_name: str) -> dict:
    summary_raw = str(payload.get("summary") or "No data returned.").strip()
    summary = _strip_numeric_citations(summary_raw)
    if len(summary) > 900:
        summary = summary[:897].rstrip() + "..."

    platforms = payload.get("platforms", [])
    if not isinstance(platforms, list):
        platforms = []
    platforms = [str(p).strip() for p in platforms if str(p).strip()][:8]

    evidence = payload.get("evidence", [])
    if not isinstance(evidence, list):
        evidence = []
    cleaned_evidence = []
    for item in evidence:
        text = _strip_numeric_citations(str(item or ""))
        if not text:
            continue
        if len(text) > 240:
            text = text[:237].rstrip() + "..."
        cleaned_evidence.append(text)
        if len(cleaned_evidence) >= 8:
            break

    return {
        "modelName": model_name,
        "isKnown": bool(payload.get("isKnown", False)),
        "summary": summary,
        "sentiment": str(payload.get("sentiment") or "Unknown"),
        "platforms": cleaned_platforms if (cleaned_platforms := platforms) else [],
        "evidence": cleaned_evidence,
        # "failed" = the model could not be reached: missing data, not "doesn't
        # know the business" (A4). The UI shows "Unavailable" for these.
        "fetchStatus": "failed" if payload.get("fetch_failed") else "ok",
    }

async def get_ai_insights(business_name: str, url: str) -> dict:
    """
    Given a business name and url (extracted from scraping),
    ask the Google Gemini model what it knows about this business online.
    Returns structured dict data expecting: modelName, isKnown, summary, sentiment, platforms, evidence.
    """
    prompt = f"""
    You are an AI research assistant. A user has a local business or website and wants to know what you and the internet know about it.
    The business name is "{business_name}" and its website is "{url}".

    Please provide a balanced, medium-detail summary of what is known about this business from major platforms like Google, Reddit, YouTube, Wikipedia, Google News, or other public sources based on your training data.

    You MUST respond in valid JSON format matching exactly this structure:
    {{
        "modelName": "Perplexity",
        "isKnown": true or false,
        "summary": "3-4 sentences summarizing what is known.",
        "sentiment": "Positive" | "Neutral" | "Negative" | "Mixed" | "Unknown",
        "platforms": ["Google", "Reddit", "Facebook", "Wikipedia"],
        "evidence": ["4-8 bullet points with specific external facts or mentions"]
    }}

    Rules:
    - Keep summary and evidence similar depth to a professional analyst brief.
    - Prefer externally verifiable mentions over vague statements.
    - Return exactly 4-8 evidence bullets.
    - JSON only.
    """

    try:
        parsed, model = await _perplexity_response_json(
            prompt=prompt,
            timeout_seconds=90,
        )
        if isinstance(parsed, dict) and parsed:
            return _normalize_insight_payload(parsed, model)
        return _normalize_insight_payload({
            "isKnown": False,
            "summary": "No data returned.",
            "sentiment": "Unknown",
            "platforms": [],
            "evidence": [],
        }, model)
    except Exception as e:
        print(f"Error fetching Perplexity insights: {e}")
        return _normalize_insight_payload({
            "isKnown": False,
            "summary": "Failed to fetch AI insights.",
            "fetch_failed": True,
            "sentiment": "Unknown",
            "platforms": [],
            "evidence": [],
        }, "Perplexity")


async def get_ai_insights_openai(business_name: str, url: str) -> dict:
    prompt = f"""
    You are an AI research assistant. A user has a local business or website and wants to know what is known online.
    The business name is "{business_name}" and website is "{url}".

        Respond in valid JSON with this exact shape:
    {{
      "modelName": "ChatGPT",
      "isKnown": true or false,
            "summary": "3-4 sentences summarizing what is known.",
      "sentiment": "Positive" | "Neutral" | "Negative" | "Mixed" | "Unknown",
      "platforms": ["Google", "Reddit", "YouTube", "Wikipedia"],
            "evidence": ["4-8 bullet points with specific external facts or mentions"]
    }}

        Rules:
        - Keep summary and evidence at medium detail, matching a concise analyst brief.
        - Prefer externally verifiable mentions over generic claims.
        - Return exactly 4-8 evidence bullets.
        - JSON only.
    """
    try:
        parsed, model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=90,
            temperature=0.2,
            max_tokens=1800,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        return _normalize_insight_payload(parsed, model)
    except Exception as e:
        print(f"Error fetching OpenAI insights: {e}")
        fallback_model = (os.getenv("OPENAI_MODEL_PHASE1") or os.getenv("OPENAI_MODEL_PHASE5") or "OpenAI").strip()
        return _normalize_insight_payload({
            "isKnown": False,
            "summary": "Failed to fetch AI insights.",
            "fetch_failed": True,
            "sentiment": "Unknown",
            "platforms": [],
            "evidence": [],
        }, fallback_model)


async def infer_business_category(
    *,
    url: str,
    business_name: str,
    scraped_description: str = "",
) -> str:
    """One cheap OpenAI call to infer a short business category from real
    scraped context — used where a category was never collected (e.g. the
    anonymous /scan flow, which per spec never asks for it up front) but a
    downstream feature genuinely needs one to generate relevant questions."""
    prompt = f"""
    Business name: {business_name or "unknown"}
    Website: {url}
    What the site itself says about the business: {(scraped_description or "no description available")[:500]}

    In 2-5 words, what category of business is this (e.g. "Luxury Hotel", "Family Dentist",
    "SaaS Project Management Tool")? Return JSON only: {{"category": "..."}}
    """
    try:
        parsed, _model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=20,
            temperature=0.2,
            max_tokens=60,
        )
        if isinstance(parsed, dict):
            return str(parsed.get("category") or "").strip()
    except Exception as e:
        print(f"Error inferring business category: {e}")
    return ""


async def get_onboarding_suggestions(
    *,
    url: str,
    business_name: str,
    category: str = "",
    location: str = "",
    scraped_description: str = "",
) -> dict:
    """One cheap OpenAI call, tailored to THIS business's real scraped
    context — replaces onboarding's old hardcoded generic service/audience
    chip lists ("Free consultation", "Local residents", ...) with real
    suggestions specific to what the business actually is. Regenerate just
    calls this again with a nudge for variety, not a different pipeline."""
    context_block = f"""
    Business name: {business_name or "unknown"}
    Website: {url}
    Category (may be empty — infer it if so): {category or "unknown, infer from context below"}
    Location: {location or "unknown"}
    What the site itself says about the business: {(scraped_description or "no description available")[:600]}
    """
    prompt = f"""
    You are helping a real business owner fill in their profile during signup. Based on the business
    context below, write real, specific suggestions — never generic filler that could apply to any
    business.

    {context_block}

    Return JSON only, this exact shape:
    {{
      "businessDescription": "2-3 plain-English sentences describing what this specific business actually does and who it serves — written for a human reader, not SEO copy.",
      "aiDescription": "2-3 sentences of extra context specifically useful for an AI assistant answering questions about this business — specific facts, specialties, or details an AI should know to describe it accurately.",
      "services": ["4-8 specific services or offerings this exact business provides, based on its real category/context — not generic placeholders"],
      "targetAudience": ["3-6 specific customer types this exact business actually serves, based on its real category/context — not generic placeholders"]
    }}

    Rules:
    - Every field must be specific to THIS business, not boilerplate that could describe any company.
    - If the category is unknown, infer the most likely one from the business name/description before writing services and audience.
    - services and targetAudience must be short phrases (2-5 words each), not full sentences.
    - services[0] MUST be the MAIN product or service itself, named the way a customer would search for it
      (for example "Online store builder", "Neighbourhood bakery", "Family dentist") - never a single feature,
      payment method or integration. Features come after it.
    - JSON only, no markdown.
    """
    try:
        parsed, _model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=45,
            temperature=0.6,
            max_tokens=900,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        services = parsed.get("services")
        audience = parsed.get("targetAudience")
        return {
            "businessDescription": str(parsed.get("businessDescription") or "").strip(),
            "aiDescription": str(parsed.get("aiDescription") or "").strip(),
            "services": [str(s).strip() for s in services if str(s or "").strip()] if isinstance(services, list) else [],
            "targetAudience": [str(a).strip() for a in audience if str(a or "").strip()] if isinstance(audience, list) else [],
        }
    except Exception as e:
        print(f"Error generating onboarding suggestions: {e}")
        return {"businessDescription": "", "aiDescription": "", "services": [], "targetAudience": []}


async def get_ai_insights_claude(business_name: str, url: str) -> dict:
    prompt = f"""
    You are an AI research assistant. A user has a local business or website and wants to know what is known online.
    The business name is "{business_name}" and website is "{url}".

    Respond in valid JSON with this exact shape:
    {{
      "modelName": "Claude",
      "isKnown": true or false,
      "summary": "3-4 sentences summarizing what is known.",
      "sentiment": "Positive" | "Neutral" | "Negative" | "Mixed" | "Unknown",
      "platforms": ["Google", "Reddit", "YouTube", "Wikipedia"],
      "evidence": ["4-8 bullet points with specific external facts or mentions"]
    }}

    Rules:
    - Keep summary and evidence at medium detail, matching a concise analyst brief.
    - Prefer externally verifiable mentions over generic claims.
    - Return exactly 4-8 evidence bullets.
    - JSON only.
    """
    try:
        parsed, model = await _anthropic_chat_json(
            prompt=prompt,
            timeout_seconds=90,
        )
        if not isinstance(parsed, dict):
            parsed = {}
        return _normalize_insight_payload(parsed, model)
    except Exception as e:
        print(f"Error fetching Claude insights: {e}")
        fallback_model = _anthropic_model_name()
        return _normalize_insight_payload({
            "isKnown": False,
            "summary": "Failed to fetch AI insights.",
            "fetch_failed": True,
            "sentiment": "Unknown",
            "platforms": [],
            "evidence": [],
        }, fallback_model)


async def get_ai_insights_gemini(business_name: str, url: str) -> dict:
    prompt = f"""
    You are an AI research assistant. A user has a local business or website and wants to know what is known online.
    The business name is "{business_name}" and website is "{url}".

    Respond in valid JSON with this exact shape:
    {{
      "modelName": "Gemini",
      "isKnown": true or false,
      "summary": "3-4 sentences summarizing what is known.",
      "sentiment": "Positive" | "Neutral" | "Negative" | "Mixed" | "Unknown",
      "platforms": ["Google", "Reddit", "YouTube", "Wikipedia"],
      "evidence": ["4-8 bullet points with specific external facts or mentions"]
    }}

    Rules:
    - Keep summary and evidence at medium detail, matching a concise analyst brief.
    - Prefer externally verifiable mentions over generic claims.
    - Return exactly 4-8 evidence bullets.
    - JSON only.
    """
    try:
        # This model spends part of its output budget on hidden "thinking"
        # tokens before the visible JSON (observed ~800 thinking tokens for
        # a short response in testing) — max_output_tokens covers both, so
        # a tight budget here intermittently truncates the response before
        # any JSON is produced at all, which silently looked like "Gemini
        # returned nothing" rather than a token-budget problem.
        response = await _generate_with_fallback_async(
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=4000,
                response_mime_type="application/json",
            ),
        )
        parsed = _safe_json_parse(response.text or "") if response is not None else {}
        return _normalize_insight_payload(parsed if isinstance(parsed, dict) else {}, _model_used(response))
    except Exception as e:
        print(f"Error fetching Gemini insights: {e}")
        fallback_model = (os.getenv("GEMINI_MODEL_PRIMARY") or os.getenv("GEMINI_MODEL") or "Gemini").strip()
        return _normalize_insight_payload({
            "isKnown": False,
            "summary": "Failed to fetch AI insights.",
            "fetch_failed": True,
            "sentiment": "Unknown",
            "platforms": [],
            "evidence": [],
        }, fallback_model)


async def get_ai_insights_multi(business_name: str, url: str) -> list[dict]:
    perplexity_task = get_ai_insights(business_name, url)
    gpt_task = get_ai_insights_openai(business_name, url)
    claude_task = get_ai_insights_claude(business_name, url)
    gemini_task = get_ai_insights_gemini(business_name, url)
    results = await asyncio.gather(perplexity_task, gpt_task, claude_task, gemini_task, return_exceptions=True)
    insights: list[dict] = []
    for r in results:
        if isinstance(r, dict):
            insights.append(r)
    return insights

async def get_vision_extraction(screenshot_bytes: bytes) -> dict:
    """
    Given a screenshot of a website as bytes, ask Google Gemini to extract 
    contact information and operating hours using Vision capabilities.
    """
    prompt = """
    You are an AI data extraction agent. Analyze this screenshot of a business website.
    Extract the following information if perfectly visible and identifiable:
    1. Phone numbers
    2. Email addresses
    3. Physical addresses
    4. Opening / Operating hours

    You MUST respond in valid JSON format matching exactly this structure:
    {
        "phones": [],
        "emails": [],
        "addresses": [],
        "hours": []
    }
    If a category is completely empty, or not explicitly found in the image, return an empty array for it. Do NOT hallucinate data. Make the hours array easy to read, e.g. ["Mon-Fri: 9am-5pm", "Sat: 10am-4pm"].
    """

    try:
        parsed, model = await _openai_vision_json(
            prompt=prompt,
            image_bytes=screenshot_bytes,
            timeout_seconds=75,
            max_tokens=1800,
        )
        if isinstance(parsed, dict) and parsed:
            parsed["modelUsed"] = model
            return parsed
        return {"phones": [], "emails": [], "addresses": [], "hours": []}
    except Exception as e:
        print(f"Error extracting vision data: {e}")
        return {"phones": [], "emails": [], "addresses": [], "hours": []}


def _safe_json_parse(text: str) -> dict:
    payload = (text or "").strip()
    if payload.startswith("```json"):
        payload = payload[7:]
    if payload.endswith("```"):
        payload = payload[:-3]
    payload = payload.strip()
    try:
        return json.loads(payload)
    except Exception:
        start = payload.find("{")
        end = payload.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(payload[start:end + 1])
            except Exception:
                return {}
    return {}


async def get_blog_analysis_perplexity(text: str, metrics: dict) -> dict:
    """
    Use Perplexity to generate blog analysis copy based on provided metrics.
    Returns a dict with overview, summary, strengths, weakSpots, improvements, suggestions.
    """
    compact_text = re.sub(r"\s+", " ", text or "").strip()[:12000]
    prompt = f"""
    You are an SEO blog analyst. Use the metrics and excerpt below to generate concise feedback.

    Metrics (authoritative): {json.dumps(metrics)}

    Blog excerpt:
    {compact_text}

    Return strict JSON only with this exact shape:
    {{
      "overview": "one short paragraph",
      "summary": "one sentence summary",
      "strengths": ["short bullet"],
      "weakSpots": ["short bullet"],
      "improvements": ["short bullet"],
      "suggestions": ["short bullet"]
    }}

    Rules:
    - Keep strings short and readable.
    - Do not invent facts outside the excerpt.
    - Do not include markdown or quotes around list items.
    - JSON only.
    """

    try:
        parsed, model = await _perplexity_response_json(
            prompt=prompt,
            timeout_seconds=80,
        )
        if not isinstance(parsed, dict):
            return {"modelUsed": model}
        parsed["modelUsed"] = model
        return parsed
    except Exception as e:
        print(f"Error in blog analysis (Perplexity): {e}")
        return {}


def _normalize_blog_sections(sections: list) -> list[dict]:
    normalized: list[dict] = []
    fallback_labels = ["Introduction", "Main benefits", "How it works", "Buying guide", "FAQ", "Conclusion"]
    for idx, section in enumerate(sections if isinstance(sections, list) else []):
        if not isinstance(section, dict):
            continue
        heading = str(section.get("heading") or section.get("label") or fallback_labels[min(idx, len(fallback_labels) - 1)]).strip()
        content = str(section.get("content") or "").strip()
        if not heading or not content:
            continue
        normalized.append({
            "id": str(section.get("id") or f"section-{idx + 1}").strip() or f"section-{idx + 1}",
            "label": str(section.get("label") or heading).strip()[:80],
            "heading": heading[:140],
            "content": content,
        })
    return normalized


def _count_words(text: str) -> int:
    return len([word for word in re.split(r"\s+", text or "") if word.strip()])


async def generate_seo_blog(
    *,
    title: str,
    target_words: int,
    business_name: str | None = None,
    primary_keyword: str | None = None,
    audience: str | None = None,
    tone: str | None = None,
    key_features: list[str] | None = None,
    selling_points: list[str] | None = None,
    internal_links: list[str] | None = None,
    selected_model: str = "chatgpt",
    facts: list[dict] | None = None,
    keywords: list[str] | None = None,
    language: str | None = None,
) -> dict:
    brand = (business_name or "").strip()
    language = language or DEFAULT_LOCALE
    facts = facts or []
    # F2: keywords are topics to cover, never phrases to insert word for word
    topic_keywords = clean_keyword_list([primary_keyword, *(keywords or [])])
    prompt = f"""
    You are an expert SEO blog strategist and conversion copywriter.
    Create a comprehensive, in-depth SEO blog article as structured JSON.

    Blog brief:
    - Title: {title}
    - Business / Brand Name: {brand or "the business"}
    - Main topic (a theme to cover, not a phrase to repeat): {primary_keyword or "infer from title"}
    - Audience: {audience or "qualified readers searching this topic"}
    - Tone: {tone or "clear, authoritative, helpful"}
    - Key features: {json.dumps(key_features or [])}
    - Selling points: {json.dumps(selling_points or [])}
{structure_prompt_block(internal_links)}{topics_prompt_block(topic_keywords)}{CLAIM_RULES.format(facts=facts_prompt_block(facts))}{language_prompt_block(language)}{date_prompt_block()}
    Return strict JSON only with this exact shape:
    {{
      "title": "optimized H1 title",
      "metaTitle": "SEO title, 50-60 characters",
      "metaDescription": "SEO meta description, 140-160 characters",
      "slug": "short-kebab-case-slug",
      "excerpt": "short blog excerpt",
      "keywords": ["primary", "secondary"],
      "sections": [
        {{"id": "intro", "label": "Intro", "heading": "Introduction heading", "content": "section text"}},
        {{"id": "section-1", "label": "Section label", "heading": "H2 heading", "content": "section text"}}
      ],
      "claims": [
        {{"text": "an exact sentence copied from the article", "source": "F3 or general"}}
      ]
    }}

    CRITICAL CONTENT RULES:
    1. BRAND MENTIONS: Name the business "{brand}" naturally where it is relevant - roughly 4 to 8 times in the whole article. Never force it into a sentence.
    2. INTEGRATION: Use the business facts above, its services and its location where they are listed. Do not add authority, awards or customer proof that is not in the facts.
    3. FORMAT: Do not include markdown code block fences. Return raw JSON only.
    4. READABILITY: plain English a busy customer reads easily. Average sentence under 18 words, everyday words over long ones, no stacked clauses. The article is scored on the Flesch reading ease and should reach 60 or more.
    """

    # F2: a draft that repeats a keyword phrase word for word is rejected and
    # written again (with a note saying which phrases); if it still does after
    # the retries, the best attempt is kept and the repeats are shown to the owner.
    best = None
    feedback = ""
    attempts = 0
    for _ in range(1 + KEYWORD_RETRIES):
        attempts += 1
        parsed, model, provider = await _blog_model_json(
            provider=selected_model,
            prompt=prompt + feedback,
            timeout_seconds=120,
            max_tokens=5200,
        )
        attempt_sections = _normalize_blog_sections(parsed.get("sections") if isinstance(parsed, dict) else [])
        # F4: things that need no rewrite (long paragraphs, extra FAQs, extra links) are fixed here
        attempt_sections, attempt_fixes = fix_structure(attempt_sections, internal_links)
        bad = keyword_violations(attempt_sections, topic_keywords)
        struct = structure_problems(attempt_sections, internal_links)
        penalty = sum(bad.values()) + len(struct)
        if best is None or penalty < best[5]:
            best = (parsed, model, provider, bad, attempt_sections, penalty, struct, attempt_fixes)
        if not bad and not struct:
            break
        feedback = (retry_feedback(bad) if bad else "") + (structure_feedback(struct) if struct else "")
    parsed, model, provider, remaining_repeats, sections, _, remaining_structure, structure_fixes = best
    # F1: every statement about the business must trace to the profile / website;
    # specific unsourced claims are removed and the rest is listed for the owner.
    vetted = vet_blog(sections, parsed.get("claims") if isinstance(parsed, dict) else [], facts)
    sections = vetted["sections"]
    # F3: whatever the writer slipped, the finished text uses the business's own English
    protect = " ".join([brand] + [f["text"] for f in facts] + [str(title)])
    sections, language_fixes = localize_spelling(sections, language, protect)
    # L3: today's year in the title / headings; a past year left in the text is listed
    raw_slug = str(parsed.get("slug") or re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")).strip()
    dated = fix_blog_dates(
        str(parsed.get("title") or title).strip(),
        str(parsed.get("metaTitle") or title).strip(),
        raw_slug,
        sections,
    )
    sections = dated["sections"]
    check_list = list(vetted["checkBeforePublishing"])
    check_list.extend(dated["notes"])
    if remaining_repeats:
        listed = "; ".join(f'"{k}" ({n} times)' for k, n in remaining_repeats.items())
        check_list.insert(0, f"Reword the repeated keyword phrases - they still appear word for word more than once: {listed}.")
    if remaining_structure:
        check_list.insert(0, "This draft doesn't fully meet the length and structure rules: " + "; ".join(remaining_structure) + ".")
    body_text = "\n\n".join(f"{s['heading']}\n{s['content']}" for s in sections)
    return {
        "claims": vetted["claims"],
        "droppedClaims": vetted["droppedClaims"],
        "checkBeforePublishing": check_list,
        "language": language,
        "languageFixes": language_fixes,
        "structureFixes": structure_fixes,
        "structureProblems": remaining_structure,
        "keywordAttempts": attempts,
        "keywordRepeats": remaining_repeats,
        "title": dated["title"],
        "metaTitle": dated["metaTitle"][:90],
        "metaDescription": str(parsed.get("metaDescription") or "").strip()[:220],
        "slug": dated["slug"],
        "excerpt": str(parsed.get("excerpt") or "").strip(),
        "keywords": [str(k).strip() for k in (parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else []) if str(k).strip()],
        "sections": sections,
        "wordCount": _count_words(body_text),
        "modelUsed": model,
        "provider": provider,
    }


async def generate_weekly_blog_ideas(
    *,
    business_name: str,
    category: str | None = None,
    location: str | None = None,
    services: list[str] | None = None,
    business_voice: str | None = None,
    existing_keywords: list[str] | None = None,
    selected_model: str = "claude",
) -> dict:
    prompt = f"""
    You are an SEO strategist for a business client.
    Suggest the most useful weekly blog plan for this business.

    Business:
    - Name: {business_name}
    - Category: {category or "not specified"}
    - Location: {location or "not specified"}
    - Services: {json.dumps(services or [])}
    - Business voice: {business_voice or "not supplied yet"}
    - Existing or preferred keywords: {json.dumps(existing_keywords or [])}

    Return strict JSON only:
    {{
      "voiceSuggestion": "short suggested brand voice",
      "keywords": ["keyword 1", "keyword 2", "keyword 3", "keyword 4", "keyword 5", "keyword 6"],
      "ideas": [
        {{
          "title": "SEO blog title",
          "primaryKeyword": "main keyword",
          "audience": "who this is for",
          "angle": "why this topic should help rankings"
        }},
        {{
          "title": "SEO blog title",
          "primaryKeyword": "main keyword",
          "audience": "who this is for",
          "angle": "why this topic should help rankings"
        }}
      ]
    }}

    {date_prompt_block()}
    Rules:
    - Return exactly 2 ideas.
    - Do not put any number, statistic, ranking claim or year in a title unless it comes from the business details above (a year, if any, is the current year).
    - Focus on likely ranking opportunities for the business niche and location.
    - Avoid generic topics; include category, service, location, or buyer intent.
    - Keywords must be natural search phrases.
    - JSON only.
    """
    parsed, model, provider = await _blog_model_json(
        provider=selected_model,
        prompt=prompt,
        timeout_seconds=90,
        max_tokens=1800,
    )
    if not isinstance(parsed, dict):
        parsed = {}
    ideas = parsed.get("ideas") if isinstance(parsed.get("ideas"), list) else []
    normalized_ideas = []
    for idx, idea in enumerate(ideas[:2]):
        if not isinstance(idea, dict):
            continue
        title = str(idea.get("title") or "").strip()
        if not title:
            continue
        normalized_ideas.append({
            "title": title,
            "primaryKeyword": str(idea.get("primaryKeyword") or "").strip(),
            "audience": str(idea.get("audience") or "").strip(),
            "angle": str(idea.get("angle") or "").strip(),
        })
    return {
        "voiceSuggestion": str(parsed.get("voiceSuggestion") or "").strip(),
        "keywords": [str(k).strip() for k in (parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else []) if str(k).strip()][:10],
        "ideas": normalized_ideas[:2],
        "modelUsed": model,
        "provider": provider,
    }


def _normalize_content_page_sections(sections: list) -> list[dict]:
    normalized: list[dict] = []
    fallback_headings = ["Overview", "Services", "Location", "Why choose this business", "Trust signals"]
    for idx, section in enumerate(sections if isinstance(sections, list) else []):
        if not isinstance(section, dict):
            continue
        heading = str(section.get("heading") or fallback_headings[min(idx, len(fallback_headings) - 1)]).strip()
        body = str(section.get("body") or section.get("content") or "").strip()
        if not heading or not body:
            continue
        normalized.append({
            "heading": heading[:140],
            "body": body,
        })
    return normalized


def _normalize_content_page_faqs(faqs: list) -> list[dict]:
    normalized: list[dict] = []
    for faq in faqs if isinstance(faqs, list) else []:
        if not isinstance(faq, dict):
            continue
        question = str(faq.get("question") or "").strip()
        answer = str(faq.get("answer") or "").strip()
        if question and answer:
            normalized.append({"question": question[:180], "answer": answer})
    return normalized[:6]


async def generate_content_page(
    *,
    business_context: dict,
    selected_model: str = "claude",
) -> dict:
    safe_context = {
        "url": business_context.get("url"),
        "businessName": business_context.get("businessName"),
        "category": business_context.get("category"),
        "location": business_context.get("location"),
        "businessDescription": business_context.get("businessDescription"),
        "aiDescription": business_context.get("aiDescription"),
        "services": business_context.get("services") or [],
        "targetAudience": business_context.get("targetAudience"),
        "competitors": business_context.get("competitors") or [],
        "scanData": business_context.get("scanData") or {},
        "promptContext": business_context.get("promptContext") or {},
    }
    prompt = f"""
    You are a senior SEO content strategist for Wonderscore.
    Generate a useful, factual, extractability-optimized website page for this business.

    Business and scan context:
    {json.dumps(safe_context, ensure_ascii=False)[:18000]}

    Return strict JSON only with this exact shape:
    {{
      "pageTitle": "clear H1 page title",
      "metaTitle": "SEO title, 50-65 characters",
      "metaDescription": "SEO meta description, 140-165 characters",
      "sections": [
        {{"heading": "H2 heading", "body": "plain-English section copy"}}
      ],
      "faqs": [
        {{"question": "customer search question", "answer": "accurate answer based only on known facts"}}
      ],
      "factsUsed": ["fact from profile or scan"],
      "warnings": ["fact-check warning or missing information note"]
    }}

    Rules:
    - Write for non-technical customers and AI answer engines.
    - Use the exact business location and category when available.
    - Do not invent awards, prices, menus, facilities, opening hours, reviews, or claims.
    - If a fact is missing, mention it in warnings instead of inventing it.
    - Make the page specific enough to publish after human fact-checking.
    - Include 4 to 6 sections and 3 to 5 FAQs.
    - Keep section bodies concise, useful, and not salesy.
    - Do not include markdown fences. JSON only.
    """
    parsed, model, provider = await _blog_model_json(
        provider=selected_model,
        prompt=prompt,
        timeout_seconds=130,
        max_tokens=5200,
    )
    sections = _normalize_content_page_sections(parsed.get("sections") if isinstance(parsed, dict) else [])
    faqs = _normalize_content_page_faqs(parsed.get("faqs") if isinstance(parsed, dict) else [])
    facts_used = [
        str(item).strip()
        for item in (parsed.get("factsUsed") if isinstance(parsed.get("factsUsed"), list) else [])
        if str(item).strip()
    ][:12]
    warnings = [
        str(item).strip()
        for item in (parsed.get("warnings") if isinstance(parsed.get("warnings"), list) else [])
        if str(item).strip()
    ][:8]

    business_name = str(safe_context.get("businessName") or safe_context.get("url") or "Business").strip()
    page_title = str(parsed.get("pageTitle") or f"{business_name} guide").strip()
    meta_title = str(parsed.get("metaTitle") or page_title).strip()[:90]
    meta_description = str(parsed.get("metaDescription") or "").strip()[:220]
    output_parts = [
        f"Page title: {page_title}",
        f"Meta title: {meta_title}",
        f"Meta description: {meta_description}",
        "",
        "Fact-check before publishing:",
        *(warnings or ["Review all business facts before publishing this page."]),
        "",
    ]
    for section in sections:
        output_parts.extend([f"## {section['heading']}", "", section["body"], ""])
    if faqs:
        output_parts.extend(["## FAQ", ""])
        for faq in faqs:
            output_parts.extend([f"### {faq['question']}", faq["answer"], ""])
    if facts_used:
        output_parts.extend(["Facts used:", *[f"- {fact}" for fact in facts_used]])

    return {
        "pageTitle": page_title,
        "metaTitle": meta_title,
        "metaDescription": meta_description,
        "sections": sections,
        "faqs": faqs,
        "factsUsed": facts_used,
        "warnings": warnings or ["Review all business facts before publishing this page."],
        "outputText": "\n".join(output_parts).strip(),
        "modelUsed": model,
        "provider": provider,
    }


async def rewrite_blog_section(
    *,
    title: str,
    section: dict,
    full_blog_context: list[dict] | None = None,
    selected_model: str = "chatgpt",
    instruction: str | None = None,
    target_words: int | None = None,
) -> dict:
    safe_target = max(90, min(int(target_words or _count_words(section.get("content", "")) or 180), 450))
    context = [
        {
            "heading": str(item.get("heading") or ""),
            "content": str(item.get("content") or "")[:1200],
        }
        for item in (full_blog_context or [])
        if isinstance(item, dict)
    ]
    prompt = f"""
    Rewrite one section of an SEO blog while preserving the article strategy.

    Article title: {title}
    Full blog context: {json.dumps(context)[:10000]}
    Section to rewrite: {json.dumps(section)}
    Extra instruction: {instruction or "Improve clarity, SEO intent coverage, and conversion value."}
    Target section length: about {safe_target} words.

    Return strict JSON only:
    {{
      "heading": "section heading",
      "content": "rewritten section body"
    }}

    Rules:
    - Keep the rewritten section consistent with surrounding sections.
    - Do not duplicate the full blog.
    - Do not include markdown fences. JSON only.
    """
    parsed, model, provider = await _blog_model_json(
        provider=selected_model,
        prompt=prompt,
        timeout_seconds=90,
        max_tokens=1800,
    )
    heading = str(parsed.get("heading") or section.get("heading") or section.get("label") or "Updated section").strip()
    content = str(parsed.get("content") or section.get("content") or "").strip()
    return {
        "id": str(section.get("id") or "section"),
        "label": str(section.get("label") or heading).strip()[:80],
        "heading": heading[:140],
        "content": content,
        "modelUsed": model,
        "provider": provider,
    }


async def get_phase1_enrichment(
    url: str,
    business_name: str,
    page_text_excerpt: str,
    current_data: dict,
) -> dict:
    """
    Enrich Phase 1 extraction and suggestions from visible page text.
    Returns a compact JSON object that can be merged with scraper results.
    """
    compact_text = re.sub(r"\s+", " ", page_text_excerpt or "").strip()[:16000]
    seed = {
        "emails": current_data.get("emails", [])[:8],
        "phones": current_data.get("phones", [])[:8],
        "addresses": current_data.get("addresses", [])[:6],
        "openingHours": current_data.get("openingHours", [])[:8],
        "socialLinks": current_data.get("socialLinks", {}),
    }

    prompt = f"""
    You are a web data extraction and optimization assistant.
    Use only the provided website text excerpt and known extracted fields.

    URL: {url}
    Business name: {business_name}
    Current extracted data: {json.dumps(seed)}

    Visible page text excerpt:
    {compact_text}

    Tasks:
    1) Find any missed contact and operating details from the text.
    2) Provide short, actionable recommendations for each score label below.

    Output strict JSON only with this exact shape:
    {{
      "emails": ["contact@example.com"],
      "phones": ["+44 20 7946 0958"],
      "addresses": ["221B Baker Street, London NW1 6XE"],
      "openingHours": ["Mon-Fri: 9:00-18:00"],
      "socialLinks": {{"instagram": "https://instagram.com/example"}},
      "logoUrls": ["https://example.com/logo.png"],
      "hasBookingPath": false,
            "confidence": {{
                "emails": 0,
                "phones": 0,
                "addresses": 0,
                "openingHours": 0,
                "socialLinks": 0,
                "logoUrls": 0,
                "bookingPath": 0
            }},
      "suggestions": {{
        "Business name": "...",
        "Description": "...",
        "Logo": "...",
        "Language": "...",
        "Phone": "...",
        "Email": "...",
        "Address": "...",
        "Hours visible": "...",
        "Hours in schema": "...",
        "Social links": "...",
        "Booking path": "...",
        "Schema present": "...",
        "Correct type": "...",
        "Key fields": "...",
        "HTTPS": "...",
        "Mobile": "...",
        "Canonical": "...",
        "Sitemap": "...",
        "Robots": "..."
      }}
    }}

    Rules:
    - Do not invent facts that are not implied by the provided text.
    - Keep suggestion strings concise (max 150 chars each).
    - confidence values must be integers 0..100.
    - Return empty arrays/objects when unknown.
    - JSON only, no markdown.
    """

    try:
        parsed, model = await _openai_chat_json(
            prompt=prompt,
            timeout_seconds=180,
            temperature=0.1,
            max_tokens=3500,
        )
        if not isinstance(parsed, dict):
            return {
                "emails": [],
                "phones": [],
                "addresses": [],
                "openingHours": [],
                "socialLinks": {},
                "logoUrls": [],
                "hasBookingPath": False,
                "suggestions": {},
                "modelUsed": model,
            }
        return {
            "emails": parsed.get("emails", []) if isinstance(parsed.get("emails"), list) else [],
            "phones": parsed.get("phones", []) if isinstance(parsed.get("phones"), list) else [],
            "addresses": parsed.get("addresses", []) if isinstance(parsed.get("addresses"), list) else [],
            "openingHours": parsed.get("openingHours", []) if isinstance(parsed.get("openingHours"), list) else [],
            "socialLinks": parsed.get("socialLinks", {}) if isinstance(parsed.get("socialLinks"), dict) else {},
            "logoUrls": parsed.get("logoUrls", []) if isinstance(parsed.get("logoUrls"), list) else [],
            "hasBookingPath": bool(parsed.get("hasBookingPath", False)),
            "confidence": parsed.get("confidence", {}) if isinstance(parsed.get("confidence"), dict) else {},
            "suggestions": parsed.get("suggestions", {}) if isinstance(parsed.get("suggestions"), dict) else {},
            "modelUsed": model,
        }
    except Exception as e:
        print(f"Error in phase1 enrichment: {e}")
        return {
            "emails": [],
            "phones": [],
            "addresses": [],
            "openingHours": [],
            "socialLinks": {},
            "logoUrls": [],
            "hasBookingPath": False,
            "confidence": {},
            "suggestions": {},
        }


async def get_phase1_contact_fallback(url: str, business_name: str) -> dict:
    """
    Focused fallback extractor for contact details using Gemini with Google Search grounding.
    Used only when core scraper still misses contact fields.
    """
    prompt = f"""
    Extract business contact details for this website using grounded web retrieval.

    Website: {url}
    Business: {business_name}

    Return strict JSON only:
    {{
      "emails": ["contact@example.com"],
      "phones": ["+44 20 7946 0958"],
      "addresses": ["221B Baker Street, London NW1 6XE"],
      "openingHours": ["Mon-Fri: 09:00-18:00"],
      "confidence": {{
        "emails": 0,
        "phones": 0,
        "addresses": 0,
        "openingHours": 0
      }}
    }}

    Rules:
    - Prefer details found on the target domain itself.
    - Do not fabricate values.
    - Confidence values are integers 0..100.
    - JSON only.
    """

    try:
        parsed, model = await _perplexity_response_json(
            prompt=prompt,
            timeout_seconds=90,
        )
        if not isinstance(parsed, dict):
            return {"emails": [], "phones": [], "addresses": [], "openingHours": [], "confidence": {}, "modelUsed": model}
        return {
            "emails": parsed.get("emails", []) if isinstance(parsed.get("emails"), list) else [],
            "phones": parsed.get("phones", []) if isinstance(parsed.get("phones"), list) else [],
            "addresses": parsed.get("addresses", []) if isinstance(parsed.get("addresses"), list) else [],
            "openingHours": parsed.get("openingHours", []) if isinstance(parsed.get("openingHours"), list) else [],
            "confidence": parsed.get("confidence", {}) if isinstance(parsed.get("confidence"), dict) else {},
            "modelUsed": model,
        }
    except Exception as e:
        print(f"Error in phase1 contact fallback: {e}")
        return {"emails": [], "phones": [], "addresses": [], "openingHours": [], "confidence": {}}
