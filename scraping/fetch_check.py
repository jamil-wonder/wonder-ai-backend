"""L1: did we actually get the website? A scan of an error page, a security-check
page or an empty shell must never turn into a Wonder Score, so the scraper
reports whether the fetch worked - and, if not, why - alongside its result."""
import re

MIN_VISIBLE_TEXT_CHARS = 100

_TAGS_TO_DROP = re.compile(r"<(script|style|noscript)\b.*?</\1>", re.I | re.S)
_ANY_TAG = re.compile(r"<[^>]+>")


# A security-check or block page, not the website. Judged on what the page IS, never on a word
# appearing somewhere in it: many sites behind Cloudflare load "cloudflare-static/email-decode.min.js",
# and a real page can say "access denied" or mention Cloudflare.
_BLOCK_TITLES = re.compile(
    r"^\s*(just a moment|attention required|access denied|403 forbidden|forbidden|security check|"
    r"checking your browser|please wait|ddos protection|are you a robot|verify you are human|one more step)\b",
    re.I,
)
_CHALLENGE_MARKERS = ("cf-browser-verification", "cf_chl_opt", "challenge-form", "_cf_chl", "cf-challenge",
                      "/_incapsula_resource", "sucuri website firewall", "captcha-delivery.com")
_BLOCK_WORDS = ("access denied", "enable cookies", "enable javascript", "security check", "verify you are human",
                "checking your browser", "request blocked", "you have been blocked")
BLOCK_PAGE_MAX_TEXT = 1500  # a block page says a sentence or two; a real home page says far more


def page_title(html: str) -> str:
    m = re.search(r"<title[^>]*>(.*?)</title>", html or "", re.I | re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def looks_like_block_page(html: str) -> bool:
    if _BLOCK_TITLES.match(page_title(html)):
        return True
    if visible_text_length(html) > BLOCK_PAGE_MAX_TEXT:
        return False
    low = (html or "").lower()
    return any(m in low for m in _CHALLENGE_MARKERS) or any(w in low for w in _BLOCK_WORDS)


def visible_text_length(html: str) -> int:
    text = _ANY_TAG.sub(" ", _TAGS_TO_DROP.sub(" ", html or ""))
    return len(re.sub(r"\s+", " ", text).strip())


def assess_fetch(http_status, html: str, blocked: bool = False) -> dict:
    """{"ok", "http_status", "reason"}. `reason` is a plain sentence for the user."""
    status = http_status if isinstance(http_status, int) else None
    if status is not None and status >= 400:
        return {"ok": False, "http_status": status, "reason": f"The website answered with an error (HTTP {status})."}
    if blocked:
        return {
            "ok": False,
            "http_status": status,
            "reason": "The website blocked our scan (it asked for a security check).",
        }
    if visible_text_length(html) < MIN_VISIBLE_TEXT_CHARS:
        return {"ok": False, "http_status": status, "reason": "The website's page came back empty."}
    return {"ok": True, "http_status": status, "reason": None}
