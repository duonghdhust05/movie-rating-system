"""MediaWiki Revisions API lay infobox & plot summary dung thoi diem t0 (Owner: TV1)."""

import json
import logging
import re
from datetime import date
from typing import Any

import httpx
import mwparserfromhell
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from movierating.config import settings

logger = logging.getLogger(__name__)

MEDIAWIKI_API_ENDPOINT = "https://en.wikipedia.org/w/api.php"
INFOBOX_FIELDS: tuple[str, ...] = (
    "budget",
    "runtime",
    "country",
    "language",
    "released",
    "studio",
)
_RETRYABLE_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_REF_TAG_RE = re.compile(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>", re.IGNORECASE | re.DOTALL)
_BR_TAG_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_EMPTY_PARENS_RE = re.compile(r"\(\s*[,;]?\s*\)")
_WHITESPACE_RE = re.compile(r"\s+")


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TimeoutException | httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS_CODES
    return False


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception(_is_retryable_exception),
)
def _query_mediawiki(client: httpx.Client, params: dict[str, Any]) -> dict[str, Any]:
    response = client.get(
        MEDIAWIKI_API_ENDPOINT,
        params=params,
        headers={"User-Agent": settings.WIKIDATA_USER_AGENT},
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return payload


def _clean_wikitext_fragment(raw_value: str) -> str:
    without_refs = _REF_TAG_RE.sub("", raw_value)
    with_commas = _BR_TAG_RE.sub(", ", without_refs)
    parsed = mwparserfromhell.parse(with_commas)
    text = parsed.strip_code(normalize=True, collapse=True)
    cleaned = _WHITESPACE_RE.sub(" ", text).strip(" ,;")
    return cleaned


def _extract_infobox_film(wikicode: mwparserfromhell.wikicode.Wikicode) -> dict[str, str]:
    infobox: dict[str, str] = {}
    for template in wikicode.filter_templates(recursive=True):
        template_name = _WHITESPACE_RE.sub(
            " ", str(template.name).replace("_", " ").strip().lower()
        )
        if not template_name.startswith("infobox film"):
            continue
        for field in INFOBOX_FIELDS:
            if template.has(field):
                raw_val = str(template.get(field).value)
                cleaned = _clean_wikitext_fragment(raw_val)
                if cleaned:
                    infobox[field] = cleaned
        break
    return infobox


def _extract_lead_summary(wikitext: str) -> str | None:
    lead_only = re.split(r"\n==+[^=].*?==+", wikitext, maxsplit=1)[0]
    cleaned_raw = _REF_TAG_RE.sub("", lead_only)
    parsed = mwparserfromhell.parse(cleaned_raw)
    # Strip top-of-article templates (infobox, short description, hatnotes) before text extraction
    for template in list(parsed.filter_templates(recursive=False)):
        try:
            parsed.remove(template)
        except ValueError:
            continue
    stripped = parsed.strip_code(normalize=True, collapse=True)
    no_empty_parens = _EMPTY_PARENS_RE.sub("", stripped)
    text = _WHITESPACE_RE.sub(" ", no_empty_parens).strip()
    return text or None


def _extract_first_revision(payload: dict[str, Any]) -> dict[str, Any] | None:
    pages = payload.get("query", {}).get("pages")
    if isinstance(pages, dict):
        page_list = list(pages.values())
    elif isinstance(pages, list):
        page_list = pages
    else:
        return None

    for page in page_list:
        if not isinstance(page, dict) or page.get("missing"):
            continue
        revisions = page.get("revisions")
        if isinstance(revisions, list) and revisions:
            return revisions[0]
    return None


def _extract_revision_wikitext(revision: dict[str, Any]) -> str:
    slots = revision.get("slots")
    if isinstance(slots, dict):
        main_slot = slots.get("main", {})
        if isinstance(main_slot, dict):
            content = main_slot.get("content") or main_slot.get("*")
            if isinstance(content, str):
                return content
    legacy_content = revision.get("*") or revision.get("content")
    return legacy_content if isinstance(legacy_content, str) else ""


def fetch_wiki_revision_asof(
    enwiki_title: str,
    as_of_date: date,
    *,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Goi MediaWiki API voi rvdir=older & rvstart=<as_of_date> de lay ban revision as-of t0."""
    title = enwiki_title.strip()
    if not title:
        raise ValueError("enwiki_title cannot be empty")

    params: dict[str, Any] = {
        "action": "query",
        "prop": "revisions",
        "titles": title,
        "redirects": 1,
        "rvlimit": 1,
        "rvprop": "ids|timestamp|content",
        "rvslots": "main",
        "rvdir": "older",
        "rvstart": f"{as_of_date.isoformat()}T23:59:59Z",
        "format": "json",
    }

    if client is not None:
        payload = _query_mediawiki(client, params)
    else:
        with httpx.Client(timeout=float(settings.REQUEST_TIMEOUT)) as owned_client:
            payload = _query_mediawiki(owned_client, params)

    revision = _extract_first_revision(payload)
    if revision is None:
        logger.warning(
            "no_pre_release_revision for title=%s as_of_date=%s",
            title,
            as_of_date.isoformat(),
        )
        return {
            "enwiki_title": title,
            "as_of_date": as_of_date,
            "rev_id": None,
            "rev_timestamp": None,
            "infobox": {},
            "infobox_json": "{}",
            "plot_summary": None,
            "budget_raw": None,
        }

    wikitext = _extract_revision_wikitext(revision)
    wikicode = mwparserfromhell.parse(wikitext)
    infobox = _extract_infobox_film(wikicode)
    plot_summary = _extract_lead_summary(wikitext)
    rev_id_raw = revision.get("revid")

    return {
        "enwiki_title": title,
        "as_of_date": as_of_date,
        "rev_id": int(rev_id_raw) if rev_id_raw is not None else None,
        "rev_timestamp": revision.get("timestamp"),
        "infobox": infobox,
        "infobox_json": json.dumps(infobox, ensure_ascii=False),
        "plot_summary": plot_summary,
        "budget_raw": infobox.get("budget"),
    }
