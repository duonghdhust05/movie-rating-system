"""Wikidata SPARQL batch crawler qua P345 (IMDb ID) (Owner: TV1)."""

import re
import time
from collections import defaultdict
from datetime import date
from typing import Any
from urllib.parse import unquote, urlparse

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from movierating.config import settings
from movierating.schemas import WikiMovieRecord

WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"
RETRYABLE_HTTP_STATUS_CODES: frozenset[int] = frozenset({429, 502, 503, 504})
_TCONST_PATTERN = re.compile(r"^tt\d{2,}$")


def _validate_tconst_list(tconst_list: list[str]) -> list[str]:
    """Validate and deduplicate IMDb IDs before interpolating into SPARQL."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for raw_id in tconst_list:
        tconst = raw_id.strip()
        if not _TCONST_PATTERN.match(tconst):
            raise ValueError(f"Invalid IMDb tconst '{raw_id}': expected format 'tt1234567'")
        if tconst not in seen:
            seen.add(tconst)
            cleaned.append(tconst)
    return cleaned


def build_sparql_query(tconst_list: list[str]) -> str:
    """Tao cau truy van SPARQL VALUES ?imdb_id de lay P345, P2130, P495, P272, enwiki_url."""
    validated = _validate_tconst_list(tconst_list)
    if not validated:
        raise ValueError("tconst_list must contain at least one IMDb tconst")

    values_clause = " ".join(f'"{tconst}"' for tconst in validated)
    return f"""
SELECT ?imdb_id ?film ?budget ?budgetUnitLabel ?countryLabel ?companyLabel ?enwiki_url
WHERE {{
  VALUES ?imdb_id {{ {values_clause} }}
  ?film wdt:P345 ?imdb_id .
  OPTIONAL {{
    ?film p:P2130/psv:P2130 [
      wikibase:quantityAmount ?budget ;
      wikibase:quantityUnit ?budgetUnit
    ] .
  }}
  OPTIONAL {{ ?film wdt:P495 ?country . }}
  OPTIONAL {{ ?film wdt:P272 ?company . }}
  OPTIONAL {{
    ?enwiki_url schema:about ?film ;
                schema:isPartOf <https://en.wikipedia.org/> .
  }}
  SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
}}
""".strip()


def _is_retryable_exception(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TimeoutException | httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in RETRYABLE_HTTP_STATUS_CODES
    return False


@retry(
    reraise=True,
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception(_is_retryable_exception),
)
def _post_sparql_query(client: httpx.Client, query: str) -> dict[str, Any]:
    headers = {
        "User-Agent": settings.WIKIDATA_USER_AGENT,
        "Accept": "application/sparql-results+json",
    }
    response = client.post(
        WIKIDATA_SPARQL_ENDPOINT,
        data={"query": query},
        headers=headers,
    )
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return payload


def _extract_wikidata_id(film_uri: str | None) -> str | None:
    if not film_uri:
        return None
    entity_id = film_uri.rstrip("/").rsplit("/", 1)[-1]
    return entity_id or None


def _extract_enwiki_title(enwiki_url: str | None) -> str | None:
    if not enwiki_url:
        return None
    parsed = urlparse(enwiki_url)
    path = parsed.path
    if "/wiki/" in path:
        raw_title = path.split("/wiki/", 1)[1]
    else:
        raw_title = path.rsplit("/", 1)[-1]
    decoded = unquote(raw_title).replace("_", " ").strip()
    return decoded or None


def _parse_budget(raw_budget: str | None) -> float | None:
    if raw_budget is None:
        return None
    try:
        amount = float(raw_budget)
    except ValueError:
        return None
    if amount < 0:
        return None
    return amount


def _append_unique(items: list[str], value: str | None) -> None:
    if value and value not in items:
        items.append(value)


def _bindings_to_records(
    bindings: list[dict[str, Any]],
    as_of_date: date,
) -> list[WikiMovieRecord]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "wikidata_id": None,
            "enwiki_title": None,
            "budget_amount": None,
            "budget_currency": None,
            "budget_raw": None,
            "countries": [],
            "production_companies": [],
        }
    )

    for row in bindings:
        imdb_id = row.get("imdb_id", {}).get("value")
        if not imdb_id:
            continue
        bucket = grouped[imdb_id]

        if bucket["wikidata_id"] is None:
            bucket["wikidata_id"] = _extract_wikidata_id(row.get("film", {}).get("value"))
        if bucket["enwiki_title"] is None:
            bucket["enwiki_title"] = _extract_enwiki_title(
                row.get("enwiki_url", {}).get("value")
            )

        raw_budget = row.get("budget", {}).get("value")
        if bucket["budget_amount"] is None and raw_budget is not None:
            parsed_budget = _parse_budget(raw_budget)
            if parsed_budget is not None:
                unit_label = row.get("budgetUnitLabel", {}).get("value")
                bucket["budget_amount"] = parsed_budget
                bucket["budget_currency"] = unit_label
                bucket["budget_raw"] = (
                    f"{raw_budget} {unit_label}".strip() if unit_label else str(raw_budget)
                )

        _append_unique(bucket["countries"], row.get("countryLabel", {}).get("value"))
        _append_unique(
            bucket["production_companies"], row.get("companyLabel", {}).get("value")
        )

    records: list[WikiMovieRecord] = []
    for tconst, fields in grouped.items():
        records.append(
            WikiMovieRecord(
                tconst=tconst,
                wikidata_id=fields["wikidata_id"],
                enwiki_title=fields["enwiki_title"],
                as_of_date=as_of_date,
                budget_raw=fields["budget_raw"],
                budget_amount=fields["budget_amount"],
                budget_currency=fields["budget_currency"],
                countries=fields["countries"],
                production_companies=fields["production_companies"],
                data_source="wikidata_wikipedia",
            )
        )
    return records


def fetch_wikidata_batch(
    tconst_list: list[str],
    client: httpx.Client | None = None,
    sleep_seconds: float = 1.5,
    *,
    as_of_date: date | None = None,
) -> list[WikiMovieRecord]:
    """Gui query SPARQL theo batch co User-Agent, rate-limit, retry tenacity va Pydantic."""
    if not tconst_list:
        return []

    query = build_sparql_query(tconst_list)
    effective_as_of = as_of_date or date.today()

    if client is not None:
        payload = _post_sparql_query(client, query)
    else:
        with httpx.Client(timeout=float(settings.REQUEST_TIMEOUT)) as owned_client:
            payload = _post_sparql_query(owned_client, query)

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    bindings = payload.get("results", {}).get("bindings", [])
    return _bindings_to_records(bindings, as_of_date=effective_as_of)
