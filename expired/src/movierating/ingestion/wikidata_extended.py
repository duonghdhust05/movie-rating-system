"""Wikidata Extended SPARQL Bronze connector (P577, P179, P364, P750 + P2130/P495/P272) - TV1.

Thu thap metadata 100% sach `as-of t0` (`supports_as_of = TRUE`) theo ADR-0001:
- P577: Ngay cong chieu som nhat (MIN publication_date) -> sua loi release_month=12 & rvstart.
- P364: Ngon ngu goc (original language).
- P750: Nha phat hanh (distributed by).
- P179: Chuoi phim / vu tru dien anh (part of the series -> is_franchise).
- P2130 / P495 / P272: Backfill ngan sach, quoc gia, hang san xuat cho toan bo cohort 54k+ phim.
"""

import argparse
import json
import logging
import random
import re
import time
from collections import defaultdict
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from movierating.config import settings
from movierating.ingestion.wikidata import (
    RETRYABLE_HTTP_STATUS_CODES,
    WIKIDATA_SPARQL_ENDPOINT,
    _extract_wikidata_id,
    _parse_budget,
    _validate_tconst_list,
)
from movierating.schemas import SourceEnrichmentRecord
from movierating.storage.db import DuckDBMovieRepository, get_connection, init_db

logger = logging.getLogger(__name__)

WIKIDATA_EXTENDED_SOURCE_NAME = "wikidata_extended"
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")


def build_extended_sparql_query(tconst_list: list[str]) -> str:
    """Tao SPARQL query toi uu (GROUP BY chong Cartesian explosion) lay P577/P179/P364/P750."""
    validated = _validate_tconst_list(tconst_list)
    if not validated:
        raise ValueError("tconst_list must contain at least one IMDb tconst")

    values_clause = " ".join(f'"{tconst}"' for tconst in validated)
    return f"""
SELECT
  ?imdb_id
  (SAMPLE(?film) AS ?filmUri)
  (MIN(?pubDate) AS ?earliestPubDate)
  (SAMPLE(?budget) AS ?budgetAmount)
  (SAMPLE(?budgetUnitLabel) AS ?budgetCurrency)
  (GROUP_CONCAT(DISTINCT ?langLabel; separator="|") AS ?languages)
  (GROUP_CONCAT(DISTINCT ?distLabel; separator="|") AS ?distributors)
  (GROUP_CONCAT(DISTINCT ?seriesLabel; separator="|") AS ?seriesNames)
  (GROUP_CONCAT(DISTINCT ?countryLabel; separator="|") AS ?countries)
  (GROUP_CONCAT(DISTINCT ?companyLabel; separator="|") AS ?companies)
WHERE {{
  VALUES ?imdb_id {{ {values_clause} }}
  ?film wdt:P345 ?imdb_id .
  OPTIONAL {{ ?film wdt:P577 ?pubDate . }}
  OPTIONAL {{
    ?film p:P2130/psv:P2130 [
      wikibase:quantityAmount ?budget ;
      wikibase:quantityUnit ?budgetUnit
    ] .
    OPTIONAL {{ ?budgetUnit rdfs:label ?budgetUnitLabel . FILTER(LANG(?budgetUnitLabel) = "en") }}
  }}
  OPTIONAL {{
    ?film wdt:P364 ?lang .
    ?lang rdfs:label ?langLabel . FILTER(LANG(?langLabel) = "en")
  }}
  OPTIONAL {{
    ?film wdt:P750 ?dist .
    ?dist rdfs:label ?distLabel . FILTER(LANG(?distLabel) = "en")
  }}
  OPTIONAL {{
    ?film wdt:P179 ?series .
    ?series rdfs:label ?seriesLabel . FILTER(LANG(?seriesLabel) = "en")
  }}
  OPTIONAL {{
    ?film wdt:P495 ?country .
    ?country rdfs:label ?countryLabel . FILTER(LANG(?countryLabel) = "en")
  }}
  OPTIONAL {{
    ?film wdt:P272 ?company .
    ?company rdfs:label ?companyLabel . FILTER(LANG(?companyLabel) = "en")
  }}
}}
GROUP BY ?imdb_id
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
def _post_extended_sparql(client: httpx.Client, query: str) -> dict[str, Any]:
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


def _parse_iso_date(raw_val: str | None) -> date | None:
    """Parse Wikidata xsd:dateTime (e.g. '2023-07-19T00:00:00Z'), rejecting month/day 00."""
    if not raw_val:
        return None
    match = _ISO_DATE_RE.match(raw_val.strip())
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1888 <= year <= 2100 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    try:
        return date(year, month, day)
    except ValueError:
        return None


def _split_pipe_unique(raw_val: str | None) -> list[str]:
    if not raw_val:
        return []
    seen: set[str] = set()
    out: list[str] = []
    for part in raw_val.split("|"):
        cleaned = part.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


_PIPE_LIST_FIELDS: tuple[tuple[str, str], ...] = (
    ("original_languages", "languages"),
    ("distributors", "distributors"),
    ("series_names", "seriesNames"),
    ("countries", "countries"),
    ("production_companies", "companies"),
)


def _merge_binding_into_bucket(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    """Merge one SPARQL binding row into a movie's grouped Bronze payload bucket."""
    if bucket["wikidata_id"] is None:
        bucket["wikidata_id"] = _extract_wikidata_id(row.get("filmUri", {}).get("value"))

    parsed_pub = _parse_iso_date(row.get("earliestPubDate", {}).get("value"))
    if parsed_pub is not None and (
        bucket["earliest_pub_date"] is None or parsed_pub < bucket["earliest_pub_date"]
    ):
        bucket["earliest_pub_date"] = parsed_pub

    if bucket["budget_amount"] is None:
        parsed_budget = _parse_budget(row.get("budgetAmount", {}).get("value"))
        if parsed_budget is not None:
            bucket["budget_amount"] = parsed_budget
            bucket["budget_currency"] = row.get("budgetCurrency", {}).get("value")

    for field_key, binding_key in _PIPE_LIST_FIELDS:
        for val in _split_pipe_unique(row.get(binding_key, {}).get("value")):
            if val not in bucket[field_key]:
                bucket[field_key].append(val)


def _bindings_to_bronze_records(
    bindings: list[dict[str, Any]],
    *,
    fallback_as_of_by_tconst: dict[str, date] | None = None,
) -> list[SourceEnrichmentRecord]:
    grouped: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "wikidata_id": None,
            "earliest_pub_date": None,
            "budget_amount": None,
            "budget_currency": None,
            "original_languages": [],
            "distributors": [],
            "series_names": [],
            "countries": [],
            "production_companies": [],
        }
    )

    for row in bindings:
        imdb_id = row.get("imdb_id", {}).get("value")
        if imdb_id:
            _merge_binding_into_bucket(grouped[imdb_id], row)

    fallback_map = fallback_as_of_by_tconst or {}
    today = date.today()
    records: list[SourceEnrichmentRecord] = []
    for tconst, data in grouped.items():
        pub_date: date | None = data["earliest_pub_date"]
        effective_as_of = pub_date or fallback_map.get(tconst) or today
        payload = {
            "wikidata_id": data["wikidata_id"],
            "earliest_pub_date": pub_date.isoformat() if pub_date is not None else None,
            "budget_amount": data["budget_amount"],
            "budget_currency": data["budget_currency"],
            "original_languages": data["original_languages"],
            "distributors": data["distributors"],
            "series_names": data["series_names"],
            "countries": data["countries"],
            "production_companies": data["production_companies"],
        }
        records.append(
            SourceEnrichmentRecord(
                source_name=WIKIDATA_EXTENDED_SOURCE_NAME,
                source_record_id=tconst,
                tconst_hint=tconst,
                release_year=pub_date.year if pub_date is not None else None,
                as_of_date=effective_as_of,
                supports_as_of=True,
                payload=payload,
            )
        )
    return records


def fetch_wikidata_extended_batch(
    tconst_list: list[str],
    *,
    client: httpx.Client | None = None,
    sleep_seconds: float = 1.5,
    fallback_as_of_by_tconst: dict[str, date] | None = None,
) -> list[SourceEnrichmentRecord]:
    """Gui query SPARQL mo rong (P577/P179/P364/P750/P2130/P495/P272) tra ve Bronze records."""
    if not tconst_list:
        return []
    query = build_extended_sparql_query(tconst_list)
    timeout = max(float(settings.REQUEST_TIMEOUT), 45.0)
    if client is not None:
        payload = _post_extended_sparql(client, query)
    else:
        with httpx.Client(timeout=timeout) as owned_client:
            payload = _post_extended_sparql(owned_client, query)

    if sleep_seconds > 0:
        time.sleep(sleep_seconds)

    bindings = payload.get("results", {}).get("bindings", [])
    return _bindings_to_bronze_records(
        bindings,
        fallback_as_of_by_tconst=fallback_as_of_by_tconst,
    )


def _compute_extended_stats(
    db_conn: Any,
    *,
    total_candidates: int,
    skipped_existing: int,
    newly_processed: int,
    http_errors: int,
) -> dict[str, Any]:
    rows = db_conn.execute(
        """
        SELECT payload_json
        FROM source_enrichment_raw
        WHERE source_name = ?
        """,
        [WIKIDATA_EXTENDED_SOURCE_NAME],
    ).fetchall()
    stored = len(rows)
    found_wikidata = 0
    has_pub_date = 0
    has_language = 0
    has_distributor = 0
    has_series = 0
    has_budget = 0
    has_country = 0

    for (raw_json,) in rows:
        try:
            payload = json.loads(raw_json) if isinstance(raw_json, str) else {}
        except json.JSONDecodeError:
            payload = {}
        if payload.get("wikidata_id"):
            found_wikidata += 1
        if payload.get("earliest_pub_date"):
            has_pub_date += 1
        if payload.get("original_languages"):
            has_language += 1
        if payload.get("distributors"):
            has_distributor += 1
        if payload.get("series_names"):
            has_series += 1
        if payload.get("budget_amount") is not None:
            has_budget += 1
        if payload.get("countries"):
            has_country += 1

    denom = max(stored, 1)
    return {
        "source_name": WIKIDATA_EXTENDED_SOURCE_NAME,
        "supports_as_of": True,
        "total_candidates": total_candidates,
        "already_crawled_skipped": skipped_existing,
        "newly_processed": newly_processed,
        "stored_total": stored,
        "found_wikidata_rate": round(found_wikidata / denom, 4),
        "has_pub_date_p577_rate": round(has_pub_date / denom, 4),
        "has_language_p364_rate": round(has_language / denom, 4),
        "has_distributor_p750_rate": round(has_distributor / denom, 4),
        "has_franchise_p179_rate": round(has_series / denom, 4),
        "has_budget_p2130_rate": round(has_budget / denom, 4),
        "has_country_p495_rate": round(has_country / denom, 4),
        "http_errors": http_errors,
    }


def _parse_years_arg(raw_years: str | None) -> list[int] | None:
    """Parse comma-separated year filter (e.g. '2024' or '2023,2024')."""
    if raw_years is None or not raw_years.strip():
        return None
    parsed: list[int] = []
    for token in raw_years.split(","):
        cleaned = token.strip()
        if not cleaned:
            continue
        parsed.append(int(cleaned))
    if not parsed:
        return None
    return sorted(set(parsed))


def _fetch_batch_with_split(
    tconsts: list[str],
    *,
    client: httpx.Client | None,
    sleep_seconds: float,
    fallback_as_of_by_tconst: dict[str, date],
    min_split_size: int = 15,
) -> tuple[list[SourceEnrichmentRecord], list[str], int]:
    """Fetch batch; if a large batch fails (e.g. SPARQL timeout), split in half once to recover."""
    try:
        found = fetch_wikidata_extended_batch(
            tconsts,
            client=client,
            sleep_seconds=sleep_seconds,
            fallback_as_of_by_tconst=fallback_as_of_by_tconst,
        )
        return found, list(tconsts), 0
    except httpx.HTTPError as exc:
        if len(tconsts) <= min_split_size:
            logger.warning("Wikidata extended batch failed (size=%d): %s", len(tconsts), exc)
            return [], [], 1
        mid = len(tconsts) // 2
        logger.warning(
            "Wikidata extended batch (size=%d) failed (%s); splitting into %d + %d",
            len(tconsts),
            exc,
            mid,
            len(tconsts) - mid,
        )
        left_found, left_done, left_err = _fetch_batch_with_split(
            tconsts[:mid],
            client=client,
            sleep_seconds=sleep_seconds,
            fallback_as_of_by_tconst=fallback_as_of_by_tconst,
            min_split_size=min_split_size,
        )
        right_found, right_done, right_err = _fetch_batch_with_split(
            tconsts[mid:],
            client=client,
            sleep_seconds=sleep_seconds,
            fallback_as_of_by_tconst=fallback_as_of_by_tconst,
            min_split_size=min_split_size,
        )
        return left_found + right_found, left_done + right_done, left_err + right_err


def _select_pending_movies(
    pending: list[Any],
    *,
    years: Sequence[int] | None,
    max_year: int | None,
    order: str,
    seed: int,
    limit: int | None,
) -> list[Any]:
    """Filter, order, and truncate pending movies for a backfill run."""
    selected = list(pending)
    if years is not None:
        year_set = {int(y) for y in years}
        selected = [item for item in selected if item.start_year in year_set]
    if max_year is not None:
        selected = [
            item for item in selected if item.start_year is not None and item.start_year <= max_year
        ]
    if order == "random":
        rng = random.Random(seed)
        rng.shuffle(selected)
    if limit is not None:
        selected = selected[:limit]
    return selected


def _build_batch_records_to_save(
    completed_tconsts: list[str],
    batch_by_tconst: dict[str, Any],
    by_tconst: dict[str, SourceEnrichmentRecord],
    fallback_dates: dict[str, date],
) -> list[SourceEnrichmentRecord]:
    """Build Bronze records for completed tconsts, inserting empty placeholders for misses."""
    to_save: list[SourceEnrichmentRecord] = []
    for tconst in completed_tconsts:
        if tconst in by_tconst:
            to_save.append(by_tconst[tconst])
        else:
            item = batch_by_tconst[tconst]
            # Persist empty Bronze placeholder so resume skips queried misses
            to_save.append(
                SourceEnrichmentRecord(
                    source_name=WIKIDATA_EXTENDED_SOURCE_NAME,
                    source_record_id=tconst,
                    tconst_hint=tconst,
                    release_year=item.start_year,
                    as_of_date=fallback_dates[tconst],
                    supports_as_of=True,
                    payload={},
                )
            )
    return to_save


def run_wikidata_extended_backfill(
    db_conn: Any,
    *,
    batch_size: int = 50,
    sleep_seconds: float | None = None,
    min_year: int | None = None,
    max_year: int | None = None,
    years: Sequence[int] | None = None,
    min_votes: int | None = None,
    order: str = "votes",
    seed: int = 42,
    limit: int | None = None,
    client: httpx.Client | None = None,
    report_path: Path | None = None,
) -> dict[str, Any]:
    """Crawl backfill co per-source checkpoint/resume vao Bronze `source_enrichment_raw`.

    Ho tro loc theo nam (`years`, `max_year`) va chon thu tu (`order='votes'` hoac
    `order='random'` co `seed` co dinh de lay mau Train khong bi vote-selection bias).
    """
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    if order not in {"votes", "random"}:
        raise ValueError(f"order must be 'votes' or 'random', got {order!r}")

    effective_min_year = min_year if min_year is not None else settings.MIN_RELEASE_YEAR
    effective_min_votes = min_votes if min_votes is not None else settings.MIN_NUM_VOTES
    effective_sleep = sleep_seconds if sleep_seconds is not None else settings.CRAWL_SLEEP_SECONDS

    repo = DuckDBMovieRepository(db_conn)
    pending, total_candidates, skipped_existing = repo.list_pending_movies(
        min_year=effective_min_year,
        min_votes=effective_min_votes,
        source_name=WIKIDATA_EXTENDED_SOURCE_NAME,
    )
    pending = _select_pending_movies(
        pending, years=years, max_year=max_year, order=order, seed=seed, limit=limit
    )

    newly_processed = 0
    http_errors = 0
    today = date.today()
    owned_client = None if client is not None else httpx.Client(timeout=45.0)
    active_client = client or owned_client

    try:
        for idx in range(0, len(pending), batch_size):
            batch = pending[idx : idx + batch_size]
            batch_by_tconst = {item.tconst: item for item in batch}
            tconsts = [item.tconst for item in batch]
            fallback_dates = {
                item.tconst: (
                    min(date(int(item.start_year), 12, 31), today)
                    if item.start_year is not None
                    else today
                )
                for item in batch
            }
            found_records, completed_tconsts, batch_errors = _fetch_batch_with_split(
                tconsts,
                client=active_client,
                sleep_seconds=effective_sleep,
                fallback_as_of_by_tconst=fallback_dates,
            )
            http_errors += batch_errors
            if not completed_tconsts:
                continue

            by_tconst = {rec.tconst_hint: rec for rec in found_records if rec.tconst_hint}
            to_save = _build_batch_records_to_save(
                completed_tconsts, batch_by_tconst, by_tconst, fallback_dates
            )
            repo.save_source_records(to_save)
            newly_processed += len(to_save)
            if newly_processed % (batch_size * 5) == 0 or idx + batch_size >= len(pending):
                logger.info(
                    "Wikidata extended progress: %d/%d processed (batch_found=%d, http_errors=%d)",
                    newly_processed,
                    len(pending),
                    len(by_tconst),
                    http_errors,
                )
    finally:
        if owned_client is not None:
            owned_client.close()

    stats = _compute_extended_stats(
        db_conn,
        total_candidates=total_candidates,
        skipped_existing=skipped_existing,
        newly_processed=newly_processed,
        http_errors=http_errors,
    )
    out_path = report_path or (settings.REPORTS_DIR / "wikidata_extended_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Wikidata extended backfill finished: %s", stats)
    return stats


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.wikidata_extended --years 2024."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Backfill Wikidata extended as-of t0 metadata")
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--max-year", type=int, default=None)
    parser.add_argument(
        "--years",
        type=str,
        default=None,
        help="Comma-separated release years to prioritize (e.g. '2024' or '2023,2024').",
    )
    parser.add_argument("--min-votes", type=int, default=settings.MIN_NUM_VOTES)
    parser.add_argument(
        "--order",
        type=str,
        choices=["votes", "random"],
        default="votes",
        help="Crawl order: 'votes' (descending) or 'random' (unbiased MCAR sample).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--sleep-seconds", type=float, default=settings.CRAWL_SLEEP_SECONDS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    try:
        stats = run_wikidata_extended_backfill(
            conn,
            batch_size=args.batch_size,
            sleep_seconds=args.sleep_seconds,
            min_year=args.min_year,
            max_year=args.max_year,
            years=_parse_years_arg(args.years),
            min_votes=args.min_votes,
            order=args.order,
            seed=args.seed,
            limit=args.limit,
            report_path=args.report_path,
        )
        logger.info("Saved stats: %s", stats)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
