"""IMDb-only raw/cohort validation, provenance tracking, atomic DuckDB storage & audit (TV1)."""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from movierating.config import settings
from movierating.ingestion.crawl_imdb_detail import load_jsonl_records
from movierating.schemas import SourceEnrichmentRecord
from movierating.storage.db import (
    ensure_schema,
    get_connection,
    init_db,
    upsert_source_records,
)

logger = logging.getLogger(__name__)

IMDB_WEB_SOURCE_NAME = "imdb_web"
IMDB_TSV_SOURCE_NAME = "imdb_tsv"
ALLOWED_IMDB_ONLY_SOURCES: tuple[str, ...] = (IMDB_WEB_SOURCE_NAME, IMDB_TSV_SOURCE_NAME)
# Sentinel only for source_enrichment_raw's NOT NULL PK when capture date is unknown.
UNKNOWN_CAPTURE_KEY_DATE = date(1900, 1, 1)


class SourceIsolationError(RuntimeError):
    """Raised when legacy non-IMDb rows are detected inside an IMDb-only target DB."""


@dataclass(frozen=True)
class CohortValidationConfig:
    """Provisional, configurable training cohort bounds (not hard-locked as final team scope)."""

    min_year: int | None = 2015
    max_year: int | None = 2025
    min_votes: int | None = 100
    allowed_title_types: tuple[str, ...] = ("movie",)
    exclude_adult: bool = True
    require_target: bool = True
    allowed_data_sources: tuple[str, ...] = ALLOWED_IMDB_ONLY_SOURCES


class ImdbCreditPerson(BaseModel):
    """Validated IMDb person credit (`nm...`)."""

    nconst: str
    primary_name: str | None = None

    @field_validator("nconst")
    @classmethod
    def validate_nconst(cls, value: str) -> str:
        clean = value.strip()
        if not clean.startswith("nm") or not clean[2:].isdigit():
            raise ValueError(f"Invalid IMDb person ID: {value!r}")
        return clean


class ImdbMoneyValue(BaseModel):
    """Monetary metric parsed from IMDb detail page."""

    amount: float | None = Field(default=None, ge=0.0)
    currency: str | None = None


class ImdbWebMovieRecord(BaseModel):
    """Validated normalized IMDb-only raw record before DuckDB storage."""

    tconst: str
    primary_title: str = Field(..., min_length=1)
    original_title: str | None = None
    page_language: str | None = None
    title_type: str = "movie"
    is_adult: bool | None = None
    start_year: int | None = Field(default=None, ge=1888, le=2100)
    release_date: str | None = None
    release_country: str | None = None
    runtime_minutes: int | None = Field(default=None, ge=1)
    genres: list[str] = Field(default_factory=list)
    plot_summary: str | None = None
    age_rating: str | None = None
    average_rating: float | None = Field(default=None, ge=1.0, le=10.0)
    num_votes: int | None = Field(default=None, ge=0)
    directors: list[ImdbCreditPerson] = Field(default_factory=list)
    writers: list[ImdbCreditPerson] = Field(default_factory=list)
    cast: list[ImdbCreditPerson] = Field(default_factory=list)
    cast_total: int | None = Field(default=None, ge=0)
    cast_extracted: int | None = Field(default=None, ge=0)
    cast_complete: bool | None = None
    director_total: int | None = Field(default=None, ge=0)
    writer_total: int | None = Field(default=None, ge=0)
    countries: list[str] = Field(default_factory=list)
    country_codes: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    language_codes: list[str] = Field(default_factory=list)
    production_companies: list[str] = Field(default_factory=list)
    production_company_details: list[dict[str, Any]] = Field(default_factory=list)
    budget_raw: str | None = None
    budget_amount: float | None = Field(default=None, ge=0.0)
    budget_currency: str | None = None
    keywords: list[str] = Field(default_factory=list)
    keywords_total: int | None = Field(default=None, ge=0)
    filming_locations: list[str] = Field(default_factory=list)
    filming_locations_total: int | None = Field(default=None, ge=0)
    domestic_gross: ImdbMoneyValue | None = None
    opening_weekend_gross: ImdbMoneyValue | None = None
    worldwide_gross: ImdbMoneyValue | None = None
    award_wins: int | None = Field(default=None, ge=0)
    award_nominations_excluding_wins: int | None = Field(default=None, ge=0)
    data_source: str = IMDB_WEB_SOURCE_NAME
    observation_mode: str = "live_selenium"
    observed_at: str | None = None
    parsed_at: str | None = None
    ingested_at: str | None = None
    as_of_date: str | None = None
    supports_as_of: bool = False
    url: str | None = None

    @field_validator("tconst")
    @classmethod
    def validate_tconst(cls, value: str) -> str:
        clean = value.strip()
        if not clean.startswith("tt") or not clean[2:].isdigit():
            raise ValueError(f"Invalid IMDb movie ID: {value!r}")
        return clean

    @field_validator("data_source")
    @classmethod
    def validate_data_source(cls, value: str) -> str:
        if value != IMDB_WEB_SOURCE_NAME:
            raise ValueError(
                f"IMDb-only ingestion strictly requires data_source='imdb_web', got {value!r}"
            )
        return value

    @field_validator("supports_as_of")
    @classmethod
    def validate_supports_as_of(cls, value: bool) -> bool:
        if value:
            raise ValueError("Current IMDb web observations must retain supports_as_of=False")
        return value


def normalize_detail_record(raw_record: dict[str, Any]) -> ImdbWebMovieRecord:
    """Validate and normalize one raw IMDb web record without mutating missing values to 0."""
    if not isinstance(raw_record, dict):
        raise ValueError("Detail record must be a dict")
    payload = dict(raw_record)
    if "observation_mode" not in payload:
        payload["observation_mode"] = (
            "saved_html"
            if (payload.get("parsed_at") and not payload.get("observed_at"))
            else "live_selenium"
        )
    if isinstance(payload.get("genres"), str):
        payload["genres"] = [g.strip() for g in payload["genres"].split(",") if g.strip()]
    return ImdbWebMovieRecord.model_validate(payload)


def check_imdb_only_isolation(db_conn: Any) -> dict[str, Any]:
    """Fail-closed check allowing imdb_web/imdb_tsv while blocking third-party non-IMDb rows."""
    ensure_schema(db_conn)
    non_imdb_bronze = db_conn.execute(
        "SELECT source_name, COUNT(*) FROM source_enrichment_raw "
        "WHERE source_name NOT IN ('imdb_web', 'imdb_tsv') GROUP BY 1 ORDER BY 1"
    ).fetchall()
    non_imdb_silver = db_conn.execute(
        "SELECT data_source, COUNT(*) FROM wiki_revisions "
        "WHERE data_source IS NULL OR data_source NOT IN ('imdb_web', 'imdb_tsv') "
        "GROUP BY 1 ORDER BY 1"
    ).fetchall()
    if non_imdb_bronze or non_imdb_silver:
        raise SourceIsolationError(
            "Target DB contains legacy non-IMDb rows "
            f"(bronze={non_imdb_bronze}, silver={non_imdb_silver}); "
            "refusing to mix legacy multi-source data with IMDb-only dataset."
        )
    return {"isolated": True, "bronze_legacy_rows": 0, "silver_legacy_rows": 0}


def _parse_capture_date(record: ImdbWebMovieRecord) -> date | None:
    """Return verified capture date ONLY from `observed_at` (never from `parsed_at` or today)."""
    raw_ts = record.observed_at
    if not raw_ts:
        return None
    try:
        return date.fromisoformat(str(raw_ts)[:10])
    except ValueError:
        try:
            return datetime.fromisoformat(str(raw_ts).replace("Z", "+00:00")).date()
        except ValueError:
            return None


def _build_people_and_credits(
    records: Sequence[ImdbWebMovieRecord],
) -> tuple[list[tuple[str, str, int | None, str]], list[tuple[str, str, int, str]]]:
    professions_by_nconst: dict[str, set[str]] = {}
    name_by_nconst: dict[str, str] = {}
    credit_rows: list[tuple[str, str, int, str]] = []

    role_map: tuple[tuple[str, str], ...] = (
        ("directors", "director"),
        ("writers", "writer"),
        ("cast", "actor"),
    )
    for rec in records:
        ordering = 1
        seen_movie_roles: set[tuple[str, str]] = set()
        for attr_name, category in role_map:
            for person in getattr(rec, attr_name):
                display_name = (person.primary_name or "").strip() or person.nconst
                name_by_nconst.setdefault(person.nconst, display_name)
                professions_by_nconst.setdefault(person.nconst, set()).add(category)
                key = (person.nconst, category)
                if key in seen_movie_roles:
                    continue
                seen_movie_roles.add(key)
                credit_rows.append((rec.tconst, person.nconst, ordering, category))
                ordering += 1

    people_rows = [
        (nconst, name_by_nconst[nconst], None, ",".join(sorted(profs)))
        for nconst, profs in sorted(professions_by_nconst.items())
    ]
    return people_rows, credit_rows


def _build_infobox_provenance(
    rec: ImdbWebMovieRecord,
    capture_date: date | None,
    ingested_at: str,
) -> str:
    return json.dumps(
        {
            "source": IMDB_WEB_SOURCE_NAME,
            "observation_mode": rec.observation_mode,
            "capture_time_known": capture_date is not None,
            "observed_at": rec.observed_at,
            "parsed_at": rec.parsed_at,
            "ingested_at": ingested_at,
            "supports_as_of": False,
            "title_type": rec.title_type,
            "is_adult": rec.is_adult,
            "page_language": rec.page_language,
            "age_rating": rec.age_rating,
            "release_date": rec.release_date,
            "release_country": rec.release_country,
            "languages": rec.languages,
            "cast_total": rec.cast_total,
            "cast_extracted": rec.cast_extracted,
            "cast_complete": rec.cast_complete,
            "keywords": rec.keywords,
            "filming_locations": rec.filming_locations,
        },
        ensure_ascii=False,
    )


def _validate_and_dedup_raw(
    raw_records: Sequence[dict[str, Any] | ImdbWebMovieRecord],
) -> tuple[list[ImdbWebMovieRecord], list[dict[str, str]], list[str]]:
    seen_tconsts: dict[str, ImdbWebMovieRecord] = {}
    rejected: list[dict[str, str]] = []
    duplicate_ids: list[str] = []

    for idx, item in enumerate(raw_records):
        try:
            rec = item if isinstance(item, ImdbWebMovieRecord) else normalize_detail_record(item)
            if rec.tconst in seen_tconsts:
                duplicate_ids.append(rec.tconst)
            seen_tconsts[rec.tconst] = rec
        except ValueError as exc:
            tid = str(item.get("tconst", f"row_{idx}")) if isinstance(item, dict) else f"row_{idx}"
            rejected.append({"tconst": tid, "reason": str(exc)})
            logger.warning("Rejected invalid raw IMDb record %s: %s", tid, exc)

    return list(seen_tconsts.values()), rejected, duplicate_ids


def _prepare_db_batches(
    normalized: Sequence[ImdbWebMovieRecord],
    *,
    snapshot_date: date | None,
    ingested_at: str,
    tsv_backed_ids: set[str] | None = None,
) -> dict[str, Any]:
    tsv_ids = tsv_backed_ids or set()
    credit_replace_recs = [
        rec for rec in normalized if rec.tconst not in tsv_ids or rec.cast_complete is True
    ]
    preserved_tsv_credit_ids = [rec.tconst for rec in normalized if rec not in credit_replace_recs]

    movie_rows = [
        (
            rec.tconst,
            rec.primary_title,
            rec.original_title,
            rec.start_year,
            rec.runtime_minutes,
            ",".join(rec.genres) if rec.genres else None,
        )
        for rec in normalized
    ]
    _, credit_rows = _build_people_and_credits(credit_replace_recs)
    people_rows, _ = _build_people_and_credits(normalized)
    rating_rows: list[tuple[str, str, float, int]] = []
    wiki_rows: list[tuple[Any, ...]] = []
    bronze_records: list[SourceEnrichmentRecord] = []
    skipped_unknown_capture = 0

    for rec in normalized:
        capture_date = _parse_capture_date(rec)
        verified_snap = snapshot_date or capture_date
        if verified_snap is not None:
            if rec.average_rating is not None and rec.num_votes is not None:
                rating_rows.append(
                    (rec.tconst, verified_snap.isoformat(), rec.average_rating, rec.num_votes)
                )
        else:
            skipped_unknown_capture += 1

        bronze_date = verified_snap if verified_snap is not None else UNKNOWN_CAPTURE_KEY_DATE
        payload = rec.model_copy(update={"ingested_at": ingested_at}).model_dump(mode="json")
        payload["capture_time_known"] = verified_snap is not None
        if verified_snap is None:
            payload["as_of_date"] = None
            payload["observed_at"] = None

        wiki_rows.append(
            (
                rec.tconst,
                None,
                None,
                verified_snap.isoformat() if verified_snap is not None else None,
                None,
                rec.budget_raw,
                rec.budget_amount,
                rec.budget_currency,
                json.dumps(rec.countries, ensure_ascii=False),
                json.dumps(rec.production_companies, ensure_ascii=False),
                rec.plot_summary,
                _build_infobox_provenance(rec, verified_snap, ingested_at),
                IMDB_WEB_SOURCE_NAME,
            )
        )
        bronze_records.append(
            SourceEnrichmentRecord(
                source_name=IMDB_WEB_SOURCE_NAME,
                source_record_id=rec.tconst,
                tconst_hint=rec.tconst,
                title=rec.primary_title,
                release_year=rec.start_year,
                as_of_date=bronze_date,
                supports_as_of=False,
                payload=payload,
            )
        )

    return {
        "movie_rows": movie_rows,
        "people_rows": people_rows,
        "credit_rows": credit_rows,
        "credit_replace_ids": [(rec.tconst,) for rec in credit_replace_recs],
        "preserved_tsv_credit_ids": preserved_tsv_credit_ids,
        "rating_rows": rating_rows,
        "wiki_rows": wiki_rows,
        "bronze_records": bronze_records,
        "skipped_unknown_capture": skipped_unknown_capture,
    }


def _find_tsv_backed_ids(db_conn: Any, incoming_ids: Sequence[str]) -> set[str]:
    if not incoming_ids:
        return set()
    db_conn.execute("CREATE OR REPLACE TEMP TABLE _tmp_web_check (tconst VARCHAR PRIMARY KEY)")
    db_conn.executemany("INSERT INTO _tmp_web_check VALUES (?)", [(pid,) for pid in incoming_ids])
    rows = db_conn.execute(
        """
        SELECT DISTINCT b.tconst_hint
        FROM source_enrichment_raw AS b
        INNER JOIN _tmp_web_check AS t ON b.tconst_hint = t.tconst
        INNER JOIN credits_raw AS c ON c.tconst = t.tconst
        WHERE b.source_name = 'imdb_tsv'
        """
    ).fetchall()
    return {str(r[0]) for r in rows}


def _find_richer_existing_credit_ids(
    db_conn: Any,
    normalized: Sequence[ImdbWebMovieRecord],
) -> set[str]:
    """Protect existing complete/larger credits when crawler supplies only partial credits."""
    if not normalized:
        return set()
    rows = db_conn.execute(
        """
        SELECT c.tconst, COUNT(*) AS credit_cnt
        FROM credits_raw AS c
        INNER JOIN _tmp_web_check AS t ON c.tconst = t.tconst
        GROUP BY c.tconst
        """
    ).fetchall()
    existing_cnt = {str(r[0]): int(r[1]) for r in rows}
    protected: set[str] = set()
    for rec in normalized:
        if rec.cast_complete is True:
            continue
        incoming_cnt = len(rec.directors) + len(rec.writers) + len(rec.cast)
        if existing_cnt.get(rec.tconst, 0) > incoming_cnt:
            protected.add(rec.tconst)
    return protected


def _parse_iso_ts_or_date(raw_val: str | None) -> datetime | None:
    if not raw_val:
        return None
    text = str(raw_val).strip()
    if len(text) == 10:
        try:
            d = date.fromisoformat(text)
            return datetime(d.year, d.month, d.day, tzinfo=UTC)
        except ValueError:
            return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)
    except ValueError:
        return None


def _filter_stale_records(
    db_conn: Any,
    normalized: Sequence[ImdbWebMovieRecord],
    snapshot_date: date | None,
) -> tuple[list[ImdbWebMovieRecord], list[str]]:
    """Prevent stale (`observed_at` older than DB or unknown overwriting known) updates."""
    if not normalized:
        return [], []
    rows = db_conn.execute(
        """
        SELECT w.tconst, w.data_source, w.as_of_date,
               json_extract_string(w.infobox_json, '$.observed_at') AS obs_at
        FROM wiki_revisions AS w
        INNER JOIN _tmp_in_ids AS t ON w.tconst = t.tconst
        """
    ).fetchall()
    existing_map = {str(r[0]): (r[1], r[2], r[3]) for r in rows}

    fresh: list[ImdbWebMovieRecord] = []
    stale_ids: list[str] = []
    for rec in normalized:
        existing = existing_map.get(rec.tconst)
        if existing is None:
            fresh.append(rec)
            continue
        ext_src, ext_as_of, ext_obs = existing
        inc_dt = _parse_iso_ts_or_date(rec.observed_at) or (
            datetime(snapshot_date.year, snapshot_date.month, snapshot_date.day, tzinfo=UTC)
            if snapshot_date is not None
            else None
        )
        ext_dt = _parse_iso_ts_or_date(ext_obs) or _parse_iso_ts_or_date(
            str(ext_as_of) if ext_as_of is not None else None
        )
        if ext_src == IMDB_WEB_SOURCE_NAME and ext_dt is not None:
            if inc_dt is None or inc_dt < ext_dt:
                stale_ids.append(rec.tconst)
                continue
        fresh.append(rec)
    return fresh, stale_ids


def _execute_atomic_ingest(
    db_conn: Any,
    normalized: Sequence[ImdbWebMovieRecord],
    batches: dict[str, Any],
) -> None:
    db_conn.execute("BEGIN TRANSACTION")
    try:
        db_conn.executemany(
            """
            INSERT INTO movies_raw (
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            )
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT (tconst) DO UPDATE SET
                primary_title = COALESCE(
                    NULLIF(excluded.primary_title, ''), movies_raw.primary_title
                ),
                original_title = COALESCE(excluded.original_title, movies_raw.original_title),
                start_year = COALESCE(excluded.start_year, movies_raw.start_year),
                runtime_minutes = COALESCE(excluded.runtime_minutes, movies_raw.runtime_minutes),
                genres = COALESCE(NULLIF(excluded.genres, ''), movies_raw.genres)
            """,
            batches["movie_rows"],
        )
        if batches["people_rows"]:
            db_conn.executemany(
                """
                INSERT INTO people_raw (
                    nconst, primary_name, birth_year, primary_profession
                )
                VALUES (?, ?, ?, ?)
                ON CONFLICT (nconst) DO UPDATE SET
                    primary_name = COALESCE(
                        NULLIF(excluded.primary_name, excluded.nconst),
                        people_raw.primary_name
                    ),
                    birth_year = COALESCE(excluded.birth_year, people_raw.birth_year),
                    primary_profession = COALESCE(
                        people_raw.primary_profession, excluded.primary_profession
                    )
                """,
                batches["people_rows"],
            )
        if batches["credit_replace_ids"]:
            db_conn.executemany(
                "DELETE FROM credits_raw WHERE tconst = ?",
                batches["credit_replace_ids"],
            )
            if batches["credit_rows"]:
                db_conn.executemany(
                    "INSERT INTO credits_raw (tconst, nconst, ordering, category) "
                    "VALUES (?, ?, ?, ?)",
                    batches["credit_rows"],
                )
        if batches["rating_rows"]:
            db_conn.executemany(
                """
                INSERT OR REPLACE INTO rating_snapshots (
                    tconst, snapshot_date, average_rating, num_votes
                )
                VALUES (?, CAST(? AS DATE), ?, ?)
                """,
                batches["rating_rows"],
            )
        db_conn.executemany(
            """
            INSERT INTO wiki_revisions (
                tconst, wikidata_id, enwiki_title, as_of_date, rev_id,
                budget_raw, budget_amount, budget_currency, countries,
                production_companies, plot_summary, infobox_json, data_source
            )
            VALUES (?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT (tconst) DO UPDATE SET
                as_of_date = COALESCE(excluded.as_of_date, wiki_revisions.as_of_date),
                budget_raw = COALESCE(excluded.budget_raw, wiki_revisions.budget_raw),
                budget_amount = COALESCE(excluded.budget_amount, wiki_revisions.budget_amount),
                budget_currency = COALESCE(
                    excluded.budget_currency, wiki_revisions.budget_currency
                ),
                countries = CASE
                    WHEN excluded.countries IS NOT NULL AND excluded.countries <> '[]'
                    THEN excluded.countries ELSE wiki_revisions.countries
                END,
                production_companies = CASE
                    WHEN excluded.production_companies IS NOT NULL
                         AND excluded.production_companies <> '[]'
                    THEN excluded.production_companies ELSE wiki_revisions.production_companies
                END,
                plot_summary = COALESCE(excluded.plot_summary, wiki_revisions.plot_summary),
                infobox_json = excluded.infobox_json,
                data_source = excluded.data_source
            """,
            batches["wiki_rows"],
        )
        upsert_source_records(db_conn, batches["bronze_records"])
        db_conn.execute("COMMIT")
    except Exception:
        db_conn.execute("ROLLBACK")
        raise


def ingest_imdb_web_records_to_db(
    raw_records: Sequence[dict[str, Any] | ImdbWebMovieRecord],
    db_conn: Any,
    *,
    snapshot_date: date | None = None,
    require_isolated_db: bool = True,
) -> dict[str, Any]:
    """Validate raw IMDb-only records and ingest atomically into DuckDB without data mixing."""
    ensure_schema(db_conn)
    if require_isolated_db:
        check_imdb_only_isolation(db_conn)

    normalized, rejected, duplicate_ids = _validate_and_dedup_raw(raw_records)
    if not normalized:
        return {
            "accepted": 0,
            "rejected": len(rejected),
            "rejected_details": rejected,
            "duplicate_ids": duplicate_ids,
            "inserted_new": 0,
            "updated_existing": 0,
            "credits_preserved_from_tsv": 0,
            "movies_raw": 0,
            "people_raw": 0,
            "credits_raw": 0,
            "rating_snapshots": 0,
            "rating_snapshots_skipped_unknown_capture": 0,
            "wiki_revisions": 0,
            "source_enrichment_raw": 0,
        }

    incoming_ids = [rec.tconst for rec in normalized]
    db_conn.execute("CREATE OR REPLACE TEMP TABLE _tmp_in_ids (tconst VARCHAR PRIMARY KEY)")
    db_conn.executemany("INSERT INTO _tmp_in_ids VALUES (?)", [(pid,) for pid in incoming_ids])
    fresh_recs, stale_ids = _filter_stale_records(db_conn, normalized, snapshot_date)
    if not fresh_recs:
        return {
            "accepted": len(normalized),
            "rejected": len(rejected),
            "rejected_details": rejected,
            "duplicate_ids": duplicate_ids,
            "skipped_stale_updates": len(stale_ids),
            "stale_ids": stale_ids,
            "inserted_new": 0,
            "updated_existing": 0,
            "credits_preserved_from_tsv": 0,
            "movies_raw": 0,
            "people_raw": 0,
            "credits_raw": 0,
            "rating_snapshots": 0,
            "rating_snapshots_skipped_unknown_capture": 0,
            "wiki_revisions": 0,
            "source_enrichment_raw": 0,
        }

    fresh_ids = [rec.tconst for rec in fresh_recs]
    existing_in_db = {
        str(r[0])
        for r in db_conn.execute(
            "SELECT m.tconst FROM movies_raw AS m "
            "INNER JOIN _tmp_in_ids AS t ON m.tconst = t.tconst"
        ).fetchall()
    }
    tsv_backed = _find_tsv_backed_ids(db_conn, fresh_ids) | _find_richer_existing_credit_ids(
        db_conn, fresh_recs
    )

    ingested_at = datetime.now(UTC).isoformat()
    batches = _prepare_db_batches(
        fresh_recs,
        snapshot_date=snapshot_date,
        ingested_at=ingested_at,
        tsv_backed_ids=tsv_backed,
    )
    _execute_atomic_ingest(db_conn, fresh_recs, batches)

    return {
        "accepted": len(fresh_recs),
        "rejected": len(rejected),
        "rejected_details": rejected,
        "duplicate_ids": duplicate_ids,
        "skipped_stale_updates": len(stale_ids),
        "stale_ids": stale_ids,
        "inserted_new": len([p for p in fresh_ids if p not in existing_in_db]),
        "updated_existing": len([p for p in fresh_ids if p in existing_in_db]),
        "credits_preserved_from_tsv": len(batches["preserved_tsv_credit_ids"]),
        "movies_raw": len(batches["movie_rows"]),
        "people_raw": len(batches["people_rows"]),
        "credits_raw": len(batches["credit_rows"]),
        "rating_snapshots": len(batches["rating_rows"]),
        "rating_snapshots_skipped_unknown_capture": batches["skipped_unknown_capture"],
        "wiki_revisions": len(batches["wiki_rows"]),
        "source_enrichment_raw": len(batches["bronze_records"]),
        "ingested_at": ingested_at,
    }


def _check_year_and_reception_reasons(
    *,
    start_year: int | None,
    avg_rating: float | None,
    num_votes: int | None,
    config: CohortValidationConfig,
) -> list[str]:
    reasons: list[str] = []
    if start_year is None:
        reasons.append("missing_year")
    elif (config.min_year is not None and start_year < config.min_year) or (
        config.max_year is not None and start_year > config.max_year
    ):
        reasons.append("outside_year_range")
    if config.require_target and avg_rating is None:
        reasons.append("missing_target_rating")
    elif avg_rating is not None and not 1.0 <= avg_rating <= 10.0:
        reasons.append("rating_out_of_range")
    if config.min_votes is not None:
        if num_votes is None:
            reasons.append("missing_votes")
        elif num_votes < config.min_votes:
            reasons.append("below_min_votes")
    return reasons


def _evaluate_row_against_cohort(
    *,
    title_type: str | None,
    is_adult: bool | None,
    start_year: int | None,
    avg_rating: float | None,
    num_votes: int | None,
    data_source: str | None,
    config: CohortValidationConfig,
) -> list[str]:
    reasons: list[str] = []
    if data_source not in config.allowed_data_sources:
        reasons.append("non_imdb_web_source")
    if title_type not in config.allowed_title_types:
        reasons.append("non_movie_title_type")
    if config.exclude_adult and is_adult is True:
        reasons.append("adult_title")
    reasons.extend(
        _check_year_and_reception_reasons(
            start_year=start_year,
            avg_rating=avg_rating,
            num_votes=num_votes,
            config=config,
        )
    )
    return reasons


def evaluate_training_cohort(
    db_conn: Any,
    *,
    cohort_config: CohortValidationConfig | None = None,
) -> dict[str, Any]:
    """Separate raw DB records from validated training cohort without mutating raw tables."""
    cfg = cohort_config or CohortValidationConfig()
    ensure_schema(db_conn)
    rows = db_conn.execute(
        """
        WITH latest_ratings AS (
            SELECT tconst, average_rating, num_votes,
                   ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
            FROM rating_snapshots
        ),
        latest_bronze AS (
            SELECT tconst_hint AS tconst, payload_json,
                   ROW_NUMBER() OVER (
                       PARTITION BY tconst_hint
                       ORDER BY CASE source_name WHEN 'imdb_web' THEN 0 ELSE 1 END, as_of_date DESC
                   ) AS rn
            FROM source_enrichment_raw
            WHERE source_name IN ('imdb_web', 'imdb_tsv') AND tconst_hint IS NOT NULL
        )
        SELECT
            m.tconst,
            m.start_year,
            r.average_rating,
            r.num_votes,
            w.data_source,
            w.infobox_json,
            b.payload_json
        FROM movies_raw AS m
        LEFT JOIN latest_ratings AS r ON m.tconst = r.tconst AND r.rn = 1
        LEFT JOIN wiki_revisions AS w ON m.tconst = w.tconst
        LEFT JOIN latest_bronze AS b ON m.tconst = b.tconst AND b.rn = 1
        ORDER BY m.tconst ASC
        """
    ).fetchall()

    valid_tconsts: list[str] = []
    rejected_rows: list[dict[str, Any]] = []
    reason_counts: dict[str, int] = {}

    for tconst, start_year, raw_rating, raw_votes, data_source, infobox_json, payload_json in rows:
        info = json.loads(infobox_json) if infobox_json else {}
        payload = json.loads(payload_json) if payload_json else {}
        avg_rating = raw_rating if raw_rating is not None else payload.get("average_rating")
        num_votes = raw_votes if raw_votes is not None else payload.get("num_votes")
        title_type = payload.get("title_type") or info.get("title_type") or "movie"
        is_adult = payload.get("is_adult") if "is_adult" in payload else info.get("is_adult")

        reasons = _evaluate_row_against_cohort(
            title_type=title_type,
            is_adult=is_adult,
            start_year=start_year,
            avg_rating=avg_rating,
            num_votes=num_votes,
            data_source=data_source,
            config=cfg,
        )
        if not reasons:
            valid_tconsts.append(str(tconst))
        else:
            rejected_rows.append({"tconst": str(tconst), "reasons": reasons})
            for reason in reasons:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1

    return {
        "cohort_config": {
            "min_year": cfg.min_year,
            "max_year": cfg.max_year,
            "min_votes": cfg.min_votes,
            "allowed_title_types": list(cfg.allowed_title_types),
            "exclude_adult": cfg.exclude_adult,
            "require_target": cfg.require_target,
            "allowed_data_sources": list(cfg.allowed_data_sources),
            "provisional_configurable": True,
        },
        "total_raw_movies": len(rows),
        "cohort_valid_count": len(valid_tconsts),
        "cohort_rejected_count": len(rejected_rows),
        "cohort_valid_tconsts": valid_tconsts,
        "cohort_rejected_details": rejected_rows,
        "rejection_reasons": reason_counts,
    }


def export_imdb_dataset_parquet(
    db_conn: Any,
    out_path: Path,
    *,
    limit: int | None = None,
    cohort_config: CohortValidationConfig | None = None,
    include_non_cohort: bool = True,
) -> int:
    """Export unbounded full IMDb dataset (or bounded/filtered cohort) cleanly to Parquet."""
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0 or None, got {limit}")
    cfg = cohort_config or CohortValidationConfig()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    escaped = str(out_path).replace("'", "''")

    filter_sql = ""
    if not include_non_cohort:
        cohort_eval = evaluate_training_cohort(db_conn, cohort_config=cfg)
        valid_ids = cohort_eval["cohort_valid_tconsts"]
        if not valid_ids:
            return 0
        import pandas as pd

        db_conn.register("_tmp_export_valid_df", pd.DataFrame({"tconst": valid_ids}))
        filter_sql = (
            "AND EXISTS (SELECT 1 FROM _tmp_export_valid_df AS v WHERE v.tconst = m.tconst)"
        )

    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
    allowed_src_sql = ", ".join(
        f"'{src.replace(chr(39), chr(39) * 2)}'" for src in cfg.allowed_data_sources
    )
    db_conn.execute(
        f"""
        COPY (
            WITH latest_ratings AS (
                SELECT tconst, average_rating, num_votes
                FROM (
                    SELECT
                        tconst,
                        average_rating,
                        num_votes,
                        ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
                    FROM rating_snapshots
                )
                WHERE rn = 1
            ),
            latest_bronze AS (
                SELECT tconst_hint AS tconst, payload_json,
                       ROW_NUMBER() OVER (
                           PARTITION BY tconst_hint
                           ORDER BY CASE source_name WHEN 'imdb_web' THEN 0 ELSE 1 END,
                                    as_of_date DESC
                       ) AS rn
                FROM source_enrichment_raw
                WHERE source_name IN ('imdb_web', 'imdb_tsv') AND tconst_hint IS NOT NULL
            )
            SELECT
                m.tconst,
                m.primary_title,
                m.original_title,
                m.start_year,
                m.runtime_minutes,
                m.genres,
                COALESCE(
                    r.average_rating,
                    TRY_CAST(json_extract_string(b.payload_json, '$.average_rating') AS DOUBLE)
                ) AS average_rating,
                COALESCE(
                    r.num_votes,
                    TRY_CAST(json_extract_string(b.payload_json, '$.num_votes') AS INTEGER)
                ) AS num_votes,
                w.budget_raw,
                w.budget_amount,
                w.budget_currency,
                w.countries,
                w.production_companies,
                w.plot_summary,
                w.data_source,
                FALSE AS supports_as_of
            FROM movies_raw AS m
            LEFT JOIN latest_ratings AS r ON m.tconst = r.tconst
            LEFT JOIN latest_bronze AS b ON m.tconst = b.tconst AND b.rn = 1
            INNER JOIN wiki_revisions AS w ON m.tconst = w.tconst
            WHERE w.data_source IN ({allowed_src_sql})
            {filter_sql}
            ORDER BY COALESCE(
                r.num_votes,
                TRY_CAST(json_extract_string(b.payload_json, '$.num_votes') AS INTEGER),
                0
            ) DESC, m.tconst ASC
            {limit_sql}
        ) TO '{escaped}' (FORMAT PARQUET)
        """
    )
    if not include_non_cohort and cfg.require_target:
        null_targets = db_conn.execute(
            f"SELECT COUNT(*) FROM read_parquet('{escaped}') WHERE average_rating IS NULL"
        ).fetchone()[0]
        if int(null_targets) > 0:
            raise ValueError(
                f"Exported cohort parquet unexpectedly contains {null_targets} NULL targets"
            )
    row = db_conn.execute(f"SELECT COUNT(*) FROM read_parquet('{escaped}')").fetchone()
    return int(row[0]) if row else 0


def export_imdb_web_sample_parquet(
    db_conn: Any,
    out_path: Path,
    *,
    limit: int | None = 1000,
    cohort_config: CohortValidationConfig | None = None,
    include_non_cohort: bool = False,
) -> int:
    """Export validated IMDb dataset Parquet (pass `limit=None` for unbounded full export)."""
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    return export_imdb_dataset_parquet(
        db_conn,
        out_path,
        limit=limit,
        cohort_config=cohort_config,
        include_non_cohort=include_non_cohort,
    )


def _build_missingness_report(db_conn: Any, total_movies: int) -> dict[str, dict[str, Any]]:
    row = db_conn.execute(
        """
        WITH latest_ratings AS (
            SELECT tconst, average_rating, num_votes,
                   ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
            FROM rating_snapshots
        ),
        latest_bronze AS (
            SELECT tconst_hint AS tconst, payload_json,
                   ROW_NUMBER() OVER (
                       PARTITION BY tconst_hint
                       ORDER BY CASE source_name WHEN 'imdb_web' THEN 0 ELSE 1 END, as_of_date DESC
                   ) AS rn
            FROM source_enrichment_raw
            WHERE source_name IN ('imdb_web', 'imdb_tsv') AND tconst_hint IS NOT NULL
        ),
        credit_flags AS (
            SELECT
                tconst,
                BOOL_OR(category = 'director') AS has_director,
                BOOL_OR(category IN ('actor', 'actress')) AS has_cast
            FROM credits_raw
            GROUP BY tconst
        ),
        effective AS (
            SELECT
                m.start_year,
                m.runtime_minutes,
                m.genres,
                COALESCE(
                    r.average_rating,
                    TRY_CAST(json_extract_string(b.payload_json, '$.average_rating') AS DOUBLE)
                ) AS eff_rating,
                COALESCE(
                    r.num_votes,
                    TRY_CAST(json_extract_string(b.payload_json, '$.num_votes') AS INTEGER)
                ) AS eff_votes,
                w.budget_amount,
                w.plot_summary,
                w.countries,
                w.production_companies,
                c.has_director,
                c.has_cast
            FROM movies_raw AS m
            LEFT JOIN latest_ratings AS r ON m.tconst = r.tconst AND r.rn = 1
            LEFT JOIN latest_bronze AS b ON m.tconst = b.tconst AND b.rn = 1
            LEFT JOIN wiki_revisions AS w ON m.tconst = w.tconst
            LEFT JOIN credit_flags AS c ON m.tconst = c.tconst
        )
        SELECT
            COUNT(*) FILTER (WHERE start_year IS NULL),
            COUNT(*) FILTER (WHERE runtime_minutes IS NULL),
            COUNT(*) FILTER (WHERE genres IS NULL OR genres = ''),
            COUNT(*) FILTER (WHERE eff_rating IS NULL),
            COUNT(*) FILTER (WHERE eff_votes IS NULL),
            COUNT(*) FILTER (WHERE budget_amount IS NULL),
            COUNT(*) FILTER (WHERE plot_summary IS NULL OR plot_summary = ''),
            COUNT(*) FILTER (WHERE countries IS NULL OR countries = '[]'),
            COUNT(*) FILTER (
                WHERE production_companies IS NULL OR production_companies = '[]'
            ),
            COUNT(*) FILTER (WHERE NOT COALESCE(has_director, FALSE)),
            COUNT(*) FILTER (WHERE NOT COALESCE(has_cast, FALSE))
        FROM effective
        """
    ).fetchone()
    fields = (
        "start_year",
        "runtime_minutes",
        "genres",
        "average_rating",
        "num_votes",
        "budget_amount",
        "plot_summary",
        "countries",
        "production_companies",
        "directors",
        "cast",
    )
    denom = max(total_movies, 1)
    return {
        field: {
            "missing_count": int(row[idx]),
            "missing_rate": round(int(row[idx]) / denom, 4),
        }
        for idx, field in enumerate(fields)
    }


def summarize_imdb_web_dataset(
    db_conn: Any,
    *,
    cohort_config: CohortValidationConfig | None = None,
    ingest_result: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate audit coverage by year, rating band, missingness, isolation & rejection reasons."""
    ensure_schema(db_conn)
    table_counts = {
        tbl: int(db_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        for tbl in (
            "movies_raw",
            "people_raw",
            "credits_raw",
            "rating_snapshots",
            "wiki_revisions",
            "source_enrichment_raw",
        )
    }
    sources = db_conn.execute(
        "SELECT source_name, COUNT(*) FROM source_enrichment_raw GROUP BY 1 ORDER BY 1"
    ).fetchall()
    wiki_sources = db_conn.execute(
        "SELECT data_source, COUNT(*) FROM wiki_revisions GROUP BY 1 ORDER BY 1"
    ).fetchall()
    cohort_eval = evaluate_training_cohort(db_conn, cohort_config=cohort_config)
    valid_set = set(cohort_eval["cohort_valid_tconsts"])

    year_rows = db_conn.execute(
        "SELECT tconst, start_year FROM movies_raw ORDER BY start_year ASC NULLS LAST, tconst ASC"
    ).fetchall()
    coverage_by_year: dict[str, dict[str, int]] = {}
    for tconst, year_val in year_rows:
        y_key = str(year_val) if year_val is not None else "missing_year"
        bucket = coverage_by_year.setdefault(y_key, {"raw_count": 0, "cohort_valid_count": 0})
        bucket["raw_count"] += 1
        if str(tconst) in valid_set:
            bucket["cohort_valid_count"] += 1

    band_row = db_conn.execute(
        """
        WITH latest AS (
            SELECT tconst, average_rating,
                   ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
            FROM rating_snapshots
        ),
        latest_bronze AS (
            SELECT tconst_hint AS tconst, payload_json,
                   ROW_NUMBER() OVER (
                       PARTITION BY tconst_hint
                       ORDER BY CASE source_name WHEN 'imdb_web' THEN 0 ELSE 1 END, as_of_date DESC
                   ) AS rn
            FROM source_enrichment_raw
            WHERE source_name IN ('imdb_web', 'imdb_tsv') AND tconst_hint IS NOT NULL
        ),
        eff_ratings AS (
            SELECT
                m.tconst,
                COALESCE(
                    r.average_rating,
                    TRY_CAST(json_extract_string(b.payload_json, '$.average_rating') AS DOUBLE)
                ) AS avg_rating
            FROM movies_raw AS m
            LEFT JOIN latest AS r ON m.tconst = r.tconst AND r.rn = 1
            LEFT JOIN latest_bronze AS b ON m.tconst = b.tconst AND b.rn = 1
        )
        SELECT
            COUNT(*),
            MIN(avg_rating),
            QUANTILE_CONT(avg_rating, 0.25),
            MEDIAN(avg_rating),
            QUANTILE_CONT(avg_rating, 0.75),
            MAX(avg_rating),
            AVG(avg_rating),
            COUNT(*) FILTER (WHERE avg_rating < 5.0),
            COUNT(*) FILTER (WHERE avg_rating >= 5.0 AND avg_rating < 6.5),
            COUNT(*) FILTER (WHERE avg_rating >= 6.5 AND avg_rating < 7.5),
            COUNT(*) FILTER (WHERE avg_rating >= 7.5),
            COUNT(*) FILTER (WHERE avg_rating IS NULL)
        FROM eff_ratings
        """
    ).fetchone()
    total_movies = table_counts["movies_raw"]

    combined_rejections = dict(cohort_eval["rejection_reasons"])
    if ingest_result:
        if ingest_result.get("rejected"):
            combined_rejections["raw_schema_rejected"] = int(ingest_result["rejected"])
        if ingest_result.get("duplicate_ids"):
            combined_rejections["duplicate_raw_ids"] = len(ingest_result["duplicate_ids"])

    return {
        "table_counts": table_counts,
        "bronze_sources": {str(src): int(cnt) for src, cnt in sources},
        "silver_data_sources": {str(src): int(cnt) for src, cnt in wiki_sources},
        "cohort_summary": {
            "cohort_config": cohort_eval["cohort_config"],
            "total_raw_movies": cohort_eval["total_raw_movies"],
            "cohort_valid_count": cohort_eval["cohort_valid_count"],
            "cohort_rejected_count": cohort_eval["cohort_rejected_count"],
            "cohort_rejected_sample": cohort_eval["cohort_rejected_details"][:50],
            "cohort_rejected_sample_truncated": len(cohort_eval["cohort_rejected_details"]) > 50,
        },
        "coverage_by_year": coverage_by_year,
        "rating_distribution": {
            "total_movies": int(band_row[0]) if band_row else 0,
            "min": band_row[1],
            "p25": band_row[2],
            "median": band_row[3],
            "p75": band_row[4],
            "max": band_row[5],
            "mean": round(float(band_row[6]), 4) if band_row[6] is not None else None,
            "buckets": {
                "lt_5_0": int(band_row[7]) if band_row else 0,
                "5_0_to_6_4": int(band_row[8]) if band_row else 0,
                "6_5_to_7_4": int(band_row[9]) if band_row else 0,
                "gte_7_5": int(band_row[10]) if band_row else 0,
                "missing_rating": int(band_row[11]) if band_row else 0,
            },
        },
        "missingness": _build_missingness_report(db_conn, total_movies),
        "rejection_reasons": combined_rejections,
    }


def ingest_imdb_web_jsonl_to_db(
    jsonl_path: Path,
    db_conn: Any,
    *,
    snapshot_date: date | None = None,
    export_sample: int | None = None,
    sample_path: Path | None = None,
    cohort_config: CohortValidationConfig | None = None,
    require_isolated_db: bool = True,
) -> dict[str, Any]:
    """Load detail JSONL records, validate raw + cohort, ingest atomically, export Parquet."""
    records = load_jsonl_records(jsonl_path)
    counts = ingest_imdb_web_records_to_db(
        records,
        db_conn,
        snapshot_date=snapshot_date,
        require_isolated_db=require_isolated_db,
    )
    if export_sample is not None and export_sample > 0 and counts["accepted"] > 0:
        target_parquet = sample_path or (
            settings.SAMPLE_DIR / f"sample_imdb_web_{export_sample}.parquet"
        )
        exported = export_imdb_web_sample_parquet(
            db_conn,
            target_parquet,
            limit=export_sample,
            cohort_config=cohort_config,
        )
        counts["sample_exported"] = exported
        counts["sample_path"] = str(target_parquet) if exported > 0 else None
    else:
        counts["sample_exported"] = 0
    return counts


def main() -> None:
    """CLI entrypoint to validate & ingest IMDb web JSONL into DuckDB."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jsonl", type=Path, required=True, help="Detail JSONL checkpoint file")
    parser.add_argument(
        "--db-url",
        type=str,
        default=settings.IMDB_ONLY_DATABASE_URL,
        help="Target IMDb-only DuckDB URL (separate from legacy multi-source DB)",
    )
    parser.add_argument("--snapshot-date", type=date.fromisoformat, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--min-votes", type=int, default=settings.MIN_NUM_VOTES)
    parser.add_argument("--export-sample", type=int, default=1000)
    parser.add_argument("--sample-path", type=Path, default=None)
    args = parser.parse_args()

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    cohort_cfg = CohortValidationConfig(
        min_year=args.min_year, max_year=args.max_year, min_votes=args.min_votes
    )
    try:
        counts = ingest_imdb_web_jsonl_to_db(
            args.jsonl,
            conn,
            snapshot_date=args.snapshot_date,
            export_sample=args.export_sample,
            sample_path=args.sample_path,
            cohort_config=cohort_cfg,
        )
        summary = summarize_imdb_web_dataset(conn, cohort_config=cohort_cfg, ingest_result=counts)
        print(json.dumps({"ingest": counts, "audit": summary}, indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
