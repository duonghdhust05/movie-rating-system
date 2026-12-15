"""IMDb Official TSV + Selenium Web synchronization into isolated DuckDB (Tasks C & D)."""

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from movierating.config import settings
from movierating.ingestion.imdb_tsv import ALLOWED_CREDIT_CATEGORIES, IMDB_DATASET_FILES
from movierating.ingestion.imdb_web_storage import (
    IMDB_TSV_SOURCE_NAME,
    IMDB_WEB_SOURCE_NAME,
    UNKNOWN_CAPTURE_KEY_DATE,
    check_imdb_only_isolation,
    ingest_imdb_web_jsonl_to_db,
)
from movierating.storage.db import ensure_schema, get_connection, init_db

logger = logging.getLogger(__name__)


def _snapshot_table_counts(db_conn: Any) -> dict[str, int]:
    tables = (
        "movies_raw",
        "people_raw",
        "credits_raw",
        "rating_snapshots",
        "wiki_revisions",
        "source_enrichment_raw",
    )
    return {t: int(db_conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]) for t in tables}


def _provenance_breakdown(db_conn: Any) -> dict[str, int]:
    rows = db_conn.execute(
        """
        WITH flags AS (
            SELECT
                tconst_hint AS tconst,
                BOOL_OR(source_name = 'imdb_tsv') AS has_tsv,
                BOOL_OR(source_name = 'imdb_web') AS has_web
            FROM source_enrichment_raw
            WHERE source_name IN ('imdb_tsv', 'imdb_web') AND tconst_hint IS NOT NULL
            GROUP BY tconst_hint
        )
        SELECT
            COUNT(*) FILTER (WHERE has_tsv AND has_web) AS both_sources,
            COUNT(*) FILTER (WHERE has_tsv AND NOT has_web) AS tsv_only,
            COUNT(*) FILTER (WHERE NOT has_tsv AND has_web) AS web_only
        FROM flags
        """
    ).fetchone()
    unrated = db_conn.execute(
        """
        SELECT COUNT(*)
        FROM movies_raw AS m
        WHERE NOT EXISTS (SELECT 1 FROM rating_snapshots AS r WHERE r.tconst = m.tconst)
        """
    ).fetchone()[0]
    return {
        "both_imdb_tsv_and_imdb_web": int(rows[0]) if rows else 0,
        "imdb_tsv_only": int(rows[1]) if rows else 0,
        "imdb_web_only": int(rows[2]) if rows else 0,
        "unrated_movies_in_db": int(unrated),
    }


def _resolve_tsv_files(raw_dir: Path) -> dict[str, Path]:
    files = {name: raw_dir / name for name in IMDB_DATASET_FILES}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing IMDb TSV files in {raw_dir}: {missing}")
    return files


def _build_tsv_movie_temp_table(
    db_conn: Any,
    basics_path: Path,
    *,
    min_year: int,
    max_year: int | None,
    title_type: str,
    exclude_adult: bool,
    tconst_filter: Sequence[str] | None,
    limit: int | None,
) -> dict[str, int]:
    read_opts = "delim='\\t', header=true, nullstr='\\\\N', quote=''"
    clauses = ["titleType = ?", "TRY_CAST(startYear AS INTEGER) >= ?", "tconst IS NOT NULL"]
    params: list[Any] = [title_type, min_year]
    if max_year is not None:
        clauses.append("TRY_CAST(startYear AS INTEGER) <= ?")
        params.append(max_year)
    if exclude_adult:
        clauses.append("TRY_CAST(isAdult AS INTEGER) = 0")
    if tconst_filter is not None:
        db_conn.execute("CREATE OR REPLACE TEMP TABLE _tmp_tsv_seed (tconst VARCHAR PRIMARY KEY)")
        db_conn.executemany(
            "INSERT INTO _tmp_tsv_seed VALUES (?)",
            [(str(pid),) for pid in dict.fromkeys(tconst_filter)],
        )
        clauses.append("EXISTS (SELECT 1 FROM _tmp_tsv_seed AS s WHERE s.tconst = tconst)")

    limit_sql = f"LIMIT {int(limit)}" if limit is not None else ""
    db_conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tmp_sync_basics AS
        SELECT
            tconst,
            primaryTitle AS primary_title,
            originalTitle AS original_title,
            titleType AS title_type,
            TRY_CAST(isAdult AS INTEGER) AS is_adult_int,
            TRY_CAST(startYear AS INTEGER) AS start_year,
            TRY_CAST(runtimeMinutes AS INTEGER) AS runtime_minutes,
            genres
        FROM read_csv(?, {read_opts})
        WHERE {" AND ".join(clauses)}
          AND primaryTitle IS NOT NULL
        ORDER BY tconst ASC
        {limit_sql}
        """,
        [str(basics_path), *params],
    )
    total = int(db_conn.execute("SELECT COUNT(*) FROM _tmp_sync_basics").fetchone()[0])
    existing = int(
        db_conn.execute(
            "SELECT COUNT(*) FROM _tmp_sync_basics AS b "
            "WHERE EXISTS (SELECT 1 FROM movies_raw AS m WHERE m.tconst = b.tconst)"
        ).fetchone()[0]
    )
    return {"selected": total, "inserted_new": total - existing, "updated_existing": existing}


def _stage_ratings_and_credits(
    db_conn: Any,
    files: dict[str, Path],
) -> tuple[int, int]:
    read_opts = "delim='\\t', header=true, nullstr='\\\\N', quote=''"
    db_conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tmp_sync_ratings AS
        SELECT
            r.tconst,
            TRY_CAST(r.averageRating AS DOUBLE) AS average_rating,
            TRY_CAST(r.numVotes AS INTEGER) AS num_votes
        FROM read_csv(?, {read_opts}) AS r
        INNER JOIN _tmp_sync_basics AS b ON r.tconst = b.tconst
        WHERE TRY_CAST(r.averageRating AS DOUBLE) IS NOT NULL
          AND TRY_CAST(r.numVotes AS INTEGER) IS NOT NULL
        """,
        [str(files["title.ratings.tsv.gz"])],
    )
    categories_sql = ", ".join(f"'{cat}'" for cat in ALLOWED_CREDIT_CATEGORIES)
    db_conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE _tmp_sync_credits AS
        SELECT
            p.tconst,
            p.nconst,
            TRY_CAST(p.ordering AS INTEGER) AS ordering,
            p.category
        FROM read_csv(?, {read_opts}) AS p
        INNER JOIN _tmp_sync_basics AS b ON p.tconst = b.tconst
        WHERE p.category IN ({categories_sql})
          AND p.nconst IS NOT NULL
        """,
        [str(files["title.principals.tsv.gz"])],
    )
    rated = int(db_conn.execute("SELECT COUNT(*) FROM _tmp_sync_ratings").fetchone()[0])
    credits_n = int(db_conn.execute("SELECT COUNT(*) FROM _tmp_sync_credits").fetchone()[0])
    return rated, credits_n


def _apply_tsv_atomic_sync(
    db_conn: Any,
    names_path: Path,
    *,
    snap_date: date,
    snap_source: str,
    ingested_at: str,
) -> dict[str, int]:
    read_opts = "delim='\\t', header=true, nullstr='\\\\N', quote=''"
    db_conn.execute("BEGIN TRANSACTION")
    try:
        db_conn.execute(
            """
            INSERT INTO movies_raw (
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            )
            SELECT
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            FROM _tmp_sync_basics
            ON CONFLICT (tconst) DO UPDATE SET
                primary_title = COALESCE(
                    NULLIF(excluded.primary_title, ''), movies_raw.primary_title
                ),
                original_title = COALESCE(excluded.original_title, movies_raw.original_title),
                start_year = COALESCE(excluded.start_year, movies_raw.start_year),
                runtime_minutes = COALESCE(excluded.runtime_minutes, movies_raw.runtime_minutes),
                genres = COALESCE(NULLIF(excluded.genres, ''), movies_raw.genres)
            """
        )
        db_conn.execute(
            """
            DELETE FROM credits_raw
            WHERE tconst IN (SELECT DISTINCT tconst FROM _tmp_sync_credits)
            """
        )
        db_conn.execute(
            """
            INSERT INTO credits_raw (tconst, nconst, ordering, category)
            SELECT tconst, nconst, ordering, category
            FROM _tmp_sync_credits
            """
        )
        db_conn.execute(
            f"""
            INSERT INTO people_raw (nconst, primary_name, birth_year, primary_profession)
            SELECT
                n.nconst,
                n.primaryName AS primary_name,
                TRY_CAST(n.birthYear AS INTEGER) AS birth_year,
                n.primaryProfession AS primary_profession
            FROM read_csv(?, {read_opts}) AS n
            INNER JOIN (SELECT DISTINCT nconst FROM _tmp_sync_credits) AS c
                ON n.nconst = c.nconst
            WHERE n.primaryName IS NOT NULL
            ON CONFLICT (nconst) DO UPDATE SET
                primary_name = COALESCE(NULLIF(excluded.primary_name, ''), people_raw.primary_name),
                birth_year = COALESCE(excluded.birth_year, people_raw.birth_year),
                primary_profession = COALESCE(
                    excluded.primary_profession, people_raw.primary_profession
                )
            """,
            [str(names_path)],
        )
        db_conn.execute(
            """
            INSERT OR REPLACE INTO rating_snapshots (
                tconst, snapshot_date, average_rating, num_votes
            )
            SELECT tconst, CAST(? AS DATE), average_rating, num_votes
            FROM _tmp_sync_ratings
            """,
            [snap_date.isoformat()],
        )
        db_conn.execute(
            """
            INSERT INTO wiki_revisions (
                tconst, wikidata_id, enwiki_title, as_of_date, rev_id,
                budget_raw, budget_amount, budget_currency, countries,
                production_companies, plot_summary, infobox_json, data_source
            )
            SELECT
                b.tconst,
                NULL,
                NULL,
                CAST(? AS DATE),
                NULL,
                NULL,
                NULL,
                NULL,
                '[]',
                '[]',
                NULL,
                json_object(
                    'source', 'imdb_tsv',
                    'snapshot_date_source', ?,
                    'title_type', b.title_type,
                    'is_adult', CASE WHEN b.is_adult_int = 1 THEN TRUE ELSE FALSE END,
                    'ingested_at', ?
                ),
                'imdb_tsv'
            FROM _tmp_sync_basics AS b
            ON CONFLICT (tconst) DO UPDATE SET
                as_of_date = COALESCE(wiki_revisions.as_of_date, excluded.as_of_date)
            """,
            [snap_date.isoformat(), snap_source, ingested_at],
        )
        db_conn.execute(
            """
            INSERT OR REPLACE INTO source_enrichment_raw (
                source_name, source_record_id, tconst_hint, title, release_year,
                as_of_date, supports_as_of, payload_json, fetched_at
            )
            SELECT
                ?,
                b.tconst,
                b.tconst,
                b.primary_title,
                b.start_year,
                CAST(? AS DATE),
                FALSE,
                json_object(
                    'source', 'imdb_tsv',
                    'title_type', b.title_type,
                    'is_adult', CASE WHEN b.is_adult_int = 1 THEN TRUE ELSE FALSE END,
                    'average_rating', r.average_rating,
                    'num_votes', r.num_votes,
                    'snapshot_date_source', ?,
                    'ingested_at', ?
                ),
                CAST(? AS TIMESTAMP)
            FROM _tmp_sync_basics AS b
            LEFT JOIN _tmp_sync_ratings AS r ON b.tconst = r.tconst
            """,
            [
                IMDB_TSV_SOURCE_NAME,
                snap_date.isoformat(),
                snap_source,
                ingested_at,
                ingested_at,
            ],
        )
        db_conn.execute("COMMIT")
    except Exception:
        db_conn.execute("ROLLBACK")
        raise

    people_matched = int(
        db_conn.execute("SELECT COUNT(DISTINCT nconst) FROM _tmp_sync_credits").fetchone()[0]
    )
    return {"people_referenced": people_matched}


def sync_imdb_tsv_to_db(
    raw_dir: Path,
    db_conn: Any,
    *,
    min_year: int = 2015,
    max_year: int | None = 2025,
    title_type: str = "movie",
    exclude_adult: bool = True,
    snapshot_date: date | None = None,
    tconst_filter: Sequence[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Synchronize filtered IMDb Official TSV files into isolated DuckDB cleanly."""
    ensure_schema(db_conn)
    check_imdb_only_isolation(db_conn)
    files = _resolve_tsv_files(raw_dir)
    if snapshot_date is not None:
        snap_date = snapshot_date
        snap_source = "explicit"
    else:
        mtime = files["title.ratings.tsv.gz"].stat().st_mtime
        snap_date = datetime.fromtimestamp(mtime, UTC).date()
        snap_source = "ratings_file_mtime"

    before_counts = _snapshot_table_counts(db_conn)
    movie_stats = _build_tsv_movie_temp_table(
        db_conn,
        files["title.basics.tsv.gz"],
        min_year=min_year,
        max_year=max_year,
        title_type=title_type,
        exclude_adult=exclude_adult,
        tconst_filter=tconst_filter,
        limit=limit,
    )
    rated_count, credits_count = _stage_ratings_and_credits(db_conn, files)
    ingested_at = datetime.now(UTC).isoformat()
    _apply_tsv_atomic_sync(
        db_conn,
        files["name.basics.tsv.gz"],
        snap_date=snap_date,
        snap_source=snap_source,
        ingested_at=ingested_at,
    )
    after_counts = _snapshot_table_counts(db_conn)
    return {
        "source": IMDB_TSV_SOURCE_NAME,
        "snapshot_date": snap_date.isoformat(),
        "snapshot_date_source": snap_source,
        "filters": {
            "min_year": min_year,
            "max_year": max_year,
            "title_type": title_type,
            "exclude_adult": exclude_adult,
            "limit": limit,
        },
        "selected_movies": movie_stats["selected"],
        "inserted_new": movie_stats["inserted_new"],
        "updated_existing": movie_stats["updated_existing"],
        "rated_movies": rated_count,
        "unrated_movies": movie_stats["selected"] - rated_count,
        "credits_synced": credits_count,
        "before_counts": before_counts,
        "after_counts": after_counts,
        "provenance_breakdown": _provenance_breakdown(db_conn),
    }


def _parse_list_row(
    rec: dict[str, Any],
    *,
    snapshot_date: date | None,
    ingested_at: str,
) -> dict[str, Any] | None:
    tid = str(rec.get("tconst") or "").strip()
    title = str(rec.get("primary_title") or "").strip()
    if not tid.startswith("tt") or not tid[2:].isdigit() or not title:
        return None

    raw_obs = rec.get("observed_at")
    verified_snap: date | None = snapshot_date
    if verified_snap is None and raw_obs:
        try:
            verified_snap = date.fromisoformat(str(raw_obs)[:10])
        except ValueError:
            verified_snap = None

    bronze_date = verified_snap if verified_snap is not None else UNKNOWN_CAPTURE_KEY_DATE
    num_votes_exact = (
        int(rec["num_votes"])
        if rec.get("num_votes") is not None and isinstance(rec.get("num_votes"), int)
        else None
    )
    avg_rating = float(rec["average_rating"]) if rec.get("average_rating") is not None else None
    if avg_rating is not None and not 1.0 <= avg_rating <= 10.0:
        avg_rating = None

    genres_raw = rec.get("genres")
    genres_str = (
        ",".join(str(g).strip() for g in genres_raw if str(g).strip())
        if isinstance(genres_raw, list)
        else (str(genres_raw).strip() if genres_raw else None)
    )
    compact_payload = {
        "tconst": tid,
        "acquisition_stage": "list_discovery",
        "observation_mode": rec.get("observation_mode") or "live_selenium",
        "observed_at": raw_obs if verified_snap is not None else None,
        "capture_time_known": verified_snap is not None,
        "average_rating": avg_rating,
        "num_votes": num_votes_exact,
        "num_votes_estimated": rec.get("num_votes_estimated"),
        "num_votes_display": rec.get("num_votes_display"),
        "num_votes_precision": rec.get("num_votes_precision")
        or ("exact" if num_votes_exact is not None else "unavailable"),
        "age_rating": rec.get("age_rating"),
        "ingested_at": ingested_at,
    }
    return {
        "tconst": tid,
        "primary_title": title,
        "original_title": str(rec["original_title"]).strip() if rec.get("original_title") else None,
        "start_year": int(rec["start_year"]) if rec.get("start_year") is not None else None,
        "runtime_minutes": (
            int(rec["runtime_minutes"]) if rec.get("runtime_minutes") is not None else None
        ),
        "genres": genres_str or None,
        "average_rating": avg_rating,
        "num_votes": num_votes_exact,
        "plot_summary": str(rec["plot_summary"]).strip() if rec.get("plot_summary") else None,
        "observed_ts": str(raw_obs)
        if (raw_obs and verified_snap is not None)
        else (f"{verified_snap.isoformat()}T00:00:00+00:00" if verified_snap is not None else None),
        "snap_date": verified_snap.isoformat() if verified_snap is not None else None,
        "bronze_date": bronze_date.isoformat(),
        "payload_json": json.dumps(compact_payload, ensure_ascii=False),
    }


def _apply_list_chunk_transaction(
    db_conn: Any,
    chunk_rows: list[dict[str, Any]],
) -> dict[str, int]:
    import pandas as pd

    dedup_map = {row["tconst"]: row for row in chunk_rows}
    dedup_rows = list(dedup_map.values())
    df = pd.DataFrame(dedup_rows)
    db_conn.register("_tmp_list_chunk", df)

    db_conn.execute("BEGIN TRANSACTION")
    try:
        stale_n = int(
            db_conn.execute(
                """
                SELECT COUNT(*)
                FROM _tmp_list_chunk AS c
                INNER JOIN wiki_revisions AS w ON c.tconst = w.tconst
                WHERE w.data_source = 'imdb_web'
                  AND COALESCE(
                      json_extract_string(w.infobox_json, '$.observed_at'),
                      CAST(w.as_of_date AS VARCHAR)
                  ) IS NOT NULL
                  AND (
                      c.observed_ts IS NULL
                      OR c.observed_ts < COALESCE(
                          json_extract_string(w.infobox_json, '$.observed_at'),
                          CAST(w.as_of_date AS VARCHAR)
                      )
                  )
                """
            ).fetchone()[0]
        )
        db_conn.execute(
            """
            CREATE OR REPLACE TEMP TABLE _tmp_list_fresh AS
            SELECT c.*
            FROM _tmp_list_chunk AS c
            LEFT JOIN wiki_revisions AS w ON c.tconst = w.tconst
            WHERE NOT (
                w.data_source = 'imdb_web'
                AND COALESCE(
                    json_extract_string(w.infobox_json, '$.observed_at'),
                    CAST(w.as_of_date AS VARCHAR)
                ) IS NOT NULL
                AND (
                    c.observed_ts IS NULL
                    OR c.observed_ts < COALESCE(
                        json_extract_string(w.infobox_json, '$.observed_at'),
                        CAST(w.as_of_date AS VARCHAR)
                    )
                )
            )
            """
        )
        fresh_n = int(db_conn.execute("SELECT COUNT(*) FROM _tmp_list_fresh").fetchone()[0])
        existing_n = int(
            db_conn.execute(
                "SELECT COUNT(*) FROM _tmp_list_fresh AS f "
                "WHERE EXISTS (SELECT 1 FROM movies_raw AS m WHERE m.tconst = f.tconst)"
            ).fetchone()[0]
        )
        db_conn.execute(
            """
            INSERT INTO movies_raw (
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            )
            SELECT
                tconst, primary_title, original_title, TRY_CAST(start_year AS INTEGER),
                TRY_CAST(runtime_minutes AS INTEGER), genres
            FROM _tmp_list_fresh
            ON CONFLICT (tconst) DO UPDATE SET
                primary_title = COALESCE(
                    NULLIF(excluded.primary_title, ''), movies_raw.primary_title
                ),
                original_title = COALESCE(excluded.original_title, movies_raw.original_title),
                start_year = COALESCE(excluded.start_year, movies_raw.start_year),
                runtime_minutes = COALESCE(excluded.runtime_minutes, movies_raw.runtime_minutes),
                genres = COALESCE(NULLIF(excluded.genres, ''), movies_raw.genres)
            """
        )
        rated_n = int(
            db_conn.execute(
                """
                SELECT COUNT(*)
                FROM _tmp_list_fresh
                WHERE snap_date IS NOT NULL
                  AND average_rating IS NOT NULL
                  AND num_votes IS NOT NULL
                """
            ).fetchone()[0]
        )
        if rated_n > 0:
            db_conn.execute(
                """
                INSERT OR REPLACE INTO rating_snapshots (
                    tconst, snapshot_date, average_rating, num_votes
                )
                SELECT
                    tconst,
                    CAST(snap_date AS DATE),
                    TRY_CAST(average_rating AS DOUBLE),
                    TRY_CAST(num_votes AS INTEGER)
                FROM _tmp_list_fresh
                WHERE snap_date IS NOT NULL
                  AND average_rating IS NOT NULL
                  AND num_votes IS NOT NULL
                """
            )
        db_conn.execute(
            """
            INSERT INTO wiki_revisions (
                tconst, wikidata_id, enwiki_title, as_of_date, rev_id,
                budget_raw, budget_amount, budget_currency, countries,
                production_companies, plot_summary, infobox_json, data_source
            )
            SELECT
                tconst,
                NULL,
                NULL,
                TRY_CAST(snap_date AS DATE),
                NULL,
                NULL,
                NULL,
                NULL,
                '[]',
                '[]',
                plot_summary,
                payload_json,
                'imdb_web'
            FROM _tmp_list_fresh
            ON CONFLICT (tconst) DO UPDATE SET
                as_of_date = COALESCE(excluded.as_of_date, wiki_revisions.as_of_date),
                plot_summary = COALESCE(excluded.plot_summary, wiki_revisions.plot_summary),
                infobox_json = CASE
                    WHEN json_extract_string(wiki_revisions.infobox_json, '$.acquisition_stage')
                         IS NULL
                         AND wiki_revisions.data_source = 'imdb_web'
                    THEN wiki_revisions.infobox_json
                    ELSE excluded.infobox_json
                END,
                data_source = CASE
                    WHEN wiki_revisions.data_source = 'imdb_web' THEN 'imdb_web'
                    ELSE excluded.data_source
                END
            """
        )
        db_conn.execute(
            """
            INSERT OR REPLACE INTO source_enrichment_raw (
                source_name, source_record_id, tconst_hint, title, release_year,
                as_of_date, supports_as_of, payload_json, fetched_at
            )
            SELECT
                ?,
                tconst,
                tconst,
                primary_title,
                TRY_CAST(start_year AS INTEGER),
                CAST(bronze_date AS DATE),
                FALSE,
                payload_json,
                CURRENT_TIMESTAMP
            FROM _tmp_list_fresh
            """,
            [IMDB_WEB_SOURCE_NAME],
        )
        db_conn.execute("COMMIT")
    except Exception:
        db_conn.execute("ROLLBACK")
        raise
    return {
        "accepted": fresh_n,
        "inserted_new": fresh_n - existing_n,
        "updated_existing": existing_n,
        "rated_snapshots": rated_n,
        "stale_skipped": stale_n,
        "duplicates_in_chunk": len(chunk_rows) - len(dedup_rows),
    }


def _commit_ingest_checkpoint(path: Path | None, lines_committed: int) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(
        json.dumps(
            {"lines_committed": lines_committed, "updated_at": datetime.now(UTC).isoformat()},
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp.replace(path)


def _flush_list_chunk(
    db_conn: Any,
    chunk: list[dict[str, Any]],
    totals: dict[str, Any],
    *,
    cur_line: int,
    resume_checkpoint_path: Path | None,
) -> None:
    if not chunk:
        return
    res = _apply_list_chunk_transaction(db_conn, chunk)
    totals["accepted"] += res["accepted"]
    totals["inserted_new"] += res["inserted_new"]
    totals["updated_existing"] += res["updated_existing"]
    totals["rated_snapshots"] += res["rated_snapshots"]
    totals["stale_skipped"] += res["stale_skipped"]
    totals["duplicates_in_chunks"] += res["duplicates_in_chunk"]
    totals["batches_committed"] += 1
    totals["lines_committed"] = cur_line
    _commit_ingest_checkpoint(resume_checkpoint_path, cur_line)


def ingest_search_discovery_to_db(
    jsonl_path: Path,
    db_conn: Any,
    *,
    batch_size: int = 10_000,
    snapshot_date: date | None = None,
    require_isolated_db: bool = True,
    resume_checkpoint_path: Path | None = None,
) -> dict[str, Any]:
    """Stream search discovery JSONL into DuckDB in bounded incremental atomic batches."""
    if batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")
    ensure_schema(db_conn)
    if require_isolated_db:
        check_imdb_only_isolation(db_conn)
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing discovery JSONL: {jsonl_path}")

    start_line = (
        int(
            json.loads(resume_checkpoint_path.read_text(encoding="utf-8")).get("lines_committed", 0)
        )
        if resume_checkpoint_path is not None and resume_checkpoint_path.exists()
        else 0
    )
    ingested_at = datetime.now(UTC).isoformat()
    totals: dict[str, Any] = {
        "accepted": 0,
        "rejected": 0,
        "inserted_new": 0,
        "updated_existing": 0,
        "rated_snapshots": 0,
        "stale_skipped": 0,
        "duplicates_in_chunks": 0,
        "batches_committed": 0,
        "lines_skipped_checkpoint": start_line,
        "lines_committed": start_line,
    }
    chunk: list[dict[str, Any]] = []
    line_idx = 0
    with jsonl_path.open(encoding="utf-8") as fh:
        for line_idx, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if line_idx <= start_line or not stripped:
                continue
            row = _parse_list_row(
                json.loads(stripped), snapshot_date=snapshot_date, ingested_at=ingested_at
            )
            if row is None:
                totals["rejected"] += 1
                continue
            chunk.append(row)
            if len(chunk) >= batch_size:
                _flush_list_chunk(
                    db_conn,
                    chunk,
                    totals,
                    cur_line=line_idx,
                    resume_checkpoint_path=resume_checkpoint_path,
                )
                chunk = []
    _flush_list_chunk(
        db_conn,
        chunk,
        totals,
        cur_line=line_idx,
        resume_checkpoint_path=resume_checkpoint_path,
    )
    return totals


def _build_enrichment_sql_condition(enrichment_fields: Sequence[str]) -> str:
    field_checks = {
        "budget": "w.budget_amount IS NULL",
        "budget_amount": "w.budget_amount IS NULL",
        "plot_summary": "(w.plot_summary IS NULL OR w.plot_summary = '')",
        "countries": "(w.countries IS NULL OR w.countries = '[]')",
        "production_companies": "(w.production_companies IS NULL OR w.production_companies = '[]')",
        "keywords": "json_array_length(json_extract(w.infobox_json, '$.keywords')) = 0",
        "release_date": "json_extract_string(w.infobox_json, '$.release_date') IS NULL",
        "languages": "json_array_length(json_extract(w.infobox_json, '$.languages')) = 0",
        "box_office": "json_extract(b.payload_json, '$.worldwide_gross') IS NULL",
        "awards": "json_extract(b.payload_json, '$.award_wins') IS NULL",
        "credits": "NOT EXISTS (SELECT 1 FROM credits_raw AS cr WHERE cr.tconst = m.tconst)",
    }
    selected_sql = [field_checks[f] for f in enrichment_fields if f in field_checks]
    return " OR ".join(selected_sql) if selected_sql else "FALSE"


def _append_candidate_ids(
    rows: Sequence[tuple[Any, ...]],
    *,
    seen: set[str],
    selected: list[str],
    completed: set[str],
    reasons: dict[str, int],
    reason_key: str,
) -> None:
    for (pid,) in rows:
        s_pid = str(pid)
        if s_pid in completed:
            reasons["skipped_already_completed"] += 1
        elif s_pid not in seen:
            seen.add(s_pid)
            selected.append(s_pid)
            reasons[reason_key] += 1


def select_detail_enrichment_candidates(
    db_conn: Any,
    *,
    min_year: int = 2015,
    max_year: int = 2025,
    enrichment_fields: Sequence[str] = (
        "budget",
        "plot_summary",
        "countries",
        "production_companies",
    ),
    candidate_ids: Sequence[str] = (),
    force_update_ids: Sequence[str] = (),
    pilot_ids: Sequence[str] = (),
    completed_detail_ids: set[str] | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Select only movies truly needing Detail-on-Demand (missing DB/enrichment/update/pilot)."""
    ensure_schema(db_conn)
    completed = completed_detail_ids or set()
    selected: list[str] = []
    seen: set[str] = set()
    reasons: dict[str, int] = {
        "pilot_or_forced": 0,
        "missing_from_db": 0,
        "missing_enrichment_fields": 0,
        "skipped_already_completed": 0,
    }

    for pid in [*pilot_ids, *force_update_ids]:
        if pid and pid not in seen:
            seen.add(pid)
            selected.append(pid)
            reasons["pilot_or_forced"] += 1

    has_cand_table = False
    if candidate_ids:
        import pandas as pd

        uniq_cand = list(dict.fromkeys(str(p) for p in candidate_ids if str(p).startswith("tt")))
        if uniq_cand:
            has_cand_table = True
            db_conn.register("_tmp_cand_df", pd.DataFrame({"tconst": uniq_cand}))
            missing_rows = db_conn.execute(
                """
                SELECT c.tconst
                FROM _tmp_cand_df AS c
                LEFT JOIN movies_raw AS m ON c.tconst = m.tconst
                WHERE m.tconst IS NULL
                """
            ).fetchall()
            _append_candidate_ids(
                missing_rows,
                seen=seen,
                selected=selected,
                completed=completed,
                reasons=reasons,
                reason_key="missing_from_db",
            )

    cond_sql = _build_enrichment_sql_condition(enrichment_fields)
    if cond_sql != "FALSE":
        cand_filter = (
            "AND EXISTS (SELECT 1 FROM _tmp_cand_df AS cf WHERE cf.tconst = m.tconst)"
            if has_cand_table
            else ""
        )
        rows = db_conn.execute(
            f"""
            WITH latest_detail AS (
                SELECT tconst_hint AS tconst, payload_json,
                       ROW_NUMBER() OVER (PARTITION BY tconst_hint ORDER BY as_of_date DESC) AS rn
                FROM source_enrichment_raw
                WHERE source_name = 'imdb_web'
                  AND tconst_hint IS NOT NULL
                  AND json_extract_string(payload_json, '$.acquisition_stage') IS NULL
            )
            SELECT m.tconst
            FROM movies_raw AS m
            LEFT JOIN wiki_revisions AS w ON m.tconst = w.tconst
            LEFT JOIN latest_detail AS b ON m.tconst = b.tconst AND b.rn = 1
            WHERE (m.start_year BETWEEN ? AND ?)
              {cand_filter}
              AND b.tconst IS NULL
              AND ({cond_sql})
            ORDER BY m.tconst ASC
            """,
            [min_year, max_year],
        ).fetchall()
        _append_candidate_ids(
            rows,
            seen=seen,
            selected=selected,
            completed=completed,
            reasons=reasons,
            reason_key="missing_enrichment_fields",
        )

    if limit is not None and limit > 0:
        selected = selected[:limit]
    return {"selected_ids": selected, "selected_count": len(selected), "counts_by_reason": reasons}


def sync_imdb_dual_sources(
    db_conn: Any,
    *,
    tsv_dir: Path | None = None,
    list_jsonl: Path | None = None,
    web_jsonl: Path | None = None,
    min_year: int = 2015,
    max_year: int | None = 2025,
    tsv_snapshot_date: date | None = None,
    web_snapshot_date: date | None = None,
    tsv_tconsts: Sequence[str] | None = None,
    tsv_limit: int | None = None,
    list_batch_size: int = 10_000,
) -> dict[str, Any]:
    """Synchronize IMDb TSV, Search List JSONL, and Detail JSONL atomically inside DuckDB."""
    ensure_schema(db_conn)
    check_imdb_only_isolation(db_conn)
    before_counts = _snapshot_table_counts(db_conn)

    tsv_summary: dict[str, Any] | None = None
    list_summary: dict[str, Any] | None = None
    web_summary: dict[str, Any] | None = None
    if tsv_dir is not None:
        tsv_summary = sync_imdb_tsv_to_db(
            tsv_dir,
            db_conn,
            min_year=min_year,
            max_year=max_year,
            snapshot_date=tsv_snapshot_date,
            tconst_filter=tsv_tconsts,
            limit=tsv_limit,
        )
    if list_jsonl is not None and list_jsonl.exists():
        list_summary = ingest_search_discovery_to_db(
            list_jsonl,
            db_conn,
            batch_size=list_batch_size,
            snapshot_date=web_snapshot_date,
        )
    if web_jsonl is not None and web_jsonl.exists():
        web_summary = ingest_imdb_web_jsonl_to_db(
            web_jsonl,
            db_conn,
            snapshot_date=web_snapshot_date,
        )

    after_counts = _snapshot_table_counts(db_conn)
    dup_movies = int(
        db_conn.execute("SELECT COUNT(*) - COUNT(DISTINCT tconst) FROM movies_raw").fetchone()[0]
    )
    dup_people = int(
        db_conn.execute("SELECT COUNT(*) - COUNT(DISTINCT nconst) FROM people_raw").fetchone()[0]
    )
    return {
        "status": "ok",
        "before_counts": before_counts,
        "after_counts": after_counts,
        "tsv_sync": tsv_summary,
        "list_sync": list_summary,
        "web_sync": web_summary,
        "provenance_breakdown": _provenance_breakdown(db_conn),
        "duplicates": {"movies_raw": dup_movies, "people_raw": dup_people},
    }


def main() -> None:
    """CLI entrypoint: synchronize IMDb TSV and/or Selenium JSONL into IMDb-only DuckDB."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-url", type=str, default=settings.IMDB_ONLY_DATABASE_URL)
    parser.add_argument("--tsv-dir", type=Path, default=None)
    parser.add_argument("--web-jsonl", type=Path, default=None)
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--tsv-snapshot-date", type=date.fromisoformat, default=None)
    parser.add_argument("--web-snapshot-date", type=date.fromisoformat, default=None)
    parser.add_argument("--tsv-limit", type=int, default=None)
    args = parser.parse_args()

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    try:
        report = sync_imdb_dual_sources(
            conn,
            tsv_dir=args.tsv_dir,
            web_jsonl=args.web_jsonl,
            min_year=args.min_year,
            max_year=args.max_year,
            tsv_snapshot_date=args.tsv_snapshot_date,
            web_snapshot_date=args.web_snapshot_date,
            tsv_limit=args.tsv_limit,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
