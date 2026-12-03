"""Full batch crawler runner co checkpoint/resume qua DB (Owner: TV1)."""

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx

from movierating.config import settings
from movierating.ingestion.wikidata import fetch_wikidata_batch
from movierating.ingestion.wikipedia import fetch_wiki_revision_asof
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import ensure_schema, get_connection, init_db, upsert_wiki_records

logger = logging.getLogger(__name__)


def _compute_as_of_date(start_year: int | None) -> date:
    today = date.today()
    if start_year is None:
        base_date = today
    else:
        base_date = min(date(int(start_year), 12, 31), today)
    return base_date + timedelta(days=settings.PREDICTION_OFFSET_DAYS)


def _enrich_with_wikipedia(
    record: WikiMovieRecord,
    as_of_date: date,
    wiki_client: httpx.Client | None,
) -> tuple[WikiMovieRecord, bool]:
    """Attach as-of-t0 Wikipedia infobox and plot summary; returns (record, had_http_error)."""
    if not record.enwiki_title:
        return record, False
    try:
        wiki_data = fetch_wiki_revision_asof(
            record.enwiki_title,
            as_of_date=as_of_date,
            client=wiki_client,
        )
    except httpx.HTTPError as exc:
        logger.warning(
            "Wikipedia HTTP error for %s (%s): %s",
            record.tconst,
            record.enwiki_title,
            exc,
        )
        return record, True

    return (
        record.model_copy(
            update={
                "as_of_date": as_of_date,
                "rev_id": wiki_data.get("rev_id"),
                "plot_summary": wiki_data.get("plot_summary"),
                "infobox_json": wiki_data.get("infobox_json"),
                "budget_raw": record.budget_raw or wiki_data.get("budget_raw"),
            }
        ),
        False,
    )


def _compute_acquisition_stats(
    db_conn: Any,
    *,
    total_tconst: int,
    skipped_existing: int,
    newly_processed: int,
    http_errors: int,
) -> dict[str, Any]:
    row = db_conn.execute(
        """
        SELECT
            COUNT(*) AS stored_total,
            COUNT(*) FILTER (WHERE wikidata_id IS NOT NULL) AS found_wikidata,
            COUNT(*) FILTER (WHERE enwiki_title IS NOT NULL) AS has_enwiki,
            COUNT(*) FILTER (WHERE rev_id IS NOT NULL) AS has_revision,
            COUNT(*) FILTER (
                WHERE budget_amount IS NOT NULL OR budget_raw IS NOT NULL
            ) AS has_budget
        FROM wiki_revisions
        """
    ).fetchone()
    stored_total, found_wikidata, has_enwiki, has_revision, has_budget = (
        int(val) for val in row
    )
    denom = max(stored_total, 1)
    return {
        "total_tconst": total_tconst,
        "already_crawled_skipped": skipped_existing,
        "newly_processed": newly_processed,
        "stored_wiki_revisions": stored_total,
        "found_on_wikidata": found_wikidata,
        "wikidata_rate": round(found_wikidata / denom, 4),
        "has_enwiki_title": has_enwiki,
        "enwiki_rate": round(has_enwiki / denom, 4),
        "has_pre_release_revision": has_revision,
        "pre_release_revision_rate": round(has_revision / denom, 4),
        "has_budget": has_budget,
        "budget_rate": round(has_budget / denom, 4),
        "http_errors": http_errors,
    }


def run_full_batch_crawl(
    db_conn: Any,
    report_path: Path | None = None,
    *,
    batch_size: int | None = None,
    sleep_seconds: float | None = None,
    wikidata_client: httpx.Client | None = None,
    wiki_client: httpx.Client | None = None,
    min_year: int | None = None,
    min_votes: int | None = None,
    fetch_wikipedia: bool = True,
    sample_parquet: Path | None = None,
    limit: int | None = None,
) -> dict[str, Any]:
    """Chay crawl hang loat cho cac tconst chua co trong wiki_revisions va xuat thong ke."""
    ensure_schema(db_conn)
    effective_min_year = min_year if min_year is not None else settings.MIN_RELEASE_YEAR
    effective_batch_size = batch_size if batch_size is not None else settings.BATCH_SIZE
    effective_sleep = (
        sleep_seconds if sleep_seconds is not None else settings.CRAWL_SLEEP_SECONDS
    )
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {effective_batch_size}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    if min_votes is not None and min_votes < 0:
        raise ValueError(f"min_votes must be >= 0, got {min_votes}")

    if sample_parquet is not None:
        if not sample_parquet.is_file():
            raise FileNotFoundError(f"Missing sample parquet file: {sample_parquet}")
        escaped_parquet = str(sample_parquet).replace("'", "''")
        movie_rows = db_conn.execute(
            f"""
            SELECT tconst, start_year
            FROM read_parquet('{escaped_parquet}')
            WHERE tconst IS NOT NULL
            ORDER BY COALESCE(num_votes, 0) DESC, tconst ASC
            """
        ).fetchall()
    else:
        votes_filter = "AND COALESCE(r.num_votes, 0) >= ?" if min_votes is not None else ""
        params: list[Any] = [effective_min_year]
        if min_votes is not None:
            params.append(min_votes)
        movie_rows = db_conn.execute(
            f"""
            WITH latest_ratings AS (
                SELECT tconst, MAX(num_votes) AS num_votes
                FROM rating_snapshots
                GROUP BY tconst
            )
            SELECT m.tconst, m.start_year
            FROM movies_raw AS m
            LEFT JOIN latest_ratings AS r ON m.tconst = r.tconst
            WHERE (m.start_year IS NULL OR m.start_year >= ?)
            {votes_filter}
            ORDER BY COALESCE(r.num_votes, 0) DESC, m.tconst ASC
            """,
            params,
        ).fetchall()

    existing_rows = db_conn.execute("SELECT tconst FROM wiki_revisions").fetchall()
    existing_tconsts = {str(row[0]) for row in existing_rows}

    year_by_tconst = {str(row[0]): row[1] for row in movie_rows}
    pending_tconsts = [
        str(row[0]) for row in movie_rows if str(row[0]) not in existing_tconsts
    ]
    skipped_existing = len(movie_rows) - len(pending_tconsts)
    if limit is not None:
        pending_tconsts = pending_tconsts[:limit]

    newly_processed = 0
    http_errors = 0

    own_wd_client = (
        None
        if wikidata_client is not None
        else httpx.Client(timeout=float(settings.REQUEST_TIMEOUT))
    )
    own_wiki_client = (
        None
        if wiki_client is not None
        else httpx.Client(timeout=float(settings.REQUEST_TIMEOUT))
    )
    active_wd_client = wikidata_client or own_wd_client
    active_wiki_client = wiki_client or own_wiki_client

    try:
        for idx in range(0, len(pending_tconsts), effective_batch_size):
            batch = pending_tconsts[idx : idx + effective_batch_size]
            try:
                records = fetch_wikidata_batch(
                    batch,
                    client=active_wd_client,
                    sleep_seconds=effective_sleep,
                )
            except httpx.HTTPError as exc:
                http_errors += 1
                logger.error("Wikidata batch failed (size=%d): %s", len(batch), exc)
                continue

            record_by_tconst: dict[str, WikiMovieRecord] = {}
            for rec in records:
                as_of = _compute_as_of_date(year_by_tconst.get(rec.tconst))
                updated = rec.model_copy(update={"as_of_date": as_of})
                if fetch_wikipedia:
                    updated, had_err = _enrich_with_wikipedia(
                        updated, as_of, active_wiki_client
                    )
                    if had_err:
                        http_errors += 1
                record_by_tconst[updated.tconst] = updated

            # Persist a placeholder for queried tconsts absent from Wikidata so resume skips them.
            batch_to_save: list[WikiMovieRecord] = []
            for tconst in batch:
                if tconst in record_by_tconst:
                    batch_to_save.append(record_by_tconst[tconst])
                else:
                    batch_to_save.append(
                        WikiMovieRecord(
                            tconst=tconst,
                            as_of_date=_compute_as_of_date(year_by_tconst.get(tconst)),
                        )
                    )

            upsert_wiki_records(db_conn, batch_to_save)
            newly_processed += len(batch_to_save)
            logger.info(
                "Batch progress: %d/%d pending movies processed "
                "(found_wikidata=%d, http_errors=%d)",
                newly_processed,
                len(pending_tconsts),
                len(record_by_tconst),
                http_errors,
            )
    finally:
        if own_wd_client is not None:
            own_wd_client.close()
        if own_wiki_client is not None:
            own_wiki_client.close()

    stats = _compute_acquisition_stats(
        db_conn,
        total_tconst=len(movie_rows),
        skipped_existing=skipped_existing,
        newly_processed=newly_processed,
        http_errors=http_errors,
    )

    out_path = report_path or (settings.REPORTS_DIR / "acquisition_stats.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Batch crawl finished: %s", stats)
    return stats


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.batch_runner."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run Wikidata + Wikipedia batch crawler")
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--sample-parquet", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--sleep-seconds", type=float, default=settings.CRAWL_SLEEP_SECONDS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-wikipedia", action="store_true")
    args = parser.parse_args()

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    try:
        stats = run_full_batch_crawl(
            db_conn=conn,
            report_path=args.report_path,
            batch_size=args.batch_size,
            sleep_seconds=args.sleep_seconds,
            min_year=args.min_year,
            min_votes=args.min_votes,
            fetch_wikipedia=not args.skip_wikipedia,
            sample_parquet=args.sample_parquet,
            limit=args.limit,
        )
        logger.info("Acquisition stats saved: %s", stats)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
