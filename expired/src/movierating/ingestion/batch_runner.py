"""Full batch crawler runner co per-source checkpoint/resume & Bronze persistence (TV1)."""

import argparse
import json
import logging
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import httpx

from movierating.config import settings
from movierating.ingestion.pipeline import (
    EnrichmentPipeline,
    MovieQuery,
    build_default_pipeline,
)
from movierating.schemas import SourceEnrichmentRecord, WikiMovieRecord
from movierating.storage.db import (
    DuckDBMovieRepository,
    MovieRepository,
    get_connection,
    init_db,
)

logger = logging.getLogger(__name__)


def _compute_as_of_date(start_year: int | None) -> date:
    today = date.today()
    if start_year is None:
        base_date = today
    else:
        base_date = min(date(int(start_year), 12, 31), today)
    return base_date + timedelta(days=settings.PREDICTION_OFFSET_DAYS)


def _persist_batch_outputs(
    repo: MovieRepository,
    queries: list[MovieQuery],
    record_by_tconst: dict[str, WikiMovieRecord],
    source_records: list[SourceEnrichmentRecord],
    source_name: str | None,
) -> int:
    """Persist Bronze source records + backward-compatible reconciled wiki_revisions."""
    bronze_to_save = list(source_records)
    if source_name is not None:
        recorded_tconsts = {rec.tconst_hint for rec in bronze_to_save if rec.tconst_hint}
        for q in queries:
            if q.tconst and q.tconst not in recorded_tconsts:
                bronze_to_save.append(
                    SourceEnrichmentRecord(
                        source_name=source_name,
                        source_record_id=q.tconst,
                        tconst_hint=q.tconst,
                        title=q.title,
                        release_year=q.release_year,
                        as_of_date=q.as_of_date,
                        supports_as_of=False,
                        payload={},
                    )
                )
    if bronze_to_save and hasattr(repo, "save_source_records"):
        repo.save_source_records(bronze_to_save)

    if source_name is None:
        batch_to_save = [
            record_by_tconst.get(q.tconst or "")
            or WikiMovieRecord(tconst=q.tconst or "", as_of_date=q.as_of_date)
            for q in queries
        ]
    else:
        batch_to_save = [
            record_by_tconst[q.tconst] for q in queries if q.tconst and q.tconst in record_by_tconst
        ]
    if batch_to_save:
        repo.save_wiki_records(batch_to_save)
    return len(queries)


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
    pipeline: EnrichmentPipeline | None = None,
    repository: MovieRepository | None = None,
    source_name: str | None = None,
) -> dict[str, Any]:
    """Chay crawl hang loat (ho tro checkpoint/backfill rieng theo source_name) va xuat thong ke."""
    effective_min_year = min_year if min_year is not None else settings.MIN_RELEASE_YEAR
    effective_batch_size = batch_size if batch_size is not None else settings.BATCH_SIZE
    effective_sleep = sleep_seconds if sleep_seconds is not None else settings.CRAWL_SLEEP_SECONDS
    if effective_batch_size <= 0:
        raise ValueError(f"batch_size must be > 0, got {effective_batch_size}")
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0, got {limit}")
    if min_votes is not None and min_votes < 0:
        raise ValueError(f"min_votes must be >= 0, got {min_votes}")

    repo: MovieRepository = repository or DuckDBMovieRepository(db_conn)
    pending, total_tconst, skipped_existing = repo.list_pending_movies(
        min_year=effective_min_year,
        min_votes=min_votes,
        sample_parquet=sample_parquet,
        source_name=source_name,
    )
    if limit is not None:
        pending = pending[:limit]

    own_wd_client = (
        None
        if pipeline is not None or wikidata_client is not None
        else httpx.Client(timeout=float(settings.REQUEST_TIMEOUT))
    )
    own_wiki_client = (
        None
        if pipeline is not None or wiki_client is not None
        else httpx.Client(timeout=float(settings.REQUEST_TIMEOUT))
    )
    active_pipeline = pipeline or build_default_pipeline(
        wikidata_client=wikidata_client or own_wd_client,
        wiki_client=wiki_client or own_wiki_client,
        sleep_seconds=effective_sleep,
        fetch_wikipedia=fetch_wikipedia,
    )

    newly_processed = 0
    http_errors = 0
    errors_by_source: dict[str, int] = {}

    try:
        for idx in range(0, len(pending), effective_batch_size):
            batch = pending[idx : idx + effective_batch_size]
            queries = [
                MovieQuery(
                    tconst=item.tconst,
                    release_year=item.start_year,
                    as_of_date=_compute_as_of_date(item.start_year),
                )
                for item in batch
            ]
            record_by_tconst, batch_http_errors = active_pipeline.enrich_batch(queries)
            http_errors += batch_http_errors
            for src, cnt in active_pipeline.last_errors_by_source.items():
                errors_by_source[src] = errors_by_source.get(src, 0) + cnt

            newly_processed += _persist_batch_outputs(
                repo,
                queries,
                record_by_tconst,
                active_pipeline.last_source_records,
                source_name,
            )
            logger.info(
                "Batch progress: %d/%d pending movies processed (found=%d, http_errors=%d)",
                newly_processed,
                len(pending),
                len(record_by_tconst),
                http_errors,
            )
    finally:
        if own_wd_client is not None:
            own_wd_client.close()
        if own_wiki_client is not None:
            own_wiki_client.close()

    stats = repo.get_acquisition_stats(
        total_tconst=total_tconst,
        skipped_existing=skipped_existing,
        newly_processed=newly_processed,
        http_errors=http_errors,
        errors_by_source=errors_by_source,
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
    parser = argparse.ArgumentParser(description="Run multi-source movie batch crawler")
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--sample-parquet", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=settings.BATCH_SIZE)
    parser.add_argument("--sleep-seconds", type=float, default=settings.CRAWL_SLEEP_SECONDS)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-wikipedia", action="store_true")
    parser.add_argument("--source-name", type=str, default=None)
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
            source_name=args.source_name,
        )
        logger.info("Acquisition stats saved: %s", stats)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
