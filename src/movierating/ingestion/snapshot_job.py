"""Job cap nhat dinh ky bang rating_snapshots de theo doi phim moi (Owner: TV1)."""

import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from movierating.config import settings
from movierating.ingestion.imdb_tsv import IMDB_DATASET_BASE_URL, _stream_file
from movierating.storage.db import ensure_schema, get_connection, init_db

logger = logging.getLogger(__name__)

RATINGS_FILENAME = "title.ratings.tsv.gz"


def _download_ratings_tsv(
    raw_dir: Path,
    client: httpx.Client | None,
) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / RATINGS_FILENAME
    url = f"{IMDB_DATASET_BASE_URL}/{RATINGS_FILENAME}"
    timeout = max(float(settings.REQUEST_TIMEOUT), 120.0)

    if client is not None:
        _stream_file(client, url, dest)
    else:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": settings.WIKIDATA_USER_AGENT},
        ) as owned_client:
            _stream_file(owned_client, url, dest)
    return dest


def run_rating_snapshot_job(
    db_conn: Any,
    *,
    raw_dir: Path | None = None,
    snapshot_date: date | None = None,
    client: httpx.Client | None = None,
    download: bool = True,
) -> int:
    """Tai title.ratings.tsv.gz moi nhat va noi them dong snapshot theo ngay hien tai."""
    ensure_schema(db_conn)
    tracked = db_conn.execute(
        "SELECT DISTINCT tconst FROM predictions WHERE tconst IS NOT NULL"
    ).fetchall()
    if not tracked:
        logger.info("No predicted tconst rows found in predictions table; skipping snapshot job.")
        return 0

    target_dir = raw_dir or settings.RAW_DIR
    ratings_path = (
        _download_ratings_tsv(target_dir, client=client)
        if download
        else target_dir / RATINGS_FILENAME
    )
    if not ratings_path.is_file():
        raise FileNotFoundError(f"Missing IMDb ratings TSV file: {ratings_path}")

    snap_date = snapshot_date or date.today()
    read_tsv_opts = "delim='\t', header=true, nullstr='\\N', quote='', escape='', all_varchar=true"
    db_conn.execute(
        f"""
        INSERT OR REPLACE INTO rating_snapshots
        SELECT
            r.tconst,
            CAST(? AS DATE) AS snapshot_date,
            TRY_CAST(r.averageRating AS DOUBLE) AS average_rating,
            TRY_CAST(r.numVotes AS INTEGER) AS num_votes
        FROM read_csv(?, {read_tsv_opts}) AS r
        INNER JOIN (
            SELECT DISTINCT tconst FROM predictions WHERE tconst IS NOT NULL
        ) AS p ON r.tconst = p.tconst
        WHERE TRY_CAST(r.averageRating AS DOUBLE) IS NOT NULL
          AND TRY_CAST(r.numVotes AS INTEGER) IS NOT NULL
        """,
        [snap_date.isoformat(), str(ratings_path)],
    )

    row = db_conn.execute(
        """
        SELECT COUNT(*)
        FROM rating_snapshots
        WHERE snapshot_date = CAST(? AS DATE)
          AND tconst IN (SELECT DISTINCT tconst FROM predictions WHERE tconst IS NOT NULL)
        """,
        [snap_date.isoformat()],
    ).fetchone()
    inserted = int(row[0]) if row else 0
    logger.info("Updated %d rating snapshot rows for date=%s", inserted, snap_date.isoformat())
    return inserted


def main() -> None:
    """CLI defaults to web refresh; legacy TSV mode requires an explicit choice."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Update rating_snapshots for tracked movies")
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--source", choices=("web", "tsv"), default=None)
    parser.add_argument("--no-download", action="store_true", help="Legacy local TSV mode")
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--interactive-verification", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--interval-days", type=int, default=1)
    args = parser.parse_args()

    source = args.source or ("tsv" if args.no_download else "web")
    if source == "web":
        if args.no_download:
            parser.error("--no-download applies only to legacy TSV mode")
        if not args.authorized:
            parser.error("Web refresh requires --authorized")
        if args.interactive_verification and not args.visible:
            parser.error("Interactive verification requires --visible")
        from movierating.ingestion.imdb_web_refresh import run_web_snapshot_job

        conn = get_connection(args.db_url)
        try:
            report = run_web_snapshot_job(
                conn,
                authorized=True,
                limit=args.limit,
                interval_days=args.interval_days,
                raw_dir=args.raw_dir,
                headless=not args.visible,
                interactive_verification=args.interactive_verification,
            )
            logger.info("Web snapshot report: %s", report)
        finally:
            conn.close()
        if report["status"] not in {"ok", "no_due"}:
            raise SystemExit(2)
        return

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    try:
        updated = run_rating_snapshot_job(
            conn,
            raw_dir=args.raw_dir,
            download=not args.no_download,
        )
        logger.info("Snapshot job updated %d rows", updated)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
