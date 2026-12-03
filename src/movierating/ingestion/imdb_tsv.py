"""Tai va nap IMDb Non-Commercial Datasets (.tsv.gz) vao DB (Owner: TV1)."""

import argparse
import logging
from datetime import date
from pathlib import Path
from typing import Any

import httpx

from movierating.config import settings
from movierating.storage.db import ensure_schema, get_connection, init_db

logger = logging.getLogger(__name__)

IMDB_DATASET_BASE_URL = "https://datasets.imdbws.com"
IMDB_DATASET_FILES: tuple[str, ...] = (
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.principals.tsv.gz",
    "name.basics.tsv.gz",
)
ALLOWED_CREDIT_CATEGORIES: tuple[str, ...] = ("director", "actor", "actress", "writer")


def _stream_file(client: httpx.Client, url: str, dest: Path) -> None:
    """Download a single URL to dest atomically via a .part temporary file."""
    tmp_path = dest.with_name(f"{dest.name}.part")
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as fh:
                for chunk in response.iter_bytes(chunk_size=65_536):
                    if chunk:
                        fh.write(chunk)
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def download_imdb_tsv(
    target_dir: Path,
    *,
    overwrite: bool = False,
    client: httpx.Client | None = None,
) -> list[Path]:
    """Tai 4 file .tsv.gz tu https://datasets.imdbws.com/ bang httpx streaming."""
    target_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []
    timeout = max(float(settings.REQUEST_TIMEOUT), 120.0)

    def _run(http_client: httpx.Client) -> None:
        for filename in IMDB_DATASET_FILES:
            dest = target_dir / filename
            if dest.exists() and dest.stat().st_size > 0 and not overwrite:
                logger.info("Skipping existing IMDb TSV file: %s", dest)
                downloaded.append(dest)
                continue
            url = f"{IMDB_DATASET_BASE_URL}/{filename}"
            logger.info("Downloading %s -> %s", url, dest)
            _stream_file(http_client, url, dest)
            downloaded.append(dest)

    if client is not None:
        _run(client)
    else:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": settings.WIKIDATA_USER_AGENT},
        ) as owned_client:
            _run(owned_client)

    return downloaded


def _validate_raw_files(raw_dir: Path) -> dict[str, Path]:
    """Verify all 4 IMDb .tsv.gz files exist before starting ingestion."""
    paths: dict[str, Path] = {}
    for filename in IMDB_DATASET_FILES:
        file_path = raw_dir / filename
        if not file_path.is_file():
            raise FileNotFoundError(f"Missing required IMDb TSV file: {file_path}")
        paths[filename] = file_path
    return paths


def _table_count(db_conn: Any, sql: str, params: list[Any] | None = None) -> int:
    row = db_conn.execute(sql, params or []).fetchone()
    return int(row[0]) if row else 0


def ingest_imdb_to_db(
    raw_dir: Path,
    db_conn: Any,
    min_year: int = 2015,
    export_sample: int | None = None,
    *,
    snapshot_date: date | None = None,
    sample_dir: Path | None = None,
) -> dict[str, int]:
    """Doc .tsv.gz bang DuckDB, loc titleType='movie' & startYear>=min_year va nap vao DB."""
    if min_year < 1888:
        raise ValueError(f"min_year must be >= 1888, got {min_year}")
    if export_sample is not None and export_sample < 0:
        raise ValueError(f"export_sample must be >= 0 or None, got {export_sample}")

    files = _validate_raw_files(raw_dir)
    snap_date = snapshot_date or date.today()
    ensure_schema(db_conn)

    read_tsv_opts = (
        "delim='\t', header=true, nullstr='\\N', quote='', escape='', all_varchar=true"
    )

    # Stage filtered movies first so downstream tables only ingest relevant records.
    db_conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE tmp_filtered_movies AS
        SELECT
            tconst,
            primaryTitle AS primary_title,
            originalTitle AS original_title,
            TRY_CAST(startYear AS INTEGER) AS start_year,
            TRY_CAST(runtimeMinutes AS INTEGER) AS runtime_minutes,
            genres
        FROM read_csv(?, {read_tsv_opts})
        WHERE titleType = 'movie'
          AND TRY_CAST(isAdult AS INTEGER) = 0
          AND TRY_CAST(startYear AS INTEGER) >= ?
          AND tconst IS NOT NULL
          AND primaryTitle IS NOT NULL
        """,
        [str(files["title.basics.tsv.gz"]), min_year],
    )

    db_conn.execute(
        """
        INSERT OR REPLACE INTO movies_raw
        SELECT tconst, primary_title, original_title, start_year, runtime_minutes, genres
        FROM tmp_filtered_movies
        """
    )

    categories_sql = ", ".join(f"'{cat}'" for cat in ALLOWED_CREDIT_CATEGORIES)
    db_conn.execute(
        f"""
        CREATE OR REPLACE TEMP TABLE tmp_filtered_credits AS
        SELECT
            p.tconst,
            p.nconst,
            TRY_CAST(p.ordering AS INTEGER) AS ordering,
            p.category
        FROM read_csv(?, {read_tsv_opts}) AS p
        INNER JOIN tmp_filtered_movies AS m ON p.tconst = m.tconst
        WHERE p.category IN ({categories_sql})
          AND p.nconst IS NOT NULL
        """,
        [str(files["title.principals.tsv.gz"])],
    )

    db_conn.execute(
        """
        DELETE FROM credits_raw
        WHERE tconst IN (SELECT tconst FROM tmp_filtered_movies)
        """
    )
    db_conn.execute(
        """
        INSERT INTO credits_raw (tconst, nconst, ordering, category)
        SELECT tconst, nconst, ordering, category
        FROM tmp_filtered_credits
        """
    )

    db_conn.execute(
        f"""
        INSERT OR REPLACE INTO people_raw
        SELECT
            n.nconst,
            n.primaryName AS primary_name,
            TRY_CAST(n.birthYear AS INTEGER) AS birth_year,
            n.primaryProfession AS primary_profession
        FROM read_csv(?, {read_tsv_opts}) AS n
        INNER JOIN (SELECT DISTINCT nconst FROM tmp_filtered_credits) AS c
            ON n.nconst = c.nconst
        WHERE n.primaryName IS NOT NULL
        """,
        [str(files["name.basics.tsv.gz"])],
    )

    db_conn.execute(
        f"""
        INSERT OR REPLACE INTO rating_snapshots
        SELECT
            r.tconst,
            CAST(? AS DATE) AS snapshot_date,
            TRY_CAST(r.averageRating AS DOUBLE) AS average_rating,
            TRY_CAST(r.numVotes AS INTEGER) AS num_votes
        FROM read_csv(?, {read_tsv_opts}) AS r
        INNER JOIN tmp_filtered_movies AS m ON r.tconst = m.tconst
        WHERE TRY_CAST(r.averageRating AS DOUBLE) IS NOT NULL
          AND TRY_CAST(r.numVotes AS INTEGER) IS NOT NULL
        """,
        [snap_date.isoformat(), str(files["title.ratings.tsv.gz"])],
    )

    sample_exported = 0
    if export_sample and export_sample > 0:
        out_dir = sample_dir or settings.SAMPLE_DIR
        out_dir.mkdir(parents=True, exist_ok=True)
        sample_path = out_dir / f"sample_{export_sample}.parquet"
        db_conn.execute(
            """
            CREATE OR REPLACE TEMP TABLE tmp_sample_export AS
            SELECT
                m.tconst,
                m.primary_title,
                m.original_title,
                m.start_year,
                m.runtime_minutes,
                m.genres,
                r.average_rating,
                r.num_votes,
                r.snapshot_date
            FROM movies_raw AS m
            LEFT JOIN rating_snapshots AS r
                ON m.tconst = r.tconst AND r.snapshot_date = CAST(? AS DATE)
            WHERE m.start_year >= ?
            ORDER BY COALESCE(r.num_votes, 0) DESC, m.tconst ASC
            LIMIT ?
            """,
            [snap_date.isoformat(), min_year, export_sample],
        )
        escaped_path = str(sample_path).replace("'", "''")
        db_conn.execute(f"COPY tmp_sample_export TO '{escaped_path}' (FORMAT PARQUET)")
        sample_exported = _table_count(db_conn, "SELECT COUNT(*) FROM tmp_sample_export")

    counts = {
        "movies_raw": _table_count(db_conn, "SELECT COUNT(*) FROM movies_raw"),
        "people_raw": _table_count(db_conn, "SELECT COUNT(*) FROM people_raw"),
        "credits_raw": _table_count(db_conn, "SELECT COUNT(*) FROM credits_raw"),
        "rating_snapshots": _table_count(
            db_conn,
            "SELECT COUNT(*) FROM rating_snapshots WHERE snapshot_date = CAST(? AS DATE)",
            [snap_date.isoformat()],
        ),
        "sample_exported": sample_exported,
    }
    logger.info("IMDb ingestion completed: %s", counts)
    return counts


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.imdb_tsv --min-year 2015."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest IMDb Non-Commercial TSV datasets")
    parser.add_argument("--raw-dir", type=Path, default=settings.RAW_DIR)
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--export-sample", type=int, default=1000)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    init_db(args.db_url)
    if not args.skip_download:
        download_imdb_tsv(args.raw_dir)

    conn = get_connection(args.db_url)
    try:
        counts = ingest_imdb_to_db(
            raw_dir=args.raw_dir,
            db_conn=conn,
            min_year=args.min_year,
            export_sample=args.export_sample,
        )
        logger.info("Finished IMDb TSV pipeline: %s", counts)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
