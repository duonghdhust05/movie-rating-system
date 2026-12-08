"""IMDb title.akas.tsv.gz Bronze connector (ADR-0001 multi-source extension - Owner: TV1).

Cung cap tin hieu pham vi phat hanh quoc te (so khu vuc, ngon ngu, thi truong chinh)
duoc nap truc tiep vao bang Bronze `source_enrichment_raw` voi `supports_as_of = FALSE`.
"""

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

IMDB_AKAS_FILENAME = "title.akas.tsv.gz"
IMDB_AKAS_SOURCE_NAME = "imdb_akas"


def download_imdb_akas(
    target_dir: Path,
    *,
    overwrite: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Tai file title.akas.tsv.gz tu https://datasets.imdbws.com/ bang httpx streaming."""
    target_dir.mkdir(parents=True, exist_ok=True)
    dest = target_dir / IMDB_AKAS_FILENAME
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        logger.info("Skipping existing IMDb AKAs TSV file: %s", dest)
        return dest

    url = f"{IMDB_DATASET_BASE_URL}/{IMDB_AKAS_FILENAME}"
    timeout = max(float(settings.REQUEST_TIMEOUT), 180.0)
    logger.info("Downloading %s -> %s", url, dest)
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


def ingest_imdb_akas_to_bronze(
    akas_path: Path,
    db_conn: Any,
    *,
    snapshot_date: date | None = None,
) -> dict[str, int]:
    """Tong hop title.akas.tsv.gz bang DuckDB va nap vao Bronze `source_enrichment_raw`.

    - Chi giu cac `titleId` ton tai trong `movies_raw` de gon bo nho va nhanh.
    - Gan trung thuc `supports_as_of = FALSE` vi file TSV la snapshot hien tai (ADR-0001).
    - Idempotent theo khoa chinh `(source_name, source_record_id, as_of_date)`.
    """
    if not akas_path.is_file():
        raise FileNotFoundError(f"Missing IMDb AKAs TSV file: {akas_path}")

    snap_date = snapshot_date or date.today()
    ensure_schema(db_conn)
    read_tsv_opts = "delim='\t', header=true, nullstr='\\N', quote='', escape='', all_varchar=true"

    db_conn.execute(
        f"""
        INSERT OR REPLACE INTO source_enrichment_raw (
            source_name,
            source_record_id,
            tconst_hint,
            title,
            release_year,
            as_of_date,
            supports_as_of,
            payload_json
        )
        WITH agg AS (
            SELECT
                a.titleId AS tconst,
                MAX(m.primary_title) AS title,
                MAX(m.start_year) AS release_year,
                COUNT(*) AS akas_num_titles,
                COUNT(DISTINCT CASE
                    WHEN a.region IS NOT NULL AND a.region != '' THEN a.region
                END) AS akas_num_regions,
                COUNT(DISTINCT CASE
                    WHEN a.language IS NOT NULL AND a.language != '' THEN a.language
                END) AS akas_num_languages,
                MAX(CASE WHEN a.region = 'US' THEN 1 ELSE 0 END) AS akas_has_us,
                MAX(CASE WHEN a.region = 'GB' THEN 1 ELSE 0 END) AS akas_has_gb,
                MAX(CASE WHEN a.region = 'JP' THEN 1 ELSE 0 END) AS akas_has_jp,
                MAX(CASE WHEN a.region = 'IN' THEN 1 ELSE 0 END) AS akas_has_in,
                MAX(CASE WHEN a.region = 'FR' THEN 1 ELSE 0 END) AS akas_has_fr,
                MAX(CASE
                    WHEN a.types IS NOT NULL AND CONTAINS(LOWER(a.types), 'festival') THEN 1
                    ELSE 0
                END) AS akas_has_festival
            FROM read_csv(?, {read_tsv_opts}) AS a
            INNER JOIN movies_raw AS m ON a.titleId = m.tconst
            GROUP BY a.titleId
        )
        SELECT
            ? AS source_name,
            tconst AS source_record_id,
            tconst AS tconst_hint,
            title,
            release_year,
            CAST(? AS DATE) AS as_of_date,
            FALSE AS supports_as_of,
            TO_JSON({{
                'akas_num_titles': akas_num_titles,
                'akas_num_regions': akas_num_regions,
                'akas_num_languages': akas_num_languages,
                'akas_has_us': akas_has_us,
                'akas_has_gb': akas_has_gb,
                'akas_has_jp': akas_has_jp,
                'akas_has_in': akas_has_in,
                'akas_has_fr': akas_has_fr,
                'akas_has_festival': akas_has_festival
            }}) AS payload_json
        FROM agg
        """,
        [str(akas_path), IMDB_AKAS_SOURCE_NAME, snap_date.isoformat()],
    )

    stored = db_conn.execute(
        """
        SELECT COUNT(*)
        FROM source_enrichment_raw
        WHERE source_name = ? AND as_of_date = CAST(? AS DATE)
        """,
        [IMDB_AKAS_SOURCE_NAME, snap_date.isoformat()],
    ).fetchone()
    total_movies = db_conn.execute("SELECT COUNT(*) FROM movies_raw").fetchone()
    counts = {
        "movies_raw": int(total_movies[0]) if total_movies else 0,
        "imdb_akas_bronze_rows": int(stored[0]) if stored else 0,
    }
    logger.info("IMDb AKAs Bronze ingestion completed: %s", counts)
    return counts


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.imdb_akas."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest IMDb title.akas.tsv.gz into Bronze table")
    parser.add_argument("--raw-dir", type=Path, default=settings.RAW_DIR)
    parser.add_argument("--db-url", type=str, default=None)
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    init_db(args.db_url)
    akas_path = (
        args.raw_dir / IMDB_AKAS_FILENAME
        if args.skip_download
        else download_imdb_akas(args.raw_dir)
    )
    conn = get_connection(args.db_url)
    try:
        counts = ingest_imdb_akas_to_bronze(akas_path, conn)
        logger.info("Finished IMDb AKAs Bronze pipeline: %s", counts)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
