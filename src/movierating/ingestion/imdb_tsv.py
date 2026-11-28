"""Tai va nap IMDb Non-Commercial Datasets (.tsv.gz) vao DB (Owner: TV1)."""

import argparse
from pathlib import Path
from typing import Any

IMDB_DATASET_FILES: tuple[str, ...] = (
    "title.basics.tsv.gz",
    "title.ratings.tsv.gz",
    "title.principals.tsv.gz",
    "name.basics.tsv.gz",
)


def download_imdb_tsv(target_dir: Path) -> list[Path]:
    """Tai 4 file .tsv.gz tu https://datasets.imdbws.com/ bang httpx streaming."""
    raise NotImplementedError("TODO(TV1): Cai dat download_imdb_tsv")


def ingest_imdb_to_db(
    raw_dir: Path,
    db_conn: Any,
    min_year: int = 2015,
    export_sample: int | None = None,
) -> dict[str, int]:
    """Doc .tsv.gz bang DuckDB, loc titleType='movie' & startYear>=min_year va nap vao DB."""
    raise NotImplementedError("TODO(TV1): Cai dat ingest_imdb_to_db")


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.imdb_tsv --min-year 2015."""
    parser = argparse.ArgumentParser(description="Ingest IMDb Non-Commercial TSV datasets")
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--export-sample", type=int, default=1000)
    args = parser.parse_args()
    raise NotImplementedError(
        f"TODO(TV1): Ket noi download_imdb_tsv + ingest_imdb_to_db (args={args})"
    )


if __name__ == "__main__":
    main()
