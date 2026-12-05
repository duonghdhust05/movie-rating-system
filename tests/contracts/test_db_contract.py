"""Tier 2 Contract Tests: DuckDB 6-table Raw Data Contract & mandatory columns."""

from datetime import date
from pathlib import Path

import duckdb
import pytest

from movierating.schemas import SourceEnrichmentRecord
from movierating.storage.db import get_connection, init_db, upsert_source_records

pytestmark = pytest.mark.contract

EXPECTED_TABLE_COLUMNS: dict[str, set[str]] = {
    "movies_raw": {
        "tconst",
        "primary_title",
        "original_title",
        "start_year",
        "runtime_minutes",
        "genres",
    },
    "people_raw": {"nconst", "primary_name", "birth_year", "primary_profession"},
    "credits_raw": {"tconst", "nconst", "ordering", "category"},
    "rating_snapshots": {"tconst", "snapshot_date", "average_rating", "num_votes"},
    "wiki_revisions": {
        "tconst",
        "wikidata_id",
        "enwiki_title",
        "as_of_date",
        "rev_id",
        "budget_raw",
        "budget_amount",
        "budget_currency",
        "countries",
        "production_companies",
        "plot_summary",
        "infobox_json",
        "data_source",
    },
    "source_enrichment_raw": {
        "source_name",
        "source_record_id",
        "tconst_hint",
        "title",
        "release_year",
        "as_of_date",
        "supports_as_of",
        "payload_json",
        "fetched_at",
    },
    "predictions": {
        "prediction_id",
        "tconst",
        "query_title",
        "model_version",
        "predicted_at",
        "as_of_date",
        "y_hat",
        "ci_lower",
        "ci_upper",
        "explanation_json",
        "data_source",
    },
}


def test_init_db_creates_all_seven_contract_tables(tmp_path: Path) -> None:
    db_url = f"duckdb:///{tmp_path / 'nested' / 'movierating.duckdb'}"
    init_db(db_url)

    conn = get_connection(db_url)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
    finally:
        conn.close()

    assert tables == set(EXPECTED_TABLE_COLUMNS)


def test_contract_tables_have_required_columns(tmp_path: Path) -> None:
    db_url = f"duckdb:///{tmp_path / 'schema_check.duckdb'}"
    init_db(db_url)

    conn = get_connection(db_url)
    try:
        for table_name, required_cols in EXPECTED_TABLE_COLUMNS.items():
            actual_cols = {
                row[0]
                for row in conn.execute(
                    """
                    SELECT column_name
                    FROM information_schema.columns
                    WHERE table_schema = 'main' AND table_name = ?
                    """,
                    [table_name],
                ).fetchall()
            }
            assert required_cols <= actual_cols, (
                f"Table '{table_name}' missing contract columns: {required_cols - actual_cols}"
            )
    finally:
        conn.close()


def test_bronze_source_enrichment_accepts_idless_records_idempotently() -> None:
    """[CONTRACT-04][Bronze-MultiSource] Persist ID-less source records without overwriting."""
    conn = duckdb.connect(":memory:")
    try:
        rec_a = SourceEnrichmentRecord(
            source_name="omdb_archive",
            source_record_id="omdb-001",
            tconst_hint=None,
            title="Dune",
            release_year=2021,
            as_of_date=date(2021, 10, 22),
            supports_as_of=True,
            payload={"budget_raw": "$165 million", "mpaa": "PG-13"},
        )
        rec_b = SourceEnrichmentRecord(
            source_name="tmdb_fallback",
            source_record_id="tmdb-438631",
            tconst_hint="tt1160419",
            title="Dune",
            release_year=2021,
            as_of_date=date(2021, 10, 22),
            supports_as_of=False,
            payload={"budget_amount": 165_000_000.0},
        )
        assert upsert_source_records(conn, [rec_a, rec_b]) == 2
        # Re-upsert same composite key must remain idempotent (still 2 rows)
        assert upsert_source_records(conn, [rec_a]) == 1
        rows = conn.execute(
            "SELECT source_name, tconst_hint, supports_as_of "
            "FROM source_enrichment_raw ORDER BY source_name"
        ).fetchall()
        assert rows == [
            ("omdb_archive", None, True),
            ("tmdb_fallback", "tt1160419", False),
        ]
    finally:
        conn.close()
