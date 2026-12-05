"""Tier 2 Contract Tests: DuckDB 6-table Raw Data Contract & mandatory columns."""

from pathlib import Path

import pytest

from movierating.storage.db import get_connection, init_db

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


def test_init_db_creates_all_six_contract_tables(tmp_path: Path) -> None:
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
