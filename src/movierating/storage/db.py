"""Khoi tao schema 6 bang theo Raw Data Contract (Owner: TV1)."""

from typing import Any

from movierating.config import settings

SCHEMA_SQL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS movies_raw (
        tconst VARCHAR PRIMARY KEY,
        primary_title VARCHAR NOT NULL,
        original_title VARCHAR,
        start_year INTEGER,
        runtime_minutes INTEGER,
        genres VARCHAR
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS people_raw (
        nconst VARCHAR PRIMARY KEY,
        primary_name VARCHAR NOT NULL,
        birth_year INTEGER,
        primary_profession VARCHAR
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS credits_raw (
        tconst VARCHAR NOT NULL,
        nconst VARCHAR NOT NULL,
        ordering INTEGER,
        category VARCHAR
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS rating_snapshots (
        tconst VARCHAR NOT NULL,
        snapshot_date DATE NOT NULL,
        average_rating DOUBLE,
        num_votes INTEGER,
        PRIMARY KEY (tconst, snapshot_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS wiki_revisions (
        tconst VARCHAR PRIMARY KEY,
        wikidata_id VARCHAR,
        enwiki_title VARCHAR,
        as_of_date DATE,
        rev_id BIGINT,
        budget_raw VARCHAR,
        budget_amount DOUBLE,
        budget_currency VARCHAR,
        countries VARCHAR,
        production_companies VARCHAR,
        plot_summary VARCHAR,
        infobox_json VARCHAR,
        data_source VARCHAR DEFAULT 'wikidata_wikipedia'
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS predictions (
        prediction_id VARCHAR PRIMARY KEY,
        tconst VARCHAR,
        query_title VARCHAR NOT NULL,
        model_version VARCHAR NOT NULL,
        predicted_at TIMESTAMP NOT NULL,
        as_of_date DATE NOT NULL,
        y_hat DOUBLE NOT NULL,
        ci_lower DOUBLE NOT NULL,
        ci_upper DOUBLE NOT NULL,
        explanation_json VARCHAR,
        data_source VARCHAR
    );
    """,
)


def get_connection(db_url: str | None = None) -> Any:
    """Tra ve ket noi DuckDB/PostgreSQL tu DATABASE_URL."""
    url = db_url or settings.DATABASE_URL
    raise NotImplementedError(f"TODO(TV1): Cai dat get_connection cho '{url}'")


def init_db(db_url: str | None = None) -> None:
    """Chay cac cau lenh CREATE TABLE IF NOT EXISTS theo Raw Data Contract."""
    _ = db_url or settings.DATABASE_URL
    raise NotImplementedError("TODO(TV1): Thuc thi SCHEMA_SQL_STATEMENTS trong init_db")
