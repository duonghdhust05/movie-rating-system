"""Khoi tao schema 6 bang theo Raw Data Contract (Owner: TV1)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import duckdb

from movierating.config import settings

if TYPE_CHECKING:
    from movierating.schemas import WikiMovieRecord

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


def _resolve_duckdb_path(db_url: str) -> str:
    """Resolve a DuckDB file path or ':memory:' from a DATABASE_URL string."""
    url = db_url.strip()
    if not url:
        raise ValueError("DATABASE_URL cannot be empty.")

    if url.startswith("duckdb:///"):
        db_path = url.removeprefix("duckdb:///")
    elif url.startswith("duckdb://"):
        db_path = url.removeprefix("duckdb://")
    elif "://" in url:
        scheme = url.split("://", 1)[0]
        raise ValueError(
            f"Unsupported database scheme '{scheme}' for local DuckDB backend: {url}"
        )
    else:
        db_path = url

    if not db_path:
        raise ValueError(f"Missing database path in DATABASE_URL: {db_url}")

    if db_path != ":memory:":
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    return db_path


def get_connection(db_url: str | None = None) -> duckdb.DuckDBPyConnection:
    """Tra ve ket noi DuckDB tu DATABASE_URL."""
    url = db_url if db_url is not None else settings.DATABASE_URL
    db_path = _resolve_duckdb_path(url)
    return duckdb.connect(db_path)


def init_db(db_url: str | None = None) -> None:
    """Chay cac cau lenh CREATE TABLE IF NOT EXISTS theo Raw Data Contract."""
    conn: Any = get_connection(db_url)
    try:
        for stmt in SCHEMA_SQL_STATEMENTS:
            conn.execute(stmt)
    finally:
        conn.close()


def ensure_schema(db_conn: Any) -> None:
    """Dam bao ca 6 bang contract da ton tai tren ket noi hien tai."""
    for stmt in SCHEMA_SQL_STATEMENTS:
        db_conn.execute(stmt)


def upsert_wiki_records(db_conn: Any, records: Sequence["WikiMovieRecord"]) -> int:
    """Luu danh sach WikiMovieRecord vao bang wiki_revisions theo dang idempotent."""
    if not records:
        return 0
    ensure_schema(db_conn)
    rows = [
        (
            rec.tconst,
            rec.wikidata_id,
            rec.enwiki_title,
            rec.as_of_date.isoformat(),
            rec.rev_id,
            rec.budget_raw,
            rec.budget_amount,
            rec.budget_currency,
            json.dumps(rec.countries, ensure_ascii=False),
            json.dumps(rec.production_companies, ensure_ascii=False),
            rec.plot_summary,
            rec.infobox_json,
            rec.data_source,
        )
        for rec in records
    ]
    db_conn.executemany(
        """
        INSERT OR REPLACE INTO wiki_revisions (
            tconst,
            wikidata_id,
            enwiki_title,
            as_of_date,
            rev_id,
            budget_raw,
            budget_amount,
            budget_currency,
            countries,
            production_companies,
            plot_summary,
            infobox_json,
            data_source
        )
        VALUES (?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )
    return len(rows)
