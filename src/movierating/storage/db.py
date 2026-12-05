"""Khoi tao schema 7 bang (6 contract goc + Bronze source_enrichment_raw theo ADR-0001) - TV1."""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import duckdb

from movierating.config import settings

if TYPE_CHECKING:
    from movierating.schemas import SourceEnrichmentRecord, WikiMovieRecord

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
    CREATE TABLE IF NOT EXISTS source_enrichment_raw (
        source_name VARCHAR NOT NULL,
        source_record_id VARCHAR NOT NULL,
        tconst_hint VARCHAR,
        title VARCHAR,
        release_year INTEGER,
        as_of_date DATE NOT NULL,
        supports_as_of BOOLEAN NOT NULL DEFAULT FALSE,
        payload_json VARCHAR NOT NULL,
        fetched_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (source_name, source_record_id, as_of_date)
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
        raise ValueError(f"Unsupported database scheme '{scheme}' for local DuckDB backend: {url}")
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
    """Chay cac cau lenh CREATE TABLE IF NOT EXISTS theo Raw Data Contract + ADR-0001."""
    conn: Any = get_connection(db_url)
    try:
        for stmt in SCHEMA_SQL_STATEMENTS:
            conn.execute(stmt)
    finally:
        conn.close()


def ensure_schema(db_conn: Any) -> None:
    """Dam bao toan bo cac bang contract da ton tai tren ket noi hien tai."""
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


def upsert_source_records(db_conn: Any, records: Sequence["SourceEnrichmentRecord"]) -> int:
    """Luu ban ghi Bronze doc lap theo (source_name, source_record_id, as_of_date) (ADR-0001)."""
    if not records:
        return 0
    ensure_schema(db_conn)
    rows = [
        (
            rec.source_name,
            rec.source_record_id,
            rec.tconst_hint,
            rec.title,
            rec.release_year,
            rec.as_of_date.isoformat(),
            bool(rec.supports_as_of),
            json.dumps(rec.payload, ensure_ascii=False, default=str),
        )
        for rec in records
    ]
    db_conn.executemany(
        """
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
        VALUES (?, ?, ?, ?, ?, CAST(? AS DATE), ?, ?)
        """,
        rows,
    )
    return len(rows)


@dataclass(frozen=True)
class MovieCandidate:
    """Dai dien mot phim cho crawl tu kho luu tru."""

    tconst: str
    start_year: int | None = None


class MovieRepository(Protocol):
    """Abstraction cho tang luu tru du lieu phim (DIP)."""

    def ensure_ready(self) -> None: ...

    def list_pending_movies(
        self,
        *,
        min_year: int,
        min_votes: int | None = None,
        sample_parquet: Path | None = None,
        source_name: str | None = None,
    ) -> tuple[list[MovieCandidate], int, int]: ...

    def save_wiki_records(self, records: Sequence["WikiMovieRecord"]) -> int: ...

    def save_source_records(self, records: Sequence["SourceEnrichmentRecord"]) -> int: ...

    def get_acquisition_stats(
        self,
        *,
        total_tconst: int,
        skipped_existing: int,
        newly_processed: int,
        http_errors: int,
        errors_by_source: dict[str, int] | None = None,
    ) -> dict[str, Any]: ...

    def find_cached_movie(
        self,
        *,
        imdb_id: str | None,
        title: str | None,
        release_year: int | None,
        as_of_date: date | None,
    ) -> dict[str, Any] | None: ...

    def get_movie_metadata(
        self,
        tconst: str,
    ) -> tuple[str | None, int | None, int | None, str | None] | None: ...


def _parse_json_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    try:
        parsed = json.loads(raw_value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in raw_value.split(",") if part.strip()]


class DuckDBMovieRepository:
    """Trien khai MovieRepository tren DuckDB theo Raw Data Contract + Bronze ADR-0001."""

    def __init__(self, db_conn: Any) -> None:
        self._conn = db_conn

    def ensure_ready(self) -> None:
        ensure_schema(self._conn)

    def _query_candidate_rows(
        self,
        *,
        min_year: int,
        min_votes: int | None,
        sample_parquet: Path | None,
    ) -> list[tuple[Any, ...]]:
        if sample_parquet is not None:
            if not sample_parquet.is_file():
                raise FileNotFoundError(f"Missing sample parquet file: {sample_parquet}")
            escaped_parquet = str(sample_parquet).replace("'", "''")
            return self._conn.execute(
                f"""
                SELECT tconst, start_year
                FROM read_parquet('{escaped_parquet}')
                WHERE tconst IS NOT NULL
                ORDER BY COALESCE(num_votes, 0) DESC, tconst ASC
                """
            ).fetchall()

        votes_filter = "AND COALESCE(r.num_votes, 0) >= ?" if min_votes is not None else ""
        params: list[Any] = [min_year]
        if min_votes is not None:
            params.append(min_votes)
        return self._conn.execute(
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

    def list_pending_movies(
        self,
        *,
        min_year: int,
        min_votes: int | None = None,
        sample_parquet: Path | None = None,
        source_name: str | None = None,
    ) -> tuple[list[MovieCandidate], int, int]:
        self.ensure_ready()
        movie_rows = self._query_candidate_rows(
            min_year=min_year,
            min_votes=min_votes,
            sample_parquet=sample_parquet,
        )
        if source_name is not None:
            existing_rows = self._conn.execute(
                """
                SELECT DISTINCT tconst_hint
                FROM source_enrichment_raw
                WHERE source_name = ? AND tconst_hint IS NOT NULL
                """,
                [source_name],
            ).fetchall()
        else:
            existing_rows = self._conn.execute("SELECT tconst FROM wiki_revisions").fetchall()

        existing_tconsts = {str(row[0]) for row in existing_rows}
        pending = [
            MovieCandidate(tconst=str(row[0]), start_year=row[1])
            for row in movie_rows
            if str(row[0]) not in existing_tconsts
        ]
        total_count = len(movie_rows)
        skipped_existing = total_count - len(pending)
        return pending, total_count, skipped_existing

    def save_wiki_records(self, records: Sequence["WikiMovieRecord"]) -> int:
        return upsert_wiki_records(self._conn, records)

    def save_source_records(self, records: Sequence["SourceEnrichmentRecord"]) -> int:
        return upsert_source_records(self._conn, records)

    def get_acquisition_stats(
        self,
        *,
        total_tconst: int,
        skipped_existing: int,
        newly_processed: int,
        http_errors: int,
        errors_by_source: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        row = self._conn.execute(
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
        source_rows = self._conn.execute(
            """
            SELECT source_name, COUNT(*) AS cnt
            FROM source_enrichment_raw
            GROUP BY source_name
            ORDER BY source_name ASC
            """
        ).fetchall()
        coverage_by_source = {str(src): int(cnt) for src, cnt in source_rows}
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
            "coverage_by_source": coverage_by_source,
            "errors_by_source": dict(errors_by_source or {}),
        }

    def find_cached_movie(
        self,
        *,
        imdb_id: str | None,
        title: str | None,
        release_year: int | None,
        as_of_date: date | None,
    ) -> dict[str, Any] | None:
        self.ensure_ready()
        params: list[Any] = []
        if imdb_id:
            where_clause = "w.tconst = ?"
            params.append(imdb_id)
        elif title:
            if release_year is not None:
                where_clause = "LOWER(m.primary_title) = LOWER(?) AND m.start_year = ?"
                params.extend([title.strip(), release_year])
            else:
                where_clause = "LOWER(m.primary_title) = LOWER(?)"
                params.append(title.strip())
        else:
            return None

        row = self._conn.execute(
            f"""
            SELECT
                w.tconst,
                m.primary_title,
                m.start_year,
                m.runtime_minutes,
                m.genres,
                w.wikidata_id,
                w.enwiki_title,
                w.as_of_date,
                w.rev_id,
                w.budget_raw,
                w.budget_amount,
                w.budget_currency,
                w.countries,
                w.production_companies,
                w.plot_summary,
                w.infobox_json,
                w.data_source
            FROM wiki_revisions AS w
            LEFT JOIN movies_raw AS m ON w.tconst = m.tconst
            WHERE {where_clause}
            LIMIT 1
            """,
            params,
        ).fetchone()
        if row is None:
            return None

        stored_as_of = row[7]
        if (
            as_of_date is not None
            and stored_as_of is not None
            and str(stored_as_of) != as_of_date.isoformat()
        ):
            return None
        if row[5] is None and row[6] is None:
            return None

        return {
            "tconst": row[0],
            "title": row[1] or title or row[6],
            "release_year": row[2] if row[2] is not None else release_year,
            "runtime_minutes": row[3],
            "genres": row[4],
            "wikidata_id": row[5],
            "enwiki_title": row[6],
            "as_of_date": stored_as_of,
            "rev_id": row[8],
            "budget_raw": row[9],
            "budget_amount": row[10],
            "budget_currency": row[11],
            "countries": _parse_json_list(row[12]),
            "production_companies": _parse_json_list(row[13]),
            "plot_summary": row[14],
            "infobox_json": row[15],
            "data_source": row[16] or "db_cache",
            "from_cache": True,
        }

    def get_movie_metadata(
        self,
        tconst: str,
    ) -> tuple[str | None, int | None, int | None, str | None] | None:
        row = self._conn.execute(
            """
            SELECT primary_title, start_year, runtime_minutes, genres
            FROM movies_raw
            WHERE tconst = ?
            LIMIT 1
            """,
            [tconst],
        ).fetchone()
        if row is None:
            return None
        return (row[0], row[1], row[2], row[3])
