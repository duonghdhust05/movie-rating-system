"""Tier 1 Unit Tests: IMDb-only ingestion connectors, snapshot job, on-demand lookup & DB guards."""

import gzip
from datetime import date
from pathlib import Path

import duckdb
import httpx
import pytest

from movierating.ingestion.imdb_tsv import IMDB_DATASET_FILES, download_imdb_tsv
from movierating.ingestion.ondemand import MovieNotFoundError, fetch_movie_ondemand
from movierating.ingestion.snapshot_job import run_rating_snapshot_job
from movierating.storage.db import ensure_schema, get_connection

pytestmark = pytest.mark.unit


def test_get_connection_rejects_invalid_urls() -> None:
    with pytest.raises(ValueError, match="empty"):
        get_connection("   ")
    with pytest.raises(ValueError, match="Unsupported database scheme"):
        get_connection("postgresql://user:pass@localhost:5432/movies")


def test_download_imdb_tsv_streams_and_skips_existing(tmp_path: Path) -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=gzip.compress(b"col1\tcol2\n1\t2\n"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        paths = download_imdb_tsv(tmp_path, client=client)
        assert len(paths) == len(IMDB_DATASET_FILES)
        assert len(requested_urls) == len(IMDB_DATASET_FILES)
        assert all(p.exists() and p.stat().st_size > 0 for p in paths)

        requested_urls.clear()
        download_imdb_tsv(tmp_path, client=client)
        assert requested_urls == []


def test_fetch_movie_ondemand_resolves_by_id_and_title_with_credits() -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO movies_raw (
                tconst, primary_title, original_title, start_year, runtime_minutes, genres
            )
            VALUES ('tt15398776', 'Oppenheimer', 'Oppenheimer', 2023, 180, 'Biography,Drama')
            """
        )
        conn.execute(
            """
            INSERT INTO credits_raw (tconst, nconst, ordering, category)
            VALUES
                ('tt15398776', 'nm0634240', 1, 'director'),
                ('tt15398776', 'nm0614165', 2, 'actor'),
                ('tt15398776', 'nm1289434', 3, 'actress'),
                ('tt15398776', 'nm0634240', 4, 'writer')
            """
        )
        conn.execute(
            """
            INSERT INTO people_raw (nconst, primary_name, birth_year, primary_profession)
            VALUES
                ('nm0634240', 'Christopher Nolan', 1970, 'writer,director,producer'),
                ('nm0614165', 'Cillian Murphy', 1976, 'actor'),
                ('nm1289434', 'Emily Blunt', 1983, 'actress')
            """
        )

        by_id = fetch_movie_ondemand(imdb_id="tt15398776", db_conn=conn)
        assert by_id["tconst"] == "tt15398776"
        assert by_id["primary_title"] == "Oppenheimer"
        assert by_id["runtime_minutes"] == 180
        assert by_id["director_nconsts"] == ["nm0634240"]
        assert by_id["writer_nconsts"] == ["nm0634240"]
        assert by_id["cast_nconsts"] == ["nm0614165", "nm1289434"]
        assert by_id["people_meta"]["nm0634240"]["birth_year"] == 1970

        by_title = fetch_movie_ondemand(title="oppenheimer", release_year=2023, db_conn=conn)
        assert by_title["tconst"] == "tt15398776"
        assert by_title["data_source"] == "imdb_tsv"
    finally:
        conn.close()


def test_fetch_movie_ondemand_raises_movie_not_found_and_rejects_empty() -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        with pytest.raises(ValueError, match="imdb_id"):
            fetch_movie_ondemand(db_conn=conn)
        with pytest.raises(MovieNotFoundError, match="Movie not found"):
            fetch_movie_ondemand(title="Nonexistent Movie XYZ 999", db_conn=conn)
    finally:
        conn.close()


def test_run_rating_snapshot_job_updates_only_predicted_movies(tmp_path: Path) -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, tconst, query_title, model_version,
                predicted_at, as_of_date, y_hat, ci_lower, ci_upper
            )
            VALUES (
                'pred-1', 'tt15398776', 'Oppenheimer', 'lgbm-v1',
                TIMESTAMP '2026-11-01 10:00:00', DATE '2026-11-01', 8.1, 7.4, 8.8
            )
            """
        )

        tsv_bytes = gzip.compress(
            b"tconst\taverageRating\tnumVotes\ntt15398776\t8.4\t800000\ntt0499549\t7.9\t1400000\n"
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=tsv_bytes)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            updated = run_rating_snapshot_job(
                conn,
                raw_dir=tmp_path,
                snapshot_date=date(2026, 12, 1),
                client=client,
            )

        assert updated == 1
        rows = conn.execute(
            "SELECT tconst, average_rating, num_votes FROM rating_snapshots"
        ).fetchall()
        assert rows == [("tt15398776", 8.4, 800000)]
    finally:
        conn.close()
