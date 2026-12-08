"""Tier 3 ML Invariants: Train-Serving Skew (38-Tabular + 2-Text Schema & Notebook SQL Parity)."""

from datetime import date
from pathlib import Path
from time import perf_counter

import duckdb
import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.ingestion.ondemand import fetch_movie_ondemand
from movierating.preparation.cleaners import IMDB_GENRES
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.history_features import (
    PeopleHistoryIndex,
    compute_cast_history_asof,
    compute_director_history_asof,
    lookup_people_history_asof,
)
from movierating.preparation.transformer import (
    FLOAT_COLUMNS,
    TEXT_COLUMNS,
    FeatureTransformer,
    build_feature_column_order,
)
from movierating.storage.db import ensure_schema
from tests.conftest import make_single_val_movie, seed_transformer_db

pytestmark = pytest.mark.ml_invariant


def test_single_movie_schema_and_values_match_batch(tmp_path: Path) -> None:
    """[SKEW-01][AC-04][Batch-vs-Single-Value-Parity] Single matches batch (38 tab + 2 text)."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        batch_df = transformer.fit_transform_batch(conn)
        single_df = transformer.transform_single_movie(make_single_val_movie(), conn)
        ondemand_row = fetch_movie_ondemand(imdb_id="tt_val_2024", db_conn=conn)
        single_from_ondemand = transformer.transform_single_movie(ondemand_row, conn)
        batch_x = extract_feature_matrix(batch_df, include_text=True)

        assert len(single_df) == 1
        assert list(single_df.columns) == list(batch_x.columns)
        assert single_df.dtypes.equals(batch_x.dtypes)
        assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(single_df.columns))
        assert "eval_num_votes" not in single_df.columns
        assert "tt_noisy" not in set(batch_df["tconst"])
        assert batch_df.loc[batch_df["tconst"] == "tt_tr1", "target_rating"].iloc[0] == 8.2

        val_row_x = batch_x.loc[batch_df["tconst"] == "tt_val_2024"].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            single_df.reset_index(drop=True),
            val_row_x,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
        pd.testing.assert_frame_equal(
            single_from_ondemand.reset_index(drop=True),
            val_row_x,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    finally:
        conn.close()


def test_transformer_ac02_probe_cold_start_artifact_persistence(tmp_path: Path) -> None:
    """[AC-02][ColdStart-Artifact-Persistence] Fresh transformer loads saved history artifacts."""
    conn = seed_transformer_db()
    try:
        t1 = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        t1.fit_transform_batch(conn)
        for path in (
            tmp_path / "processed" / "imdb_processed.parquet",
            tmp_path / "processed" / "imdb_processed.csv",
            tmp_path / "models" / "people_history_latest.parquet",
            tmp_path / "models" / "people_history_index.joblib",
            tmp_path / "reports" / "imdb_data_funnel.json",
        ):
            assert path.is_file()

        t2 = FeatureTransformer(models_dir=tmp_path / "models").load_artifacts()
        pd.testing.assert_frame_equal(
            t1.transform_single_movie(make_single_val_movie(), conn),
            t2.transform_single_movie(make_single_val_movie(), conn),
        )
    finally:
        conn.close()


def test_hist_ac05_probe_batch_vs_single_parity_and_order_invariance() -> None:
    """[AC-05][Batch-Single-Parity] On-demand lookup matches batch history at exact as_of_date."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2020-05-01",
                "start_year": 2020,
                "average_rating": 7.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt3",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2021-06-01",
                "start_year": 2021,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt4",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2024-07-01",
                "start_year": 2024,
                "average_rating": 3.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a2",
                "category": "actress",
                "ordering": 2,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
        ]
    )

    batch_dir = compute_director_history_asof(df, min_num_votes=100).set_index("tconst")
    batch_dir_rev = compute_director_history_asof(df.iloc[::-1], min_num_votes=100).set_index(
        "tconst"
    )
    batch_cast = compute_cast_history_asof(df, top_k=3, min_num_votes=100).set_index("tconst")

    single = lookup_people_history_asof(
        df, ["nm_dir"], ["nm_a1", "nm_a2"], as_of=date(2022, 11, 15), top_k=3, min_num_votes=100
    )

    pd.testing.assert_frame_equal(batch_dir.sort_index(), batch_dir_rev.sort_index())
    assert single == {
        "director_prev_movies_count": int(batch_dir.loc["tt_target", "director_prev_movies_count"]),
        "director_prev_avg_rating": pytest.approx(
            float(batch_dir.loc["tt_target", "director_prev_avg_rating"])
        ),
        "is_debut_director": int(batch_dir.loc["tt_target", "is_debut_director"]),
        "cast_top3_prev_movies_sum": int(batch_cast.loc["tt_target", "cast_top3_prev_movies_sum"]),
        "cast_top3_prev_avg_rating": pytest.approx(
            float(batch_cast.loc["tt_target", "cast_top3_prev_avg_rating"])
        ),
        "is_debut_cast": int(batch_cast.loc["tt_target", "is_debut_cast"]),
    }


def test_transform_empty_dataframe_returns_valid_contract_schema(tmp_path: Path) -> None:
    """[REFACTOR-03][Empty-Transform-Contract] Empty DF transform preserves 38 tab + 2 text."""
    transformer = FeatureTransformer(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    empty_x = transformer.transform(pd.DataFrame())
    expected_cols = build_feature_column_order() + list(TEXT_COLUMNS)
    assert len(empty_x) == 0
    assert list(empty_x.columns) == expected_cols
    for col in build_feature_column_order():
        expected_dtype = np.dtype("float64") if col in FLOAT_COLUMNS else np.dtype("int64")
        assert empty_x[col].dtype == expected_dtype
    for txt_col in TEXT_COLUMNS:
        assert str(empty_x[txt_col].dtype) in {"string", "str", "object"}


def test_ac01_notebook_cell6_sql_exact_parity(tmp_path: Path) -> None:
    """[AC-01][Notebook-Cell6-SQL-Parity] Batch & serving match TV3 Cell 6 SQL bit-for-bit."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        movies = [
            ("tt01", "Alpha", "Alpha Orig", 2018, 100, "Drama"),
            ("tt02", "Beta", None, 2019, 110, "Action,Sci-Fi"),
            ("tt03", "Gamma", "Gamma Orig", 2020, 95, None),
            ("tt04", "Delta", "Delta Orig", 2024, 125, "Drama,Thriller"),
        ]
        ratings = [
            ("tt01", "2025-01-01", 8.0, 500),
            ("tt02", "2025-01-01", 8.0, 500),
            ("tt03", "2025-01-01", 5.0, 500),
            ("tt04", "2025-01-01", 7.4, 500),
        ]
        credits = [
            # Prior careers: nm_a has 2 cast movies (8.0, 8.0); nm_b has 1 cast movie (5.0)
            # nm_d1 has 1 dir movie (8.0); nm_d2 has 2 dir movies (8.0, 5.0)
            ("tt01", "nm_d1", 1, "director"),
            ("tt01", "nm_a", 2, "actor"),
            ("tt02", "nm_d2", 1, "director"),
            ("tt02", "nm_a", 2, "actor"),
            ("tt03", "nm_d2", 1, "director"),
            ("tt03", "nm_b", 2, "actress"),
            # Target movie tt04: co-directors (nm_d1 rank 1 vs nm_d2 rank 2), writer nm_w (no prof),
            # cast nm_a (rank 1), nm_b (rank 2), nm_missing (rank 3, absent from people_raw)
            ("tt04", "nm_d1", 1, "director"),
            ("tt04", "nm_d2", 2, "director"),
            ("tt04", "nm_w", 3, "writer"),
            ("tt04", "nm_a", 4, "actor"),
            ("tt04", "nm_b", 5, "actress"),
            ("tt04", "nm_missing", 6, "actor"),
        ]
        people = [
            ("nm_d1", "Dir One", 1974, "director,producer"),
            ("nm_d2", "Dir Two", 1960, "director"),
            ("nm_w", "Writer Bare", 1800, None),  # age=224 -> out of [0,110] -> NaN
            ("nm_a", "Actor Alpha", 1984, "actor"),
            ("nm_b", "Actress Beta", 1994, "actress,singer"),
        ]
        conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
        conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)
        conn.executemany("INSERT INTO credits_raw VALUES (?, ?, ?, ?)", credits)
        conn.executemany("INSERT INTO people_raw VALUES (?, ?, ?, ?)", people)

        # Reference query transcribed verbatim from notebooks/IMDb_Rating_Jina_TabM.ipynb Cell 6
        genre_sql = ",\n".join(
            f"CASE WHEN list_contains(string_split(coalesce(m.genres,''),','),'{g}') "
            f"THEN 1 ELSE 0 END AS genre_{g.replace('-', '_')}"
            for g in IMDB_GENRES
        )
        ref_df = conn.execute(
            f"""
            WITH m AS (
              SELECT m.tconst, m.primary_title AS primaryTitle, m.original_title AS originalTitle,
                     m.start_year AS release_year, m.genres,
                     CASE WHEN m.runtime_minutes BETWEEN 30 AND 360
                          THEN round(m.runtime_minutes) END AS runtime_minutes,
                     r.average_rating AS target_rating, r.num_votes AS eval_num_votes,
                     CASE WHEN m.start_year<=2023 THEN 'train'
                          WHEN m.start_year=2024 THEN 'val'
                          WHEN m.start_year=2025 THEN 'test' ELSE 'prospective' END AS split
              FROM movies_raw m INNER JOIN rating_snapshots r USING(tconst)
              WHERE r.average_rating BETWEEN 1 AND 10 AND r.num_votes >= 100
            ), dedup AS (
              SELECT p.tconst, p.nconst,
                     CASE WHEN p.category IN ('actor','actress') THEN 'cast'
                          ELSE p.category END AS role,
                     min(coalesce(p.ordering, 2147483647)) AS credit_order
              FROM credits_raw p INNER JOIN m USING(tconst)
              WHERE p.category IN ('director','writer','actor','actress') AND p.nconst IS NOT NULL
              GROUP BY 1,2,3
            ), credits AS (
              SELECT *, row_number() OVER(PARTITION BY tconst, role
                                          ORDER BY credit_order, nconst) AS credit_rank
              FROM dedup
            ), person_year AS (
              SELECT c.nconst, c.role, m.release_year,
                     count(m.target_rating) AS year_n, coalesce(sum(m.target_rating),0) AS year_sum
              FROM credits c JOIN m USING(tconst)
              WHERE c.role IN ('director','cast') GROUP BY 1,2,3
            ), history AS (
              SELECT nconst, role, release_year,
                     coalesce(sum(year_n) OVER w, 0)::BIGINT AS prev_n,
                     coalesce(sum(year_sum) OVER w, 0)::DOUBLE AS prev_sum
              FROM person_year
              WINDOW w AS (PARTITION BY nconst, role ORDER BY release_year
                           ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
            ), selected_credits AS (
              SELECT c.tconst, c.nconst, c.role, c.credit_rank,
                     CASE WHEN m.release_year - p.birth_year BETWEEN 0 AND 110
                          THEN m.release_year - p.birth_year END AS age,
                     coalesce(h.prev_n, 0) AS prev_n, coalesce(h.prev_sum, 0) AS prev_sum,
                     coalesce(p.primary_name, 'Unknown')
                       || coalesce(' (' || p.primary_profession || ')', '') AS person_text
              FROM credits c JOIN m USING(tconst) LEFT JOIN people_raw p USING(nconst)
              LEFT JOIN history h
                ON c.nconst=h.nconst AND c.role=h.role AND m.release_year=h.release_year
              WHERE (c.role IN ('director','writer') AND c.credit_rank=1)
                 OR (c.role='cast' AND c.credit_rank<=3)
            ), personnel AS (
              SELECT tconst,
                     max(person_text) FILTER(WHERE role='director') AS director_text,
                     max(person_text) FILTER(WHERE role='writer') AS writer_text,
                     string_agg(person_text, '; ' ORDER BY credit_rank)
                       FILTER(WHERE role='cast') AS cast_text,
                     coalesce(max(prev_n) FILTER(WHERE role='director'),0)
                       AS director_prev_movies_count,
                     max(prev_sum/nullif(prev_n,0)) FILTER(WHERE role='director')
                       AS director_prev_avg_rating,
                     coalesce(sum(prev_n) FILTER(WHERE role='cast'),0)::BIGINT
                       AS cast_top3_prev_movies_sum,
                     sum(prev_sum) FILTER(WHERE role='cast')
                       / nullif(sum(prev_n) FILTER(WHERE role='cast'),0)
                       AS cast_top3_prev_avg_rating,
                     max(age) FILTER(WHERE role='director') AS director_age,
                     max(age) FILTER(WHERE role='writer') AS writer_age,
                     avg(age) FILTER(WHERE role='cast') AS cast_top3_avg_age,
                     min(age) FILTER(WHERE role='cast') AS cast_top3_min_age,
                     max(age) FILTER(WHERE role='cast') AS cast_top3_max_age
              FROM selected_credits GROUP BY tconst
            )
            SELECT m.tconst, m.release_year, m.split, m.target_rating, m.eval_num_votes,
                   m.runtime_minutes, {genre_sql},
                   coalesce(p.director_prev_movies_count,0) AS director_prev_movies_count,
                   p.director_prev_avg_rating,
                   (coalesce(p.director_prev_movies_count,0)=0)::INTEGER AS is_debut_director,
                   coalesce(p.cast_top3_prev_movies_sum,0) AS cast_top3_prev_movies_sum,
                   p.cast_top3_prev_avg_rating,
                   (coalesce(p.cast_top3_prev_movies_sum,0)=0)::INTEGER AS is_debut_cast,
                   p.director_age, p.writer_age,
                   p.cast_top3_avg_age, p.cast_top3_min_age, p.cast_top3_max_age,
                   coalesce(m.primaryTitle,'Unknown') AS primary_title,
                   concat('Title: ', coalesce(m.primaryTitle,'Unknown'),
                          ' | Original title: ', coalesce(m.originalTitle,'Unknown'),
                          ' | Genres: ', coalesce(m.genres,'Unknown'),
                          ' | Director: ', coalesce(p.director_text,'Unknown'),
                          ' | Writer: ', coalesce(p.writer_text,'Unknown'),
                          ' | Cast: ', coalesce(p.cast_text,'Unknown')) AS movie_text
            FROM m LEFT JOIN personnel p USING(tconst)
            ORDER BY m.release_year, m.tconst
            """
        ).fetchdf()

        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        got_df = transformer.fit_transform_batch(conn)

        assert list(got_df.columns) == list(ref_df.columns)
        for col in build_feature_column_order():
            np.testing.assert_allclose(
                got_df[col].to_numpy(dtype=np.float64),
                ref_df[col].to_numpy(dtype=np.float64),
                rtol=1e-12,
                atol=1e-12,
                equal_nan=True,
                err_msg=f"Mismatch on tabular column {col}",
            )
        for txt_col in TEXT_COLUMNS:
            assert got_df[txt_col].tolist() == ref_df[txt_col].tolist()

        # Verify tt04 hand-computed values & single-movie cold-start parity (no db_conn!)
        tt04_row = got_df.loc[got_df["tconst"] == "tt04"].iloc[0]
        assert tt04_row["director_prev_movies_count"] == 1
        assert tt04_row["director_prev_avg_rating"] == pytest.approx(8.0)
        assert tt04_row["cast_top3_prev_movies_sum"] == 3
        assert tt04_row["cast_top3_prev_avg_rating"] == pytest.approx(7.0)
        assert tt04_row["director_age"] == pytest.approx(50.0)
        assert pd.isna(tt04_row["writer_age"])
        assert tt04_row["cast_top3_avg_age"] == pytest.approx(35.0)
        assert tt04_row["cast_top3_min_age"] == pytest.approx(30.0)
        assert tt04_row["cast_top3_max_age"] == pytest.approx(40.0)
        assert tt04_row["movie_text"] == (
            "Title: Delta | Original title: Delta Orig | Genres: Drama,Thriller "
            "| Director: Dir One (director,producer) | Writer: Writer Bare "
            "| Cast: Actor Alpha (actor); Actress Beta (actress,singer); Unknown"
        )

        # Single-movie serving from fetch_movie_ondemand + reloaded cold-start transformer
        raw_tt04 = fetch_movie_ondemand(imdb_id="tt04", db_conn=conn)
        reloaded = FeatureTransformer(models_dir=tmp_path / "models").load_artifacts()
        single_tt04 = reloaded.transform_single_movie(raw_tt04, db_conn=None)
        expected_tt04 = (
            extract_feature_matrix(got_df, include_text=True)
            .loc[got_df["tconst"] == "tt04"]
            .reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            single_tt04.reset_index(drop=True),
            expected_tt04,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    finally:
        conn.close()


def test_people_history_index_matches_dataframe_lookup_and_persists(tmp_path: Path) -> None:
    """[FR-DP-06][NFR-PF-01] Pre-indexed RAM PeopleHistoryIndex matches DataFrame lookup."""
    date_df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2020-05-01",
                "start_year": 2020,
                "average_rating": 7.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 2,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt3",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2021-06-01",
                "start_year": 2021,
                "average_rating": 8.2,
                "num_votes": 500,
            },
            {
                "tconst": "tt4",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2025-01-01",
                "start_year": 2025,
                "average_rating": 2.0,
                "num_votes": 500,
            },
        ]
    )
    year_only_df = date_df.drop(columns=["as_of_date"])

    for frame in (date_df, year_only_df):
        idx = PeopleHistoryIndex.from_dataframe(frame, min_num_votes=100)
        for cutoff in (date(2022, 11, 15), 2022):
            expected = lookup_people_history_asof(
                frame, ["nm_d1"], ["nm_a1", "nm_unknown"], as_of=cutoff, top_k=3, min_num_votes=100
            )
            actual = idx.lookup(["nm_d1"], ["nm_a1", "nm_unknown"], as_of=cutoff, top_k=3)
            assert actual == expected
            debut_exp = lookup_people_history_asof(
                frame, ["nm_new"], ["nm_new2"], as_of=cutoff, top_k=3, min_num_votes=100
            )
            assert idx.lookup(["nm_new"], ["nm_new2"], as_of=cutoff, top_k=3) == debut_exp

    conn = seed_transformer_db()
    try:
        t1 = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        t1.fit_transform_batch(conn)
        assert (tmp_path / "models" / "people_history_index.joblib").is_file()

        t2 = FeatureTransformer(models_dir=tmp_path / "models").load_artifacts()
        assert t2._people_history_index is not None
        pd.testing.assert_frame_equal(
            t1.transform_single_movie(make_single_val_movie(), conn),
            t2.transform_single_movie(make_single_val_movie(), conn),
            check_exact=False,
            atol=1e-12,
        )
    finally:
        conn.close()


def test_people_history_index_lookup_meets_latency_budget_on_50k_credits() -> None:
    """[NFR-PF-01][RAM-Index-Latency] O(1) lookup on 50k credits completes well under 5ms."""
    n = 50_000
    large_df = pd.DataFrame(
        {
            "tconst": [f"tt{i:07d}" for i in range(n)],
            "nconst": [f"nm{i % 5000:07d}" for i in range(n)],
            "category": ["director" if i % 4 == 0 else "actor" for i in range(n)],
            "ordering": [1 + (i % 3) for i in range(n)],
            "as_of_date": [f"{2015 + (i % 10)}-06-15" for i in range(n)],
            "start_year": [2015 + (i % 10) for i in range(n)],
            "average_rating": [5.0 + (i % 40) * 0.1 for i in range(n)],
            "num_votes": [500] * n,
        }
    )
    idx = PeopleHistoryIndex.from_dataframe(large_df, min_num_votes=100)

    t0 = perf_counter()
    for _ in range(20):
        res = idx.lookup(
            ["nm0000000"], ["nm0000001", "nm0000002", "nm0000003"], as_of=date(2024, 1, 1)
        )
    avg_ms = ((perf_counter() - t0) / 20.0) * 1000.0

    assert res["director_prev_movies_count"] > 0
    assert res["cast_top3_prev_movies_sum"] > 0
    assert avg_ms < 5.0, f"Indexed lookup took {avg_ms:.2f}ms (budget: < 5ms)"
