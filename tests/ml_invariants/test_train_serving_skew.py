"""Tier 3 ML Invariants: Train-Serving Skew (33-Feature IMDb Schema & Value Parity)."""

from datetime import date
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.history_features import (
    PeopleHistoryIndex,
    compute_cast_history_asof,
    compute_director_history_asof,
    lookup_people_history_asof,
)
from movierating.preparation.transformer import (
    FLOAT_COLUMNS,
    FeatureTransformer,
    build_feature_column_order,
)
from tests.conftest import make_single_val_movie, seed_transformer_db

pytestmark = pytest.mark.ml_invariant


def test_single_movie_schema_and_values_match_batch(tmp_path: Path) -> None:
    """[SKEW-01][Batch-vs-Single-Value-Parity] Single inference matches batch schema AND values."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        batch_df = transformer.fit_transform_batch(conn)
        single_df = transformer.transform_single_movie(make_single_val_movie(), conn)
        batch_x = extract_feature_matrix(batch_df)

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
    """[REFACTOR-03][Empty-Transform-Contract] Empty DF transform preserves 33-col schema."""
    transformer = FeatureTransformer(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    empty_x = transformer.transform(pd.DataFrame())
    expected_cols = build_feature_column_order()
    assert len(empty_x) == 0
    assert list(empty_x.columns) == expected_cols
    for col in expected_cols:
        expected_dtype = np.dtype("float64") if col in FLOAT_COLUMNS else np.dtype("int64")
        assert empty_x[col].dtype == expected_dtype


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
