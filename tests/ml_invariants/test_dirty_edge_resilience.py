"""Tier 3 ML Invariants: Dirty & Edge Data Resilience across the 38-tab + 2-text IMDb pipeline."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from movierating.storage.db import ensure_schema
from tests.conftest import seed_transformer_db

pytestmark = pytest.mark.ml_invariant


def test_resilience_all_null_optional_metadata_preserves_nan_no_zero_fill(tmp_path: Path) -> None:
    """[DIRTY-01][All-Null-Optional] 100% missing credits/runtime keeps NaN (no fillna(0))."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        movies = [
            (f"tt_null_{i}", f"Minimal Film {i}", None, 2018 + (i % 6), None, None)
            for i in range(6)
        ]
        ratings = [(f"tt_null_{i}", "2025-01-01", 6.0 + 0.2 * i, 200) for i in range(6)]
        conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
        conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)

        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
        feature_x = extract_feature_matrix(feature_table)

        assert len(feature_x) == 6
        assert len(feature_x.columns) == 38
        assert not np.isinf(feature_x.to_numpy(dtype=np.float64)).any()
        assert feature_x["runtime_minutes"].isna().all()
        assert feature_x["director_prev_avg_rating"].isna().all()
        assert (feature_x["is_debut_director"] == 1).all()
        assert feature_x["cast_top3_prev_avg_rating"].isna().all()
        assert (feature_x["is_debut_cast"] == 1).all()
        for age_col in (
            "director_age",
            "writer_age",
            "cast_top3_avg_age",
            "cast_top3_min_age",
            "cast_top3_max_age",
        ):
            assert feature_x[age_col].isna().all()
        assert (
            feature_table["movie_text"]
            .str.endswith(
                "| Original title: Unknown | Genres: Unknown "
                "| Director: Unknown | Writer: Unknown | Cast: Unknown"
            )
            .all()
        )
    finally:
        conn.close()


def test_resilience_extreme_outliers_malformed_strings_and_unicode_noise(tmp_path: Path) -> None:
    """[DIRTY-02][Extreme-Malformed] Outliers & unknown genres fail closed cleanly."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        movies = [
            ("tt_d1", "Film <b>One</b>", None, 2018, -50, "Action,UnknownGenre"),
            ("tt_d2", "Film Two; DROP TABLE", None, 2019, 99999, r"\N"),
            ("tt_d3", "Amelie - Cafe", None, 2020, 10, ""),
            ("tt_d4", "Valid One", None, 2021, 120, "Drama"),
            ("tt_d5", "Valid Two", None, 2022, 110, "Comedy"),
            ("tt_d6", "Valid Normal", None, 2023, 130, "Sci-Fi"),
        ]
        ratings = [(f"tt_d{i}", "2025-01-01", 6.5, 300) for i in range(1, 7)]
        conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
        conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)

        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
        by_id = feature_table.set_index("tconst")
        feature_x = extract_feature_matrix(feature_table)

        assert not np.isinf(feature_x.to_numpy(dtype=np.float64)).any()
        assert pd.isna(by_id.loc["tt_d1", "runtime_minutes"])
        assert pd.isna(by_id.loc["tt_d2", "runtime_minutes"])
        assert pd.isna(by_id.loc["tt_d3", "runtime_minutes"])
        assert by_id.loc["tt_d1", "genre_Action"] == 1
        assert by_id.loc["tt_d6", "genre_Sci_Fi"] == 1
    finally:
        conn.close()


def test_resilience_unseen_categories_and_debut_cast_at_inference(tmp_path: Path) -> None:
    """[DIRTY-03][Unseen-Inference] Unknown genre/nconst & outlier runtime transform safely."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        transformer.fit_transform_batch(conn)

        unseen_movie = {
            "tconst": "tt9998887",
            "title": "Brand New Festival Film 2026",
            "release_year": 2026,
            "runtime_minutes": 999,
            "genres": "Cyberpunk,Neo-Experimental",
            "director_nconsts": ["nm_brand_new_dir"],
            "cast_nconsts": ["nm_brand_new_act1", "nm_brand_new_act2"],
        }
        row_df = transformer.transform_single_movie(unseen_movie, conn)
        row = row_df.iloc[0]

        assert len(row_df) == 1
        assert len(row_df.columns) == 40
        numeric_row = extract_feature_matrix(row_df)
        assert not np.isinf(numeric_row.to_numpy(dtype=np.float64)).any()
        assert pd.isna(row["runtime_minutes"])
        assert row["is_debut_director"] == 1
        assert pd.isna(row["director_prev_avg_rating"])
        assert row["is_debut_cast"] == 1
        assert pd.isna(row["cast_top3_prev_avg_rating"])
        assert pd.isna(row["director_age"])
        assert pd.isna(row["writer_age"])
        assert pd.isna(row["cast_top3_avg_age"])
        assert row["movie_text"] == (
            "Title: Brand New Festival Film 2026 | Original title: Unknown "
            "| Genres: Cyberpunk,Neo-Experimental | Director: Unknown "
            "| Writer: Unknown | Cast: Unknown; Unknown"
        )
    finally:
        conn.close()


def test_resilience_empty_or_all_filtered_cohort_fails_closed(tmp_path: Path) -> None:
    """[DIRTY-04][Empty-Cohort-FailClosed] Empty or 100%-filtered DB raises typed ValueError."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            "INSERT INTO movies_raw VALUES "
            "('tt_low', 'Low Vote Film', 'Low Vote Film', 2022, 90, 'Drama')"
        )
        conn.execute("INSERT INTO rating_snapshots VALUES ('tt_low', DATE '2025-01-01', 7.0, 15)")
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        with pytest.raises(ValueError, match="Empty cohort"):
            transformer.fit_transform_batch(conn)
    finally:
        conn.close()
