"""Tier 3 ML Invariants: Dirty & Edge Data Resilience across the end-to-end feature pipeline."""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from movierating.storage.db import ensure_schema
from tests.conftest import FakePlotEncoder, seed_transformer_db

pytestmark = pytest.mark.ml_invariant


def test_resilience_all_null_optional_metadata_preserves_nan_no_zero_fill(tmp_path: Path) -> None:
    """[DIRTY-01][All-Null-Optional] 100% missing wiki/credits/runtime keeps NaN (no fillna(0))."""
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
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
        feature_x = extract_feature_matrix(feature_table)

        assert len(feature_x) == 6
        assert not np.isinf(feature_x.to_numpy(dtype=np.float64)).any()
        assert feature_x["runtime_minutes"].isna().all()
        assert feature_x["budget_usd"].isna().all()
        assert feature_x["log_budget_usd"].isna().all()
        assert (feature_x["is_budget_missing"] == 1).all()
        assert feature_x["director_prev_avg_rating"].isna().all()
        assert (feature_x["is_debut_director"] == 1).all()
        assert feature_x["cast_top3_prev_avg_rating"].isna().all()
        assert (feature_x["is_debut_cast"] == 1).all()
        assert (feature_x["plot_char_len"] == 0).all()
        emb_cols = [f"plot_emb_{i}" for i in range(4)]
        assert np.isfinite(feature_x[emb_cols].to_numpy(dtype=np.float64)).all()
    finally:
        conn.close()


def test_resilience_extreme_outliers_malformed_strings_and_unicode_noise(tmp_path: Path) -> None:
    """[DIRTY-02][Extreme-Malformed] Outliers, broken JSON & Unicode noise fail closed cleanly."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        movies = [
            ("tt_d1", "Film 🎬 <b>One</b>", None, 2018, -50, "Action,UnknownGenre"),
            ("tt_d2", "Film Two; DROP TABLE", None, 2019, 99999, r"\N"),
            ("tt_d3", "Amélie — Café", None, 2020, 10, ""),
            ("tt_d4", "Extreme Budget", None, 2021, 120, "Drama"),
            ("tt_d5", "Zero Budget", None, 2022, 110, "Comedy"),
            ("tt_d6", "Valid Normal", None, 2023, 130, "Sci-Fi"),
        ]
        ratings = [(f"tt_d{i}", "2025-01-01", 6.5, 300) for i in range(1, 7)]
        wikis = [
            (
                "tt_d1",
                "Q1",
                "Film One",
                "2018-01-10",
                1,
                "-$999M",
                None,
                None,
                '["broken json',
                '["broken json',
                "<b>Plot</b> with emoji 🎥 & null-safe text.",
                "{}",
            ),
            (
                "tt_d2",
                "Q2",
                "Film Two",
                "2019-02-10",
                2,
                "not a number",
                None,
                "Zorkmid",
                r"\N",
                "",
                r"\N",
                "{}",
            ),
            (
                "tt_d3",
                "Q3",
                "Amélie",
                "2020-03-10",
                3,
                "0 USD",
                0.0,
                "USD",
                '["Atlantis"]',
                '["Studio 1"]',
                "   ",
                "{}",
            ),
            (
                "tt_d4",
                "Q4",
                "Extreme",
                "2021-04-10",
                4,
                "$500 million",
                500_000_000.0,
                "USD",
                '["United States"]',
                '["MegaStudio"]',
                "Big budget story.",
                "{}",
            ),
            (
                "tt_d5",
                "Q5",
                "Zero",
                "2022-05-10",
                5,
                None,
                None,
                None,
                "[]",
                "[]",
                None,
                "{}",
            ),
            (
                "tt_d6",
                "Q6",
                "Valid",
                "2023-06-10",
                6,
                "$20M",
                20_000_000.0,
                "USD",
                '["Japan"]',
                '["Toho"]',
                "Clean sci-fi plot.",
                "{}",
            ),
        ]
        conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
        conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)
        conn.executemany(
            "INSERT INTO wiki_revisions VALUES "
            "(?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, 'wikidata_wikipedia')",
            wikis,
        )

        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
        by_id = feature_table.set_index("tconst")
        feature_x = extract_feature_matrix(feature_table)

        assert not np.isinf(feature_x.to_numpy(dtype=np.float64)).any()
        # Out-of-range runtimes (-50, 99999, 10) fail closed to NaN
        assert pd.isna(by_id.loc["tt_d1", "runtime_minutes"])
        assert pd.isna(by_id.loc["tt_d2", "runtime_minutes"])
        assert pd.isna(by_id.loc["tt_d3", "runtime_minutes"])
        # Negative, invalid, and zero budgets fail closed to NaN + is_budget_missing=1
        for tid in ("tt_d1", "tt_d2", "tt_d3"):
            assert pd.isna(by_id.loc[tid, "budget_usd"])
            assert by_id.loc[tid, "is_budget_missing"] == 1
        # Unseen country ("Atlantis") maps to country_Other=1
        assert by_id.loc["tt_d3", "country_Other"] == 1
        assert by_id.loc["tt_d1", "num_production_companies"] == 0
    finally:
        conn.close()


def test_resilience_unseen_categories_and_debut_cast_at_inference(tmp_path: Path) -> None:
    """[DIRTY-03][Unseen-Inference] Unknown genre/country/currency/nconst transform safely."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        transformer.fit_transform_batch(conn)

        unseen_movie = {
            "tconst": "tt9998887",
            "title": "Brand New Festival Film 2026",
            "release_year": 2026,
            "runtime_minutes": 999,  # outlier -> NaN
            "genres": "Cyberpunk,Neo-Experimental",  # unseen genres -> all 0
            "budget_amount": 5_000_000.0,
            "budget_currency": "VND_UNKNOWN",  # unknown currency -> fail closed
            "budget_raw": "undisclosed",
            "countries": ["Vietnam", "Wakanda"],  # unseen countries -> country_Other=1
            "production_companies": ["Indie House"],
            "director_nconsts": ["nm_brand_new_dir"],
            "cast_nconsts": ["nm_brand_new_act1", "nm_brand_new_act2"],
            "plot_summary": None,
        }
        row_df = transformer.transform_single_movie(unseen_movie, conn)
        row = row_df.iloc[0]

        assert len(row_df) == 1
        assert not np.isinf(row_df.to_numpy(dtype=np.float64)).any()
        assert pd.isna(row["runtime_minutes"])
        assert pd.isna(row["budget_usd"])
        assert row["is_budget_missing"] == 1
        assert row["country_Other"] == 1
        assert row["is_debut_director"] == 1
        assert pd.isna(row["director_prev_avg_rating"])
        assert row["is_debut_cast"] == 1
        assert pd.isna(row["cast_top3_prev_avg_rating"])
        assert row["plot_char_len"] == 0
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
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        with pytest.raises(ValueError, match="train"):
            transformer.fit_transform_batch(conn)
    finally:
        conn.close()
