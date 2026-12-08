"""Tier 2 Contract Tests: Feature Table schema, dtypes, domain ranges, null rates & zero Inf."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cohort import assert_no_forbidden_columns, extract_feature_matrix
from movierating.preparation.transformer import (
    COUNTRY_COLUMNS,
    FLOAT_BASE_COLUMNS,
    GENRE_COLUMNS,
    METADATA_COLUMNS,
    FeatureTransformer,
    build_feature_column_order,
)
from tests.conftest import FakePlotEncoder, seed_transformer_db

pytestmark = pytest.mark.contract

VALID_SPLITS = frozenset({"train", "val", "test", "prospective"})


@pytest.mark.parametrize(
    "bad_col",
    sorted(FORBIDDEN_LEAKAGE_COLUMNS) + ["NUM_VOTES", "eval_num_votes"],
)
def test_cohort_ac03_probe_assert_no_forbidden_columns_blocklist(bad_col: str) -> None:
    """[AC-03][Forbidden-Blocklist] Reject every forbidden leakage column and eval_num_votes."""
    df = pd.DataFrame([{"runtime_minutes": 120, bad_col: 1}])
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        assert_no_forbidden_columns(df)


def test_cohort_ac03_probe_assert_no_forbidden_columns_accepts_clean_features() -> None:
    """[AC-03][Clean-Pass] Allow clean as-of t0 feature columns without raising."""
    clean_df = pd.DataFrame(
        [
            {
                "runtime_minutes": 120,
                "budget_usd": 50_000_000.0,
                "is_budget_missing": 0,
                "director_prev_avg_rating": 7.5,
            }
        ]
    )
    assert_no_forbidden_columns(clean_df)


def test_cohort_ac04_probe_extract_feature_matrix_strips_metadata_and_blocks_leakage() -> None:
    """[AC-04][FeatureMatrix-Extraction] Strip metadata/label and guard against hidden leakage."""
    feature_table = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "release_year": 2023,
                "split": "train",
                "target_rating": 7.4,
                "eval_num_votes": 500,
                "runtime_minutes": 115,
                "budget_usd": 20_000_000.0,
                "is_budget_missing": 0,
            }
        ]
    )

    clean_x = extract_feature_matrix(feature_table)
    assert list(clean_x.columns) == ["runtime_minutes", "budget_usd", "is_budget_missing"]

    dirty_table = feature_table.assign(worldwide_gross=100_000_000.0)
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        extract_feature_matrix(dirty_table)


def test_feature_table_locks_exact_columns_and_dtypes(tmp_path: Path) -> None:
    """[CONTRACT-01][Schema-Dtype-Lock] Lock exact column order and strict dtypes of feature X."""
    n_pca = 4
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=n_pca,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    expected_x_cols = build_feature_column_order(n_pca)
    assert list(feature_table.columns) == list(METADATA_COLUMNS) + expected_x_cols

    assert str(feature_table["tconst"].dtype) in {"string", "str"}
    assert feature_table["release_year"].dtype == np.dtype("int64")
    assert feature_table["target_rating"].dtype == np.dtype("float64")
    assert feature_table["eval_num_votes"].dtype == np.dtype("int64")
    assert set(feature_table["split"].unique()) <= VALID_SPLITS

    feature_x = extract_feature_matrix(feature_table)
    float_cols = FLOAT_BASE_COLUMNS | {f"plot_emb_{i}" for i in range(n_pca)}
    for col in expected_x_cols:
        expected_dtype = np.dtype("float64") if col in float_cols else np.dtype("int64")
        assert feature_x[col].dtype == expected_dtype, (
            f"Column '{col}' expected dtype {expected_dtype}, got {feature_x[col].dtype}"
        )


def test_feature_table_enforces_domain_ranges_and_zero_inf(tmp_path: Path) -> None:
    """[CONTRACT-02][Domain-Range-ZeroInf] Enforce value bounds and zero Inf/-Inf across X."""
    n_pca = 4
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=n_pca,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    feature_x = extract_feature_matrix(feature_table)

    # Zero +Inf / -Inf anywhere in numeric columns (NaN is allowed only on optional float cols)
    numeric_arr = feature_x.to_numpy(dtype=np.float64)
    assert not np.isinf(numeric_arr).any(), "Feature matrix X must never contain Inf/-Inf"

    # Metadata target & vote domains
    assert feature_table["target_rating"].between(1.0, 10.0).all()
    assert (feature_table["eval_num_votes"] >= 100).all()
    assert feature_table["tconst"].is_unique

    # Continuous feature domains (when non-null)
    valid_runtime = feature_x["runtime_minutes"].dropna()
    assert valid_runtime.between(30.0, 360.0).all()
    valid_month = feature_x["release_month"].dropna()
    assert valid_month.between(1.0, 12.0).all()
    valid_budget = feature_x["budget_usd"].dropna()
    assert (valid_budget > 0.0).all()
    valid_log_budget = feature_x["log_budget_usd"].dropna()
    assert (valid_log_budget >= 0.0).all()
    for avg_col in ("director_prev_avg_rating", "cast_top3_prev_avg_rating"):
        non_null = feature_x[avg_col].dropna()
        assert non_null.between(1.0, 10.0).all()

    # Non-negative counts
    for count_col in (
        "num_production_companies",
        "director_prev_movies_count",
        "cast_top3_prev_movies_sum",
        "plot_char_len",
    ):
        assert (feature_x[count_col] >= 0).all()

    # Binary indicators strictly in {0, 1}
    binary_cols = (
        "is_budget_missing",
        "is_debut_director",
        "is_debut_cast",
        *COUNTRY_COLUMNS,
        *GENRE_COLUMNS,
    )
    for bin_col in binary_cols:
        assert set(feature_x[bin_col].unique()) <= {0, 1}, f"Non-binary values in {bin_col}"

    # Embedding columns must be 100% finite (zero NaN and zero Inf)
    emb_cols = [f"plot_emb_{i}" for i in range(n_pca)]
    assert np.isfinite(feature_x[emb_cols].to_numpy(dtype=np.float64)).all()


def test_feature_table_enforces_max_null_rates_and_non_nullable_columns(tmp_path: Path) -> None:
    """[CONTRACT-03][Null-Budget] Enforce 0% null on required cols and bounded optional nulls."""
    n_pca = 4
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=n_pca,
            encoder=FakePlotEncoder(),
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    non_nullable_cols = (
        *METADATA_COLUMNS,
        "is_budget_missing",
        "num_production_companies",
        *COUNTRY_COLUMNS,
        *GENRE_COLUMNS,
        "director_prev_movies_count",
        "is_debut_director",
        "cast_top3_prev_movies_sum",
        "is_debut_cast",
        "plot_char_len",
        *(f"plot_emb_{i}" for i in range(n_pca)),
    )
    for col in non_nullable_cols:
        null_rate = float(feature_table[col].isna().mean())
        assert null_rate == 0.0, f"Non-nullable column '{col}' had null_rate={null_rate:.2%}"

    # Optional float columns must remain consistent with their missing/debut indicator flags
    budget_missing_mask = feature_table["is_budget_missing"] == 1
    assert feature_table.loc[budget_missing_mask, "budget_usd"].isna().all()
    assert feature_table.loc[~budget_missing_mask, "budget_usd"].notna().all()

    debut_dir_mask = feature_table["is_debut_director"] == 1
    assert feature_table.loc[debut_dir_mask, "director_prev_avg_rating"].isna().all()
    assert feature_table.loc[~debut_dir_mask, "director_prev_avg_rating"].notna().all()

    # Controlled null ceilings on the seeded contract dataset
    assert float(feature_table["runtime_minutes"].isna().mean()) <= 0.10
    assert float(feature_table["release_month"].isna().mean()) <= 0.10
    assert float(feature_table["budget_usd"].isna().mean()) <= 0.50
