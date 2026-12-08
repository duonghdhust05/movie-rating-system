"""Tier 2 Contract Tests: IMDb 38-Tabular + 2-Text Feature Table schema, dtypes, ranges & nulls."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cohort import assert_no_forbidden_columns, extract_feature_matrix
from movierating.preparation.transformer import (
    AGE_COLUMNS,
    FLOAT_COLUMNS,
    GENRE_COLUMNS,
    METADATA_COLUMNS,
    TEXT_COLUMNS,
    FeatureTransformer,
    build_feature_column_order,
)
from tests.conftest import seed_transformer_db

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
                "runtime_minutes": 120.0,
                "genre_Drama": 1,
                "director_prev_avg_rating": 7.5,
                "is_debut_director": 0,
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
                "runtime_minutes": 115.0,
                "genre_Drama": 1,
            }
        ]
    )

    clean_x = extract_feature_matrix(feature_table)
    assert list(clean_x.columns) == ["runtime_minutes", "genre_Drama"]

    dirty_table = feature_table.assign(worldwide_gross=100_000_000.0)
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        extract_feature_matrix(dirty_table)


def test_feature_table_locks_exact_38_tabular_and_2_text_columns(tmp_path: Path) -> None:
    """[CONTRACT-01][Schema-Dtype-Lock] Lock 45-col table (5 meta + 38 tabular + 2 text)."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    expected_x_cols = build_feature_column_order()
    assert len(expected_x_cols) == 38
    assert list(feature_table.columns) == (
        list(METADATA_COLUMNS) + expected_x_cols + list(TEXT_COLUMNS)
    )

    assert str(feature_table["tconst"].dtype) in {"string", "str"}
    assert feature_table["release_year"].dtype == np.dtype("int64")
    assert feature_table["target_rating"].dtype == np.dtype("float64")
    assert feature_table["eval_num_votes"].dtype == np.dtype("int64")
    assert set(feature_table["split"].unique()) <= VALID_SPLITS

    feature_x = extract_feature_matrix(feature_table)
    assert list(feature_x.columns) == expected_x_cols
    for col in expected_x_cols:
        expected_dtype = np.dtype("float64") if col in FLOAT_COLUMNS else np.dtype("int64")
        assert feature_x[col].dtype == expected_dtype, (
            f"Column '{col}' expected dtype {expected_dtype}, got {feature_x[col].dtype}"
        )

    feature_with_text = extract_feature_matrix(feature_table, include_text=True)
    assert list(feature_with_text.columns) == expected_x_cols + list(TEXT_COLUMNS)
    for txt_col in TEXT_COLUMNS:
        assert str(feature_with_text[txt_col].dtype) in {"string", "str", "object"}


def test_feature_table_enforces_domain_ranges_and_zero_inf(tmp_path: Path) -> None:
    """[CONTRACT-02][Domain-Range-ZeroInf] Enforce value bounds and zero Inf/-Inf across X."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    feature_x = extract_feature_matrix(feature_table)

    numeric_arr = feature_x.to_numpy(dtype=np.float64)
    assert not np.isinf(numeric_arr).any(), "Feature matrix X must never contain Inf/-Inf"

    assert feature_table["target_rating"].between(1.0, 10.0).all()
    assert (feature_table["eval_num_votes"] >= 100).all()
    assert feature_table["tconst"].is_unique

    valid_runtime = feature_x["runtime_minutes"].dropna()
    assert valid_runtime.between(30.0, 360.0).all()
    for avg_col in ("director_prev_avg_rating", "cast_top3_prev_avg_rating"):
        non_null = feature_x[avg_col].dropna()
        assert non_null.between(1.0, 10.0).all()

    for age_col in AGE_COLUMNS:
        non_null_age = feature_x[age_col].dropna()
        assert non_null_age.between(0.0, 110.0).all()

    for count_col in ("director_prev_movies_count", "cast_top3_prev_movies_sum"):
        assert (feature_x[count_col] >= 0).all()

    binary_cols = ("is_debut_director", "is_debut_cast", *GENRE_COLUMNS)
    for bin_col in binary_cols:
        assert set(feature_x[bin_col].unique()) <= {0, 1}, f"Non-binary values in {bin_col}"

    assert feature_table["movie_text"].str.startswith("Title: ").all()
    assert feature_table["movie_text"].str.contains(r" \| Cast: ", regex=True).all()


def test_feature_table_enforces_max_null_rates_and_non_nullable_columns(tmp_path: Path) -> None:
    """[CONTRACT-03][Null-Budget] Enforce 0% null on required cols and consistent debut flags."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
        )
        feature_table = transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    non_nullable_cols = (
        *METADATA_COLUMNS,
        *GENRE_COLUMNS,
        *TEXT_COLUMNS,
        "director_prev_movies_count",
        "is_debut_director",
        "cast_top3_prev_movies_sum",
        "is_debut_cast",
    )
    for col in non_nullable_cols:
        null_rate = float(feature_table[col].isna().mean())
        assert null_rate == 0.0, f"Non-nullable column '{col}' had null_rate={null_rate:.2%}"

    debut_dir_mask = feature_table["is_debut_director"] == 1
    assert feature_table.loc[debut_dir_mask, "director_prev_avg_rating"].isna().all()
    assert feature_table.loc[~debut_dir_mask, "director_prev_avg_rating"].notna().all()

    debut_cast_mask = feature_table["is_debut_cast"] == 1
    assert feature_table.loc[debut_cast_mask, "cast_top3_prev_avg_rating"].isna().all()
    assert feature_table.loc[~debut_cast_mask, "cast_top3_prev_avg_rating"].notna().all()

    assert float(feature_table["runtime_minutes"].isna().mean()) <= 0.10
