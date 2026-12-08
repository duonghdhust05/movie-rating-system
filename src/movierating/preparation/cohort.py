"""Loc cohort, chia temporal split va chan cac cot gay Data Leakage (Owner: TV2)."""

import numpy as np
import pandas as pd

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS, settings

TRAIN_MAX_YEAR = 2023
VAL_YEAR = 2024
TEST_YEAR = 2025
MIN_VALID_RATING = 1.0
MAX_VALID_RATING = 10.0

NON_FEATURE_METADATA_COLUMNS: frozenset[str] = frozenset(
    {
        "tconst",
        "release_year",
        "split",
        "target_rating",
        "eval_num_votes",
    }
)
TEXT_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "primary_title",
        "movie_text",
    }
)
_FORBIDDEN_LOWER: frozenset[str] = frozenset(
    {col.lower() for col in FORBIDDEN_LEAKAGE_COLUMNS} | {"eval_num_votes"}
)
_METADATA_LOWER: frozenset[str] = frozenset(col.lower() for col in NON_FEATURE_METADATA_COLUMNS)
_TEXT_LOWER: frozenset[str] = frozenset(col.lower() for col in TEXT_FEATURE_COLUMNS)


def filter_valid_cohort(
    df: pd.DataFrame,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Loc phim co num_votes >= min_num_votes (mac dinh settings.MIN_NUM_VOTES = 100).

    Luu y: Neu TV3 thu nghiem sample_weight, giu cot metadata rieng (vd eval_num_votes)
    va KHONG dua num_votes vao tap feature X.
    """
    min_votes = settings.MIN_NUM_VOTES if min_num_votes is None else min_num_votes
    if isinstance(min_votes, bool) or not isinstance(min_votes, int) or min_votes < 0:
        raise ValueError(f"min_num_votes must be a non-negative integer, got {min_votes!r}")
    if "num_votes" not in df.columns:
        raise ValueError("df is missing required column: 'num_votes'")

    out = df.copy()
    votes = pd.to_numeric(out["num_votes"], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(votes) & (votes >= min_votes)

    rating_col = (
        "target_rating"
        if "target_rating" in out.columns
        else ("average_rating" if "average_rating" in out.columns else None)
    )
    if rating_col is not None:
        ratings = pd.to_numeric(out[rating_col], errors="coerce").to_numpy(dtype=float)
        mask &= np.isfinite(ratings) & (ratings >= MIN_VALID_RATING) & (ratings <= MAX_VALID_RATING)

    filtered = out.loc[mask].copy()
    filtered["eval_num_votes"] = np.rint(votes[mask]).astype("int64")
    filtered = filtered.drop(columns=["num_votes"]).reset_index(drop=True)
    return filtered


def assign_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Gan cot split: <=2023 train, 2024 val, 2025 test, >=2026 prospective."""
    if "release_year" in df.columns:
        year_col = "release_year"
    elif "start_year" in df.columns:
        year_col = "start_year"
    else:
        raise ValueError("df is missing required column: 'release_year' or 'start_year'")

    if "tconst" in df.columns:
        tconsts = df["tconst"].astype("string").str.strip()
        duplicates = tconsts[tconsts.duplicated()].dropna().unique().tolist()
        if duplicates:
            raise ValueError(f"Duplicate tconst detected across cohort: {duplicates[:5]}")

    out = df.copy()
    numeric_years = pd.to_numeric(out[year_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(numeric_years).all():
        raise ValueError("Missing or invalid release_year values detected in cohort")

    release_years = np.rint(numeric_years).astype("int64")
    out["release_year"] = release_years

    if out.empty:
        out["split"] = pd.Series(dtype="object")
        return out

    conditions = [
        release_years <= TRAIN_MAX_YEAR,
        release_years == VAL_YEAR,
        release_years == TEST_YEAR,
        release_years >= TEST_YEAR + 1,
    ]
    choices = ["train", "val", "test", "prospective"]
    out["split"] = np.select(conditions, choices, default="unknown")
    return out


def assert_no_forbidden_columns(feature_df: pd.DataFrame) -> None:
    """Kiem tra feature_df khong chua cot nao trong FORBIDDEN_LEAKAGE_COLUMNS."""
    violations = [
        str(col) for col in feature_df.columns if str(col).strip().lower() in _FORBIDDEN_LOWER
    ]
    if violations:
        raise ValueError(f"Forbidden leakage columns detected in features X: {violations}")


def extract_feature_matrix(
    df: pd.DataFrame,
    *,
    include_text: bool = False,
) -> pd.DataFrame:
    """Tach ma tran dac trung X sach (bo metadata/label) va tu chay assert_no_forbidden_columns.

    Mac dinh (`include_text=False`) tra ve ma tran so thuan (38 cot tabular).
    Dat `include_text=True` de giu them 2 cot van ban (`primary_title`, `movie_text`) cho
    mo hinh da phuong thuc (Jina + TabM).
    """
    excluded = _METADATA_LOWER if include_text else (_METADATA_LOWER | _TEXT_LOWER)
    feature_cols = [col for col in df.columns if str(col).strip().lower() not in excluded]
    feature_x = df[feature_cols].copy()
    assert_no_forbidden_columns(feature_x)
    return feature_x
