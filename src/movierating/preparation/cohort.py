"""Loc cohort, chia temporal split va chan cac cot gay Data Leakage (Owner: TV2)."""

import pandas as pd


def filter_valid_cohort(
    df: pd.DataFrame,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Loc phim co num_votes >= min_num_votes (mac dinh settings.MIN_NUM_VOTES = 100).

    Luu y: Neu TV3 thu nghiem sample_weight, giu cot metadata rieng (vd eval_num_votes)
    va KHONG dua num_votes vao tap feature X.
    """
    raise NotImplementedError("TODO(TV2): Cai dat filter_valid_cohort")


def assign_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Gan cot split: <=2023 train, 2024 val, 2025 test, >=2026 prospective."""
    raise NotImplementedError("TODO(TV2): Cai dat assign_temporal_split")


def assert_no_forbidden_columns(feature_df: pd.DataFrame) -> None:
    """Kiem tra feature_df khong chua cot nao trong FORBIDDEN_LEAKAGE_COLUMNS."""
    raise NotImplementedError("TODO(TV2): Cai dat assert_no_forbidden_columns")
