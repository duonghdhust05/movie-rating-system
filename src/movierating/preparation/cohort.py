"""Loc cohort, chia temporal split va chan cac cot gay Data Leakage (Owner: TV2)."""

import pandas as pd


def assign_temporal_split(df: pd.DataFrame) -> pd.DataFrame:
    """Gan cot split: <=2023 train, 2024 val, 2025 test, >=2026 prospective."""
    raise NotImplementedError("TODO(TV2): Cai dat assign_temporal_split")


def assert_no_forbidden_columns(feature_df: pd.DataFrame) -> None:
    """Kiem tra feature_df khong chua cot nao trong FORBIDDEN_LEAKAGE_COLUMNS."""
    raise NotImplementedError("TODO(TV2): Cai dat assert_no_forbidden_columns")
