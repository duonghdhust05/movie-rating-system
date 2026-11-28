"""Phan tich EDA 2015-2025 va xuat bieu do bao cao (Owner: TV3)."""

from pathlib import Path

import pandas as pd


def generate_eda_reports(df: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Xuat 4 bieu do EDA (rating distribution, genre avg, yearly trend, correlation)."""
    raise NotImplementedError("TODO(TV3): Cai dat generate_eda_reports")
