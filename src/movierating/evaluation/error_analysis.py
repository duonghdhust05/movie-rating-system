"""Phan tich sai so Top 20 phim du doan lech nhat tren Test 2025 (Owner: TV4)."""

from pathlib import Path

import pandas as pd


def export_top_errors(df_test: pd.DataFrame, output_path: Path, top_n: int = 20) -> pd.DataFrame:
    """Loc va xuat Top N phim co abs(target_rating - y_hat) lon nhat."""
    raise NotImplementedError("TODO(TV4): Cai dat export_top_errors")
