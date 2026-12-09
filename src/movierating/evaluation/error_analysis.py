"""Phan tich sai so Top N phim du doan lech nhat tren Test 2025 (Owner: TV4)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

TARGET_COL = "target_rating"
PRED_COL = "y_hat"


def export_top_errors(df_test: pd.DataFrame, output_path: Path, top_n: int = 20) -> pd.DataFrame:
    """Loc va xuat Top N phim co abs(target_rating - y_hat) lon nhat ra CSV.

    Them 2 cot: `error = y_hat - target_rating` (duong = du doan cao hon thuc te) va
    `abs_error`. Sap xep giam dan theo `abs_error` (on dinh, giu thu tu goc khi bang nhau).
    Fail-closed: nem ValueError khi thieu cot, chua NaN/Inf hoac top_n <= 0.
    """
    if top_n <= 0:
        raise ValueError(f"top_n phai > 0, nhan {top_n!r}")
    missing = [c for c in (TARGET_COL, PRED_COL) if c not in df_test.columns]
    if missing:
        raise ValueError(f"Thieu cot bat buoc cho error analysis: {missing}")

    y_true = df_test[TARGET_COL].to_numpy(dtype=np.float64)
    y_hat = df_test[PRED_COL].to_numpy(dtype=np.float64)
    if not (np.isfinite(y_true).all() and np.isfinite(y_hat).all()):
        raise ValueError("target_rating / y_hat chua NaN/Inf; hay xu ly truoc khi phan tich.")

    result = df_test.copy()
    result["error"] = y_hat - y_true
    result["abs_error"] = np.abs(result["error"])
    top = (
        result.sort_values("abs_error", ascending=False, kind="mergesort")
        .head(top_n)
        .reset_index(drop=True)
    )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(output_path, index=False, encoding="utf-8")
    return top
