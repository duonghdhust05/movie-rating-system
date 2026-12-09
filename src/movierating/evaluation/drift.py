"""Giam sat Data Drift giua tap Train va tap Test/Prospective bang KS-test (Owner: TV4)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DEFAULT_ALPHA = 0.05
# Voi n hang nghin mau, p-value gan nhu luon < 0.05: dung KS statistic lam muc do (effect size).
KS_SEVERITY_THRESHOLDS: tuple[tuple[float, str], ...] = ((0.2, "high"), (0.1, "moderate"))

# 10 bien lien tuc thuc co trong bang chuan 45 cot (HANDOVER_CHECKLIST TV4-5).
DRIFT_FEATURES: tuple[str, ...] = (
    "runtime_minutes",
    "director_prev_movies_count",
    "director_prev_avg_rating",
    "cast_top3_prev_movies_sum",
    "cast_top3_prev_avg_rating",
    "director_age",
    "writer_age",
    "cast_top3_avg_age",
    "cast_top3_min_age",
    "cast_top3_max_age",
)


def ks_severity(ks_stat: float) -> str:
    """Phan loai muc do drift theo KS statistic: high >= 0.2, moderate >= 0.1, con lai low."""
    for threshold, label in KS_SEVERITY_THRESHOLDS:
        if ks_stat >= threshold:
            return label
    return "low"


def _clean_numeric(series: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
    return arr[np.isfinite(arr)]


def compute_feature_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    numeric_cols: list[str],
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, Any]:
    """Chay KS-test hai mau cho tung cot, bo qua NaN/Inf tung phia.

    Tra ve dict JSON-serializable:
    `{"alpha", "n_reference", "n_current", "features": {col: {...}}, "drifted_features": [...]}`.
    Mot cot bi danh dau drift khi p_value < alpha. Cot khong du du lieu (rong sau khi bo NaN)
    duoc ghi `status="insufficient_data"` va khong tinh la drift.
    Fail-closed: nem ValueError khi thieu cot hoac alpha khong hop le.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha phai nam trong (0, 1), nhan {alpha!r}")
    if not numeric_cols:
        raise ValueError("numeric_cols rong, khong co gi de kiem dinh drift.")
    missing = sorted(
        {c for c in numeric_cols if c not in reference_df.columns}
        | {c for c in numeric_cols if c not in current_df.columns}
    )
    if missing:
        raise ValueError(f"Thieu cot de kiem dinh drift: {missing}")

    features: dict[str, dict[str, Any]] = {}
    drifted: list[str] = []
    for col in numeric_cols:
        ref = _clean_numeric(reference_df[col])
        cur = _clean_numeric(current_df[col])
        entry: dict[str, Any] = {"n_reference": int(ref.size), "n_current": int(cur.size)}
        if ref.size == 0 or cur.size == 0:
            entry.update(
                {
                    "ks_stat": None,
                    "p_value": None,
                    "drift": False,
                    "status": "insufficient_data",
                }
            )
        else:
            result = ks_2samp(ref, cur)
            p_value = float(result.pvalue)
            is_drift = bool(p_value < alpha)
            entry.update(
                {
                    "ks_stat": float(result.statistic),
                    "p_value": p_value,
                    "drift": is_drift,
                    "severity": ks_severity(float(result.statistic)),
                    "status": "ok",
                    "reference_mean": float(ref.mean()),
                    "current_mean": float(cur.mean()),
                    "reference_median": float(np.median(ref)),
                    "current_median": float(np.median(cur)),
                }
            )
            if is_drift:
                drifted.append(col)
        features[col] = entry

    return {
        "alpha": float(alpha),
        "n_reference": int(len(reference_df)),
        "n_current": int(len(current_df)),
        "features": features,
        "drifted_features": drifted,
    }
