"""Tinh metrics hoi quy, danh gia theo lat cat va Model Gate (Owner: TV4).

Single Source of Truth cho moi con so MAE/RMSE/R2 trong du an: TV3 (model_comparison.csv),
TV4 (Test 2025, Prospective) va Model Gate deu goi chung cac ham o day.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

METRIC_KEYS: tuple[str, ...] = ("mae", "rmse", "r2", "within_0_5_pct", "within_1_0_pct")
LOW_VOTES_BAND = "100-999"
HIGH_VOTES_BAND = ">=1000"
VOTES_BAND_EDGE = 1000
_GATE_TOLERANCE = 1e-9

SLICE_COLUMNS: tuple[str, ...] = (
    "slice_family",
    "slice_value",
    "n",
    "mae",
    "rmse",
    "bias",
    "within_0_5_pct",
    "within_1_0_pct",
)


def _as_1d_float(values: object, name: str) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError(f"{name} rong, khong the tinh metrics.")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} chua NaN/Inf; hay xu ly truoc khi danh gia.")
    return arr


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tinh mae, rmse, r2, within_0_5_pct va within_1_0_pct (phan tram 0-100).

    Fail-closed: nem ValueError khi rong, lech do dai hoac chua NaN/Inf.
    `r2` tra NaN khi y_true hang so (khong dinh nghia duoc).
    """
    true_arr = _as_1d_float(y_true, "y_true")
    pred_arr = _as_1d_float(y_pred, "y_pred")
    if true_arr.shape != pred_arr.shape:
        raise ValueError(f"Lech do dai: y_true={true_arr.shape}, y_pred={pred_arr.shape}")

    abs_err = np.abs(pred_arr - true_arr)
    ss_res = float(np.sum((true_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((true_arr - true_arr.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")

    return {
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(abs_err**2))),
        "r2": float(r2),
        "within_0_5_pct": float(np.mean(abs_err <= 0.5 + _GATE_TOLERANCE) * 100.0),
        "within_1_0_pct": float(np.mean(abs_err <= 1.0 + _GATE_TOLERANCE) * 100.0),
    }


def should_promote_model(
    val_mae: float,
    baseline_mae: float,
    min_improvement: float = 0.05,
) -> bool:
    """Tra ve True neu val_mae giam it nhat `min_improvement` (ti le) so voi baseline_mae."""
    for name, value in (("val_mae", val_mae), ("baseline_mae", baseline_mae)):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} phai la so huu han >= 0, nhan {value!r}")
    if baseline_mae == 0.0:
        raise ValueError("baseline_mae = 0 khong the dung lam moc so sanh.")
    if not 0.0 <= min_improvement < 1.0:
        raise ValueError("min_improvement phai nam trong [0, 1).")

    improvement = (baseline_mae - val_mae) / baseline_mae
    return bool(improvement + _GATE_TOLERANCE >= min_improvement)


def relative_improvement(val_mae: float, baseline_mae: float) -> float:
    """Ti le cai thien MAE so voi baseline (0.05 = 5%) de log len MLflow/bao cao."""
    if baseline_mae <= 0.0:
        raise ValueError("baseline_mae phai > 0.")
    return float((baseline_mae - val_mae) / baseline_mae)


def _slice_row(family: str, value: str, part: pd.DataFrame, target: str, pred: str) -> dict:
    err = part[pred].to_numpy(np.float64) - part[target].to_numpy(np.float64)
    abs_err = np.abs(err)
    return {
        "slice_family": family,
        "slice_value": value,
        "n": len(part),
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "bias": float(err.mean()),
        "within_0_5_pct": float(np.mean(abs_err <= 0.5 + _GATE_TOLERANCE) * 100.0),
        "within_1_0_pct": float(np.mean(abs_err <= 1.0 + _GATE_TOLERANCE) * 100.0),
    }


def evaluate_by_slices(
    df: pd.DataFrame,
    pred_col: str = "y_hat",
    votes_col: str = "eval_num_votes",
    target_col: str = "target_rating",
    min_slice_size: int = 30,
) -> pd.DataFrame:
    """Phan ra sai so theo lat cat (NFR-ML-07).

    Lat cat: overall, tang vote (100-999 vs >=1000), is_debut_director, is_debut_cast,
    release_year va tung cot genre_* (multi-label, chi giu nhom co >= min_slice_size phim).
    Cot lat cat nao khong co trong df se duoc bo qua; thieu target/pred thi nem KeyError.
    """
    missing = [col for col in (target_col, pred_col) if col not in df.columns]
    if missing:
        raise KeyError(f"Thieu cot bat buoc cho evaluate_by_slices: {missing}")
    data = df.dropna(subset=[target_col, pred_col])
    if data.empty:
        raise ValueError("Khong con dong hop le sau khi bo NaN o target/pred.")

    groups = [("overall", "all", data)]
    groups += _votes_groups(data, votes_col)
    groups += _categorical_groups(data)
    groups += _genre_groups(data, min_slice_size)
    rows = [_slice_row(fam, val, part, target_col, pred_col) for fam, val, part in groups]
    return pd.DataFrame(rows, columns=list(SLICE_COLUMNS))


SliceGroup = tuple[str, str, pd.DataFrame]


def _votes_groups(data: pd.DataFrame, votes_col: str) -> list[SliceGroup]:
    if votes_col not in data.columns:
        return []
    votes = data[votes_col].to_numpy(np.float64)
    masks = ((LOW_VOTES_BAND, votes < VOTES_BAND_EDGE), (HIGH_VOTES_BAND, votes >= VOTES_BAND_EDGE))
    return [("votes_band", label, data[mask]) for label, mask in masks if mask.any()]


def _categorical_groups(data: pd.DataFrame) -> list[SliceGroup]:
    groups: list[SliceGroup] = []
    for col in ("is_debut_director", "is_debut_cast", "release_year"):
        if col in data.columns:
            keys = data[col].fillna(-1).astype(int)
            groups += [(col, str(key), part) for key, part in data.groupby(keys)]
    return groups


def _genre_groups(data: pd.DataFrame, min_slice_size: int) -> list[SliceGroup]:
    genre_cols = sorted(col for col in data.columns if str(col).startswith("genre_"))
    parts = ((col, data[data[col] == 1]) for col in genre_cols)
    return [("genre", col, part) for col, part in parts if len(part) >= min_slice_size]
