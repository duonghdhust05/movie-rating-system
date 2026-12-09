"""SHAP Explainability cho toan cuc va tung phim don le (Owner: TV4)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap


def build_explainer(model: Any) -> shap.TreeExplainer:
    """Tao shap.TreeExplainer cho mo hinh cay (LightGBM/CatBoost/XGBoost/RF).

    Mo hinh PyTorch TabM/Jina cua TV3 khong dung ham nay: giai thich cuc bo khi serving do
    `IMDbRatingPredictorAdapter` (occlusion) dam nhan.
    """
    try:
        return shap.TreeExplainer(model)
    except Exception as exc:  # shap nem nhieu loai loi khac nhau cho model khong ho tro
        raise TypeError(
            f"build_explainer chi ho tro mo hinh cay, nhan {type(model).__name__}: {exc}"
        ) from exc


def _to_python_scalar(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    return value


def explain_single(
    explainer: Any,
    X_single_row: pd.DataFrame,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Tra ve Top K yeu to SHAP dang [{'feature': ..., 'value': ..., 'shap_impact': ...}].

    Sap xep giam dan theo |shap_impact|. Fail-closed khi dau vao khong dung 1 dong.
    """
    if top_k <= 0:
        raise ValueError(f"top_k phai > 0, nhan {top_k!r}")
    if not isinstance(X_single_row, pd.DataFrame) or len(X_single_row) != 1:
        raise ValueError("X_single_row phai la DataFrame dung 1 dong.")

    raw = explainer.shap_values(X_single_row)
    if isinstance(raw, list):  # mot so phien ban shap tra list theo output
        raw = raw[0]
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    if values.size != X_single_row.shape[1]:
        raise ValueError(
            f"So SHAP value ({values.size}) khong khop so cot ({X_single_row.shape[1]})."
        )

    order = np.argsort(-np.abs(values), kind="stable")[:top_k]
    row = X_single_row.iloc[0]
    return [
        {
            "feature": str(X_single_row.columns[i]),
            "value": _to_python_scalar(row.iloc[i]),
            "shap_impact": float(values[i]),
        }
        for i in order
    ]


def occlusion_importance(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    X: np.ndarray,
    groups: Mapping[str, tuple[Sequence[int], np.ndarray | float]],
    y_true: np.ndarray | None = None,
) -> pd.DataFrame:
    """Do quan trong toan cuc kieu occlusion (model-agnostic, dung cho TabM + Jina).

    Moi nhom `name -> (chi so cot, gia tri thay the)` duoc thay bang gia tri tham chieu
    (vd. trung vi train da scale; khoi text 256d -> tam 0). Tra DataFrame sap giam dan theo
    `mean_abs_delta` = trung binh |y_hat_goc - y_hat_occluded|; them `mae_increase` neu co y_true.
    """
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("X phai la ma tran 2 chieu khong rong.")
    if not groups:
        raise ValueError("groups rong.")
    base = np.asarray(predict_fn(X), dtype=np.float64).reshape(-1)
    base_mae = None
    if y_true is not None:
        y = np.asarray(y_true, dtype=np.float64).reshape(-1)
        base_mae = float(np.mean(np.abs(y - base)))

    rows: list[dict[str, Any]] = []
    for name, (cols, fill) in groups.items():
        idx = np.asarray(list(cols), dtype=int)
        if idx.size == 0 or idx.min() < 0 or idx.max() >= X.shape[1]:
            raise ValueError(f"Chi so cot khong hop le cho nhom {name!r}.")
        X_occ = X.copy()
        X_occ[:, idx] = np.asarray(fill, dtype=np.float32)
        pred = np.asarray(predict_fn(X_occ), dtype=np.float64).reshape(-1)
        row: dict[str, Any] = {
            "feature": name,
            "n_columns": int(idx.size),
            "mean_abs_delta": float(np.mean(np.abs(pred - base))),
        }
        if base_mae is not None:
            row["mae_increase"] = float(np.mean(np.abs(y - pred))) - base_mae
        rows.append(row)
    return (
        pd.DataFrame(rows)
        .sort_values("mean_abs_delta", ascending=False, kind="mergesort")
        .reset_index(drop=True)
    )


def plot_global_importance(
    importance: pd.DataFrame,
    output_path: Path,
    title: str = "Global feature importance (occlusion)",
    top_n: int = 20,
) -> Path:
    """Ve bar chart ngang Top N `mean_abs_delta` ra PNG (dung cho Tab 2 UI)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    top = importance.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.32 * len(top) + 1.4), dpi=150)
    ax.barh(top["feature"], top["mean_abs_delta"], color="#3b6ea8")
    ax.set_xlabel("Mean |change in predicted rating| when feature is occluded")
    ax.set_title(title, loc="left", fontsize=11)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)
    return output_path
