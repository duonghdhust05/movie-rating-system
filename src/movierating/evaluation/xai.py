"""SHAP Explainability cho toan cuc va tung phim don le (Owner: TV4)."""

from __future__ import annotations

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
