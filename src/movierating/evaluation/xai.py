"""SHAP Explainability cho toan cuc va tung phim don le (Owner: TV4)."""

from typing import Any

import pandas as pd


def build_explainer(model: Any) -> Any:
    """Tao shap.TreeExplainer cho mo hinh cay (LightGBM/CatBoost/XGBoost/RF)."""
    raise NotImplementedError("TODO(TV4): Cai dat build_explainer")


def explain_single(
    explainer: Any,
    X_single_row: pd.DataFrame,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Tra ve Top K yeu to SHAP dang [{'feature': ..., 'value': ..., 'shap_impact': ...}]."""
    raise NotImplementedError("TODO(TV4): Cai dat explain_single")
