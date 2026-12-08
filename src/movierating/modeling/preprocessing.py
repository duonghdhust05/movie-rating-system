"""EDA feature selection, missing indicators, median imputation & scaling (Owner: TV3).

Dong bo tuyet doi voi Cells 20-24 cua `notebooks/IMDb_Rating_Jina_TabM.ipynb`:
- Chon 32/38 dac trung tabular sau EDA (`SELECTED_FEATURE_COLS`)
- Sinh 3 co thieu (`is_runtime_missing`, `is_director_age_missing`, `is_cast_age_missing`) -> 35 cot
- Fit median imputation va z-score standardization CHI tren `train` (giu binary `genre_*`/`is_*`
  nguyen 0/1) va xuat dung format `tabular_preprocessing.npz` cho `IMDbRatingPredictor`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from movierating.preparation.cohort import assert_no_forbidden_columns
from movierating.preparation.transformer import FEATURE_COLUMNS

DROP_REASONS: dict[str, str] = {
    "genre_Film_Noir": "Zero variance",
    "genre_Short": "Zero variance",
    "genre_Game_Show": "Only 1 training sample",
    "genre_Talk_Show": "Only 3 training samples",
    "writer_age": "High missing rate and correlation with director_age",
    "cast_top3_max_age": "High correlation with cast_top3_avg_age",
}

SELECTED_FEATURE_COLS: tuple[str, ...] = tuple(
    col for col in FEATURE_COLUMNS if col not in DROP_REASONS
)

MISSING_INDICATORS: dict[str, str] = {
    "is_runtime_missing": "runtime_minutes",
    "is_director_age_missing": "director_age",
    "is_cast_age_missing": "cast_top3_avg_age",
}

FINAL_FEATURE_COLS: tuple[str, ...] = (
    *SELECTED_FEATURE_COLS,
    *tuple(MISSING_INDICATORS.keys()),
)


def is_binary_feature(col: str) -> bool:
    """Tra ve True neu cot la dac trung nhi phan (`genre_*` hoac `is_*`)."""
    return col.startswith("genre_") or col.startswith("is_")


def build_tabular_frame(
    data: pd.DataFrame,
    selected_cols: tuple[str, ...] = SELECTED_FEATURE_COLS,
    missing_indicators: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Chon 32 cot sau EDA va bo sung 3 co thieu -> DataFrame 35 cot (khop Cell 23)."""
    indicators = MISSING_INDICATORS if missing_indicators is None else missing_indicators
    missing_cols = [col for col in selected_cols if col not in data.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required selected columns: {missing_cols}")

    result = data[list(selected_cols)].copy()
    assert_no_forbidden_columns(result)

    for indicator, source in indicators.items():
        if source not in result.columns:
            raise ValueError(f"Missing indicator source column {source!r} not in selected_cols")
        result[indicator] = result[source].isna().astype(np.float32)

    final_cols = [*selected_cols, *indicators.keys()]
    return result[final_cols]


class TabularPreprocessor:
    """Fit median imputation & z-score scaling tren `train` (khop `tabular_preprocessing.npz`)."""

    def __init__(
        self,
        *,
        selected_cols: tuple[str, ...] = SELECTED_FEATURE_COLS,
        missing_indicators: dict[str, str] | None = None,
    ) -> None:
        self.selected_cols: tuple[str, ...] = tuple(selected_cols)
        self.missing_indicators: dict[str, str] = (
            dict(MISSING_INDICATORS) if missing_indicators is None else dict(missing_indicators)
        )
        self.feature_cols: tuple[str, ...] = (
            *self.selected_cols,
            *tuple(self.missing_indicators.keys()),
        )
        self.binary_mask: np.ndarray = np.array(
            [is_binary_feature(col) for col in self.feature_cols],
            dtype=bool,
        )
        self.median_: np.ndarray | None = None
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def _require_fitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.median_ is None or self.center_ is None or self.scale_ is None:
            raise RuntimeError("TabularPreprocessor must be fitted before calling transform/save.")
        return self.median_, self.center_, self.scale_

    def fit(self, train_df: pd.DataFrame) -> TabularPreprocessor:
        """Fit imputation medians va scaling params chi tren tap train."""
        if train_df.empty:
            raise ValueError("Cannot fit TabularPreprocessor on an empty DataFrame.")

        tabular_df = build_tabular_frame(
            train_df,
            selected_cols=self.selected_cols,
            missing_indicators=self.missing_indicators,
        )
        x_raw = tabular_df.to_numpy(dtype=np.float32, copy=True)
        x_raw[~np.isfinite(x_raw)] = np.nan

        med = np.nanmedian(x_raw, axis=0).astype(np.float32)
        if not np.isfinite(med).all():
            bad_cols = [
                col
                for col, val in zip(self.feature_cols, med.tolist(), strict=True)
                if not np.isfinite(val)
            ]
            raise ValueError(
                f"All-NaN columns detected during TabularPreprocessor.fit(): {bad_cols}"
            )

        x_imp = np.where(np.isnan(x_raw), med, x_raw).astype(np.float32)
        center = x_imp.mean(axis=0).astype(np.float32)
        scale = x_imp.std(axis=0).astype(np.float32)

        center[self.binary_mask] = 0.0
        scale[self.binary_mask] = 1.0
        scale[scale < 1e-6] = 1.0

        self.median_ = med
        self.center_ = center
        self.scale_ = scale
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Bien doi DataFrame thanh ma tran float32 (N, 35) khong NaN/Inf."""
        med, center, scale = self._require_fitted()
        tabular_df = build_tabular_frame(
            df,
            selected_cols=self.selected_cols,
            missing_indicators=self.missing_indicators,
        )
        if tabular_df.empty:
            return np.empty((0, len(self.feature_cols)), dtype=np.float32)

        x_raw = tabular_df.to_numpy(dtype=np.float32, copy=True)
        x_raw[~np.isfinite(x_raw)] = np.nan
        x_imp = np.where(np.isnan(x_raw), med, x_raw)
        x_scaled = ((x_imp - center) / scale).astype(np.float32)
        if not np.isfinite(x_scaled).all():
            raise ValueError("Non-finite values produced by TabularPreprocessor.transform()")
        return x_scaled

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        return self.fit(train_df).transform(train_df)

    def save_npz(self, path: Path) -> None:
        """Luu `tabular_preprocessing.npz` dung cau truc khoa cua TV3 handover."""
        med, center, scale = self._require_fitted()
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            feature_cols=np.array(self.feature_cols),
            selected_cols=np.array(self.selected_cols),
            indicator_names=np.array(list(self.missing_indicators.keys())),
            indicator_sources=np.array(list(self.missing_indicators.values())),
            median=med,
            center=center,
            scale=scale,
        )

    def save_selected_features(self, path: Path) -> None:
        """Luu danh sach 32 cot da chon ra `selected_features.json`."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(list(self.selected_cols), indent=2), encoding="utf-8")

    @classmethod
    def load_npz(cls, path: Path) -> TabularPreprocessor:
        """Nap lai `TabularPreprocessor` tu file `tabular_preprocessing.npz` da luu."""
        with np.load(path, allow_pickle=False) as cfg:
            selected = tuple(str(c) for c in cfg["selected_cols"].tolist())
            indicators = dict(
                zip(
                    (str(k) for k in cfg["indicator_names"].tolist()),
                    (str(v) for v in cfg["indicator_sources"].tolist()),
                    strict=True,
                )
            )
            instance = cls(selected_cols=selected, missing_indicators=indicators)
            instance.median_ = np.asarray(cfg["median"], dtype=np.float32)
            instance.center_ = np.asarray(cfg["center"], dtype=np.float32)
            instance.scale_ = np.asarray(cfg["scale"], dtype=np.float32)
        return instance
