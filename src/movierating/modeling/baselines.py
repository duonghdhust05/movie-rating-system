"""Cac mo hinh Baseline chuan de do muc san hieu nang (Owner: TV3).

Gom 2 baseline gon sach:
- `ConstantMedianBaseline`: moc tham chieu chinh trong Notebook TV3 (Cells 44 & 50).
- `GenreMeanBaseline`: du doan bang trung binh cac the loai `genre_*` tren tap train.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class ConstantMedianBaseline:
    """Du doan diem IMDb bang trung vi `target_rating` cua tap train (khop Cells 44 & 50)."""

    def __init__(self) -> None:
        self.median_: float | None = None

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "target_rating",
    ) -> ConstantMedianBaseline:
        if target_col not in df.columns:
            raise ValueError(f"Missing target column {target_col!r} in training DataFrame.")
        y = pd.to_numeric(df[target_col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        y = y[np.isfinite(y)]
        if y.size == 0:
            raise ValueError("Cannot fit ConstantMedianBaseline: no valid finite target values.")
        self.median_ = float(np.median(y))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.median_ is None:
            raise RuntimeError("ConstantMedianBaseline must be fitted before predict().")
        return np.full(len(df), self.median_, dtype=np.float32)


class GenreMeanBaseline:
    """Du doan diem IMDb bang trung binh diem cac the loai `genre_* == 1` tren tap train."""

    def __init__(self) -> None:
        self.global_mean_: float | None = None
        self.genre_means_: dict[str, float] = {}

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "target_rating",
    ) -> GenreMeanBaseline:
        if target_col not in df.columns:
            raise ValueError(f"Missing target column {target_col!r} in training DataFrame.")
        y = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        valid_y = np.isfinite(y)
        if not valid_y.any():
            raise ValueError("Cannot fit GenreMeanBaseline: no valid finite target values.")

        self.global_mean_ = float(y[valid_y].mean())
        genre_cols = [col for col in df.columns if str(col).startswith("genre_")]
        genre_means: dict[str, float] = {}
        for col in genre_cols:
            active = valid_y & (pd.to_numeric(df[col], errors="coerce").fillna(0).to_numpy() == 1)
            if active.any():
                genre_means[col] = float(y[active].mean())
        self.genre_means_ = genre_means
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.global_mean_ is None:
            raise RuntimeError("GenreMeanBaseline must be fitted before predict().")
        n = len(df)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        available_genres = [col for col in self.genre_means_ if col in df.columns]
        if not available_genres:
            return np.full(n, self.global_mean_, dtype=np.float32)

        indicator_matrix = (
            df[available_genres].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy() == 1.0
        )
        weights = np.array([self.genre_means_[col] for col in available_genres], dtype=np.float64)
        counts = indicator_matrix.sum(axis=1)
        sums = indicator_matrix.astype(np.float64) @ weights
        preds = np.where(
            counts > 0,
            np.divide(sums, counts, out=np.full(n, self.global_mean_), where=counts > 0),
            self.global_mean_,
        )
        return np.clip(preds, 1.0, 10.0).astype(np.float32)
