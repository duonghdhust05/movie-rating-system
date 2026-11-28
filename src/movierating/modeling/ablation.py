"""Ablation Study chung minh dong gop cua tung nhom feature (Owner: TV3)."""

from pathlib import Path

import pandas as pd


def run_ablation_study(feature_path: Path, output_path: Path) -> pd.DataFrame:
    """Danh gia 4 cau hinh: IMDb co ban -> +Cast/Crew -> +Budget/Country -> +Plot Embeddings."""
    raise NotImplementedError("TODO(TV3): Cai dat run_ablation_study")
