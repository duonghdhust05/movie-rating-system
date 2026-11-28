"""Tao Text Embeddings tu plot summary bang sentence-transformers + PCA (Owner: TV2)."""

from typing import Any

import pandas as pd


def build_plot_embeddings(
    df: pd.DataFrame,
    n_components: int = 16,
    train_mask: pd.Series | None = None,
) -> tuple[pd.DataFrame, Any]:
    """Sinh plot_emb_0..N (chi fit PCA tren tap train de chong leakage)."""
    raise NotImplementedError("TODO(TV2): Cai dat build_plot_embeddings")
