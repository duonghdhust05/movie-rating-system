"""Tao Text Embeddings tu plot summary bang sentence-transformers + PCA (Owner: TV2)."""

from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
PCA_RANDOM_STATE = 42
TRAIN_MAX_YEAR = 2023


@lru_cache(maxsize=2)
def get_embedding_encoder(model_name: str = DEFAULT_EMBEDDING_MODEL) -> Any:
    """Tai va cache SentenceTransformer encoder trong RAM cho batch va API."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _clean_str(value: Any) -> str:
    if value is None or isinstance(value, list | tuple | dict | set | np.ndarray):
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        return "" if stripped == r"\N" else stripped
    if pd.isna(value):
        return ""
    stripped = str(value).strip()
    return "" if stripped == r"\N" else stripped


def _format_genres_fallback(raw_genres: Any) -> str:
    if isinstance(raw_genres, list | tuple):
        parts = [_clean_str(item) for item in raw_genres]
        return ",".join(part for part in parts if part)
    return _clean_str(raw_genres)


def _prepare_texts_and_char_lens(df: pd.DataFrame) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    char_lens: list[int] = []
    for row in df.to_dict(orient="records"):
        raw_plot = _clean_str(row.get("plot_summary"))
        if raw_plot:
            texts.append(raw_plot)
            char_lens.append(len(raw_plot))
            continue

        title = _clean_str(row.get("primary_title")) or _clean_str(row.get("title"))
        genres = _format_genres_fallback(row.get("genres"))
        fallback = " - ".join(part for part in (title, genres) if part) or "unknown"
        texts.append(fallback)
        char_lens.append(0)
    return texts, char_lens


def _resolve_train_mask(df: pd.DataFrame, train_mask: pd.Series | None) -> np.ndarray:
    if train_mask is not None:
        if len(train_mask) != len(df):
            raise ValueError(
                f"train_mask length ({len(train_mask)}) must match df length ({len(df)})"
            )
        mask = train_mask.fillna(False).to_numpy(dtype=bool)
    elif "split" in df.columns:
        mask = (
            df["split"]
            .astype("string")
            .str.strip()
            .str.lower()
            .eq("train")
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    elif "release_year" in df.columns or "start_year" in df.columns:
        year_col = "release_year" if "release_year" in df.columns else "start_year"
        years = pd.to_numeric(df[year_col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(years) & (years <= TRAIN_MAX_YEAR)
    else:
        raise ValueError(
            "train_mask is required when df has neither 'split' nor 'release_year'/'start_year'"
        )

    if not mask.any():
        raise ValueError("train_mask selects 0 train rows; cannot fit PCA")
    return mask


def _encode_texts(texts: list[str], encoder: Any | None) -> np.ndarray:
    active_encoder = encoder if encoder is not None else get_embedding_encoder()
    raw = active_encoder.encode(texts, show_progress_bar=False)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError(f"Expected 2D embeddings with {len(texts)} rows, got shape {arr.shape!r}")
    if not np.isfinite(arr).all():
        raise ValueError("Encoder produced non-finite (NaN/Inf) embedding values")
    return arr


def _build_output_df(
    char_lens: list[int],
    reduced: np.ndarray,
    index: pd.Index,
) -> pd.DataFrame:
    data: dict[str, Any] = {"plot_char_len": np.asarray(char_lens, dtype=np.int64)}
    for idx in range(reduced.shape[1]):
        data[f"plot_emb_{idx}"] = reduced[:, idx].astype(np.float64)
    return pd.DataFrame(data, index=index)


def _clean_str(value: Any) -> str:
    if value is None or isinstance(value, list | tuple | dict | set | np.ndarray):
        return ""
    if isinstance(value, str):
        stripped = value.strip()
        return "" if stripped == r"\N" else stripped
    if pd.isna(value):
        return ""
    stripped = str(value).strip()
    return "" if stripped == r"\N" else stripped


def _format_genres_fallback(raw_genres: Any) -> str:
    if isinstance(raw_genres, list | tuple):
        parts = [_clean_str(item) for item in raw_genres]
        return ",".join(part for part in parts if part)
    return _clean_str(raw_genres)


def _prepare_texts_and_char_lens(df: pd.DataFrame) -> tuple[list[str], list[int]]:
    texts: list[str] = []
    char_lens: list[int] = []
    for row in df.to_dict(orient="records"):
        raw_plot = _clean_str(row.get("plot_summary"))
        if raw_plot:
            texts.append(raw_plot)
            char_lens.append(len(raw_plot))
            continue

        title = _clean_str(row.get("primary_title")) or _clean_str(row.get("title"))
        genres = _format_genres_fallback(row.get("genres"))
        fallback = " - ".join(part for part in (title, genres) if part) or "unknown"
        texts.append(fallback)
        char_lens.append(0)
    return texts, char_lens


def _resolve_train_mask(df: pd.DataFrame, train_mask: pd.Series | None) -> np.ndarray:
    if train_mask is not None:
        if len(train_mask) != len(df):
            raise ValueError(
                f"train_mask length ({len(train_mask)}) must match df length ({len(df)})"
            )
        mask = train_mask.fillna(False).to_numpy(dtype=bool)
    elif "split" in df.columns:
        mask = (
            df["split"]
            .astype("string")
            .str.strip()
            .str.lower()
            .eq("train")
            .fillna(False)
            .to_numpy(dtype=bool)
        )
    elif "release_year" in df.columns or "start_year" in df.columns:
        year_col = "release_year" if "release_year" in df.columns else "start_year"
        years = pd.to_numeric(df[year_col], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(years) & (years <= TRAIN_MAX_YEAR)
    else:
        raise ValueError(
            "train_mask is required when df has neither 'split' nor 'release_year'/'start_year'"
        )

    if not mask.any():
        raise ValueError("train_mask selects 0 train rows; cannot fit PCA")
    return mask


def _encode_texts(texts: list[str], encoder: Any | None) -> np.ndarray:
    active_encoder = encoder if encoder is not None else get_embedding_encoder()
    raw = active_encoder.encode(texts, show_progress_bar=False)
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] != len(texts):
        raise ValueError(f"Expected 2D embeddings with {len(texts)} rows, got shape {arr.shape!r}")
    if not np.isfinite(arr).all():
        raise ValueError("Encoder produced non-finite (NaN/Inf) embedding values")
    return arr


def _build_output_df(
    char_lens: list[int],
    reduced: np.ndarray,
    index: pd.Index,
) -> pd.DataFrame:
    data: dict[str, Any] = {"plot_char_len": np.asarray(char_lens, dtype=np.int64)}
    for idx in range(reduced.shape[1]):
        data[f"plot_emb_{idx}"] = reduced[:, idx].astype(np.float64)
    return pd.DataFrame(data, index=index)


def build_plot_embeddings(
    df: pd.DataFrame,
    n_components: int = 16,
    train_mask: pd.Series | None = None,
    encoder: Any | None = None,
) -> tuple[pd.DataFrame, PCA]:
    """Sinh plot_char_len va plot_emb_0..N-1 (chi fit PCA tren tap train de chong leakage)."""
    if isinstance(n_components, bool) or not isinstance(n_components, int) or n_components <= 0:
        raise ValueError(f"n_components must be a positive integer, got {n_components!r}")

    mask = _resolve_train_mask(df, train_mask)
    train_count = int(mask.sum())
    if train_count < n_components:
        raise ValueError(f"n_components={n_components} exceeds train sample count ({train_count})")
    mask = _resolve_train_mask(df, train_mask)
    train_count = int(mask.sum())
    if train_count < n_components:
        raise ValueError(f"n_components={n_components} exceeds train sample count ({train_count})")

    texts, char_lens = _prepare_texts_and_char_lens(df)
    raw_embeddings = _encode_texts(texts, encoder)
    if raw_embeddings.shape[1] < n_components:
        raise ValueError(
            f"n_components={n_components} exceeds embedding dimension ({raw_embeddings.shape[1]})"
        )

    pca = PCA(
        n_components=n_components,
        svd_solver="full",
        random_state=PCA_RANDOM_STATE,
    )
    pca.fit(raw_embeddings[mask])
    reduced = np.asarray(pca.transform(raw_embeddings), dtype=np.float64)
    return _build_output_df(char_lens, reduced, df.index), pca


def transform_plot_embeddings(
    df: pd.DataFrame,
    pca_model: Any,
    encoder: Any | None = None,
) -> pd.DataFrame:
    """Bien doi plot_summary thanh plot_char_len + plot_emb_0..N-1 bang PCA da fit."""
    if pca_model is None:
        raise ValueError("pca_model must not be None")

    if df.empty:
        n_comp = int(getattr(pca_model, "n_components_", getattr(pca_model, "n_components", 0)))
        cols = ["plot_char_len"] + [f"plot_emb_{i}" for i in range(n_comp)]
        return pd.DataFrame(columns=cols, index=df.index)

    texts, char_lens = _prepare_texts_and_char_lens(df)
    raw_embeddings = _encode_texts(texts, encoder)
    reduced = np.asarray(pca_model.transform(raw_embeddings), dtype=np.float64)
    return _build_output_df(char_lens, reduced, df.index)


def save_pca_model(pca_model: Any, output_path: Path) -> Path:
    """Luu PCA model ra dia bang joblib."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pca_model, output_path)
    return output_path


def load_pca_model(model_path: Path) -> Any:
    """Nap PCA model tu dia bang joblib."""
    if not model_path.is_file():
        raise FileNotFoundError(f"PCA model file not found: {model_path}")
    return joblib.load(model_path)
