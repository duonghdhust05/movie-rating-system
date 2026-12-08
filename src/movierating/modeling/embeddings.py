"""Frozen Jina v5 Nano text embedding, SHA-256 cache, scaling & fusion (Owner: TV3).

Dong bo voi Cells 25-37 cua `notebooks/IMDb_Rating_Jina_TabM.ipynb`:
- Ma hoa `movie_text` bang frozen `jinaai/jina-embeddings-v5-text-nano-text-matching`
  (dim=256, max_length=192, normalize_embeddings=True) theo tung chunk memmap.
- Fit z-score scaling CHI tren tap train (`text_preprocessing.npz`).
- Ghep `[X_tab (35), X_text_scaled (256)] -> X_fusion (291)` cho `E02_Jina_TabM`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

DEFAULT_EMBEDDING_MODEL_ID = "jinaai/jina-embeddings-v5-text-nano-text-matching"
DEFAULT_EMBED_DIM = 256
DEFAULT_MAX_LENGTH = 192
DEFAULT_ENCODE_BATCH = 16
DEFAULT_ENCODE_CHUNK = 1024


class TextEncoderProtocol(Protocol):
    """Giao dien DI cho SentenceTransformer / encoder gia lap trong test offline."""

    def encode(
        self,
        texts: list[str],
        *,
        batch_size: int = DEFAULT_ENCODE_BATCH,
        truncate_dim: int = DEFAULT_EMBED_DIM,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray: ...


def compute_text_input_hash(df: pd.DataFrame) -> str:
    """Tinh fingerprint SHA-256 tren `(tconst, movie_text)` de xac thuc cache embedding."""
    for col in ("tconst", "movie_text"):
        if col not in df.columns:
            raise ValueError(f"DataFrame is missing required column for text hashing: {col!r}")
    hashed = pd.util.hash_pandas_object(df[["tconst", "movie_text"]], index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()


def load_jina_encoder(
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    *,
    revision: str | None = None,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str | None = None,
) -> tuple[Any, str | None]:
    """Nap frozen Jina v5 Nano encoder (lazy import `torch` & `sentence_transformers`)."""
    import torch
    from sentence_transformers import SentenceTransformer

    resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if str(resolved_device).startswith("cuda") else torch.float32

    resolved_revision = revision
    if resolved_revision is None:
        try:
            from huggingface_hub import HfApi

            resolved_revision = HfApi().model_info(model_id).sha
        except Exception:
            resolved_revision = None

    encoder = SentenceTransformer(
        model_id,
        revision=resolved_revision,
        trust_remote_code=True,
        device=str(resolved_device),
        model_kwargs={"dtype": dtype},
    )
    encoder.max_seq_length = max_length
    encoder.requires_grad_(False)
    encoder.eval()
    return encoder, resolved_revision


def _try_load_cached_embeddings(
    df: pd.DataFrame,
    *,
    embed_path: Path,
    ids_path: Path,
    config_path: Path,
    expected_hash: str,
    embed_dim: int,
    model_id: str,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if not (embed_path.is_file() and ids_path.is_file() and config_path.is_file()):
        return None
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("input_hash") != expected_hash
        or config.get("embedding_dim") != embed_dim
        or config.get("model_id") != model_id
    ):
        return None
    saved_ids = np.load(ids_path, allow_pickle=False)
    expected_ids = df["tconst"].to_numpy(dtype=str)
    if not np.array_equal(saved_ids, expected_ids):
        return None
    arr = np.load(embed_path, allow_pickle=False)
    if arr.shape != (len(df), embed_dim) or not np.isfinite(arr).all():
        return None
    return arr.astype(np.float32, copy=False), config


def encode_movie_texts(
    df: pd.DataFrame,
    *,
    out_dir: Path,
    encoder: TextEncoderProtocol | None = None,
    model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    revision: str | None = None,
    embed_dim: int = DEFAULT_EMBED_DIM,
    max_length: int = DEFAULT_MAX_LENGTH,
    batch_size: int = DEFAULT_ENCODE_BATCH,
    chunk_size: int = DEFAULT_ENCODE_CHUNK,
    device: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Ma hoa toan bo `movie_text` theo chunk memmap va luu cache SHA-256 (khop Cell 34)."""
    for col in ("tconst", "movie_text"):
        if col not in df.columns:
            raise ValueError(f"DataFrame is missing required column: {col!r}")
    if df["tconst"].duplicated().any():
        raise ValueError("Duplicate tconst values detected before text embedding.")
    if df["movie_text"].isna().any():
        raise ValueError("Null movie_text values detected before text embedding.")

    out_dir.mkdir(parents=True, exist_ok=True)
    embed_path = out_dir / "X_text_embeddings.npy"
    temp_embed_path = out_dir / "X_text_embeddings.tmp.npy"
    ids_path = out_dir / "embedding_movie_ids.npy"
    config_path = out_dir / "embedding_config.json"

    input_hash = compute_text_input_hash(df)
    cached = _try_load_cached_embeddings(
        df,
        embed_path=embed_path,
        ids_path=ids_path,
        config_path=config_path,
        expected_hash=input_hash,
        embed_dim=embed_dim,
        model_id=model_id,
    )
    if cached is not None:
        return cached

    active_encoder: Any = encoder
    resolved_revision = revision
    if active_encoder is None:
        active_encoder, resolved_revision = load_jina_encoder(
            model_id=model_id,
            revision=revision,
            max_length=max_length,
            device=device,
        )

    n_rows = len(df)
    movie_ids = df["tconst"].to_numpy(dtype=str)
    start = time.perf_counter()

    memmap = np.lib.format.open_memmap(
        temp_embed_path,
        mode="w+",
        dtype=np.float32,
        shape=(n_rows, embed_dim),
    )
    try:
        for left in range(0, n_rows, chunk_size):
            right = min(left + chunk_size, n_rows)
            batch_texts = df.iloc[left:right]["movie_text"].astype(str).tolist()
            batch_emb = np.asarray(
                active_encoder.encode(
                    batch_texts,
                    batch_size=batch_size,
                    truncate_dim=embed_dim,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    show_progress_bar=False,
                ),
                dtype=np.float32,
            )
            if batch_emb.shape != (right - left, embed_dim):
                raise ValueError(
                    f"Encoder returned unexpected shape {batch_emb.shape}; "
                    f"expected {(right - left, embed_dim)}"
                )
            if not np.isfinite(batch_emb).all():
                raise ValueError("Non-finite values returned by text encoder.")
            memmap[left:right] = batch_emb
            memmap.flush()
    finally:
        memmap.flush()
        del memmap

    elapsed = time.perf_counter() - start
    temp_embed_path.replace(embed_path)
    np.save(ids_path, movie_ids)

    config: dict[str, Any] = {
        "model_id": model_id,
        "revision": resolved_revision,
        "embedding_dim": int(embed_dim),
        "max_length": int(max_length),
        "batch_size": int(batch_size),
        "precision": "float16" if device and str(device).startswith("cuda") else "float32",
        "output_dtype": "float32",
        "normalize_embeddings": True,
        "frozen": True,
        "num_movies": int(n_rows),
        "input_hash": input_hash,
        "elapsed_seconds": round(elapsed, 4),
    }
    config_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return np.load(embed_path, allow_pickle=False).astype(np.float32, copy=False), config


class TextEmbeddingScaler:
    """Chuan hoa z-score cho text embedding chi fit tren `train` (`text_preprocessing.npz`)."""

    def __init__(self) -> None:
        self.center_: np.ndarray | None = None
        self.scale_: np.ndarray | None = None

    def fit(self, x_text_train: np.ndarray) -> TextEmbeddingScaler:
        arr = np.asarray(x_text_train, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] == 0:
            raise ValueError(f"Expected non-empty 2D training embeddings, got shape {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Training text embeddings contain NaN/Inf.")

        center = arr.mean(axis=0).astype(np.float32)
        scale = arr.std(axis=0).astype(np.float32)
        scale[scale < 1e-6] = 1.0
        self.center_ = center
        self.scale_ = scale
        return self

    def transform(self, x_text: np.ndarray) -> np.ndarray:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("TextEmbeddingScaler must be fitted before transform().")
        arr = np.asarray(x_text, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.center_.shape[0]:
            raise ValueError(f"Expected shape (N, {self.center_.shape[0]}), got {arr.shape}")
        scaled = ((arr - self.center_) / self.scale_).astype(np.float32)
        if not np.isfinite(scaled).all():
            raise ValueError("Non-finite values produced by TextEmbeddingScaler.transform()")
        return scaled

    def fit_transform(self, x_text_train: np.ndarray) -> np.ndarray:
        return self.fit(x_text_train).transform(x_text_train)

    def save_npz(self, path: Path) -> None:
        if self.center_ is None or self.scale_ is None:
            raise RuntimeError("TextEmbeddingScaler must be fitted before save_npz().")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, center=self.center_, scale=self.scale_)

    @classmethod
    def load_npz(cls, path: Path) -> TextEmbeddingScaler:
        instance = cls()
        with np.load(path, allow_pickle=False) as cfg:
            instance.center_ = np.asarray(cfg["center"], dtype=np.float32)
            instance.scale_ = np.asarray(cfg["scale"], dtype=np.float32)
        return instance


def fuse_tabular_and_text(x_tab: np.ndarray, x_text_scaled: np.ndarray) -> np.ndarray:
    """Ghep ma tran tabular (N, D_tab) va text scaled (N, D_text) thanh `X_fusion` float32."""
    tab_arr = np.asarray(x_tab, dtype=np.float32)
    txt_arr = np.asarray(x_text_scaled, dtype=np.float32)
    if tab_arr.ndim != 2 or txt_arr.ndim != 2:
        raise ValueError(f"Expected 2D arrays for fusion, got {tab_arr.shape} and {txt_arr.shape}")
    if tab_arr.shape[0] != txt_arr.shape[0]:
        raise ValueError(
            f"Row count mismatch between tabular ({tab_arr.shape[0]}) and text ({txt_arr.shape[0]})"
        )
    fused = np.concatenate([tab_arr, txt_arr], axis=1).astype(np.float32)
    if not np.isfinite(fused).all():
        raise ValueError("Non-finite values detected in fused feature matrix.")
    return fused
