"""Suy luan & dong goi ban giao model TV3 (`IMDbRatingPredictor` + Handover) - Owner: TV3.

Dong bo voi Cells 56-58 cua `notebooks/IMDb_Rating_Jina_TabM.ipynb`.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from movierating.modeling.embeddings import TextEncoderProtocol, load_jina_encoder


class IMDbRatingPredictor:
    """Predictor chinh thuc cho E01_TabM (35 dims) va E02_Jina_TabM (291 dims)."""

    def __init__(
        self,
        model_dir: Path | str,
        experiment: str = "E02_Jina_TabM",
        device: str | None = None,
        *,
        encoder: TextEncoderProtocol | None = None,
    ) -> None:
        import torch
        from tabm import TabM

        self.root = Path(model_dir)
        self.experiment = experiment
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        checkpoint = torch.load(
            self.root / f"{experiment}.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.model = TabM.make(
            n_num_features=int(checkpoint["input_dim"]),
            **checkpoint["model_config"],
        ).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

        self.input_dim = int(checkpoint["input_dim"])
        self.target_offset = float(checkpoint["target_offset"])

        with np.load(self.root / "tabular_preprocessing.npz", allow_pickle=False) as tab_npz:
            self.tab_config: dict[str, np.ndarray] = {k: tab_npz[k] for k in tab_npz.files}

        text_npz_path = self.root / "text_preprocessing.npz"
        if text_npz_path.is_file():
            with np.load(text_npz_path, allow_pickle=False) as txt_npz:
                self.text_config: dict[str, np.ndarray] | None = {
                    k: txt_npz[k] for k in txt_npz.files
                }
        else:
            self.text_config = None

        embed_cfg_path = self.root / "embedding_config.json"
        if embed_cfg_path.is_file():
            self.embedding_config: dict[str, Any] | None = json.loads(
                embed_cfg_path.read_text(encoding="utf-8")
            )
        else:
            self.embedding_config = None

        self.encoder: Any = encoder

    def load_encoder(self) -> None:
        """Nap 1 lan frozen Jina v5 Nano encoder cho `E02_Jina_TabM`."""
        if self.encoder is not None:
            return
        if self.embedding_config is None:
            raise FileNotFoundError(
                f"Missing embedding_config.json in {self.root} for {self.experiment}"
            )
        self.encoder, _ = load_jina_encoder(
            model_id=str(self.embedding_config["model_id"]),
            revision=self.embedding_config.get("revision"),
            max_length=int(self.embedding_config["max_length"]),
            device=str(self.device),
        )

    def preprocess_tabular(self, movies: pd.DataFrame) -> np.ndarray:
        """Chon 32 cot, sinh 3 co thieu, median impute & z-score scale -> float32 (N, 35)."""
        selected = [str(c) for c in self.tab_config["selected_cols"].tolist()]
        final = [str(c) for c in self.tab_config["feature_cols"].tolist()]

        data = movies[selected].copy()
        for indicator, source in zip(
            self.tab_config["indicator_names"].tolist(),
            self.tab_config["indicator_sources"].tolist(),
            strict=True,
        ):
            data[str(indicator)] = data[str(source)].isna().astype(np.float32)

        x_mat = data[final].to_numpy(dtype=np.float32, copy=True)
        x_mat[~np.isfinite(x_mat)] = np.nan
        x_mat = np.where(np.isnan(x_mat), self.tab_config["median"], x_mat)
        x_mat = (x_mat - self.tab_config["center"]) / self.tab_config["scale"]
        return x_mat.astype(np.float32)

    def preprocess_text(self, texts: list[str]) -> np.ndarray:
        """Ma hoa `movie_text` bang frozen Jina v5 Nano va scale theo `text_preprocessing.npz`."""
        import torch

        self.load_encoder()
        if self.embedding_config is None or self.text_config is None:
            raise RuntimeError("Missing embedding_config.json or text_preprocessing.npz.")

        with torch.inference_mode():
            embeddings = self.encoder.encode(
                texts,
                batch_size=int(self.embedding_config["batch_size"]),
                truncate_dim=int(self.embedding_config["embedding_dim"]),
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        arr = np.asarray(embeddings, dtype=np.float32)
        arr = (arr - self.text_config["center"]) / self.text_config["scale"]
        return arr.astype(np.float32)

    def predict_matrix(self, x_mat: np.ndarray) -> np.ndarray:
        """Suy luan tren ma tran da tien xu ly (35 hoac 291 chieu), clamp [1.0, 10.0]."""
        import torch

        x_arr = np.asarray(x_mat, dtype=np.float32)
        if x_arr.ndim != 2 or x_arr.shape[1] != self.input_dim:
            raise ValueError(f"Invalid input shape {x_arr.shape}; expected (N, {self.input_dim})")
        if not np.isfinite(x_arr).all():
            raise ValueError("Non-finite model inputs")
        if len(x_arr) == 0:
            return np.empty(0, dtype=np.float32)

        predictions: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(x_arr), 1024):
                tensor = torch.as_tensor(
                    x_arr[start : start + 1024],
                    dtype=torch.float32,
                    device=self.device,
                )
                pred = self.model(tensor).mean(dim=1).squeeze(-1) + self.target_offset
                predictions.append(pred.clamp(1.0, 10.0).cpu().numpy())
        return np.concatenate(predictions).astype(np.float32, copy=False)

    def predict(self, movies: pd.DataFrame) -> np.ndarray:
        """Suy luan end-to-end tu DataFrame 40 cot cua TV2 (`38 tabular + primary_title + text`)."""
        x_tab = self.preprocess_tabular(movies)
        if self.experiment == "E01_TabM":
            return self.predict_matrix(x_tab)
        if "movie_text" not in movies.columns:
            raise ValueError("Input DataFrame is missing required 'movie_text' column.")
        x_text = self.preprocess_text(movies["movie_text"].astype(str).tolist())
        x_fusion = np.concatenate([x_tab, x_text], axis=1)
        return self.predict_matrix(x_fusion)


def export_handover_package(
    artifacts_dir: Path,
    export_dir: Path,
    *,
    experiments: Sequence[str] = ("E01_TabM", "E02_Jina_TabM"),
) -> Path:
    """Dong goi thu muc `IMDb_Model_Handover` tuong thich `IMDbRatingPredictorAdapter`."""
    export_dir.mkdir(parents=True, exist_ok=True)
    models_subdir = artifacts_dir / "models"

    for exp in experiments:
        ckpt_src = models_subdir / f"{exp}.pt"
        if ckpt_src.is_file():
            shutil.copy2(ckpt_src, export_dir / f"{exp}.pt")

    for filename in (
        "tabular_preprocessing.npz",
        "text_preprocessing.npz",
        "embedding_config.json",
        "selected_features.json",
    ):
        src = artifacts_dir / filename
        if src.is_file():
            shutil.copy2(src, export_dir / filename)

    val_csv = models_subdir / "validation_results.csv"
    if val_csv.is_file():
        shutil.copy2(val_csv, export_dir / "validation_results.csv")

    shutil.copy2(Path(__file__).resolve(), export_dir / "inference.py")
    return export_dir
