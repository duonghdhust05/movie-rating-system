"""Temporal split & huan luyen TabM (E01_TabM & E02_Jina_TabM) - Owner: TV3.

Dong bo voi Cells 39-46 cua `notebooks/IMDb_Rating_Jina_TabM.ipynb`.
"""

from __future__ import annotations

import argparse
import gc
import logging
import random
import time
from collections.abc import Sequence
from importlib.metadata import version as pkg_version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from movierating.modeling.baselines import ConstantMedianBaseline, GenreMeanBaseline
from movierating.modeling.embeddings import (
    DEFAULT_EMBED_DIM,
    DEFAULT_EMBEDDING_MODEL_ID,
    DEFAULT_ENCODE_BATCH,
    DEFAULT_MAX_LENGTH,
    TextEmbeddingScaler,
    TextEncoderProtocol,
    encode_movie_texts,
    fuse_tabular_and_text,
)
from movierating.modeling.preprocessing import TabularPreprocessor
from movierating.preparation.cohort import TEST_YEAR, TRAIN_MAX_YEAR, VAL_YEAR

logger = logging.getLogger(__name__)

DEFAULT_TABM_MODEL_CONFIG: dict[str, Any] = {
    "d_out": 1,
    "arch_type": "tabm",
    "n_blocks": 3,
    "d_block": 256,
    "dropout": 0.1,
    "k": 8,
}

DEFAULT_TABM_TRAIN_CONFIG: dict[str, Any] = {
    "seed": 42,
    "batch_size": 256,
    "max_epochs": 50,
    "patience": 5,
    "time_budget_seconds": 300,
    "learning_rate": 1e-3,
    "weight_decay": 1e-4,
    "min_delta": 1e-4,
    "loss": "Huber",
    "huber_delta": 1.0,
}

MAX_TRAINABLE_PARAMS = 1_000_000


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Tinh mae, rmse, r2, within_0_5_pct va within_1_0_pct (0-100%, khop Cell 40 & TV4)."""
    true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()
    if true_arr.size == 0 or true_arr.shape != pred_arr.shape:
        raise ValueError(
            f"Invalid shapes for regression metrics: "
            f"y_true={true_arr.shape}, y_pred={pred_arr.shape}"
        )
    if not (np.isfinite(true_arr).all() and np.isfinite(pred_arr).all()):
        raise ValueError("Non-finite values encountered while computing regression metrics.")
    abs_err = np.abs(pred_arr - true_arr)
    ss_res = float(np.sum((true_arr - pred_arr) ** 2))
    ss_tot = float(np.sum((true_arr - true_arr.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("nan")
    return {
        "mae": float(abs_err.mean()),
        "rmse": float(np.sqrt(np.mean(abs_err**2))),
        "r2": float(r2),
        "within_0_5_pct": float((abs_err <= 0.5).mean() * 100.0),
        "within_1_0_pct": float((abs_err <= 1.0).mean() * 100.0),
    }


def _import_tabm_and_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise ImportError("PyTorch is required to train TabM models.") from exc
    try:
        from tabm import TabM
    except ImportError as exc:
        raise ImportError(
            "Package `tabm==0.0.3` is required for TV3 TabM training/inference. "
            "Install it with `uv pip install tabm==0.0.3`."
        ) from exc
    return torch, F, TabM


def _seed_all(seed: int, torch_mod: Any) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch_mod.manual_seed(seed)
    if torch_mod.cuda.is_available():
        torch_mod.cuda.manual_seed_all(seed)


def split_by_year(
    df: pd.DataFrame,
    year_col: str = "release_year",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia du lieu theo thoi gian nghiem ngat: <=2023 train, 2024 val, 2025 test."""
    if year_col not in df.columns:
        raise ValueError(f"DataFrame is missing required year column: {year_col!r}")
    if "tconst" in df.columns and df["tconst"].duplicated().any():
        raise ValueError("Duplicate tconst detected before temporal split.")

    years = pd.to_numeric(df[year_col], errors="coerce")
    if years.isna().any():
        raise ValueError(f"Missing or non-numeric values in {year_col!r}")

    train_df = df.loc[years <= TRAIN_MAX_YEAR].reset_index(drop=True)
    val_df = df.loc[years == VAL_YEAR].reset_index(drop=True)
    test_df = df.loc[years == TEST_YEAR].reset_index(drop=True)
    return train_df, val_df, test_df


def predict_tabm(
    model: Any,
    x_tensor: Any,
    target_offset: float,
    *,
    batch_size: int = 1024,
) -> np.ndarray:
    """Suy luan trung binh ensemble TabM + `target_offset` va clamp [1.0, 10.0] (khop Cell 40)."""
    import torch

    model.eval()
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for batch in x_tensor.split(batch_size):
            pred = model(batch)
            if pred.ndim != 3:
                raise ValueError(
                    f"Expected 3D TabM output (B, k, 1), got shape {tuple(pred.shape)}"
                )
            pred = pred.mean(dim=1).squeeze(-1) + target_offset
            pred = pred.clamp(1.0, 10.0)
            outputs.append(pred.cpu().numpy())
    if not outputs:
        return np.empty(0, dtype=np.float32)
    return np.concatenate(outputs).astype(np.float32, copy=False)


def train_tabm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    *,
    experiment_name: str,
    model_dir: Path,
    val_tconsts: Sequence[str] | None = None,
    model_config: dict[str, Any] | None = None,
    train_config: dict[str, Any] | None = None,
    device: str | None = None,
    max_params: int = MAX_TRAINABLE_PARAMS,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Huan luyen TabM voi Huber loss, early stopping theo Val MAE va luu `.pt` checkpoint."""
    torch, F, TabM = _import_tabm_and_torch()

    x_tr = np.asarray(x_train, dtype=np.float32)
    y_tr = np.asarray(y_train, dtype=np.float32).ravel()
    x_va = np.asarray(x_val, dtype=np.float32)
    y_va = np.asarray(y_val, dtype=np.float32).ravel()

    if x_tr.ndim != 2 or x_va.ndim != 2 or x_tr.shape[1] != x_va.shape[1]:
        raise ValueError(f"Invalid feature shapes: train={x_tr.shape}, val={x_va.shape}")
    if len(x_tr) == 0 or len(x_va) == 0:
        raise ValueError("x_train and x_val must be non-empty.")
    if not (
        np.isfinite(x_tr).all()
        and np.isfinite(y_tr).all()
        and np.isfinite(x_va).all()
        and np.isfinite(y_va).all()
    ):
        raise ValueError("Non-finite values detected in training or validation inputs.")

    m_cfg = {**DEFAULT_TABM_MODEL_CONFIG, **(model_config or {})}
    t_cfg = {**DEFAULT_TABM_TRAIN_CONFIG, **(train_config or {})}
    seed = int(t_cfg["seed"])
    _seed_all(seed, torch)

    resolved_device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    model_dir.mkdir(parents=True, exist_ok=True)

    x_train_t = torch.as_tensor(x_tr, dtype=torch.float32, device=resolved_device)
    y_train_t = torch.as_tensor(y_tr, dtype=torch.float32, device=resolved_device)
    x_val_t = torch.as_tensor(x_va, dtype=torch.float32, device=resolved_device)
    target_offset = float(y_train_t.mean().item())

    model = TabM.make(n_num_features=int(x_tr.shape[1]), **m_cfg).to(resolved_device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if n_params > max_params:
        raise ValueError(f"Trainable parameters {n_params:,} exceed budget {max_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )

    batch_size = int(t_cfg["batch_size"])
    max_epochs = int(t_cfg["max_epochs"])
    patience = int(t_cfg["patience"])
    min_delta = float(t_cfg["min_delta"])
    time_budget = float(t_cfg["time_budget_seconds"])
    huber_delta = float(t_cfg["huber_delta"])

    history: list[dict[str, Any]] = []
    best_mae = float("inf")
    best_epoch = 0
    best_state: dict[str, Any] | None = None
    bad_epochs = 0
    stop_reason = "max_epochs"

    start = time.perf_counter()
    for epoch in range(1, max_epochs + 1):
        model.train()
        permutation = torch.randperm(len(x_train_t), device=resolved_device)
        epoch_loss = 0.0
        sample_count = 0

        for batch_ix in permutation.split(batch_size):
            xb = x_train_t[batch_ix]
            yb = y_train_t[batch_ix]
            optimizer.zero_grad(set_to_none=True)

            pred = model(xb).squeeze(-1) + target_offset
            target = yb[:, None].expand_as(pred)
            loss = F.huber_loss(pred, target, delta=huber_delta, reduction="mean")
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss encountered in TabM.")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            epoch_loss += float(loss.detach().item()) * len(batch_ix)
            sample_count += len(batch_ix)

        train_loss = epoch_loss / max(sample_count, 1)
        val_pred = predict_tabm(model, x_val_t, target_offset)
        val_metrics = _compute_regression_metrics(y_va, val_pred)
        val_mae = val_metrics["mae"]
        elapsed = time.perf_counter() - start

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_mae": val_mae,
                "val_rmse": val_metrics["rmse"],
                "val_r2": val_metrics["r2"],
                "elapsed_seconds": elapsed,
            }
        )

        if val_mae < best_mae:
            significant = (best_mae - val_mae) > min_delta
            best_mae = val_mae
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone() for key, value in model.state_dict().items()
            }
            bad_epochs = 0 if significant else bad_epochs + 1
        else:
            bad_epochs += 1

        if bad_epochs >= patience:
            stop_reason = "early_stopping"
            break
        if elapsed >= time_budget:
            stop_reason = "time_budget"
            break

    if best_state is None:
        raise RuntimeError("Training completed without capturing a valid checkpoint.")

    model.load_state_dict(best_state)
    final_val_pred = predict_tabm(model, x_val_t, target_offset)
    final_metrics = _compute_regression_metrics(y_va, final_val_pred)
    training_seconds = time.perf_counter() - start

    history_df = pd.DataFrame(history)
    history_df.to_csv(model_dir / f"{experiment_name}_history.csv", index=False)

    checkpoint = {
        "experiment": experiment_name,
        "model_state_dict": best_state,
        "model_config": dict(m_cfg),
        "train_config": dict(t_cfg),
        "input_dim": int(x_tr.shape[1]),
        "target_offset": target_offset,
        "best_epoch": best_epoch,
        "validation_metrics": {
            "MAE": final_metrics["mae"],
            "RMSE": final_metrics["rmse"],
            "R2": final_metrics["r2"],
            "Accuracy@0.5": final_metrics["within_0_5_pct"],
            "Accuracy@1.0": final_metrics["within_1_0_pct"],
        },
        "tabm_version": pkg_version("tabm"),
        "torch_version": str(torch.__version__),
    }
    torch.save(checkpoint, model_dir / f"{experiment_name}.pt")

    if val_tconsts is not None:
        pd.DataFrame(
            {
                "tconst": list(val_tconsts),
                "actual_rating": y_va,
                "predicted_rating": final_val_pred,
            }
        ).to_csv(model_dir / f"{experiment_name}_val_predictions.csv", index=False)

    result: dict[str, Any] = {
        "experiment": experiment_name,
        "input_dim": int(x_tr.shape[1]),
        "trainable_parameters": int(n_params),
        "epochs_completed": len(history),
        "best_epoch": best_epoch,
        "stop_reason": stop_reason,
        "training_seconds": round(training_seconds, 4),
        "MAE": final_metrics["mae"],
        "RMSE": final_metrics["rmse"],
        "R2": final_metrics["r2"],
        "Accuracy@0.5": final_metrics["within_0_5_pct"],
        "Accuracy@1.0": final_metrics["within_1_0_pct"],
    }

    del model, optimizer, x_train_t, y_train_t, x_val_t, best_state, checkpoint
    gc.collect()
    return result, history_df


def run_experiments(
    feature_path: Path,
    output_dir: Path,
    *,
    encoder: TextEncoderProtocol | None = None,
    embed_model_id: str = DEFAULT_EMBEDDING_MODEL_ID,
    embed_revision: str | None = None,
    embed_dim: int = DEFAULT_EMBED_DIM,
    max_length: int = DEFAULT_MAX_LENGTH,
    encode_batch: int = DEFAULT_ENCODE_BATCH,
    model_config: dict[str, Any] | None = None,
    train_config: dict[str, Any] | None = None,
    device: str | None = None,
    run_e02: bool = True,
) -> pd.DataFrame:
    """Chay quy trinh TV3: preprocessing -> Jina embedding -> train E01_TabM & E02_Jina_TabM."""
    df = pd.read_parquet(feature_path).reset_index(drop=True)
    train_df, val_df, _ = split_by_year(df)
    if train_df.empty or val_df.empty:
        raise ValueError("Need non-empty train (<=2023) and val (2024) splits to run experiments.")

    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fit tabular preprocessing strictly on train
    tab_prep = TabularPreprocessor().fit(train_df)
    tab_prep.save_npz(output_dir / "tabular_preprocessing.npz")
    tab_prep.save_selected_features(output_dir / "selected_features.json")

    x_tab_train = tab_prep.transform(train_df)
    x_tab_val = tab_prep.transform(val_df)
    y_train = train_df["target_rating"].to_numpy(dtype=np.float32)
    y_val = val_df["target_rating"].to_numpy(dtype=np.float32)
    val_ids = val_df["tconst"].astype(str).tolist() if "tconst" in val_df.columns else None

    rows: list[dict[str, Any]] = []

    # 2. Baselines (ConstantMedian & GenreMean)
    for b_name, baseline in (
        ("ConstantMedianBaseline", ConstantMedianBaseline()),
        ("GenreMeanBaseline", GenreMeanBaseline()),
    ):
        baseline.fit(train_df)
        b_pred = baseline.predict(val_df)
        b_metrics = _compute_regression_metrics(y_val, b_pred)
        rows.append(
            {
                "experiment": b_name,
                "input_dim": int(x_tab_train.shape[1]),
                "trainable_parameters": 0,
                "epochs_completed": 0,
                "best_epoch": 0,
                "stop_reason": "closed_form",
                "training_seconds": 0.0,
                "MAE": b_metrics["mae"],
                "RMSE": b_metrics["rmse"],
                "R2": b_metrics["r2"],
                "Accuracy@0.5": b_metrics["within_0_5_pct"],
                "Accuracy@1.0": b_metrics["within_1_0_pct"],
            }
        )

    # 3. E01_TabM (Tabular only, 35 dims)
    res_e01, _ = train_tabm(
        x_tab_train,
        y_train,
        x_tab_val,
        y_val,
        experiment_name="E01_TabM",
        model_dir=model_dir,
        val_tconsts=val_ids,
        model_config=model_config,
        train_config=train_config,
        device=device,
    )
    rows.append(res_e01)

    # 4. E02_Jina_TabM (Tabular 35 + Frozen Jina text 256 -> 291 dims)
    if run_e02:
        train_val_df = pd.concat([train_df, val_df], ignore_index=True)
        x_text_all, _ = encode_movie_texts(
            train_val_df,
            out_dir=output_dir,
            encoder=encoder,
            model_id=embed_model_id,
            revision=embed_revision,
            embed_dim=embed_dim,
            max_length=max_length,
            batch_size=encode_batch,
            device=device,
        )
        n_train = len(train_df)
        text_scaler = TextEmbeddingScaler().fit(x_text_all[:n_train])
        text_scaler.save_npz(output_dir / "text_preprocessing.npz")

        x_fusion_train = fuse_tabular_and_text(
            x_tab_train, text_scaler.transform(x_text_all[:n_train])
        )
        x_fusion_val = fuse_tabular_and_text(x_tab_val, text_scaler.transform(x_text_all[n_train:]))

        res_e02, _ = train_tabm(
            x_fusion_train,
            y_train,
            x_fusion_val,
            y_val,
            experiment_name="E02_Jina_TabM",
            model_dir=model_dir,
            val_tconsts=val_ids,
            model_config=model_config,
            train_config=train_config,
            device=device,
        )
        rows.append(res_e02)

    results_df = pd.DataFrame(rows)
    results_df.to_csv(model_dir / "validation_results.csv", index=False)
    results_df.to_csv(output_dir / "model_comparison.csv", index=False)
    return results_df


def main(argv: Sequence[str] | None = None) -> None:
    """CLI entrypoint huan luyen TV3 (E01_TabM & E02_Jina_TabM) tu `imdb_processed.parquet`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train TV3 TabM / Jina+TabM models.")
    parser.add_argument(
        "--feature-path",
        type=Path,
        default=Path("data/processed/imdb_processed.parquet"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("models/tv3_artifacts"))
    parser.add_argument("--tabular-only", action="store_true", help="Only run E01_TabM.")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    summary = run_experiments(
        args.feature_path,
        args.output_dir,
        run_e02=not args.tabular_only,
        device=args.device,
    )
    logger.info("Finished TV3 experiments:\n%s", summary.to_string(index=False))


if __name__ == "__main__":
    main()
