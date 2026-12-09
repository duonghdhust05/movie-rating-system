"""TV4-2/3/4/5: Xuat toan bo bao cao danh gia cho Test 2025 + (tuy chon) log MLflow.

Nguon du lieu (da chot 09/12):
- Du doan model: `evaluation_data.npz` cua goi TV3 (khop 100% so lieu TV3).
- Lat cat / baseline / drift: `data/processed/imdb_processed.parquet` cua TV2, ghep theo tconst.

    uv run python scripts/tv4_build_reports.py
    uv run python scripts/tv4_build_reports.py --mlflow      # log E01 & E02 + Model Gate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from movierating.evaluation.conformal import CALIBRATION_FILENAME
from movierating.evaluation.drift import DRIFT_FEATURES, compute_feature_drift
from movierating.evaluation.error_analysis import export_top_errors
from movierating.evaluation.metrics import (
    compute_regression_metrics,
    evaluate_by_slices,
    relative_improvement,
)
from movierating.evaluation.xai import occlusion_importance, plot_global_importance
from movierating.modeling.baselines import ConstantMedianBaseline, GenreMeanBaseline
from movierating.modeling.inference import IMDbRatingPredictor

EXPERIMENTS = {"E01_TabM": "X_tab", "E02_Jina_TabM": "X_fusion"}
MAIN_EXPERIMENT = "E02_Jina_TabM"
TOP_ERROR_COLUMNS = [
    "tconst",
    "primary_title",
    "release_year",
    "target_rating",
    "y_hat",
    "error",
    "abs_error",
    "eval_num_votes",
    "is_debut_director",
    "is_debut_cast",
    "runtime_minutes",
    "director_prev_avg_rating",
    "cast_top3_prev_avg_rating",
]


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload, indent=2, default=float), encoding="utf-8")


def _occlusion_groups(model_dir: Path, input_dim: int) -> dict[str, tuple[list[int], object]]:
    with np.load(model_dir / "tabular_preprocessing.npz", allow_pickle=False) as tab:
        names = tab["feature_cols"].tolist()
        fill = (tab["median"] - tab["center"]) / tab["scale"]  # trung vi train, da scale
    groups: dict[str, tuple[list[int], object]] = {
        name: ([i], float(fill[i])) for i, name in enumerate(names)
    }
    if input_dim > len(names):
        groups["movie_text (Jina 256d)"] = (list(range(len(names), input_dim)), 0.0)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/IMDb_Model_Handover"))
    parser.add_argument(
        "--parquet", type=Path, default=Path("data/processed/imdb_processed.parquet")
    )
    parser.add_argument("--reports-dir", type=Path, default=Path("docs/reports"))
    parser.add_argument("--mlflow", action="store_true", help="Log E01/E02 len MLflow + Gate")
    args = parser.parse_args()
    out = args.reports_dir
    out.mkdir(parents=True, exist_ok=True)

    with np.load(args.model_dir / "evaluation_data.npz", allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}
    df = pd.read_parquet(args.parquet)

    # ---------------- du doan TV3 tren Val 2024 & Test 2025 (day du, n theo TV3)
    predictors: dict[str, IMDbRatingPredictor] = {}
    preds: dict[str, dict[str, np.ndarray]] = {}
    full_metrics: dict[str, dict[str, dict[str, float]]] = {}
    for exp, key in EXPERIMENTS.items():
        predictors[exp] = IMDbRatingPredictor(args.model_dir, experiment=exp, device="cpu")
        preds[exp] = {}
        full_metrics[exp] = {}
        for split in ("val", "test"):
            y_hat = predictors[exp].predict_matrix(data[f"{split}_{key}"]).astype(np.float64)
            preds[exp][split] = y_hat
            full_metrics[exp][split] = compute_regression_metrics(data[f"{split}_y"], y_hat)

    train_median = float(data["train_median"])
    median_val_mae = float(np.mean(np.abs(data["val_y"] - train_median)))

    # ---------------- ghep Test 2025 voi bang TV2 de co lat cat va baseline
    test = pd.DataFrame(
        {
            "tconst": data["test_ids"],
            "y_true_tv3": data["test_y"].astype(np.float64),
            **{f"y_hat_{exp}": preds[exp]["test"] for exp in EXPERIMENTS},
        }
    )
    merged = test.merge(df, on="tconst", how="inner", validate="one_to_one")
    # Nhan chuan = nhan TV3 (cung snapshot voi so lieu model); ghi lai so phim lech nhan TV2.
    label_diff = np.abs(merged["target_rating"].to_numpy(np.float64) - merged["y_true_tv3"])
    merged["target_rating_tv2"] = merged["target_rating"]
    merged["target_rating"] = merged["y_true_tv3"]
    train_df = df[df["split"] == "train"]
    baselines = {
        "ConstantMedianBaseline": ConstantMedianBaseline().fit(train_df),
        "GenreMeanBaseline": GenreMeanBaseline().fit(train_df),
    }
    y_common = merged["target_rating"].to_numpy(np.float64)

    comparison_rows = []
    model_preds = {name: m.predict(merged) for name, m in baselines.items()}
    model_preds.update({exp: merged[f"y_hat_{exp}"].to_numpy() for exp in EXPERIMENTS})
    median_mae = None
    for name, y_hat in model_preds.items():
        m = compute_regression_metrics(y_common, y_hat)
        if name == "ConstantMedianBaseline":
            median_mae = m["mae"]
        comparison_rows.append({"model": name, "n_test": len(y_common), **m})
    comparison = pd.DataFrame(comparison_rows)
    comparison["mae_improvement_vs_median"] = [
        relative_improvement(mae, median_mae) for mae in comparison["mae"]
    ]
    comparison.to_csv(out / "model_comparison.csv", index=False)

    # ---------------- slices + top-20 errors cho model chinh
    main_df = merged.assign(y_hat=merged[f"y_hat_{MAIN_EXPERIMENT}"])
    evaluate_by_slices(main_df).to_csv(out / "test_2025_slices.csv", index=False)
    top = export_top_errors(main_df, out / "top20_errors_test2025.csv", top_n=20)
    keep = [c for c in TOP_ERROR_COLUMNS if c in top.columns]
    top[keep].to_csv(out / "top20_errors_test2025.csv", index=False)

    # ---------------- drift Train vs Test / Prospective (bang TV2)
    drift_cols = [c for c in DRIFT_FEATURES if c in df.columns]
    drift = {
        "features_tested": drift_cols,
        "train_vs_test": compute_feature_drift(train_df, df[df["split"] == "test"], drift_cols),
        "train_vs_prospective": compute_feature_drift(
            train_df, df[df["split"] == "prospective"], drift_cols
        ),
    }
    _write_json(out / "drift_report.json", drift)

    # ---------------- global importance (occlusion) cho E02 tren Test 2025
    main_pred = predictors[MAIN_EXPERIMENT]
    importance = occlusion_importance(
        main_pred.predict_matrix,
        data["test_X_fusion"],
        _occlusion_groups(args.model_dir, main_pred.input_dim),
        y_true=data["test_y"],
    )
    importance.to_csv(out / "global_importance_E02_test2025.csv", index=False)
    plot_global_importance(
        importance,
        out / "shap_summary.png",
        title="E02 Jina+TabM - global importance on Test 2025 (occlusion)",
    )

    # ---------------- tong hop Test 2025
    calib_path = args.model_dir / CALIBRATION_FILENAME
    evaluation = {
        "main_experiment": MAIN_EXPERIMENT,
        "tv3_full_sets": full_metrics,
        "n_test_tv3": int(len(data["test_y"])),
        "n_test_joined_tv2": int(len(merged)),
        "label_source": "tv3_evaluation_data_npz",
        "n_label_mismatch_tv2_vs_tv3": int((label_diff > 0.05).sum()),
        "label_max_abs_diff_tv2_vs_tv3": float(label_diff.max()),
        "constant_median_val_mae": median_val_mae,
        "gate_improvement_vs_median_val": {
            exp: relative_improvement(full_metrics[exp]["val"]["mae"], median_val_mae)
            for exp in EXPERIMENTS
        },
        "conformal": json.loads(calib_path.read_text()) if calib_path.is_file() else None,
        "top_drifted_train_vs_test": drift["train_vs_test"]["drifted_features"],
    }
    _write_json(out / "test_2025_evaluation.json", evaluation)

    if args.mlflow:
        from movierating.evaluation.registry import log_handover_run, setup_mlflow

        setup_mlflow()
        for exp in EXPERIMENTS:
            metrics = {f"val_{k}": v for k, v in full_metrics[exp]["val"].items()}
            metrics |= {f"test_{k}": v for k, v in full_metrics[exp]["test"].items()}
            result = log_handover_run(
                args.model_dir,
                exp,
                params={"input_dim": predictors[exp].input_dim},
                metrics={k: v for k, v in metrics.items() if np.isfinite(v)},
                val_mae=full_metrics[exp]["val"]["mae"],
                baseline_mae=median_val_mae,
                promote=exp == MAIN_EXPERIMENT,
            )
            print(f"MLflow {exp}: {result}")

    print(comparison.to_string(index=False))
    print(f"Reports written to {out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
