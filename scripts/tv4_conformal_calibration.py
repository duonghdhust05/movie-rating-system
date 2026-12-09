"""TV4-1: Hieu chinh Split Conformal 80% cho model TV3 va xuat conformal_calibration.json.

Dung ma tran da tien xu ly trong `evaluation_data.npz` cua goi IMDb_Model_Handover nen
khong can tai Jina encoder va so lieu khop 100% voi bao cao cua TV3.

    uv run python scripts/tv4_conformal_calibration.py
    uv run python scripts/tv4_conformal_calibration.py --experiment E01_TabM --no-write-handover
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from movierating.evaluation.conformal import (
    CALIBRATION_FILENAME,
    DEFAULT_ALPHA,
    empirical_coverage,
    fit_conformal_regressor,
    predict_intervals,
    save_calibration_json,
)
from movierating.evaluation.metrics import compute_regression_metrics
from movierating.modeling.inference import IMDbRatingPredictor

COVERAGE_DOD = (0.75, 0.85)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/IMDb_Model_Handover"))
    parser.add_argument("--experiment", default="E02_Jina_TabM")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--reports-dir", type=Path, default=Path("docs/reports"))
    parser.add_argument("--no-write-handover", action="store_true")
    args = parser.parse_args()

    matrix_key = "X_fusion" if args.experiment == "E02_Jina_TabM" else "X_tab"
    with np.load(args.model_dir / "evaluation_data.npz", allow_pickle=False) as npz:
        data = {k: npz[k] for k in npz.files}

    predictor = IMDbRatingPredictor(args.model_dir, experiment=args.experiment, device="cpu")
    conformal = fit_conformal_regressor(
        predictor, data[f"val_{matrix_key}"], data["val_y"], alpha=args.alpha
    )

    report: dict[str, object] = {
        "experiment": args.experiment,
        "alpha": args.alpha,
        "q_hat": conformal.q_hat,
        "interval_width": 2 * conformal.q_hat,
    }
    for split in ("val", "test", "prospective"):
        y = data[f"{split}_y"]
        mask = np.isfinite(y)
        X_split = data[f"{split}_{matrix_key}"][mask]
        y_hat, lo, hi = predict_intervals(conformal, X_split, args.alpha)
        report[split] = {
            "n": int(mask.sum()),
            **compute_regression_metrics(y[mask], y_hat),
            "empirical_coverage": empirical_coverage(y[mask], lo, hi),
            "mean_width_after_clip": float(np.mean(hi - lo)),
        }

    test_cov = report["test"]["empirical_coverage"]  # type: ignore[index]
    report["test_coverage_within_dod"] = COVERAGE_DOD[0] <= test_cov <= COVERAGE_DOD[1]

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    report_path = args.reports_dir / f"conformal_report_{args.experiment}.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if not args.no_write_handover:
        payload = save_calibration_json(
            conformal,
            args.model_dir / CALIBRATION_FILENAME,
            experiment=args.experiment,
            extra={"test_2025_empirical_coverage": round(float(test_cov), 6)},
        )
        print(f"Wrote {args.model_dir / CALIBRATION_FILENAME}: {payload}")
    print(f"Wrote {report_path}")
    return 0 if report["test_coverage_within_dod"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
