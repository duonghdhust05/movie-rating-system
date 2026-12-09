"""Prospective Evaluation: doi chieu bang predictions voi rating_snapshots thuc te (Owner: TV4).

Quy tac (chong "nhin truoc" ket qua):
- Chi dung du doan co `tconst` va duoc tao TRUOC HOAC TRONG ngay cua snapshot moi nhat.
- Moi phim lay 1 du doan: ban moi nhat thoa dieu kien tren (tranh dem trung khi user
  bam du doan nhieu lan).
- Chi cham phim co `num_votes >= min_num_votes` (mac dinh settings.MIN_NUM_VOTES = 100).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from movierating.config import settings
from movierating.evaluation.metrics import compute_regression_metrics

PROSPECTIVE_COLUMNS: tuple[str, ...] = (
    "tconst",
    "query_title",
    "model_version",
    "predicted_at",
    "as_of_date",
    "y_hat",
    "ci_lower",
    "ci_upper",
    "snapshot_date",
    "actual_rating",
    "actual_num_votes",
    "abs_error",
    "in_interval",
)

_PROSPECTIVE_SQL = """
WITH latest_ratings AS (
    SELECT
        tconst,
        snapshot_date,
        average_rating,
        num_votes,
        ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
    FROM rating_snapshots
    WHERE average_rating IS NOT NULL AND num_votes IS NOT NULL
),
eligible AS (
    SELECT
        p.tconst,
        p.query_title,
        p.model_version,
        p.predicted_at,
        p.as_of_date,
        p.y_hat,
        p.ci_lower,
        p.ci_upper,
        r.snapshot_date,
        r.average_rating AS actual_rating,
        r.num_votes AS actual_num_votes,
        ROW_NUMBER() OVER (
            PARTITION BY p.tconst ORDER BY p.predicted_at DESC, p.prediction_id DESC
        ) AS pn
    FROM predictions AS p
    INNER JOIN latest_ratings AS r
        ON p.tconst = r.tconst AND r.rn = 1
    WHERE p.tconst IS NOT NULL
      AND CAST(p.predicted_at AS DATE) <= r.snapshot_date
      AND r.num_votes >= ?
)
SELECT
    tconst, query_title, model_version, predicted_at, as_of_date,
    y_hat, ci_lower, ci_upper, snapshot_date, actual_rating, actual_num_votes
FROM eligible
WHERE pn = 1
ORDER BY tconst
"""


def evaluate_prospective_predictions(
    db_conn: Any,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """So sanh du doan da luu (y_hat, ci_lower, ci_upper) voi rating that moi nhat.

    Tra DataFrame theo `PROSPECTIVE_COLUMNS` (rong neu chua co phim nao du dieu kien).
    """
    threshold = settings.MIN_NUM_VOTES if min_num_votes is None else int(min_num_votes)
    if threshold < 0:
        raise ValueError(f"min_num_votes phai >= 0, nhan {threshold!r}")

    df = db_conn.execute(_PROSPECTIVE_SQL, [threshold]).df()
    if df.empty:
        return pd.DataFrame(columns=list(PROSPECTIVE_COLUMNS))

    actual = df["actual_rating"].to_numpy(np.float64)
    df["abs_error"] = np.abs(df["y_hat"].to_numpy(np.float64) - actual)
    df["in_interval"] = (actual >= df["ci_lower"].to_numpy(np.float64)) & (
        actual <= df["ci_upper"].to_numpy(np.float64)
    )
    return df[list(PROSPECTIVE_COLUMNS)].reset_index(drop=True)


def summarize_prospective(df: pd.DataFrame) -> dict[str, Any]:
    """Tong hop KPI Live Tracking: n, MAE/RMSE/R2 va Empirical Coverage (0-1)."""
    if df.empty:
        return {"n": 0, "mae": None, "rmse": None, "empirical_coverage": None}
    metrics = compute_regression_metrics(df["actual_rating"], df["y_hat"])
    return {
        "n": int(len(df)),
        **{k: (None if not np.isfinite(v) else float(v)) for k, v in metrics.items()},
        "empirical_coverage": float(df["in_interval"].mean()),
        "mean_interval_width": float((df["ci_upper"] - df["ci_lower"]).mean()),
        "first_prediction_at": str(df["predicted_at"].min()),
        "latest_snapshot_date": str(df["snapshot_date"].max()),
    }
