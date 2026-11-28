"""Prospective Evaluation: doi chieu bang predictions voi rating_snapshots thuc te (Owner: TV4)."""

from typing import Any

import pandas as pd


def evaluate_prospective_predictions(
    db_conn: Any,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """So sanh du doan da luu (y_hat, ci_lower, ci_upper) voi rating that moi nhat.

    Ho tro ca du doan tai t0=0 lan phim sap chieu T-7 (Wave 3), chi doi chieu khi phim
    dat toi thieu min_num_votes (mac dinh settings.MIN_NUM_VOTES = 100).
    """
    raise NotImplementedError("TODO(TV4): Cai dat evaluate_prospective_predictions")
