"""Tinh dac trung lich su dao dien va dien vien as-of t0 (chong Data Leakage) (Owner: TV2)."""

import pandas as pd


def compute_director_history_asof(
    df: pd.DataFrame,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Tinh director_prev_movies_count va director_prev_avg_rating chi tu phim truoc t0.

    Khi co cot num_votes, chi tinh lich su tu cac phim dat >= min_num_votes
    (mac dinh settings.MIN_NUM_VOTES = 100).
    """
    raise NotImplementedError("TODO(TV2): Cai dat compute_director_history_asof")


def compute_cast_history_asof(
    df: pd.DataFrame,
    top_k: int = 3,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Tinh cast_top3_prev_avg_rating va cast_top3_prev_movies_sum chi tu phim truoc t0."""
    raise NotImplementedError("TODO(TV2): Cai dat compute_cast_history_asof")
