"""TDD suite cho TV2 - Data Preparation & Anti-Leakage Feature Engineering."""

import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cleaners import parse_budget_to_usd
from movierating.preparation.history_features import compute_director_history_asof


@pytest.mark.skip(reason="TODO(TV2): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_budget_parser():
    assert parse_budget_to_usd("$50 million") == 50_000_000.0
    assert parse_budget_to_usd("12,500,000 USD") == 12_500_000.0
    assert parse_budget_to_usd("unknown") is None


@pytest.mark.skip(reason="TODO(TV2): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_temporal_anti_leakage_invariance():
    """Neu thay doi du lieu phim tuong lai (2025), feature phim qua khu (2022) KHONG DUOC doi."""
    base_movies = pd.DataFrame(
        [
            {"tconst": "tt1", "nconst": "nm1", "start_year": 2020, "average_rating": 8.0},
            {"tconst": "tt2", "nconst": "nm1", "start_year": 2022, "average_rating": 6.0},
            {"tconst": "tt3", "nconst": "nm1", "start_year": 2025, "average_rating": 9.5},
        ]
    )
    modified_movies = pd.DataFrame(
        [
            {"tconst": "tt1", "nconst": "nm1", "start_year": 2020, "average_rating": 8.0},
            {"tconst": "tt2", "nconst": "nm1", "start_year": 2022, "average_rating": 6.0},
            {"tconst": "tt3", "nconst": "nm1", "start_year": 2025, "average_rating": 1.0},
        ]
    )

    feat_base = compute_director_history_asof(base_movies)
    feat_mod = compute_director_history_asof(modified_movies)

    row_2022_base = feat_base.loc[feat_base["tconst"] == "tt2"].iloc[0]
    row_2022_mod = feat_mod.loc[feat_mod["tconst"] == "tt2"].iloc[0]

    assert row_2022_base["director_prev_avg_rating"] == 8.0
    assert row_2022_base["director_prev_avg_rating"] == row_2022_mod["director_prev_avg_rating"]
    assert row_2022_base["director_prev_movies_count"] == 1
    assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(feat_base.columns) - {"average_rating"})
