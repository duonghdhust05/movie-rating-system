"""Tier 3 ML Invariants: Anti-Leakage, Temporal Split Isolation & as-of t0 Compliance."""

from pathlib import Path

import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.modeling.train import split_by_year
from movierating.preparation.cohort import assign_temporal_split
from movierating.preparation.history_features import compute_director_history_asof
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import make_single_val_movie, seed_transformer_db

pytestmark = pytest.mark.ml_invariant


def test_temporal_anti_leakage_invariance() -> None:
    """[LEAK-02][Future-Mutation-Invariance] Mutating 2025 rating keeps 2022 history identical."""
    base_movies = pd.DataFrame(
        [
            {"tconst": "tt1", "nconst": "nm1", "start_year": 2020, "average_rating": 8.0},
            {"tconst": "tt2", "nconst": "nm1", "start_year": 2022, "average_rating": 6.0},
            {"tconst": "tt3", "nconst": "nm1", "start_year": 2025, "average_rating": 9.5},
        ]
    )
    modified_movies = base_movies.copy()
    modified_movies.loc[modified_movies["tconst"] == "tt3", "average_rating"] = 1.0

    feat_base = compute_director_history_asof(base_movies)
    feat_mod = compute_director_history_asof(modified_movies)

    row_2022_base = feat_base.loc[feat_base["tconst"] == "tt2"].iloc[0]
    row_2022_mod = feat_mod.loc[feat_mod["tconst"] == "tt2"].iloc[0]

    assert row_2022_base["director_prev_avg_rating"] == 8.0
    assert row_2022_base["director_prev_avg_rating"] == row_2022_mod["director_prev_avg_rating"]
    assert row_2022_base["director_prev_movies_count"] == 1
    assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(feat_base.columns))


def test_hist_ac01_probe_same_year_invariance_and_no_forbidden_cols() -> None:
    """[AC-01][SameYear-Invariance] Same-year films must not leak into each other."""
    base = pd.DataFrame(
        [
            {
                "tconst": "tt10",
                "nconst": "nm1",
                "start_year": 2020,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt20",
                "nconst": "nm1",
                "start_year": 2020,
                "average_rating": 4.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt30",
                "nconst": "nm1",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt40",
                "nconst": "nm1",
                "start_year": 2022,
                "average_rating": 2.0,
                "num_votes": 500,
            },
        ]
    )
    mutated = base.copy()
    mutated.loc[mutated["tconst"] == "tt30", "average_rating"] = 1.0
    mutated.loc[mutated["tconst"] == "tt40", "average_rating"] = 10.0

    feat_base = compute_director_history_asof(base)
    feat_mut = compute_director_history_asof(mutated)

    for tid in ("tt30", "tt40"):
        row_b = feat_base.loc[feat_base["tconst"] == tid].iloc[0]
        row_m = feat_mut.loc[feat_mut["tconst"] == tid].iloc[0]
        assert row_b["director_prev_movies_count"] == 2
        assert row_b["director_prev_avg_rating"] == pytest.approx(6.0)
        assert row_b["director_prev_avg_rating"] == row_m["director_prev_avg_rating"]
    assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(feat_base.columns))


def test_cohort_ac01_probe_temporal_split_boundaries_and_zero_overlap() -> None:
    """[AC-01][Temporal-Ordering-ZeroOverlap] Assign exact temporal splits, zero overlap."""
    df = pd.DataFrame(
        [
            {"tconst": "tt1", "start_year": 2015},
            {"tconst": "tt2", "start_year": 2023},
            {"tconst": "tt3", "start_year": 2024},
            {"tconst": "tt4", "start_year": 2025},
            {"tconst": "tt5", "start_year": 2026},
            {"tconst": "tt6", "start_year": 2027},
        ]
    )

    out = assign_temporal_split(df)

    assert out["split"].tolist() == ["train", "train", "val", "test", "prospective", "prospective"]
    assert out["release_year"].tolist() == [2015, 2023, 2024, 2025, 2026, 2027]
    split_sets = [set(out.loc[out["split"] == name, "tconst"]) for name in set(out["split"])]
    assert sum(len(s) for s in split_sets) == len(set().union(*split_sets))


def test_cohort_ac01_probe_temporal_split_fail_closed_on_duplicates_or_missing_year() -> None:
    """[AC-01][FailClosed] Reject duplicate tconst, missing release_year, or missing year column."""
    dup_df = pd.DataFrame(
        [{"tconst": "tt1", "release_year": 2023}, {"tconst": "tt1", "release_year": 2024}]
    )
    with pytest.raises(ValueError, match="Duplicate tconst"):
        assign_temporal_split(dup_df)

    nan_year_df = pd.DataFrame([{"tconst": "tt2", "release_year": None}])
    with pytest.raises(ValueError, match="release_year"):
        assign_temporal_split(nan_year_df)

    no_year_col_df = pd.DataFrame([{"tconst": "tt3", "primary_title": "Unknown"}])
    with pytest.raises(ValueError, match="missing required column"):
        assign_temporal_split(no_year_col_df)


def test_transformer_ac03_probe_end_to_end_anti_leakage_and_debut(tmp_path: Path) -> None:
    """[AC-03][EndToEnd-AntiLeakage] Future 2025 mutation keeps 2024 identical; debut keeps NaN."""
    t_high = FeatureTransformer(
        processed_dir=tmp_path / "p1",
        models_dir=tmp_path / "m1",
        reports_dir=tmp_path / "r1",
    )
    t_low = FeatureTransformer(
        processed_dir=tmp_path / "p2",
        models_dir=tmp_path / "m2",
        reports_dir=tmp_path / "r2",
    )
    c_high, c_low = seed_transformer_db(9.5), seed_transformer_db(1.5)
    try:
        t_high.fit_transform_batch(c_high)
        t_low.fit_transform_batch(c_low)

        pd.testing.assert_frame_equal(
            t_high.transform_single_movie(make_single_val_movie(), c_high),
            t_low.transform_single_movie(make_single_val_movie(), c_low),
        )

        unseen = t_high.transform_single_movie(
            {"title": "Indie 2026", "release_year": 2026}, c_high
        )
        assert unseen.iloc[0]["is_debut_director"] == 1
        assert pd.isna(unseen.iloc[0]["director_prev_avg_rating"])
        assert unseen.iloc[0]["is_debut_cast"] == 1
        assert pd.isna(unseen.iloc[0]["cast_top3_prev_avg_rating"])
    finally:
        c_high.close()
        c_low.close()


@pytest.mark.tv3
@pytest.mark.xfail(
    strict=True,
    raises=NotImplementedError,
    reason="TODO(TV3): implement split_by_year in movierating.modeling.train",
)
def test_temporal_split_strictly_ordered() -> None:
    df = pd.DataFrame(
        {
            "tconst": [f"tt{i}" for i in range(6)],
            "release_year": [2021, 2022, 2023, 2024, 2025, 2026],
            "runtime_minutes": [90, 100, 110, 120, 130, 140],
            "target_rating": [6.0, 6.5, 7.0, 7.2, 7.5, 7.8],
        }
    )
    train_df, val_df, test_df = split_by_year(df)
    assert set(train_df["tconst"]).isdisjoint(val_df["tconst"])
    assert set(val_df["tconst"]).isdisjoint(test_df["tconst"])
    assert train_df["release_year"].max() <= 2023
    assert val_df["release_year"].unique().tolist() == [2024]
    assert test_df["release_year"].unique().tolist() == [2025]
