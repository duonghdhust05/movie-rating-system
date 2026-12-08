"""Tier 1 Unit Tests: Cast/director aggregation, cohort filters & fail-closed validation."""

from pathlib import Path

import pandas as pd
import pytest

from movierating.preparation.cohort import filter_valid_cohort
from movierating.preparation.history_features import (
    compute_cast_history_asof,
    compute_director_history_asof,
)
from movierating.preparation.transformer import FeatureTransformer

pytestmark = pytest.mark.unit


def test_hist_ac02_probe_vote_threshold_and_target_preservation() -> None:
    """[AC-02][VoteThreshold-TargetPreservation] Filter history < min_votes, keep new target."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt_low",
                "nconst": "nm1",
                "start_year": 2019,
                "average_rating": 9.0,
                "num_votes": 50,
            },
            {
                "tconst": "tt_ok",
                "nconst": "nm1",
                "start_year": 2020,
                "average_rating": 8.0,
                "num_votes": 250,
            },
            {
                "tconst": "tt_nan",
                "nconst": "nm1",
                "start_year": 2021,
                "average_rating": 10.0,
                "num_votes": None,
            },
            {
                "tconst": "tt_new",
                "nconst": "nm1",
                "start_year": 2026,
                "average_rating": None,
                "num_votes": 0,
            },
        ]
    )

    out = compute_director_history_asof(df, min_num_votes=100)
    target = out.loc[out["tconst"] == "tt_new"].iloc[0]

    assert target["director_prev_movies_count"] == 1
    assert target["director_prev_avg_rating"] == 8.0
    assert target["is_debut_director"] == 0


def test_hist_ac03_probe_cast_full_career_before_topk_and_dedup() -> None:
    """[AC-03][CastCareer-TopK-Dedup] Compute full career before slicing top_k=3 and deduping."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt_2018",
                "nconst": "nm_d",
                "category": "actor",
                "ordering": 1,
                "start_year": 2018,
                "average_rating": 1.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt_2019",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 5,
                "start_year": 2019,
                "average_rating": 7.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2020",
                "nconst": "nm_b",
                "category": "actress",
                "ordering": 1,
                "start_year": 2020,
                "average_rating": 9.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2022",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 1,
                "start_year": 2022,
                "average_rating": 6.5,
                "num_votes": 400,
            },
            {
                "tconst": "tt_2022",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 1,
                "start_year": 2022,
                "average_rating": 6.5,
                "num_votes": 400,
            },
            {
                "tconst": "tt_2022",
                "nconst": "nm_b",
                "category": "actress",
                "ordering": 2,
                "start_year": 2022,
                "average_rating": 6.5,
                "num_votes": 400,
            },
            {
                "tconst": "tt_2022",
                "nconst": "nm_c",
                "category": "actor",
                "ordering": 3,
                "start_year": 2022,
                "average_rating": 6.5,
                "num_votes": 400,
            },
            {
                "tconst": "tt_2022",
                "nconst": "nm_d",
                "category": "actor",
                "ordering": 4,
                "start_year": 2022,
                "average_rating": 6.5,
                "num_votes": 400,
            },
        ]
    )

    out = compute_cast_history_asof(df, top_k=3, min_num_votes=100)
    rows_2022 = out.loc[out["tconst"] == "tt_2022"]

    assert len(rows_2022) == 1
    assert rows_2022.iloc[0]["cast_top3_prev_movies_sum"] == 2
    assert rows_2022.iloc[0]["cast_top3_prev_avg_rating"] == pytest.approx(8.0)
    assert rows_2022.iloc[0]["is_debut_cast"] == 0


def test_hist_ac02_probe_cast_weighted_pooled_average_matches_notebook() -> None:
    """[AC-02][Cast-Weighted-Pooled] cast_top3_prev_avg_rating uses sum(prev_sum)/sum(prev_n)."""
    df = pd.DataFrame(
        [
            # Actor A has 2 prior movies rated 8.0 each (prev_n=2, prev_sum=16.0)
            {
                "tconst": "tt_a1",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 1,
                "start_year": 2018,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt_a2",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 1,
                "start_year": 2019,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            # Actor B has 1 prior movie rated 5.0 (prev_n=1, prev_sum=5.0)
            {
                "tconst": "tt_b1",
                "nconst": "nm_b",
                "category": "actress",
                "ordering": 1,
                "start_year": 2020,
                "average_rating": 5.0,
                "num_votes": 500,
            },
            # Target movie in 2022 stars A (rank 1) and B (rank 2)
            {
                "tconst": "tt_target",
                "nconst": "nm_a",
                "category": "actor",
                "ordering": 1,
                "start_year": 2022,
                "average_rating": 7.5,
                "num_votes": 500,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_b",
                "category": "actress",
                "ordering": 2,
                "start_year": 2022,
                "average_rating": 7.5,
                "num_votes": 500,
            },
        ]
    )

    out = compute_cast_history_asof(df, top_k=3, min_num_votes=100)
    target = out.loc[out["tconst"] == "tt_target"].iloc[0]

    # Weighted pooled mean: (16.0 + 5.0) / (2 + 1) = 7.0 (NOT unweighted mean (8.0 + 5.0) / 2 = 6.5)
    assert target["cast_top3_prev_movies_sum"] == 3
    assert target["cast_top3_prev_avg_rating"] == pytest.approx(7.0)
    assert target["is_debut_cast"] == 0


def test_hist_ac03_probe_codirector_selects_rank1_only_with_nconst_tiebreak() -> None:
    """[AC-02][CoDirector-Rank1] Only 1st-billed director (ORDER BY ordering, nconst) is used."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt_2020",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "start_year": 2020,
                "average_rating": 8.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2019",
                "nconst": "nm_d2",
                "category": "director",
                "ordering": 1,
                "start_year": 2019,
                "average_rating": 5.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2021",
                "nconst": "nm_d2",
                "category": "director",
                "ordering": 1,
                "start_year": 2021,
                "average_rating": 5.0,
                "num_votes": 300,
            },
            # Target 2023 co-directed by nm_d1 (ordering=1) and nm_d2 (ordering=2)
            {
                "tconst": "tt_2023",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "start_year": 2023,
                "average_rating": 7.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2023",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 3,
                "start_year": 2023,
                "average_rating": 7.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2023",
                "nconst": "nm_d2",
                "category": "director",
                "ordering": 2,
                "start_year": 2023,
                "average_rating": 7.0,
                "num_votes": 300,
            },
        ]
    )

    out = compute_director_history_asof(df, min_num_votes=100)
    rows_2023 = out.loc[out["tconst"] == "tt_2023"]

    assert len(rows_2023) == 1
    assert rows_2023.iloc[0]["director_prev_movies_count"] == 1
    assert rows_2023.iloc[0]["director_prev_avg_rating"] == pytest.approx(8.0)
    assert rows_2023.iloc[0]["is_debut_director"] == 0


def test_hist_ac04_probe_debut_no_fillna_zero_and_fail_closed_validation() -> None:
    """[AC-04][Debut-FailClosed] Debut keeps None/NaN (no fillna(0)); bad args raise ValueError."""
    debut_df = pd.DataFrame([{"tconst": "tt_deb", "nconst": "nm_new", "start_year": 2024}])

    dir_out = compute_director_history_asof(debut_df)
    cast_out = compute_cast_history_asof(debut_df)
    assert dir_out.iloc[0]["director_prev_movies_count"] == 0
    assert pd.isna(dir_out.iloc[0]["director_prev_avg_rating"])
    assert dir_out.iloc[0]["is_debut_director"] == 1
    assert cast_out.iloc[0]["cast_top3_prev_movies_sum"] == 0
    assert pd.isna(cast_out.iloc[0]["cast_top3_prev_avg_rating"])
    assert cast_out.iloc[0]["is_debut_cast"] == 1

    with pytest.raises(ValueError, match="missing required columns"):
        compute_director_history_asof(pd.DataFrame([{"tconst": "tt1", "start_year": 2024}]))
    with pytest.raises(ValueError, match="min_num_votes"):
        compute_director_history_asof(debut_df, min_num_votes=-1)
    with pytest.raises(ValueError, match="top_k"):
        compute_cast_history_asof(debut_df, top_k=0)


def test_cohort_ac02_probe_filter_valid_cohort_threshold_and_eval_metadata() -> None:
    """[AC-02][Cohort-VoteThreshold-EvalMetadata] Filter < min_votes and map num_votes to eval."""
    df = pd.DataFrame(
        [
            {"tconst": "tt_99", "num_votes": 99, "target_rating": 7.0},
            {"tconst": "tt_100", "num_votes": 100, "target_rating": 7.5},
            {"tconst": "tt_no_rating", "num_votes": 500, "target_rating": None},
            {"tconst": "tt_bad_rating", "num_votes": 500, "target_rating": 11.0},
            {"tconst": "tt_nan_votes", "num_votes": None, "target_rating": 8.0},
            {"tconst": "tt_250", "num_votes": 250, "target_rating": 6.2},
        ]
    )

    out = filter_valid_cohort(df, min_num_votes=100)

    assert out["tconst"].tolist() == ["tt_100", "tt_250"]
    assert "num_votes" not in out.columns
    assert out["eval_num_votes"].tolist() == [100, 250]
    assert "num_votes" in df.columns
    with pytest.raises(ValueError, match="min_num_votes"):
        filter_valid_cohort(df, min_num_votes=-1)
    with pytest.raises(ValueError, match="missing required column"):
        filter_valid_cohort(pd.DataFrame([{"tconst": "tt1"}]))


def test_transformer_ac04_probe_fail_closed_bad_input(tmp_path: Path) -> None:
    """[AC-04][FailClosed] Non-dict payload to transform_single_movie raises ValueError."""
    transformer = FeatureTransformer(models_dir=tmp_path / "empty_models")
    with pytest.raises(ValueError, match="raw_movie"):
        transformer.transform_single_movie("not_a_dict", None)  # type: ignore[arg-type]
