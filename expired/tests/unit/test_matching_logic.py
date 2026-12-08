"""Tier 1 Unit Tests: 2-tier Entity Resolution matching logic & fail-closed validation."""

import pandas as pd
import pytest

from movierating.preparation.matching import match_imdb_and_wiki

pytestmark = pytest.mark.unit


def test_ac01_probe_exact_id_match_priority_over_fuzzy() -> None:
    """[AC-01][2-Tier-Isolation] Tier 1 exact tconst separates same-title remakes (T2.2)."""
    movies_df = pd.DataFrame(
        [
            {"tconst": "tt0087182", "primary_title": "Dune", "start_year": 1984},
            {"tconst": "tt1160419", "primary_title": "Dune", "start_year": 2021},
        ]
    )
    wiki_df = pd.DataFrame(
        [
            {"tconst": "tt1160419", "enwiki_title": "Dune (2021 film)", "budget_raw": "$165M"},
            {"tconst": "tt0087182", "enwiki_title": "Dune (1984 film)", "budget_raw": "$40M"},
        ]
    )

    matched, funnel = match_imdb_and_wiki(movies_df, wiki_df)
    by_id = matched.set_index("tconst")

    assert by_id.loc["tt0087182", "budget_raw"] == "$40M"
    assert by_id.loc["tt1160419", "budget_raw"] == "$165M"
    assert (by_id["match_method"] == "exact_id").all()
    assert (by_id["match_score"] == 100.0).all()
    assert funnel["exact_id_matches"] == 2
    assert funnel["fuzzy_matches"] == 0


def test_ac01_probe_wiki_with_unknown_tconst_never_falls_back_to_fuzzy() -> None:
    """[AC-01][2-Tier-Isolation] Wiki row carrying another tconst must never fuzzy-match."""
    movies_df = pd.DataFrame([{"tconst": "tt1160419", "primary_title": "Dune", "start_year": 2021}])
    wiki_df = pd.DataFrame(
        [
            {
                "tconst": "tt9999999",
                "enwiki_title": "Dune (2021 film)",
                "start_year": 2021,
                "budget_raw": "$165M",
            }
        ]
    )

    matched, funnel = match_imdb_and_wiki(movies_df, wiki_df)

    assert matched.iloc[0]["match_method"] == "unmatched"
    assert pd.isna(matched.iloc[0]["budget_raw"])
    assert funnel["fuzzy_matches"] == 0
    assert funnel["wiki_with_id_unmatched"] == 1


@pytest.mark.parametrize(
    ("imdb_row", "wiki_row", "expected_method", "min_score"),
    [
        pytest.param(
            {"tconst": "tt0468569", "primary_title": "The Dark Knight", "start_year": 2008},
            {"tconst": None, "enwiki_title": "Dark Knight, The (2008 film)", "budget_raw": "$185M"},
            "fuzzy",
            100.0,
            id="AC-02-inverted-article-exact-year",
        ),
        pytest.param(
            {"tconst": "tt1375666", "primary_title": "Inception", "start_year": 2010},
            {"tconst": None, "enwiki_title": "Inception", "as_of_date": "2011-01-02"},
            "fuzzy",
            100.0,
            id="AC-02-plus-minus-1-year",
        ),
        pytest.param(
            {"tconst": "tt1661199", "primary_title": "Cinderella", "start_year": 2015},
            {"tconst": None, "enwiki_title": "Cinderella (1950 film)", "budget_raw": "$2.9M"},
            "unmatched",
            None,
            id="AC-02-remake-blocked-by-year",
        ),
        pytest.param(
            {
                "tconst": "tt1630029",
                "primary_title": "Avatar: The Way of Water",
                "start_year": 2022,
            },
            {"tconst": None, "enwiki_title": "Avatar", "start_year": 2022},
            "unmatched",
            None,
            id="AC-02-low-similarity-rejected",
        ),
        pytest.param(
            {"tconst": "tt6723592", "primary_title": "Tenet", "start_year": 2020},
            {"tconst": None, "enwiki_title": "Tenet", "start_year": None, "as_of_date": None},
            "unmatched",
            None,
            id="AC-02-missing-year-fail-closed",
        ),
    ],
)
def test_ac02_probe_fuzzy_year_blocking_and_threshold(
    imdb_row: dict,
    wiki_row: dict,
    expected_method: str,
    min_score: float | None,
) -> None:
    """[AC-02][Year-Blocking-Threshold] Enforce year +-1 blocking and >= 92 fuzzy threshold."""
    matched, _ = match_imdb_and_wiki(pd.DataFrame([imdb_row]), pd.DataFrame([wiki_row]))
    row = matched.iloc[0]

    assert row["match_method"] == expected_method
    if min_score is None:
        assert pd.isna(row["match_score"])
    else:
        assert row["match_score"] >= min_score


def test_ac03_probe_ambiguous_fuzzy_collision_fail_closed() -> None:
    """[AC-03][Ambiguity-FailClosed] Reject tied top-score candidates instead of guessing."""
    movies_df = pd.DataFrame(
        [
            {"tconst": "tt0000010", "primary_title": "Home", "start_year": 2021},
            {"tconst": "tt0000011", "primary_title": "Home", "start_year": 2021},
        ]
    )
    wiki_df = pd.DataFrame(
        [{"tconst": None, "enwiki_title": "Home", "start_year": 2021, "budget_raw": "$5M"}]
    )

    matched, funnel = match_imdb_and_wiki(movies_df, wiki_df)

    assert (matched["match_method"] == "unmatched").all()
    assert funnel["fuzzy_matches"] == 0
    assert funnel["ambiguous_fuzzy_skipped"] == 1


def test_ac04_probe_smart_dedup_flat_schema_and_funnel_stats() -> None:
    """[AC-04][SmartDedup-FlatSchema] Prefer richer duplicate wiki rows and return flat DF."""
    movies_df = pd.DataFrame(
        [
            {"tconst": "tt0000100", "primary_title": "Oppenheimer", "start_year": 2023},
            {"tconst": "tt0000200", "primary_title": "No Wiki Film", "start_year": 2023},
        ]
    )
    wiki_df = pd.DataFrame(
        [
            {
                "tconst": "tt0000100",
                "enwiki_title": "Oppenheimer",
                "plot_summary": None,
                "budget_raw": None,
            },
            {
                "tconst": "tt0000100",
                "enwiki_title": "Oppenheimer (film)",
                "plot_summary": "Story of J. Robert Oppenheimer.",
                "budget_raw": "$100 million",
                "start_year": 2023,
            },
        ]
    )

    matched, funnel = match_imdb_and_wiki(movies_df, wiki_df)
    opp = matched.loc[matched["tconst"] == "tt0000100"].iloc[0]

    assert opp["plot_summary"] == "Story of J. Robert Oppenheimer."
    assert matched.loc[matched["tconst"] == "tt0000200", "match_method"].iloc[0] == "unmatched"
    assert not any(col.endswith(("_x", "_y")) for col in matched.columns)
    assert funnel == {
        "total_imdb_movies": 2,
        "total_wiki_records": 2,
        "exact_id_matches": 1,
        "fuzzy_matches": 0,
        "total_matched": 1,
        "unmatched_imdb": 1,
        "match_rate": 0.5,
        "ambiguous_fuzzy_skipped": 0,
        "wiki_with_id_unmatched": 0,
    }


def test_ac04_probe_invalid_inputs_fail_closed() -> None:
    """[AC-04][FailClosed] Reject missing required columns and out-of-range fuzzy_threshold."""
    bad_movies = pd.DataFrame([{"tconst": "tt0000001", "start_year": 2023}])
    wiki_df = pd.DataFrame([{"tconst": "tt0000001", "enwiki_title": "Valid"}])
    with pytest.raises(ValueError, match="missing required columns"):
        match_imdb_and_wiki(bad_movies, wiki_df)

    valid_movies = pd.DataFrame(
        [{"tconst": "tt0000001", "primary_title": "Valid", "start_year": 2023}]
    )
    with pytest.raises(ValueError, match="fuzzy_threshold"):
        match_imdb_and_wiki(valid_movies, wiki_df, fuzzy_threshold=101)
    with pytest.raises(ValueError, match="fuzzy_threshold"):
        match_imdb_and_wiki(valid_movies, wiki_df, fuzzy_threshold=-1)
