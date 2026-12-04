"""TDD suite cho TV2 - Data Preparation & Anti-Leakage Feature Engineering."""

import hashlib
import math
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cleaners import (
    IMDB_GENRES,
    clean_runtime,
    encode_genres,
    extract_budget_features,
    normalize_title,
    parse_budget_to_usd,
    parse_string_list,
    resolve_budget_to_usd,
)
from movierating.preparation.cohort import (
    assert_no_forbidden_columns,
    assign_temporal_split,
    extract_feature_matrix,
    filter_valid_cohort,
)
from movierating.preparation.history_features import (
    compute_cast_history_asof,
    compute_director_history_asof,
    lookup_people_history_asof,
)
from movierating.preparation.matching import (
    export_fuzzy_audit_sample,
    match_imdb_and_wiki,
)
from movierating.preparation.text_features import (
    build_plot_embeddings,
    load_pca_model,
    save_pca_model,
    transform_plot_embeddings,
)
from movierating.preparation.transformer import FeatureTransformer
from movierating.storage.db import ensure_schema


def test_budget_parser():
    assert parse_budget_to_usd("$50 million") == 50_000_000.0
    assert parse_budget_to_usd("12,500,000 USD") == 12_500_000.0
    assert parse_budget_to_usd("unknown") is None


def test_normalize_title_edge_cases():
    assert normalize_title("The Dark Knight (2008)") == "dark knight"
    assert normalize_title("Dark Knight, The") == "dark knight"
    assert normalize_title("Dune (2021 film)") == "dune"
    assert normalize_title("A Beautiful Mind") == "beautiful mind"
    assert normalize_title("An American Werewolf in London") == "american werewolf in london"
    assert normalize_title("Amélie") == "amelie"
    assert normalize_title("Spider-Man: No Way Home!") == "spider man no way home"
    assert normalize_title("The") == "the"
    assert normalize_title(None) == ""
    assert normalize_title("   ") == ""


def test_parse_budget_to_usd_currencies_ranges_and_invalid():
    assert parse_budget_to_usd("EUR 10M") == 10_800_000.0
    assert parse_budget_to_usd("£5 million") == 6_350_000.0
    assert parse_budget_to_usd("¥500 million") == 3_350_000.0
    assert parse_budget_to_usd("₹100 million") == 1_200_000.0
    assert parse_budget_to_usd("$10–15 million[1]") == 12_500_000.0
    assert parse_budget_to_usd("$10 to 15 million") == 12_500_000.0
    assert parse_budget_to_usd("0 USD") is None
    assert parse_budget_to_usd("-$50 million") is None
    assert parse_budget_to_usd(None) is None


def test_resolve_budget_and_extract_features():
    assert resolve_budget_to_usd(50_000_000.0, "United States dollar") == 50_000_000.0
    assert resolve_budget_to_usd(10_000_000.0, "euro") == 10_800_000.0
    # Unrecognized Wikidata currency must fail closed and fall back to budget_raw
    assert resolve_budget_to_usd(10_000_000.0, "Zorkmid", "$8 million") == 8_000_000.0
    assert resolve_budget_to_usd(10_000_000.0, "Zorkmid", None) is None

    present = extract_budget_features(50_000_000.0, "USD", None)
    assert present["budget_usd"] == 50_000_000.0
    assert present["log_budget_usd"] == pytest.approx(math.log1p(50_000_000.0))
    assert present["is_budget_missing"] == 0

    missing = extract_budget_features(None, None, "unknown")
    assert missing == {
        "budget_usd": None,
        "log_budget_usd": None,
        "is_budget_missing": 1,
    }


def test_clean_runtime_boundaries():
    assert clean_runtime(30) == 30
    assert clean_runtime(360) == 360
    assert clean_runtime(148.0) == 148
    assert clean_runtime(29) is None
    assert clean_runtime(361) is None
    assert clean_runtime(None) is None
    assert clean_runtime(float("nan")) is None
    assert clean_runtime(float("inf")) is None
    assert clean_runtime(True) is None
    assert clean_runtime(False) is None


def test_encode_genres_deterministic_26():
    encoded = encode_genres("Action,Sci-Fi,Drama,UnknownGenre")
    assert len(IMDB_GENRES) == 26
    assert len(encoded) == 26
    assert encoded["genre_Action"] == 1
    assert encoded["genre_Sci_Fi"] == 1
    assert encoded["genre_Drama"] == 1
    assert encoded["genre_Comedy"] == 0

    assert sum(encode_genres(r"\N").values()) == 0
    assert sum(encode_genres(None).values()) == 0
    assert encode_genres(["comedy", "Film-Noir"])["genre_Comedy"] == 1
    assert encode_genres(["comedy", "Film-Noir"])["genre_Film_Noir"] == 1


def test_parse_string_list_formats():
    assert parse_string_list('["United States", "United Kingdom", "United States"]') == [
        "United States",
        "United Kingdom",
    ]
    assert parse_string_list(["Warner Bros.", "  ", "Warner Bros.", "A24"]) == [
        "Warner Bros.",
        "A24",
    ]
    assert parse_string_list("France, Germany, France") == ["France", "Germany"]
    assert parse_string_list(None) == []
    assert parse_string_list("") == []
    assert parse_string_list(r"\N") == []
    assert parse_string_list('["broken json') == []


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


def test_ac01_probe_exact_id_match_priority_over_fuzzy():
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


def test_ac01_probe_wiki_with_unknown_tconst_never_falls_back_to_fuzzy():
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
):
    """[AC-02][Year-Blocking-Threshold] Enforce year +-1 blocking and >= 92 fuzzy threshold."""
    matched, _ = match_imdb_and_wiki(pd.DataFrame([imdb_row]), pd.DataFrame([wiki_row]))
    row = matched.iloc[0]

    assert row["match_method"] == expected_method
    if min_score is None:
        assert pd.isna(row["match_score"])
    else:
        assert row["match_score"] >= min_score


def test_ac03_probe_all_pairs_greedy_1to1_and_order_invariance():
    """[AC-03][AllPairs-1to1] All-pairs greedy prevents starvation and is row-order invariant."""
    movies_df = pd.DataFrame(
        [
            {
                "tconst": "tt0000001",
                "primary_title": "The Great Adventure Part 1",
                "start_year": 2021,
            },
            {
                "tconst": "tt0000002",
                "primary_title": "The Great Adventure Part 2",
                "start_year": 2021,
            },
        ]
    )
    wiki_df = pd.DataFrame(
        [
            {"tconst": None, "enwiki_title": "Great Adventure Part 1", "start_year": 2021},
            {"tconst": None, "enwiki_title": "Great Adventure Part 10", "start_year": 2021},
        ]
    )

    m1, funnel1 = match_imdb_and_wiki(movies_df, wiki_df)
    m2, _ = match_imdb_and_wiki(movies_df.iloc[::-1], wiki_df.iloc[::-1])

    map1 = m1.set_index("tconst")[["enwiki_title", "match_method"]].to_dict("index")
    map2 = m2.set_index("tconst")[["enwiki_title", "match_method"]].to_dict("index")

    assert funnel1["fuzzy_matches"] == 2
    assert map1["tt0000001"] == {"enwiki_title": "Great Adventure Part 1", "match_method": "fuzzy"}
    assert map1["tt0000002"] == {"enwiki_title": "Great Adventure Part 10", "match_method": "fuzzy"}
    assert map1 == map2


def test_ac03_probe_ambiguous_fuzzy_collision_fail_closed():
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


def test_ac04_probe_smart_dedup_flat_schema_and_funnel_stats():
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


def test_ac04_probe_invalid_inputs_fail_closed():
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


def test_ac05_probe_export_fuzzy_audit_sample_reproducible(tmp_path: Path):
    """[AC-05][AuditSample] Export deterministic CSV sample containing only fuzzy matches."""
    matched_df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "primary_title": "Exact",
                "start_year": 2020,
                "enwiki_title": "Exact",
                "match_method": "exact_id",
                "match_score": 100.0,
            },
            {
                "tconst": "tt2",
                "primary_title": "Fuzzy A",
                "start_year": 2021,
                "enwiki_title": "Fuzzy A",
                "match_method": "fuzzy",
                "match_score": 96.0,
            },
            {
                "tconst": "tt3",
                "primary_title": "Fuzzy B",
                "start_year": 2021,
                "enwiki_title": "Fuzzy B",
                "match_method": "fuzzy",
                "match_score": 94.0,
            },
            {
                "tconst": "tt4",
                "primary_title": "Fuzzy C",
                "start_year": 2022,
                "enwiki_title": "Fuzzy C",
                "match_method": "fuzzy",
                "match_score": 93.0,
            },
            {
                "tconst": "tt5",
                "primary_title": "Fuzzy D",
                "start_year": 2022,
                "enwiki_title": "Fuzzy D",
                "match_method": "fuzzy",
                "match_score": 98.0,
            },
            {
                "tconst": "tt6",
                "primary_title": "Miss",
                "start_year": 2023,
                "enwiki_title": None,
                "match_method": "unmatched",
                "match_score": None,
            },
        ]
    )

    out1 = export_fuzzy_audit_sample(
        matched_df, tmp_path / "audit_1.csv", sample_size=2, random_state=42
    )
    out2 = export_fuzzy_audit_sample(
        matched_df, tmp_path / "audit_2.csv", sample_size=2, random_state=42
    )

    df1 = pd.read_csv(out1)
    df2 = pd.read_csv(out2)
    assert len(df1) == 2
    assert set(df1["tconst"]).issubset({"tt2", "tt3", "tt4", "tt5"})
    assert ["tconst", "primary_title", "start_year", "enwiki_title", "match_score"] == list(
        df1.columns
    )
    pd.testing.assert_frame_equal(df1, df2)


def test_hist_ac01_probe_same_year_invariance_and_no_forbidden_cols():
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


def test_hist_ac02_probe_vote_threshold_and_target_preservation():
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


def test_hist_ac03_probe_cast_full_career_before_topk_and_dedup():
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


def test_hist_ac03_probe_codirector_aggregation_and_dedup():
    """[AC-03][CoDirector-Dedup] Co-directors aggregate to 1 row/movie without double count."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt_2020",
                "nconst": "nm_d1",
                "category": "director",
                "start_year": 2020,
                "average_rating": 8.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2023",
                "nconst": "nm_d1",
                "category": "director",
                "start_year": 2023,
                "average_rating": 7.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2023",
                "nconst": "nm_d1",
                "category": "director",
                "start_year": 2023,
                "average_rating": 7.0,
                "num_votes": 300,
            },
            {
                "tconst": "tt_2023",
                "nconst": "nm_d2",
                "category": "director",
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
    assert rows_2023.iloc[0]["director_prev_avg_rating"] == 8.0
    assert rows_2023.iloc[0]["is_debut_director"] == 0


def test_hist_ac04_probe_debut_no_fillna_zero_and_fail_closed_validation():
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


def test_hist_ac05_probe_batch_vs_single_parity_and_order_invariance():
    """[AC-05][Batch-Single-Parity] On-demand lookup matches batch history at exact as_of_date."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2020-05-01",
                "start_year": 2020,
                "average_rating": 7.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt3",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2021-06-01",
                "start_year": 2021,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt4",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2024-07-01",
                "start_year": 2024,
                "average_rating": 3.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a2",
                "category": "actress",
                "ordering": 2,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
        ]
    )

    batch_dir = compute_director_history_asof(df, min_num_votes=100).set_index("tconst")
    batch_dir_rev = compute_director_history_asof(df.iloc[::-1], min_num_votes=100).set_index(
        "tconst"
    )
    batch_cast = compute_cast_history_asof(df, top_k=3, min_num_votes=100).set_index("tconst")
    single = lookup_people_history_asof(
        df, ["nm_dir"], ["nm_a1", "nm_a2"], as_of=date(2022, 11, 15), top_k=3, min_num_votes=100
    )

    pd.testing.assert_frame_equal(batch_dir.sort_index(), batch_dir_rev.sort_index())
    assert single == {
        "director_prev_movies_count": int(batch_dir.loc["tt_target", "director_prev_movies_count"]),
        "director_prev_avg_rating": pytest.approx(
            float(batch_dir.loc["tt_target", "director_prev_avg_rating"])
        ),
        "is_debut_director": int(batch_dir.loc["tt_target", "is_debut_director"]),
        "cast_top3_prev_movies_sum": int(batch_cast.loc["tt_target", "cast_top3_prev_movies_sum"]),
        "cast_top3_prev_avg_rating": pytest.approx(
            float(batch_cast.loc["tt_target", "cast_top3_prev_avg_rating"])
        ),
        "is_debut_cast": int(batch_cast.loc["tt_target", "is_debut_cast"]),
    }


def test_cohort_ac01_probe_temporal_split_boundaries_and_zero_overlap():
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


def test_cohort_ac01_probe_temporal_split_fail_closed_on_duplicates_or_missing_year():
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


def test_cohort_ac02_probe_filter_valid_cohort_threshold_and_eval_metadata():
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


@pytest.mark.parametrize(
    "bad_col",
    sorted(FORBIDDEN_LEAKAGE_COLUMNS) + ["NUM_VOTES", "eval_num_votes"],
)
def test_cohort_ac03_probe_assert_no_forbidden_columns_blocklist(bad_col: str):
    """[AC-03][Forbidden-Blocklist] Reject every forbidden leakage column and eval_num_votes."""
    df = pd.DataFrame([{"runtime_minutes": 120, bad_col: 1}])
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        assert_no_forbidden_columns(df)


def test_cohort_ac03_probe_assert_no_forbidden_columns_accepts_clean_features():
    """[AC-03][Clean-Pass] Allow clean as-of t0 feature columns without raising."""
    clean_df = pd.DataFrame(
        [
            {
                "runtime_minutes": 120,
                "budget_usd": 50_000_000.0,
                "is_budget_missing": 0,
                "director_prev_avg_rating": 7.5,
            }
        ]
    )
    assert_no_forbidden_columns(clean_df)


def test_cohort_ac04_probe_extract_feature_matrix_strips_metadata_and_blocks_leakage():
    """[AC-04][FeatureMatrix-Extraction] Strip metadata/label and guard against hidden leakage."""
    feature_table = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "release_year": 2023,
                "split": "train",
                "target_rating": 7.4,
                "eval_num_votes": 500,
                "runtime_minutes": 115,
                "budget_usd": 20_000_000.0,
                "is_budget_missing": 0,
            }
        ]
    )

    clean_x = extract_feature_matrix(feature_table)
    assert list(clean_x.columns) == ["runtime_minutes", "budget_usd", "is_budget_missing"]

    dirty_table = feature_table.assign(worldwide_gross=100_000_000.0)
    with pytest.raises(ValueError, match="Forbidden leakage columns"):
        extract_feature_matrix(dirty_table)


class _FakePlotEncoder:
    """Deterministic fake SentenceTransformer boundary for offline unit tests."""

    def __init__(self) -> None:
        self.last_texts: list[str] = []

    def encode(self, texts: list[str], **_kwargs: object) -> np.ndarray:
        self.last_texts = list(texts)
        rows = [
            [b / 255.0 for b in hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()]
            for t in texts
        ]
        return np.asarray(rows, dtype=np.float64)


def _make_text_probe_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "primary_title": "M1",
                "genres": "Drama",
                "split": "train",
                "plot_summary": "A space epic.",
            },
            {
                "primary_title": "M2",
                "genres": "Action",
                "split": "train",
                "plot_summary": "Heist in Paris.",
            },
            {
                "primary_title": "M3",
                "genres": "Comedy",
                "split": "train",
                "plot_summary": "Chef opens bistro.",
            },
            {
                "primary_title": "M4",
                "genres": "Sci-Fi",
                "split": "train",
                "plot_summary": "Time loop lab.",
            },
            {
                "primary_title": "M5",
                "genres": "Horror",
                "split": "train",
                "plot_summary": "Haunted lighthouse.",
            },
            {
                "primary_title": "M6",
                "genres": "Crime",
                "split": "train",
                "plot_summary": "Detective cold case.",
            },
            {
                "primary_title": "M7",
                "genres": "Drama",
                "split": "val",
                "plot_summary": "Val 2024 story.",
            },
            {
                "primary_title": "M8",
                "genres": "Action",
                "split": "test",
                "plot_summary": "Test 2025 story.",
            },
        ]
    )


def test_text_ac01_probe_pca_test2025_lockout():
    """[AC-01][Test2025-PCA-Lockout] Mutating val/test plots must not affect train PCA."""
    base_df = _make_text_probe_df()
    mut_df = base_df.copy()
    mut_df.loc[mut_df["split"].isin(["val", "test"]), "plot_summary"] = "ZZZZ extreme future " * 10
    enc = _FakePlotEncoder()

    emb_base, pca_base = build_plot_embeddings(base_df, n_components=4, encoder=enc)
    emb_mut, pca_mut = build_plot_embeddings(mut_df, n_components=4, encoder=enc)

    assert np.allclose(pca_base.components_, pca_mut.components_, atol=1e-12)
    assert np.allclose(emb_base.iloc[:6].to_numpy(), emb_mut.iloc[:6].to_numpy(), atol=1e-12)


def test_text_ac02_probe_plot_fallback_char_len_and_schema():
    """[AC-02][PlotFallback-CharLen-Schema] Missing plot uses title-genres fallback, char_len=0."""
    df = _make_text_probe_df().iloc[:6].copy()
    df.loc[df.index[5], "primary_title"] = "Dune"
    df.loc[df.index[5], "genres"] = "Action,Sci-Fi"
    df.loc[df.index[5], "plot_summary"] = None
    enc = _FakePlotEncoder()

    emb_df, _ = build_plot_embeddings(df, n_components=4, encoder=enc)

    assert list(emb_df.columns) == [
        "plot_char_len",
        "plot_emb_0",
        "plot_emb_1",
        "plot_emb_2",
        "plot_emb_3",
    ]
    assert emb_df.iloc[0]["plot_char_len"] == 13
    assert emb_df.iloc[5]["plot_char_len"] == 0
    assert enc.last_texts[5] == "Dune - Action,Sci-Fi"
    assert np.isfinite(emb_df.to_numpy(dtype=float)).all()


def test_text_ac03_probe_joblib_save_load_and_single_transform_parity(tmp_path: Path):
    """[AC-03][Joblib-Parity-SingleTransform] Saved PCA single transform matches batch output."""
    df = _make_text_probe_df()
    enc = _FakePlotEncoder()
    emb_batch, pca_model = build_plot_embeddings(df, n_components=4, encoder=enc)

    saved_path = save_pca_model(pca_model, tmp_path / "pca_model.joblib")
    loaded_pca = load_pca_model(saved_path)
    single_1 = transform_plot_embeddings(df.iloc[[7]], loaded_pca, encoder=enc)
    single_2 = transform_plot_embeddings(df.iloc[[7]], loaded_pca, encoder=enc)

    assert list(single_1.columns) == list(emb_batch.columns)
    assert np.allclose(single_1.to_numpy(), emb_batch.iloc[[7]].to_numpy(), atol=1e-12)
    pd.testing.assert_frame_equal(single_1, single_2)


def test_text_ac04_probe_fail_closed_validation():
    """[AC-04][FailClosed-Validation] Reject missing train_mask, empty train, bad n_components."""
    enc = _FakePlotEncoder()
    no_split_df = pd.DataFrame([{"primary_title": "A", "plot_summary": "One"}])
    with pytest.raises(ValueError, match="train_mask"):
        build_plot_embeddings(no_split_df, n_components=1, encoder=enc)

    df = _make_text_probe_df()
    with pytest.raises(ValueError, match="train"):
        build_plot_embeddings(
            df, n_components=4, train_mask=pd.Series([False] * len(df)), encoder=enc
        )
    with pytest.raises(ValueError, match="n_components"):
        build_plot_embeddings(df, n_components=0, encoder=enc)
    with pytest.raises(ValueError, match="n_components"):
        build_plot_embeddings(df.iloc[:2], n_components=4, encoder=enc)


def _seed_transformer_db(future_rating_2025: float = 9.5) -> duckdb.DuckDBPyConnection:
    conn = duckdb.connect(":memory:")
    ensure_schema(conn)
    movies = [
        ("tt_tr1", "Space Dawn", "Space Dawn", 2018, 120, "Action,Sci-Fi"),
        ("tt_tr2", "Paris Heist", "Paris Heist", 2019, 105, "Crime,Thriller"),
        ("tt_tr3", "Bistro Chef", "Bistro Chef", 2020, 98, "Comedy,Drama"),
        ("tt_tr4", "Time Loop", "Time Loop", 2021, 112, "Mystery,Sci-Fi"),
        ("tt_tr5", "Dark Lighthouse", "Dark Lighthouse", 2022, 95, "Horror"),
        ("tt_tr6", "Cold Trail", "Cold Trail", 2023, 130, "Crime,Drama"),
        ("tt_noisy", "Tiny Short", "Tiny Short", 2022, 90, "Drama"),
        ("tt_val_2024", "Horizon 2024", "Horizon 2024", 2024, 140, "Drama,Sci-Fi"),
        ("tt_test_2025", "Future 2025", "Future 2025", 2025, 135, "Action"),
    ]
    conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
    ratings = [
        ("tt_tr1", "2024-01-01", 5.0, 200),
        ("tt_tr1", "2025-01-01", 8.2, 500),
        ("tt_tr2", "2025-01-01", 7.1, 300),
        ("tt_tr3", "2025-01-01", 8.0, 400),
        ("tt_tr4", "2025-01-01", 7.4, 250),
        ("tt_tr5", "2025-01-01", 6.5, 220),
        ("tt_tr6", "2025-01-01", 7.8, 350),
        ("tt_noisy", "2025-01-01", 9.9, 40),
        ("tt_val_2024", "2025-01-01", 7.6, 300),
        ("tt_test_2025", "2025-01-01", future_rating_2025, 400),
    ]
    conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)
    credits = [
        ("tt_tr3", "nm_dir", 1, "director"),
        ("tt_tr3", "nm_a1", 2, "actor"),
        ("tt_val_2024", "nm_dir", 1, "director"),
        ("tt_val_2024", "nm_a1", 2, "actor"),
        ("tt_val_2024", "nm_a2", 3, "actress"),
        ("tt_test_2025", "nm_dir", 1, "director"),
    ]
    conn.executemany("INSERT INTO credits_raw VALUES (?, ?, ?, ?)", credits)
    wikis = [
        (
            "tt_tr1",
            "Q1",
            "Space Dawn",
            "2018-05-01",
            1,
            "$50M",
            50e6,
            "USD",
            '["United States"]',
            '["A24"]',
            "Space mission.",
            "{}",
        ),
        (
            "tt_tr2",
            "Q2",
            "Paris Heist",
            "2019-06-01",
            2,
            "EUR 10M",
            None,
            None,
            '["France"]',
            '["Pathé","Gaumont"]',
            "Heist plot.",
            "{}",
        ),
        (
            "tt_tr3",
            "Q3",
            "Bistro Chef",
            "2020-07-01",
            3,
            None,
            None,
            None,
            '["France"]',
            '["StudioX"]',
            "Chef story.",
            "{}",
        ),
        (
            "tt_tr4",
            "Q4",
            "Time Loop",
            "2021-08-01",
            4,
            "$12M",
            12e6,
            "USD",
            '["United Kingdom"]',
            '["BBC"]',
            "Loop lab.",
            "{}",
        ),
        (
            "tt_tr5",
            "Q5",
            "Dark Lighthouse",
            "2022-09-01",
            5,
            None,
            None,
            None,
            '["Canada"]',
            "[]",
            None,
            "{}",
        ),
        (
            "tt_tr6",
            "Q6",
            "Cold Trail",
            "2023-10-01",
            6,
            "$25M",
            25e6,
            "USD",
            '["Germany"]',
            '["UFA"]',
            "Cold trail.",
            "{}",
        ),
        (
            "tt_val_2024",
            "Q7",
            "Horizon 2024",
            "2024-06-15",
            7,
            "$80M",
            None,
            None,
            '["United States"]',
            '["Warner Bros.","Syncopy"]',
            "Horizon plot.",
            "{}",
        ),
        (
            "tt_test_2025",
            "Q8",
            "Future 2025",
            "2025-05-01",
            8,
            "$90M",
            90e6,
            "USD",
            '["Japan"]',
            '["Toho"]',
            "Future plot.",
            "{}",
        ),
    ]
    conn.executemany(
        "INSERT INTO wiki_revisions VALUES "
        "(?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, 'wikidata_wikipedia')",
        wikis,
    )
    return conn


def _make_single_val_movie() -> dict:
    return {
        "tconst": "tt_val_2024",
        "title": "Horizon 2024",
        "release_year": 2024,
        "runtime_minutes": 140,
        "genres": "Drama,Sci-Fi",
        "as_of_date": date(2024, 6, 15),
        "budget_raw": "$80M",
        "budget_amount": None,
        "budget_currency": None,
        "countries": ["United States"],
        "production_companies": ["Warner Bros.", "Syncopy"],
        "plot_summary": "Horizon plot.",
    }


def test_single_movie_schema_matches_batch(tmp_path: Path):
    """[AC-01][Train-Inference-Schema-Parity] Single movie vector matches batch X schema (T2.4)."""
    conn = _seed_transformer_db()
    transformer = FeatureTransformer(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        n_pca_components=4,
        encoder=_FakePlotEncoder(),
    )
    batch_df = transformer.fit_transform_batch(conn)
    single_df = transformer.transform_single_movie(_make_single_val_movie(), conn)
    batch_x = extract_feature_matrix(batch_df)

    assert len(single_df) == 1
    assert list(single_df.columns) == list(batch_x.columns)
    assert single_df.dtypes.equals(batch_x.dtypes)
    assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(single_df.columns))
    assert "eval_num_votes" not in single_df.columns
    assert "tt_noisy" not in set(batch_df["tconst"])
    assert batch_df.loc[batch_df["tconst"] == "tt_tr1", "target_rating"].iloc[0] == 8.2


def test_transformer_ac02_probe_cold_start_artifact_persistence(tmp_path: Path):
    """[AC-02][ColdStart-Artifact-Persistence] Fresh transformer loads saved PCA & history."""
    conn = _seed_transformer_db()
    enc = _FakePlotEncoder()
    t1 = FeatureTransformer(
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
        n_pca_components=4,
        encoder=enc,
    )
    t1.fit_transform_batch(conn)
    for path in (
        tmp_path / "processed" / "feature_table.parquet",
        tmp_path / "processed" / "fuzzy_audit_sample.csv",
        tmp_path / "models" / "pca_model.joblib",
        tmp_path / "models" / "people_history_latest.parquet",
        tmp_path / "reports" / "data_funnel.json",
    ):
        assert path.is_file()

    t2 = FeatureTransformer(models_dir=tmp_path / "models", n_pca_components=4, encoder=enc)
    pd.testing.assert_frame_equal(
        t1.transform_single_movie(_make_single_val_movie(), conn),
        t2.transform_single_movie(_make_single_val_movie(), conn),
    )


def test_transformer_ac03_probe_end_to_end_anti_leakage_and_debut_missing_budget(tmp_path: Path):
    """[AC-03][EndToEnd-AntiLeakage] Future 2025 mutation keeps 2024 identical; debut keeps NaN."""
    enc = _FakePlotEncoder()
    t_high = FeatureTransformer(
        processed_dir=tmp_path / "p1",
        models_dir=tmp_path / "m1",
        reports_dir=tmp_path / "r1",
        n_pca_components=4,
        encoder=enc,
    )
    t_low = FeatureTransformer(
        processed_dir=tmp_path / "p2",
        models_dir=tmp_path / "m2",
        reports_dir=tmp_path / "r2",
        n_pca_components=4,
        encoder=enc,
    )
    c_high, c_low = _seed_transformer_db(9.5), _seed_transformer_db(1.5)
    t_high.fit_transform_batch(c_high)
    t_low.fit_transform_batch(c_low)

    pd.testing.assert_frame_equal(
        t_high.transform_single_movie(_make_single_val_movie(), c_high),
        t_low.transform_single_movie(_make_single_val_movie(), c_low),
    )

    unseen = t_high.transform_single_movie(
        {"title": "Indie 2026", "release_year": 2026, "budget_raw": "unknown"}, c_high
    )
    assert unseen.iloc[0]["is_budget_missing"] == 1
    assert pd.isna(unseen.iloc[0]["budget_usd"])
    assert unseen.iloc[0]["is_debut_director"] == 1
    assert pd.isna(unseen.iloc[0]["director_prev_avg_rating"])


def test_transformer_ac04_probe_fail_closed_missing_artifacts_and_bad_input(tmp_path: Path):
    """[AC-04][FailClosed] Missing PCA artifact or non-dict payload fails explicitly."""
    empty_t = FeatureTransformer(models_dir=tmp_path / "empty_models", encoder=_FakePlotEncoder())
    with pytest.raises(FileNotFoundError, match="pca_model"):
        empty_t.transform_single_movie({"title": "X", "release_year": 2026}, None)
    with pytest.raises(ValueError, match="raw_movie"):
        empty_t.transform_single_movie("not_a_dict", None)  # type: ignore[arg-type]
