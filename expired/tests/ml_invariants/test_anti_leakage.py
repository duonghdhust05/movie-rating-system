"""Tier 3 ML Invariants: Anti-Leakage, Temporal Split Isolation & as-of t0 Compliance."""

import json
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.ingestion.wikipedia import fetch_wiki_revision_asof
from movierating.modeling.train import split_by_year
from movierating.preparation.cohort import assign_temporal_split
from movierating.preparation.history_features import compute_director_history_asof
from movierating.preparation.matching import SourceMatchSpec, reconcile_sources
from movierating.preparation.text_features import build_plot_embeddings
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import (
    FakePlotEncoder,
    make_single_val_movie,
    make_text_probe_df,
    seed_transformer_db,
)

pytestmark = pytest.mark.ml_invariant


def test_wiki_revision_respects_asof_date() -> None:
    """[LEAK-01][MediaWiki-AsOf-t0] MediaWiki request strictly passes rvdir=older & rvstart."""
    captured_params: dict[str, str] = {}
    captured_headers: dict[str, str] = {}
    wikitext = (
        "{{Short description|2023 film}}\n"
        "{{Infobox film\n"
        "| name = Oppenheimer\n"
        "| director = [[Christopher Nolan]]\n"
        "| budget = $100 million<ref>Variety</ref>\n"
        "| runtime = 180 minutes\n"
        "| country = United States<br />United Kingdom\n"
        "| studio = [[Syncopy Inc.]]\n"
        "}}\n"
        "'''''Oppenheimer''''' ({{IPAc-en|ˈ|ɒ|p|ə|n|h|aɪ|m|ər}}) is a 2023 biographical thriller "
        "film written and directed by [[Christopher Nolan]].<ref>IMDb</ref>\n\n"
        "== Plot ==\nLater section ignored."
    )

    def mock_handler(request: httpx.Request) -> httpx.Response:
        captured_params.update(dict(request.url.params))
        captured_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "68868755": {
                            "pageid": 68868755,
                            "title": "Oppenheimer (film)",
                            "revisions": [
                                {
                                    "revid": 1166345678,
                                    "timestamp": "2023-07-21T18:00:00Z",
                                    "slots": {"main": {"content": wikitext}},
                                }
                            ],
                        }
                    }
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        result = fetch_wiki_revision_asof(
            "Oppenheimer (film)",
            as_of_date=date(2023, 7, 21),
            client=client,
        )

    assert captured_params["rvdir"] == "older"
    assert captured_params["rvstart"] == "2023-07-21T23:59:59Z"
    assert "HUST-MovieRatingProject" in captured_headers["user-agent"]
    assert result["rev_id"] == 1166345678
    assert result["budget_raw"] == "$100 million"
    assert result["infobox"]["runtime"] == "180 minutes"
    assert result["infobox"]["country"] == "United States, United Kingdom"
    assert "biographical thriller film" in result["plot_summary"]
    assert "( )" not in result["plot_summary"]
    assert "Later section ignored" not in result["plot_summary"]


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


def test_text_ac01_probe_pca_test2025_lockout() -> None:
    """[AC-01][Test2025-PCA-Lockout] Mutating val/test plots must not affect train PCA."""
    base_df = make_text_probe_df()
    mut_df = base_df.copy()
    mut_df.loc[mut_df["split"].isin(["val", "test"]), "plot_summary"] = "ZZZZ extreme future " * 10
    enc = FakePlotEncoder()

    emb_base, pca_base = build_plot_embeddings(base_df, n_components=4, encoder=enc)
    emb_mut, pca_mut = build_plot_embeddings(mut_df, n_components=4, encoder=enc)

    assert np.allclose(pca_base.components_, pca_mut.components_, atol=1e-12)
    assert np.allclose(emb_base.iloc[:6].to_numpy(), emb_mut.iloc[:6].to_numpy(), atol=1e-12)


def test_transformer_ac03_probe_end_to_end_anti_leakage_and_debut_missing_budget(
    tmp_path: Path,
) -> None:
    """[AC-03][EndToEnd-AntiLeakage] Future 2025 mutation keeps 2024 identical; debut keeps NaN."""
    enc = FakePlotEncoder()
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
    c_high, c_low = seed_transformer_db(9.5), seed_transformer_db(1.5)
    try:
        t_high.fit_transform_batch(c_high)
        t_low.fit_transform_batch(c_low)

        pd.testing.assert_frame_equal(
            t_high.transform_single_movie(make_single_val_movie(), c_high),
            t_low.transform_single_movie(make_single_val_movie(), c_low),
        )

        unseen = t_high.transform_single_movie(
            {"title": "Indie 2026", "release_year": 2026, "budget_raw": "unknown"}, c_high
        )
        assert unseen.iloc[0]["is_budget_missing"] == 1
        assert pd.isna(unseen.iloc[0]["budget_usd"])
        assert unseen.iloc[0]["is_debut_director"] == 1
        assert pd.isna(unseen.iloc[0]["director_prev_avg_rating"])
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


def test_reconcile_sources_blocks_non_asof_sources_and_tracks_provenance() -> None:
    """[ADR-0001][MultiSource-AsOf-Survivorship] 3-source resolution blocks non-asof by default."""
    movies_df = pd.DataFrame(
        [
            {"tconst": "tt1160419", "primary_title": "Dune", "start_year": 2021},
            {"tconst": "tt15398776", "primary_title": "Oppenheimer", "start_year": 2023},
        ]
    )
    wiki_df = pd.DataFrame(
        [
            {
                "tconst": "tt1160419",
                "enwiki_title": "Dune (2021 film)",
                "start_year": 2021,
                "plot_summary": "Wiki as-of Dune plot.",
                "budget_amount": None,
                "supports_as_of": True,
            }
        ]
    )
    # ID-less 3rd source (fuzzy match via title + year) with supports_as_of=True
    archive_df = pd.DataFrame(
        [
            {
                "tconst": None,
                "film_title": "Dune",
                "year": 2021,
                "budget_amount": 165_000_000.0,
                "budget_currency": "USD",
                "supports_as_of": True,
            }
        ]
    )
    # Non-as-of fallback (e.g., TMDB): must be blocked when require_as_of=True
    tmdb_df = pd.DataFrame(
        [
            {
                "tconst": "tt15398776",
                "title": "Oppenheimer",
                "release_year": 2023,
                "budget_amount": 100_000_000.0,
                "plot_summary": "Post-release TMDB overview.",
                "supports_as_of": False,
            }
        ]
    )

    specs = {
        "wikidata_wikipedia": SourceMatchSpec(
            source_name="wikidata_wikipedia", id_col="tconst", title_col="enwiki_title"
        ),
        "boxoffice_archive": SourceMatchSpec(
            source_name="boxoffice_archive",
            id_col="tconst",
            title_col="film_title",
            year_col="year",
        ),
        "tmdb_fallback": SourceMatchSpec(
            source_name="tmdb_fallback", id_col="tconst", title_col="title", year_col="release_year"
        ),
    }
    frames = {
        "wikidata_wikipedia": wiki_df,
        "boxoffice_archive": archive_df,
        "tmdb_fallback": tmdb_df,
    }

    strict_df, strict_report = reconcile_sources(movies_df, frames, specs=specs, require_as_of=True)
    by_id = strict_df.set_index("tconst")
    assert strict_report["dropped_non_as_of_rows"]["tmdb_fallback"] == 1
    assert by_id.loc["tt1160419", "plot_summary"] == "Wiki as-of Dune plot."
    assert by_id.loc["tt1160419", "budget_amount"] == 165_000_000.0
    dune_prov = json.loads(by_id.loc["tt1160419", "field_provenance_json"])
    assert dune_prov["plot_summary"] == "wikidata_wikipedia"
    assert dune_prov["budget_amount"] == "boxoffice_archive"
    # Oppenheimer had only non-as-of TMDB -> must remain None under strict anti-leakage
    assert pd.isna(by_id.loc["tt15398776", "budget_amount"])

    # Controlled ablation mode (require_as_of=False) permits TMDB fill with explicit provenance
    ablation_df, _ = reconcile_sources(movies_df, frames, specs=specs, require_as_of=False)
    opp_row = ablation_df.set_index("tconst").loc["tt15398776"]
    assert opp_row["budget_amount"] == 100_000_000.0
    assert json.loads(opp_row["field_provenance_json"])["budget_amount"] == "tmdb_fallback"
