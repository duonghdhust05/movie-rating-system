"""Unit & Integration Tests for Wikidata Extended as-of t0 (P577, P179, P364, P750) - ADR-0001."""

from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from movierating.ingestion.wikidata_extended import (
    WIKIDATA_EXTENDED_SOURCE_NAME,
    build_extended_sparql_query,
    fetch_wikidata_extended_batch,
    run_wikidata_extended_backfill,
)
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from movierating.preparation.wikidata_extended_features import (
    WD_DISTRIBUTOR_PROXY_COLUMNS,
    WD_EXTENDED_CLEAN_OUTPUT_COLUMNS,
    WD_EXTENDED_OUTPUT_COLUMNS,
    WikidataExtendedFeatureBlock,
)
from tests.conftest import FakePlotEncoder, seed_synthetic_signal_db

pytestmark = pytest.mark.unit


def test_build_extended_sparql_query_includes_all_properties_and_validates() -> None:
    query = build_extended_sparql_query(["tt15398776", "tt1160419"])
    for prop in ("P345", "P577", "P179", "P364", "P750", "P2130", "P495", "P272", "MIN(?pubDate)"):
        assert prop in query

    with pytest.raises(ValueError, match="Invalid IMDb tconst"):
        build_extended_sparql_query(["bad_id"])


def test_fetch_wikidata_extended_picks_earliest_p577_and_marks_as_of() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "results": {
                    "bindings": [
                        {
                            "imdb_id": {"value": "tt1160419"},
                            "filmUri": {"value": "http://www.wikidata.org/entity/Q60834962"},
                            "earliestPubDate": {"value": "2021-10-22T00:00:00Z"},
                            "budgetAmount": {"value": "165000000"},
                            "budgetCurrency": {"value": "United States dollar"},
                            "languages": {"value": "English"},
                            "distributors": {"value": "Warner Bros. Pictures"},
                            "seriesNames": {"value": "Dune"},
                            "countries": {"value": "United States"},
                            "companies": {"value": "Legendary Pictures|Villeneuve Films"},
                        },
                        {
                            "imdb_id": {"value": "tt1160419"},
                            "filmUri": {"value": "http://www.wikidata.org/entity/Q60834962"},
                            "earliestPubDate": {"value": "2021-09-03T00:00:00Z"},
                        },
                    ]
                }
            },
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        records = fetch_wikidata_extended_batch(["tt1160419"], client=client, sleep_seconds=0.0)

    assert len(records) == 1
    rec = records[0]
    assert rec.source_name == WIKIDATA_EXTENDED_SOURCE_NAME
    assert rec.supports_as_of is True
    # Earliest P577 date (Venice premiere 2021-09-03) strictly beats later 2021-10-22
    assert rec.as_of_date == date(2021, 9, 3)
    assert rec.payload["earliest_pub_date"] == "2021-09-03"
    assert rec.payload["series_names"] == ["Dune"]
    assert rec.payload["original_languages"] == ["English"]
    assert rec.payload["distributors"] == ["Warner Bros. Pictures"]


def test_wikidata_extended_backfill_resume_and_feature_block_parity(tmp_path: Path) -> None:
    """[ADR-0001][WikidataExt-E2E] Backfill Bronze -> resume skips -> FeatureBlock batch=single."""
    conn = seed_synthetic_signal_db(n_train=8, seed=42)
    calls = {"count": 0}
    try:

        def handler(request: httpx.Request) -> httpx.Response:
            calls["count"] += 1
            body = request.content.decode("utf-8")
            bindings = []
            if "tt1000000" in body:
                bindings.append(
                    {
                        "imdb_id": {"value": "tt1000000"},
                        "filmUri": {"value": "http://www.wikidata.org/entity/Q7000"},
                        "earliestPubDate": {"value": "2016-06-15T00:00:00Z"},
                        "budgetAmount": {"value": "80000000"},
                        "budgetCurrency": {"value": "United States dollar"},
                        "languages": {"value": "English|Japanese"},
                        "distributors": {"value": "Warner Bros. Pictures|A24"},
                        "seriesNames": {"value": "Horizon Saga"},
                        "countries": {"value": "United States"},
                        "companies": {"value": "Warner Bros.|Syncopy"},
                    }
                )
            return httpx.Response(200, json={"results": {"bindings": bindings}})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            stats1 = run_wikidata_extended_backfill(
                conn,
                batch_size=50,
                sleep_seconds=0.0,
                min_year=2015,
                min_votes=100,
                client=client,
                report_path=tmp_path / "wd_ext_1.json",
            )
            stats2 = run_wikidata_extended_backfill(
                conn,
                batch_size=50,
                sleep_seconds=0.0,
                min_year=2015,
                min_votes=100,
                client=client,
                report_path=tmp_path / "wd_ext_2.json",
            )

        assert calls["count"] == 1
        assert stats1["newly_processed"] == 8
        assert stats2["already_crawled_skipped"] == 8
        assert stats2["newly_processed"] == 0
        assert stats1["supports_as_of"] is True

        # Default mode: clean as-of t0 features only (P750 distributor proxy cols excluded)
        wd_clean_block = WikidataExtendedFeatureBlock.from_db(conn)
        assert wd_clean_block.output_columns == WD_EXTENDED_CLEAN_OUTPUT_COLUMNS
        clean_df = wd_clean_block.transform(pd.DataFrame({"tconst": ["tt1000000", "tt1000001"]}))
        for proxy_col in WD_DISTRIBUTOR_PROXY_COLUMNS:
            assert proxy_col not in clean_df.columns
        assert clean_df.loc[0, "wd_release_month"] == 6.0
        assert clean_df.loc[1, "is_wd_ext_missing"] == 1.0

        # Opt-in full mode (including P750 distributor cols for controlled ablation)
        wd_block = WikidataExtendedFeatureBlock.from_db(conn, include_distributor_features=True)
        assert wd_block.output_columns == WD_EXTENDED_OUTPUT_COLUMNS
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "p",
            models_dir=tmp_path / "m",
            reports_dir=tmp_path / "r",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
            extra_blocks=[wd_block],
        )
        batch_df = transformer.fit_transform_batch(conn)
        row0 = conn.execute(
            """
            SELECT m.tconst, m.primary_title, m.start_year, m.runtime_minutes, m.genres,
                   w.as_of_date, w.budget_raw, w.budget_amount, w.budget_currency,
                   w.countries, w.production_companies, w.plot_summary
            FROM movies_raw m JOIN wiki_revisions w ON m.tconst = w.tconst
            WHERE m.tconst = 'tt1000000'
            """
        ).fetchone()
        raw_single = {
            "tconst": row0[0],
            "title": row0[1],
            "release_year": row0[2],
            "runtime_minutes": row0[3],
            "genres": row0[4],
            "as_of_date": row0[5],
            "budget_raw": row0[6],
            "budget_amount": row0[7],
            "budget_currency": row0[8],
            "countries": row0[9],
            "production_companies": row0[10],
            "plot_summary": row0[11],
        }
        single_x = transformer.transform_single_movie(raw_single, conn)
        batch_x = extract_feature_matrix(batch_df)

        for col in WD_EXTENDED_OUTPUT_COLUMNS:
            assert col in batch_x.columns
            assert col in single_x.columns

        target_x = batch_x.loc[batch_df["tconst"] == "tt1000000"].reset_index(drop=True)
        assert target_x.loc[0, "wd_release_month"] == 6.0
        assert target_x.loc[0, "wd_is_franchise"] == 1.0
        assert target_x.loc[0, "wd_dist_major"] == 1.0
        assert target_x.loc[0, "wd_dist_prestige"] == 1.0
        assert target_x.loc[0, "wd_dist_streaming"] == 0.0
        assert target_x.loc[0, "wd_lang_en"] == 1.0
        assert target_x.loc[0, "wd_lang_ja"] == 1.0
        assert target_x.loc[0, "wd_ext_budget_usd"] == 80_000_000.0
        assert target_x.loc[0, "is_wd_ext_missing"] == 0.0

        # Movie absent from Wikidata extended preserves NaN + is_wd_ext_missing=1
        miss_row = batch_x.loc[batch_df["tconst"] == "tt1000001"].iloc[0]
        assert miss_row["is_wd_ext_missing"] == 1.0
        assert np.isnan(miss_row["wd_release_month"])
        assert np.isnan(miss_row["wd_ext_budget_usd"])

        # Zero train-serving skew
        pd.testing.assert_frame_equal(
            single_x.reset_index(drop=True),
            target_x,
            check_exact=False,
            atol=1e-12,
        )
    finally:
        conn.close()


def test_wikidata_extended_year_filter_and_random_order(tmp_path: Path) -> None:
    """Verify --years/max_year filters and deterministic random order for unbiased sampling."""
    conn = seed_synthetic_signal_db(n_train=10, seed=42)
    try:
        # Force 2 specific movies into 2024 so we can test Val-first filtering
        conn.execute(
            "UPDATE movies_raw SET start_year = 2024 WHERE tconst IN ('tt1000000', 'tt1000001')"
        )
        seen_tconsts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = request.content.decode("utf-8")
            seen_tconsts.append(body)
            return httpx.Response(200, json={"results": {"bindings": []}})

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            stats_val = run_wikidata_extended_backfill(
                conn,
                batch_size=50,
                sleep_seconds=0.0,
                min_year=2015,
                years=[2024],
                min_votes=100,
                client=client,
                report_path=tmp_path / "wd_val.json",
            )
            stats_train = run_wikidata_extended_backfill(
                conn,
                batch_size=50,
                sleep_seconds=0.0,
                min_year=2015,
                max_year=2023,
                min_votes=100,
                order="random",
                seed=7,
                limit=3,
                client=client,
                report_path=tmp_path / "wd_train.json",
            )

        assert stats_val["newly_processed"] == 2
        assert stats_train["newly_processed"] == 3
        assert stats_train["stored_total"] == 5
        assert "tt1000000" in seen_tconsts[0] and "tt1000001" in seen_tconsts[0]
        assert "tt1000002" not in seen_tconsts[0]
    finally:
        conn.close()
