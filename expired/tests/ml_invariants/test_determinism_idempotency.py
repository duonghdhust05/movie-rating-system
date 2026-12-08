"""Tier 3 ML Invariants: Determinism, Row-Order Invariance & Pipeline Idempotency."""

import json
from datetime import date
from pathlib import Path

import duckdb
import httpx
import numpy as np
import pandas as pd
import pytest

from movierating.ingestion.batch_runner import run_full_batch_crawl
from movierating.ingestion.imdb_tsv import ingest_imdb_to_db
from movierating.preparation.matching import export_fuzzy_audit_sample, match_imdb_and_wiki
from movierating.preparation.transformer import FeatureTransformer
from movierating.storage.db import ensure_schema
from tests.conftest import FakePlotEncoder, seed_transformer_db, write_tsv_gz

pytestmark = pytest.mark.ml_invariant


def test_ingest_imdb_to_db_filters_movies_and_exports_sample(tmp_path: Path) -> None:
    """[DET-01][Ingestion-Idempotency] Re-ingesting IMDb TSVs on same date produces zero dupes."""
    raw_dir = tmp_path / "raw"
    sample_dir = tmp_path / "sample"
    raw_dir.mkdir(parents=True)

    write_tsv_gz(
        raw_dir / "title.basics.tsv.gz",
        [
            (
                "tconst\ttitleType\tprimaryTitle\toriginalTitle\tisAdult"
                "\tstartYear\tendYear\truntimeMinutes\tgenres"
            ),
            (
                'tt15398776\tmovie\tOppenheimer "IMAX"\tOppenheimer'
                "\t0\t2023\t\\N\t180\tBiography,Drama"
            ),
            "tt0499549\tmovie\tAvatar\tAvatar\t0\t2009\t\\N\t162\tAction,Adventure",
            "tt9999991\tmovie\tAdult Movie\tAdult Movie\t1\t2023\t\\N\t90\tDrama",
            "tt9999992\ttvSeries\tSome Show\tSome Show\t0\t2023\t\\N\t45\tDrama",
            "tt9999993\tmovie\tNo Runtime Movie\tNo Runtime Movie\t0\t2024\t\\N\t\\N\tComedy",
        ],
    )
    write_tsv_gz(
        raw_dir / "title.ratings.tsv.gz",
        [
            "tconst\taverageRating\tnumVotes",
            "tt15398776\t8.3\t750000",
            "tt0499549\t7.9\t1400000",
            "tt9999993\t6.5\t120",
        ],
    )
    write_tsv_gz(
        raw_dir / "title.principals.tsv.gz",
        [
            "tconst\tordering\tnconst\tcategory\tjob\tcharacters",
            "tt15398776\t1\tnm0634240\tdirector\t\\N\t\\N",
            'tt15398776\t2\tnm0614165\tactor\t\\N\t["J. Robert Oppenheimer"]',
            "tt15398776\t3\tnm0000001\tcomposer\t\\N\t\\N",
            "tt0499549\t1\tnm0000116\tdirector\t\\N\t\\N",
        ],
    )
    write_tsv_gz(
        raw_dir / "name.basics.tsv.gz",
        [
            "nconst\tprimaryName\tbirthYear\tdeathYear\tprimaryProfession\tknownForTitles",
            "nm0634240\tChristopher Nolan\t1970\t\\N\twriter,director,producer\ttt15398776",
            "nm0614165\tCillian Murphy\t1976\t\\N\tactor\ttt15398776",
            "nm0000001\tFiltered Composer\t1980\t\\N\tcomposer\ttt15398776",
            "nm0000116\tJames Cameron\t1954\t\\N\tdirector\ttt0499549",
        ],
    )

    conn = duckdb.connect(":memory:")
    try:
        snap1 = date(2026, 12, 1)
        counts1 = ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=1,
            snapshot_date=snap1,
            sample_dir=sample_dir,
        )
        counts2 = ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=1,
            snapshot_date=snap1,
            sample_dir=sample_dir,
        )
        snap2 = date(2026, 12, 8)
        ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=None,
            snapshot_date=snap2,
        )

        assert counts1 == counts2
        assert counts2 == {
            "movies_raw": 2,
            "people_raw": 2,
            "credits_raw": 2,
            "rating_snapshots": 2,
            "sample_exported": 1,
        }
        total_snapshots = conn.execute("SELECT COUNT(*) FROM rating_snapshots").fetchone()[0]
        assert total_snapshots == 4

        sample_file = sample_dir / "sample_1.parquet"
        assert sample_file.is_file()
        sample_rows = conn.execute(
            f"SELECT tconst, primary_title, num_votes FROM read_parquet('{sample_file.as_posix()}')"
        ).fetchall()
        assert sample_rows == [("tt15398776", 'Oppenheimer "IMAX"', 750000)]
    finally:
        conn.close()


def test_resume_skips_existing_tconst(tmp_path: Path) -> None:
    """[DET-02][BatchCrawl-Resume-Idempotency] Batch crawler skips already persisted tconsts."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO movies_raw (tconst, primary_title, original_title, start_year)
            VALUES
                ('tt0499549', 'Avatar', 'Avatar', 2009),
                ('tt15398776', 'Oppenheimer', 'Oppenheimer', 2023)
            """
        )
        conn.execute(
            """
            INSERT INTO wiki_revisions (tconst, wikidata_id, enwiki_title, as_of_date)
            VALUES ('tt0499549', 'Q24871', 'Avatar (2009 film)', DATE '2009-12-18')
            """
        )

        queried_bodies: list[str] = []

        def wd_handler(request: httpx.Request) -> httpx.Response:
            queried_bodies.append(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "results": {
                        "bindings": [
                            {
                                "imdb_id": {"value": "tt15398776"},
                                "film": {"value": "http://www.wikidata.org/entity/Q108839994"},
                                "budget": {"value": "100000000"},
                                "budgetUnitLabel": {"value": "United States dollar"},
                                "countryLabel": {"value": "United States"},
                                "companyLabel": {"value": "Syncopy Inc."},
                                "enwiki_url": {
                                    "value": "https://en.wikipedia.org/wiki/Oppenheimer_(film)"
                                },
                            }
                        ]
                    }
                },
            )

        def wiki_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "1": {
                                "revisions": [
                                    {
                                        "revid": 42,
                                        "timestamp": "2023-12-31T00:00:00Z",
                                        "slots": {
                                            "main": {
                                                "content": (
                                                    "{{Infobox film|budget=$100M}}\n"
                                                    "''Oppenheimer'' lead."
                                                )
                                            }
                                        },
                                    }
                                ]
                            }
                        }
                    }
                },
            )

        report_path = tmp_path / "acquisition_stats.json"
        with (
            httpx.Client(transport=httpx.MockTransport(wd_handler)) as wd_client,
            httpx.Client(transport=httpx.MockTransport(wiki_handler)) as wiki_client,
        ):
            stats = run_full_batch_crawl(
                conn,
                report_path=report_path,
                min_year=2000,
                batch_size=50,
                sleep_seconds=0.0,
                wikidata_client=wd_client,
                wiki_client=wiki_client,
            )

        assert len(queried_bodies) == 1
        assert "tt15398776" in queried_bodies[0]
        assert "tt0499549" not in queried_bodies[0]
        assert stats["already_crawled_skipped"] == 1
        assert stats["newly_processed"] == 1
        assert stats["stored_wiki_revisions"] == 2
        assert report_path.is_file()
        loaded = json.loads(report_path.read_text(encoding="utf-8"))
        assert loaded["http_errors"] == 0
    finally:
        conn.close()


def test_ac03_probe_all_pairs_greedy_1to1_and_order_invariance() -> None:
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


def test_ac05_probe_export_fuzzy_audit_sample_reproducible(tmp_path: Path) -> None:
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


def test_transformer_fit_transform_batch_is_deterministic_and_idempotent(tmp_path: Path) -> None:
    """[DET-03][EndToEnd-Determinism-Idempotency] Repeated & row-reversed runs match bit-for-bit."""
    conn_fwd = seed_transformer_db(reverse_insert_order=False)
    conn_rev = seed_transformer_db(reverse_insert_order=True)
    try:
        enc = FakePlotEncoder()
        t_same = FeatureTransformer(
            processed_dir=tmp_path / "same_run" / "processed",
            models_dir=tmp_path / "same_run" / "models",
            reports_dir=tmp_path / "same_run" / "reports",
            n_pca_components=4,
            encoder=enc,
        )
        run_1 = t_same.fit_transform_batch(conn_fwd)
        run_2 = t_same.fit_transform_batch(conn_fwd)
        pd.testing.assert_frame_equal(run_1, run_2)

        t_rev = FeatureTransformer(
            processed_dir=tmp_path / "rev_run" / "processed",
            models_dir=tmp_path / "rev_run" / "models",
            reports_dir=tmp_path / "rev_run" / "reports",
            n_pca_components=4,
            encoder=enc,
        )
        run_rev = t_rev.fit_transform_batch(conn_rev)

        # PCA sign can flip globally across identical eigenspaces when row order changes;
        # all non-PCA features must be bit-identical, and PCA magnitudes must match closely.
        non_pca_cols = [c for c in run_1.columns if not c.startswith("plot_emb_")]
        pd.testing.assert_frame_equal(
            run_1[non_pca_cols].sort_values("tconst").reset_index(drop=True),
            run_rev[non_pca_cols].sort_values("tconst").reset_index(drop=True),
        )
        pca_cols = [c for c in run_1.columns if c.startswith("plot_emb_")]
        a_pca = run_1.sort_values("tconst")[pca_cols].to_numpy(dtype=np.float64)
        b_pca = run_rev.sort_values("tconst")[pca_cols].to_numpy(dtype=np.float64)
        assert np.allclose(np.abs(a_pca), np.abs(b_pca), atol=1e-10)
    finally:
        conn_fwd.close()
        conn_rev.close()
