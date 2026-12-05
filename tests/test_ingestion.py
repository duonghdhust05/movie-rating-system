"""TDD suite cho TV1 - Data Engineering (Ingestion & Storage)."""

import gzip
import json
from datetime import date
from pathlib import Path

import duckdb
import httpx
import pytest
from pydantic import ValidationError

from movierating.config import settings
from movierating.ingestion.batch_runner import run_full_batch_crawl
from movierating.ingestion.imdb_tsv import (
    IMDB_DATASET_FILES,
    download_imdb_tsv,
    ingest_imdb_to_db,
)
from movierating.ingestion.ondemand import MovieNotFoundError, fetch_movie_ondemand
from movierating.ingestion.pipeline import (
    EnrichmentPipeline,
    MovieQuery,
    merge_wiki_records,
)
from movierating.ingestion.snapshot_job import run_rating_snapshot_job
from movierating.ingestion.tmdb import fetch_tmdb_fallback
from movierating.ingestion.wikidata import build_sparql_query, fetch_wikidata_batch
from movierating.ingestion.wikipedia import fetch_wiki_revision_asof
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import ensure_schema, get_connection, init_db


def test_pydantic_rejects_invalid_tconst_and_negative_budget():
    with pytest.raises(ValidationError):
        WikiMovieRecord(tconst="bad_id", as_of_date=date(2023, 7, 21), budget_amount=-100.0)


def test_wikidata_retries_on_429_and_sends_user_agent():
    attempts = {"count": 0}
    captured_headers: dict[str, str] = {}

    def mock_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        captured_headers.update(dict(request.headers))
        if attempts["count"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "results": {
                    "bindings": [
                        {
                            "imdb_id": {"value": "tt0499549"},
                            "budget": {"value": "237000000"},
                            "countryLabel": {"value": "United States"},
                            "companyLabel": {"value": "20th Century Fox"},
                            "enwiki_url": {
                                "value": "https://en.wikipedia.org/wiki/Avatar_(2009_film)"
                            },
                        }
                    ]
                }
            },
        )

    transport = httpx.MockTransport(mock_handler)
    with httpx.Client(transport=transport) as client:
        records = fetch_wikidata_batch(["tt0499549"], client=client, sleep_seconds=0)

    assert attempts["count"] == 3
    assert "user-agent" in captured_headers
    assert "HUST-MovieRatingProject" in captured_headers["user-agent"]
    assert len(records) == 1
    assert records[0].tconst == "tt0499549"
    assert records[0].budget_amount == 237_000_000.0


def _write_tsv_gz(path: Path, rows: list[str]) -> None:
    content = "\n".join(rows) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(content)


def test_init_db_creates_all_six_contract_tables(tmp_path: Path) -> None:
    db_url = f"duckdb:///{tmp_path / 'nested' / 'movierating.duckdb'}"
    init_db(db_url)

    conn = get_connection(db_url)
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
    finally:
        conn.close()

    assert tables == {
        "movies_raw",
        "people_raw",
        "credits_raw",
        "rating_snapshots",
        "wiki_revisions",
        "predictions",
    }


def test_get_connection_rejects_invalid_urls() -> None:
    with pytest.raises(ValueError, match="empty"):
        get_connection("   ")
    with pytest.raises(ValueError, match="Unsupported database scheme"):
        get_connection("postgresql://user:pass@localhost:5432/movies")


def test_download_imdb_tsv_streams_and_skips_existing(tmp_path: Path) -> None:
    requested_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(200, content=gzip.compress(b"col1\tcol2\n1\t2\n"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        paths = download_imdb_tsv(tmp_path, client=client)
        assert len(paths) == len(IMDB_DATASET_FILES)
        assert len(requested_urls) == len(IMDB_DATASET_FILES)
        assert all(p.exists() and p.stat().st_size > 0 for p in paths)

        requested_urls.clear()
        download_imdb_tsv(tmp_path, client=client)
        assert requested_urls == []


def test_ingest_imdb_to_db_filters_movies_and_exports_sample(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    sample_dir = tmp_path / "sample"
    raw_dir.mkdir(parents=True)

    _write_tsv_gz(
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
    _write_tsv_gz(
        raw_dir / "title.ratings.tsv.gz",
        [
            "tconst\taverageRating\tnumVotes",
            "tt15398776\t8.3\t750000",
            "tt0499549\t7.9\t1400000",
            "tt9999993\t6.5\t120",
        ],
    )
    _write_tsv_gz(
        raw_dir / "title.principals.tsv.gz",
        [
            "tconst\tordering\tnconst\tcategory\tjob\tcharacters",
            'tt15398776\t1\tnm0634240\tdirector\t\\N\t\\N',
            'tt15398776\t2\tnm0614165\tactor\t\\N\t["J. Robert Oppenheimer"]',
            "tt15398776\t3\tnm0000001\tcomposer\t\\N\t\\N",
            "tt0499549\t1\tnm0000116\tdirector\t\\N\t\\N",
        ],
    )
    _write_tsv_gz(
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
        # Re-run on same date to verify idempotency (no duplicate credits)
        counts2 = ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=1,
            snapshot_date=snap1,
            sample_dir=sample_dir,
        )
        # Run again on a newer date to verify snapshots append by date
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


def test_build_sparql_query_rejects_invalid_tconst() -> None:
    with pytest.raises(ValueError, match="Invalid IMDb tconst"):
        build_sparql_query(['tt0499549" }'])


def test_wiki_revision_respects_asof_date() -> None:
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


def test_wiki_revision_handles_missing_pre_release_revision() -> None:
    def mock_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": {"pages": {"-1": {"missing": ""}}}})

    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        result = fetch_wiki_revision_asof("Unknown Film", date(2023, 7, 21), client=client)

    assert result["rev_id"] is None
    assert result["plot_summary"] is None
    assert result["infobox"] == {}


def test_resume_skips_existing_tconst(tmp_path: Path) -> None:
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


def test_fetch_movie_ondemand_cache_live_and_not_found() -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO movies_raw (tconst, primary_title, start_year, runtime_minutes, genres)
            VALUES ('tt0499549', 'Avatar', 2009, 162, 'Action,Adventure')
            """
        )
        conn.execute(
            """
            INSERT INTO wiki_revisions (
                tconst, wikidata_id, enwiki_title, as_of_date, rev_id,
                budget_amount, countries, production_companies, plot_summary
            )
            VALUES (
                'tt0499549', 'Q24871', 'Avatar (2009 film)', DATE '2009-12-18', 111,
                237000000.0, '["United States"]', '["20th Century Fox"]', 'Pandora.'
            )
            """
        )

        # Cache hit should make zero HTTP requests
        def fail_handler(request: httpx.Request) -> httpx.Response:
            raise AssertionError(f"Unexpected HTTP call: {request.url}")

        with httpx.Client(transport=httpx.MockTransport(fail_handler)) as fail_client:
            cached = fetch_movie_ondemand(
                imdb_id="tt0499549",
                as_of_date=date(2009, 12, 18),
                db_conn=conn,
                wikidata_client=fail_client,
                wiki_client=fail_client,
            )
        assert cached["from_cache"] is True
        assert cached["budget_amount"] == 237_000_000.0
        assert cached["countries"] == ["United States"]

        # Live fetch by title with T-7 date
        def wd_title_handler(request: httpx.Request) -> httpx.Response:
            if "wbsearchentities" in str(request.url):
                return httpx.Response(200, json={"search": [{"id": "Q108839994"}]})
            if "wbgetentities" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "entities": {
                            "Q108839994": {
                                "claims": {
                                    "P345": [{"mainsnak": {"datavalue": {"value": "tt15398776"}}}]
                                },
                                "sitelinks": {"enwiki": {"title": "Oppenheimer (film)"}},
                            }
                        }
                    },
                )
            return httpx.Response(
                200,
                json={
                    "results": {
                        "bindings": [
                            {
                                "imdb_id": {"value": "tt15398776"},
                                "film": {"value": "http://www.wikidata.org/entity/Q108839994"},
                                "budget": {"value": "100000000"},
                                "enwiki_url": {
                                    "value": "https://en.wikipedia.org/wiki/Oppenheimer_(film)"
                                },
                            }
                        ]
                    }
                },
            )

        def wiki_live_handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "1": {
                                "revisions": [
                                    {
                                        "revid": 999,
                                        "timestamp": "2023-07-14T10:00:00Z",
                                        "slots": {
                                            "main": {"content": "Oppenheimer pre-release lead."}
                                        },
                                    }
                                ]
                            }
                        }
                    }
                },
            )

        with (
            httpx.Client(transport=httpx.MockTransport(wd_title_handler)) as wd_c,
            httpx.Client(transport=httpx.MockTransport(wiki_live_handler)) as wiki_c,
        ):
            live = fetch_movie_ondemand(
                title="Oppenheimer",
                release_year=2023,
                as_of_date=date(2023, 7, 14),
                db_conn=conn,
                wikidata_client=wd_c,
                wiki_client=wiki_c,
            )

        assert live["from_cache"] is False
        assert live["tconst"] == "tt15398776"
        assert live["rev_id"] == 999
        assert live["as_of_date"] == date(2023, 7, 14)

        # Missing movie raises MovieNotFoundError
        def empty_handler(request: httpx.Request) -> httpx.Response:
            if "opensearch" in str(request.url):
                return httpx.Response(200, json=["Nope", []])
            if "wbsearchentities" in str(request.url):
                return httpx.Response(200, json={"search": []})
            return httpx.Response(200, json={"results": {"bindings": []}})

        with (
            httpx.Client(transport=httpx.MockTransport(empty_handler)) as empty_c,
            pytest.raises(MovieNotFoundError),
        ):
            fetch_movie_ondemand(
                title="Nonexistent Movie XYZ 999",
                db_conn=conn,
                wikidata_client=empty_c,
                wiki_client=empty_c,
            )
    finally:
        conn.close()


def test_run_rating_snapshot_job_updates_only_predicted_movies(tmp_path: Path) -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO predictions (
                prediction_id, tconst, query_title, model_version,
                predicted_at, as_of_date, y_hat, ci_lower, ci_upper
            )
            VALUES (
                'pred-1', 'tt15398776', 'Oppenheimer', 'lgbm-v1',
                TIMESTAMP '2026-11-01 10:00:00', DATE '2026-11-01', 8.1, 7.4, 8.8
            )
            """
        )

        tsv_bytes = gzip.compress(
            (
                "tconst\taverageRating\tnumVotes\n"
                "tt15398776\t8.4\t800000\n"
                "tt0499549\t7.9\t1400000\n"
            ).encode("utf-8")
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=tsv_bytes)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            updated = run_rating_snapshot_job(
                conn,
                raw_dir=tmp_path,
                snapshot_date=date(2026, 12, 1),
                client=client,
            )

        assert updated == 1
        rows = conn.execute(
            "SELECT tconst, average_rating, num_votes FROM rating_snapshots"
        ).fetchall()
        assert rows == [("tt15398776", 8.4, 800000)]
    finally:
        conn.close()


def test_tmdb_fallback_disabled_by_default_and_works_when_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert fetch_tmdb_fallback(imdb_id="tt15398776") is None

    monkeypatch.setattr(settings, "ENABLE_TMDB_FALLBACK", True)
    monkeypatch.setattr(settings, "TMDB_API_KEY", "dummy-test-key")

    def tmdb_handler(request: httpx.Request) -> httpx.Response:
        if "/find/tt15398776" in str(request.url):
            return httpx.Response(200, json={"movie_results": [{"id": 872585}]})
        return httpx.Response(
            200,
            json={
                "budget": 100_000_000,
                "overview": "Physicist story.",
                "production_countries": [{"name": "United States of America"}],
                "production_companies": [{"name": "Syncopy"}],
            },
        )

    with httpx.Client(transport=httpx.MockTransport(tmdb_handler)) as client:
        rec = fetch_tmdb_fallback(
            imdb_id="tt15398776",
            as_of_date=date(2023, 7, 14),
            client=client,
        )

    assert rec is not None
    assert rec.data_source == "tmdb_fallback"
    assert rec.budget_amount == 100_000_000.0
    assert rec.countries == ["United States of America"]


def test_batch_crawl_filters_min_votes_and_orders_highest_first(tmp_path: Path) -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO movies_raw (tconst, primary_title, start_year)
            VALUES
                ('tt0000001', 'Low Vote', 2022),
                ('tt0000002', 'Medium Vote', 2022),
                ('tt0000003', 'High Vote', 2022)
            """
        )
        conn.execute(
            """
            INSERT INTO rating_snapshots (tconst, snapshot_date, average_rating, num_votes)
            VALUES
                ('tt0000001', DATE '2026-12-01', 5.0, 20),
                ('tt0000002', DATE '2026-12-01', 6.5, 500),
                ('tt0000003', DATE '2026-12-01', 8.0, 50000)
            """
        )

        queried_bodies: list[str] = []

        def wd_handler(request: httpx.Request) -> httpx.Response:
            queried_bodies.append(request.content.decode("utf-8"))
            return httpx.Response(200, json={"results": {"bindings": []}})

        with httpx.Client(transport=httpx.MockTransport(wd_handler)) as wd_c:
            stats = run_full_batch_crawl(
                conn,
                report_path=tmp_path / "stats.json",
                min_year=2020,
                min_votes=100,
                batch_size=1,
                sleep_seconds=0.0,
                wikidata_client=wd_c,
                fetch_wikipedia=False,
            )

        assert stats["total_tconst"] == 2
        assert len(queried_bodies) == 2
        assert "tt0000003" in queried_bodies[0]
        assert "tt0000002" in queried_bodies[1]
    finally:
        conn.close()


def test_merge_wiki_records_preserves_primary_fields_and_fills_gaps() -> None:
    primary = WikiMovieRecord(
        tconst="tt15398776",
        wikidata_id="Q108839994",
        as_of_date=date(2023, 7, 14),
        plot_summary="Primary as-of-t0 plot.",
        countries=["United States"],
    )
    fallback = WikiMovieRecord(
        tconst="tt15398776",
        as_of_date=date(2026, 1, 1),
        budget_amount=100_000_000.0,
        budget_currency="USD",
        plot_summary="Post-release Oscar winner plot that must NOT overwrite primary.",
        countries=["United Kingdom"],
        production_companies=["Syncopy"],
        data_source="tmdb_fallback",
    )

    merged = merge_wiki_records(primary, fallback)
    assert merged is not None
    assert merged.as_of_date == date(2023, 7, 14)
    assert merged.plot_summary == "Primary as-of-t0 plot."
    assert merged.countries == ["United States"]
    assert merged.budget_amount == 100_000_000.0
    assert merged.production_companies == ["Syncopy"]
    assert merged.data_source == "wikidata_wikipedia"


def test_pipeline_accepts_custom_source_without_modifying_core(tmp_path: Path) -> None:
    class PrimaryStubSource:
        name = "primary_stub"

        def is_enabled(self) -> bool:
            return True

        def fetch_one(
            self,
            query: MovieQuery,
            current: WikiMovieRecord | None = None,
        ) -> WikiMovieRecord | None:
            _ = current
            if not query.tconst:
                return None
            return WikiMovieRecord(
                tconst=query.tconst,
                wikidata_id="Q123",
                as_of_date=query.as_of_date,
                countries=["Vietnam"],
            )

    class CustomOmdbExtensionSource:
        name = "custom_omdb"

        def is_enabled(self) -> bool:
            return True

        def fetch_one(
            self,
            query: MovieQuery,
            current: WikiMovieRecord | None = None,
        ) -> WikiMovieRecord | None:
            _ = current
            if not query.tconst:
                return None
            return WikiMovieRecord(
                tconst=query.tconst,
                as_of_date=query.as_of_date,
                budget_amount=5_000_000.0,
                plot_summary="Filled by newly plugged extension source.",
                countries=["Should Not Overwrite"],
            )

    pipeline = EnrichmentPipeline(
        sources=[PrimaryStubSource(), CustomOmdbExtensionSource()]
    )
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            "INSERT INTO movies_raw (tconst, primary_title, start_year) "
            "VALUES ('tt9000001', 'Demo Movie', 2025)"
        )

        # Works transparently in batch_runner without touching batch_runner code
        stats = run_full_batch_crawl(
            conn,
            report_path=tmp_path / "custom_stats.json",
            pipeline=pipeline,
        )
        assert stats["has_budget"] == 1

        # And works transparently via on-demand cache/live path
        ondemand_res = fetch_movie_ondemand(
            imdb_id="tt9000001",
            as_of_date=date(2025, 12, 31),
            db_conn=conn,
            pipeline=pipeline,
        )
        assert ondemand_res["budget_amount"] == 5_000_000.0
        assert ondemand_res["countries"] == ["Vietnam"]
        assert ondemand_res["plot_summary"] == "Filled by newly plugged extension source."
    finally:
        conn.close()
