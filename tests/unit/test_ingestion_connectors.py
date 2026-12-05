"""Tier 1 Unit Tests: Ingestion HTTP boundary connectors, query validation & DB URL guards."""

import gzip
from datetime import date
from pathlib import Path

import duckdb
import httpx
import pytest

from movierating.config import settings
from movierating.ingestion.batch_runner import run_full_batch_crawl
from movierating.ingestion.imdb_tsv import IMDB_DATASET_FILES, download_imdb_tsv
from movierating.ingestion.ondemand import MovieNotFoundError, fetch_movie_ondemand
from movierating.ingestion.pipeline import (
    EnrichmentPipeline,
    MovieQuery,
    SourceRegistry,
    build_default_pipeline,
    merge_wiki_records,
)
from movierating.ingestion.snapshot_job import run_rating_snapshot_job
from movierating.ingestion.tmdb import fetch_tmdb_fallback
from movierating.ingestion.wikidata import build_sparql_query, fetch_wikidata_batch
from movierating.ingestion.wikipedia import fetch_wiki_revision_asof
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import ensure_schema, get_connection

pytestmark = pytest.mark.unit


def test_get_connection_rejects_invalid_urls() -> None:
    with pytest.raises(ValueError, match="empty"):
        get_connection("   ")
    with pytest.raises(ValueError, match="Unsupported database scheme"):
        get_connection("postgresql://user:pass@localhost:5432/movies")


def test_build_sparql_query_rejects_invalid_tconst() -> None:
    with pytest.raises(ValueError, match="Invalid IMDb tconst"):
        build_sparql_query(['tt0499549" }'])


def test_wikidata_retries_on_429_and_sends_user_agent() -> None:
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

    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        records = fetch_wikidata_batch(["tt0499549"], client=client, sleep_seconds=0)

    assert attempts["count"] == 3
    assert "user-agent" in captured_headers
    assert "HUST-MovieRatingProject" in captured_headers["user-agent"]
    assert len(records) == 1
    assert records[0].tconst == "tt0499549"
    assert records[0].budget_amount == 237_000_000.0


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


def test_wiki_revision_handles_missing_pre_release_revision() -> None:
    def mock_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"query": {"pages": {"-1": {"missing": ""}}}})

    with httpx.Client(transport=httpx.MockTransport(mock_handler)) as client:
        result = fetch_wiki_revision_asof("Unknown Film", date(2023, 7, 21), client=client)

    assert result["rev_id"] is None
    assert result["plot_summary"] is None
    assert result["infobox"] == {}


def test_fetch_movie_ondemand_cache_hit_makes_zero_http_calls() -> None:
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
    finally:
        conn.close()


def test_fetch_movie_ondemand_live_by_title_with_t7_date() -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)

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
    finally:
        conn.close()


def test_fetch_movie_ondemand_raises_movie_not_found() -> None:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)

        def empty_handler(request: httpx.Request) -> httpx.Response:
            if "opensearch" in str(request.url):
                return httpx.Response(200, json=["Nope", []])
            if "wbsearchentities" in str(request.url):
                return httpx.Response(200, json={"search": []})
            return httpx.Response(200, json={"results": {"bindings": []}})

        with (
            httpx.Client(transport=httpx.MockTransport(empty_handler)) as empty_c,
            pytest.raises(MovieNotFoundError, match="Movie not found"),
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
            b"tconst\taverageRating\tnumVotes\ntt15398776\t8.4\t800000\ntt0499549\t7.9\t1400000\n"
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
        supports_as_of=False,
    )

    merged = merge_wiki_records(primary, fallback)
    assert merged is not None
    assert merged.as_of_date == date(2023, 7, 14)
    assert merged.plot_summary == "Primary as-of-t0 plot."
    assert merged.countries == ["United States"]
    assert merged.budget_amount == 100_000_000.0
    assert merged.production_companies == ["Syncopy"]
    assert merged.data_source == "wikidata_wikipedia+tmdb_fallback"
    assert merged.supports_as_of is False
    assert merged.field_provenance["plot_summary"] == "wikidata_wikipedia"
    assert merged.field_provenance["budget_amount"] == "tmdb_fallback"
    assert merged.field_provenance["production_companies"] == "tmdb_fallback"


def test_pipeline_accepts_custom_source_without_modifying_core(tmp_path: Path) -> None:
    class PrimaryStubSource:
        name = "primary_stub"
        supports_as_of = True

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
                data_source="primary_stub",
            )

    class CustomOmdbExtensionSource:
        name = "custom_omdb"
        supports_as_of = True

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
                data_source="custom_omdb",
            )

    pipeline = EnrichmentPipeline(sources=[PrimaryStubSource(), CustomOmdbExtensionSource()])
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
        assert stats["coverage_by_source"] == {"custom_omdb": 1, "primary_stub": 1}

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


def test_source_registry_and_fault_isolation_batch_and_ondemand(tmp_path: Path) -> None:
    """[ADR-0001][Registry-FaultIsolation] Registry builds custom sources & isolates HTTP errors."""

    class _FailingBatch:
        name = "failing_batch"
        supports_as_of = True

        def is_enabled(self) -> bool:
            return True

        def fetch_batch(self, queries: list[MovieQuery]) -> dict[str, WikiMovieRecord]:
            _ = queries
            raise httpx.ConnectTimeout("simulated batch timeout")

    class _HealthySingle:
        name = "healthy_ext"
        supports_as_of = True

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
                budget_amount=15_000_000.0,
                budget_currency="USD",
                data_source="healthy_ext",
            )

    registry = SourceRegistry()
    registry.register("failing_batch", lambda **_kw: _FailingBatch())
    registry.register("healthy_ext", lambda **_kw: _HealthySingle())

    pipeline = build_default_pipeline(
        enabled_sources=["failing_batch", "healthy_ext"],
        registry=registry,
    )
    query = MovieQuery(tconst="tt8880001", as_of_date=date(2024, 6, 1))

    batch_recs, batch_errs = pipeline.enrich_batch([query])
    assert batch_errs == 1
    assert pipeline.last_errors_by_source == {"failing_batch": 1}
    assert batch_recs["tt8880001"].budget_amount == 15_000_000.0

    one_rec = pipeline.enrich_one(query)
    assert one_rec is not None
    assert one_rec.budget_amount == 15_000_000.0
    assert pipeline.last_errors_by_source == {"failing_batch": 1}

    # Verify per-source backfill does NOT skip movies already present in wiki_revisions
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            "INSERT INTO movies_raw (tconst, primary_title, start_year) "
            "VALUES ('tt8880001', 'Existing Wiki Film', 2024)"
        )
        conn.execute(
            "INSERT INTO wiki_revisions (tconst, wikidata_id, as_of_date) "
            "VALUES ('tt8880001', 'Q888', DATE '2024-12-31')"
        )
        stats = run_full_batch_crawl(
            conn,
            report_path=tmp_path / "backfill.json",
            pipeline=EnrichmentPipeline(sources=[_HealthySingle()]),
            source_name="healthy_ext",
        )
        assert stats["already_crawled_skipped"] == 0
        assert stats["newly_processed"] == 1
        assert stats["coverage_by_source"]["healthy_ext"] == 1

        # Second run with same source_name skips it cleanly
        stats2 = run_full_batch_crawl(
            conn,
            report_path=tmp_path / "backfill2.json",
            pipeline=EnrichmentPipeline(sources=[_HealthySingle()]),
            source_name="healthy_ext",
        )
        assert stats2["already_crawled_skipped"] == 1
        assert stats2["newly_processed"] == 0
    finally:
        conn.close()
