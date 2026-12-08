"""Capture objective 4-Axis Refactor Eval Scorecard metrics (Before vs. After)."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np

from movierating.ingestion.batch_runner import run_full_batch_crawl
from movierating.ingestion.pipeline import EnrichmentPipeline, MovieQuery
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import ensure_schema

REPO_ROOT = Path(__file__).resolve().parents[1]


def _count_c901_warnings(paths: list[str]) -> int:
    proc = subprocess.run(
        ["uv", "run", "--no-sync", "ruff", "check", "--select", "C901", *paths],
        capture_output=True,
        text=True,
        check=False,
    )
    return sum(1 for line in proc.stdout.splitlines() if line.startswith("C901 "))


def _measure_fault_isolation() -> dict[str, bool]:
    """Probe whether HTTP errors in BatchMovieSource / enrich_one are isolated per source."""

    class _FailingBatchSource:
        name = "failing_batch"
        supports_as_of = True

        def is_enabled(self) -> bool:
            return True

        def fetch_batch(self, queries: list[MovieQuery]) -> dict[str, WikiMovieRecord]:
            _ = queries
            raise httpx.ConnectTimeout("simulated batch timeout")

    class _FailingSingleSource:
        name = "failing_single"
        supports_as_of = True

        def is_enabled(self) -> bool:
            return True

        def fetch_one(
            self,
            query: MovieQuery,
            current: WikiMovieRecord | None = None,
        ) -> WikiMovieRecord | None:
            _ = (query, current)
            raise httpx.ConnectTimeout("simulated single timeout")

    class _HealthySingleSource:
        name = "healthy_fallback"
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
                budget_amount=10_000_000.0,
                budget_currency="USD",
                data_source="healthy_fallback",
            )

    query = MovieQuery(tconst="tt9999001", as_of_date=date(2024, 6, 1))

    batch_isolated = False
    try:
        pipe_b = EnrichmentPipeline(sources=[_FailingBatchSource(), _HealthySingleSource()])
        recs, errs = pipe_b.enrich_batch([query])
        batch_isolated = ("tt9999001" in recs) and errs >= 1
    except Exception:
        batch_isolated = False

    ondemand_isolated = False
    try:
        pipe_s = EnrichmentPipeline(sources=[_FailingSingleSource(), _HealthySingleSource()])
        rec = pipe_s.enrich_one(query)
        ondemand_isolated = rec is not None and rec.budget_amount == 10_000_000.0
    except Exception:
        ondemand_isolated = False

    return {
        "batch_source_fault_isolated": batch_isolated,
        "ondemand_source_fault_isolated": ondemand_isolated,
    }


def _measure_storage_capabilities() -> dict[str, bool]:
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'main'"
            ).fetchall()
        }
        has_bronze_table = "source_enrichment_raw" in tables
        has_provenance_field = "field_provenance" in WikiMovieRecord.model_fields
    finally:
        conn.close()
    return {
        "has_bronze_multi_source_table": has_bronze_table,
        "has_field_provenance_contract": has_provenance_field,
    }


def _measure_tv2_benchmark(n_rows: int = 2000) -> dict[str, Any]:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from tests.conftest import FakePlotEncoder, make_single_val_movie, seed_synthetic_signal_db

    conn = seed_synthetic_signal_db(n_train=n_rows, seed=42)
    try:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            t = FeatureTransformer(
                processed_dir=p / "p",
                models_dir=p / "m",
                reports_dir=p / "r",
                n_pca_components=8,
                encoder=FakePlotEncoder(),
            )
            t0 = time.perf_counter()
            ft = t.fit_transform_batch(conn)
            batch_sec = time.perf_counter() - t0

            s0 = time.perf_counter()
            t.transform_single_movie(make_single_val_movie(), conn)
            single_ms = (time.perf_counter() - s0) * 1000.0

            x_mat = extract_feature_matrix(ft)
            has_inf = bool(np.isinf(x_mat.to_numpy(dtype=np.float64)).any())
            return {
                "rows": int(len(ft)),
                "n_features": int(x_mat.shape[1]),
                "batch_sec": round(batch_sec, 4),
                "single_ms": round(single_ms, 2),
                "zero_inf": not has_inf,
                "budget_fill_rate": round(float(x_mat["budget_usd"].notna().mean()), 4),
                "runtime_fill_rate": round(float(x_mat["runtime_minutes"].notna().mean()), 4),
            }
    finally:
        conn.close()


def _measure_backfill_capability(tmp_dir: Path) -> bool:
    """Check if adding a new source can backfill an already-crawled tconst."""
    conn = duckdb.connect(":memory:")
    try:
        ensure_schema(conn)
        conn.execute(
            "INSERT INTO movies_raw (tconst, primary_title, start_year) "
            "VALUES ('tt7777001', 'Backfill Film', 2024)"
        )
        conn.execute(
            "INSERT INTO wiki_revisions (tconst, wikidata_id, as_of_date) "
            "VALUES ('tt7777001', 'Q777', DATE '2024-12-31')"
        )
        called = {"count": 0}

        class _NewSource:
            name = "new_source_backfill"
            supports_as_of = True

            def is_enabled(self) -> bool:
                return True

            def fetch_one(
                self,
                query: MovieQuery,
                current: WikiMovieRecord | None = None,
            ) -> WikiMovieRecord | None:
                _ = current
                called["count"] += 1
                return WikiMovieRecord(
                    tconst=query.tconst or "tt7777001",
                    as_of_date=query.as_of_date,
                    budget_amount=25_000_000.0,
                    budget_currency="USD",
                    data_source="new_source_backfill",
                )

        try:
            run_full_batch_crawl(
                conn,
                report_path=tmp_dir / "backfill_stats.json",
                pipeline=EnrichmentPipeline(sources=[_NewSource()]),
                source_name="new_source_backfill",  # type: ignore[call-arg]
            )
        except TypeError:
            return False
        return called["count"] == 1
    finally:
        conn.close()


def collect_scorecard(label: str) -> dict[str, Any]:
    acq_path = Path("docs/reports/acquisition_stats.json")
    acq_stats = json.loads(acq_path.read_text(encoding="utf-8")) if acq_path.is_file() else {}
    with tempfile.TemporaryDirectory() as td:
        can_backfill = _measure_backfill_capability(Path(td))
    return {
        "label": label,
        "recorded_at": date.today().isoformat(),
        "axis1_architecture_complexity": {
            "c901_warnings_tv1": _count_c901_warnings(
                ["src/movierating/ingestion", "src/movierating/storage"]
            ),
            "c901_warnings_tv2": _count_c901_warnings(["src/movierating/preparation"]),
            **_measure_storage_capabilities(),
            "supports_per_source_backfill": can_backfill,
        },
        "axis2_data_quality_tv1_snapshot": acq_stats,
        "axis4_performance_and_resilience": {
            **_measure_tv2_benchmark(n_rows=2000),
            **_measure_fault_isolation(),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Capture 4-Axis Refactor Eval Scorecard")
    parser.add_argument("--label", type=str, default="baseline")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    payload = collect_scorecard(args.label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
