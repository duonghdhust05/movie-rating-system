"""IMDb-only end-to-end batch orchestrator (Pilot vs Full mode, Search -> Detail -> DuckDB) - TV1.

Does NOT call Wikidata, Wikipedia, TMDB, or IMDb TSV datasets.
"""

import argparse
import csv
import json
import logging
from datetime import UTC, date, datetime
from itertools import zip_longest
from pathlib import Path
from typing import Any, Literal

from movierating.config import settings
from movierating.ingestion.crawl_imdb_detail import collect, existing_ids, parse_movie, seed_ids
from movierating.ingestion.crawl_imdb_list import parse_chart
from movierating.ingestion.crawl_imdb_search import (
    build_full_discovery_plans,
    build_stratified_search_plans,
    discover_search_pages,
)
from movierating.ingestion.imdb_coverage import evaluate_dataset_coverage
from movierating.ingestion.imdb_web_common import assert_visible_for_interactive, imdb_id
from movierating.ingestion.imdb_web_storage import (
    CohortValidationConfig,
    export_imdb_dataset_parquet,
    ingest_imdb_web_jsonl_to_db,
    ingest_imdb_web_records_to_db,
    summarize_imdb_web_dataset,
)
from movierating.ingestion.imdb_web_sync import (
    ingest_search_discovery_to_db,
    select_detail_enrichment_candidates,
    sync_imdb_dual_sources,
)
from movierating.storage.db import ensure_schema, get_connection, init_db

logger = logging.getLogger(__name__)


def _ingest_offline_detail_dir(detail_dir: Path, detail_jsonl: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for html_file in sorted(detail_dir.glob("*.html")):
        detected_id = imdb_id(html_file.stem)
        if not detected_id:
            logger.warning("Skipping HTML file without tt ID in filename: %s", html_file.name)
            continue
        rec = parse_movie(
            html_file.read_text(encoding="utf-8"),
            detected_id,
            observation_mode="saved_html",
        )
        records.append(rec)
    if records:
        detail_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with detail_jsonl.open("w", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return records


def _select_detail_ids(
    ids_path: Path,
    detail_limit: int | None,
) -> tuple[list[str], str]:
    """Preserve full stratified order or interleave round-robin when an explicit cap is given."""
    if detail_limit is None or ids_path.suffix.lower() != ".csv":
        return seed_ids(ids_path), "all_discovered_ids"

    buckets: dict[str, list[str]] = {}
    with ids_path.open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "search_stratum" not in reader.fieldnames:
            return seed_ids(ids_path), "seed_order_explicit_limit"
        for row in reader:
            pid = imdb_id(row.get("tconst") or row.get("imdb_id") or row.get("url"))
            if not pid:
                continue
            stratum = str(row.get("search_stratum") or "default")
            bucket = buckets.setdefault(stratum, [])
            if pid not in bucket:
                bucket.append(pid)

    if len(buckets) <= 1:
        return seed_ids(ids_path), "seed_order_explicit_limit"

    interleaved: list[str] = []
    seen: set[str] = set()
    for group in zip_longest(*buckets.values()):
        for pid in group:
            if pid is not None and pid not in seen:
                seen.add(pid)
                interleaved.append(pid)
    return interleaved, "round_robin_across_strata"


def run_imdb_only_batch_pipeline(
    db_conn: Any,
    *,
    crawl_mode: Literal["pilot", "full"] = "pilot",
    raw_dir: Path | None = None,
    ids_path: Path | None = None,
    search_html_files: list[Path] | None = None,
    detail_html_dir: Path | None = None,
    detail_jsonl: Path | None = None,
    report_path: Path | None = None,
    min_year: int = 2015,
    max_year: int = 2025,
    min_votes: int = 100,
    discovery_min_votes: int | None = None,
    stratified: bool | None = None,
    pagination_mode: Literal["load_more", "single_page", "url_start"] = "url_start",
    max_search_pages: int | None = None,
    per_stratum_limit: int | None = None,
    detail_limit: int | None = None,
    delay_seconds: float = 3.0,
    authorized: bool = False,
    headless: bool = False,
    interactive_verification: bool = False,
    update_existing: bool = False,
    tsv_dir: Path | None = None,
    enrichment_fields: tuple[str, ...] = (
        "budget",
        "plot_summary",
        "countries",
        "production_companies",
    ),
    skip_detail: bool = False,
    export_sample: int | None = None,
    sample_path: Path | None = None,
    snapshot_date: date | None = None,
    search_driver_factory: Any = None,
    detail_driver_factory: Any = None,
    search_prompt_fn: Any = None,
    detail_prompt_fn: Any = None,
) -> dict[str, Any]:
    """Run unified IMDb-only acquisition pipeline (List-first + optional Detail-on-demand)."""
    assert_visible_for_interactive(interactive_verification, headless)
    work_dir = raw_dir or settings.IMDB_WEB_RAW_DIR
    work_dir.mkdir(parents=True, exist_ok=True)
    target_jsonl = detail_jsonl or (work_dir / "detail_v2.jsonl")
    # In full mode with export_sample=None, perform FULL unbounded dataset export (`limit=None`)!
    effective_export: int | None = (
        100 if (crawl_mode == "pilot" and export_sample is None) else export_sample
    )
    cohort_cfg = CohortValidationConfig(
        min_year=min_year,
        max_year=max_year,
        min_votes=min_votes,
    )
    search_stats: dict[str, Any] | None = None
    collect_stats: dict[str, Any] | None = None
    enrichment_selection: dict[str, Any] | None = None

    use_stratified = (crawl_mode == "pilot") if stratified is None else stratified
    effective_ids_path = ids_path
    search_jsonl = work_dir / "search_discovery.jsonl"
    if detail_html_dir is not None:
        _ingest_offline_detail_dir(detail_html_dir, target_jsonl)
    else:
        if effective_ids_path is None:
            plans = (
                build_stratified_search_plans(
                    min_year=min_year,
                    max_year=max_year,
                    min_votes=min_votes,
                )
                if use_stratified
                else build_full_discovery_plans(
                    min_year=min_year,
                    max_year=max_year,
                    min_votes=discovery_min_votes,
                )
            )
            search_csv = work_dir / "search_cohort.csv"
            search_stats = discover_search_pages(
                plans,
                checkpoint_jsonl=search_jsonl,
                csv_out=search_csv,
                html_files=search_html_files,
                authorized=authorized,
                crawl_mode=crawl_mode,
                pagination_mode=pagination_mode,
                max_pages_per_query=max_search_pages,
                per_stratum_limit=per_stratum_limit,
                delay_seconds=delay_seconds,
                headless=headless,
                interactive_verification=interactive_verification,
                driver_factory=search_driver_factory,
                prompt_fn=search_prompt_fn,
            )
            effective_ids_path = search_csv

        search_aborted = str((search_stats or {}).get("stopped_reason") or "").startswith(
            "stopped_verification_aborted"
        )
        if (
            authorized
            and not skip_detail
            and not search_aborted
            and effective_ids_path is not None
            and effective_ids_path.exists()
        ):
            if delay_seconds < 3.0 and detail_driver_factory is None:
                raise ValueError(f"delay_seconds must be >= 3.0, got {delay_seconds}")
            candidate_ids, detail_sampling_strategy = _select_detail_ids(
                effective_ids_path, detail_limit
            )
            if crawl_mode == "full" and enrichment_fields and ids_path is None:
                enrichment_selection = select_detail_enrichment_candidates(
                    db_conn,
                    min_year=min_year,
                    max_year=max_year,
                    enrichment_fields=enrichment_fields,
                    candidate_ids=candidate_ids,
                    completed_detail_ids=existing_ids(target_jsonl),
                    limit=detail_limit,
                )
                target_detail_ids = enrichment_selection["selected_ids"]
                detail_sampling_strategy = "detail_on_demand_missing_enrichment"
            else:
                target_detail_ids = candidate_ids
            if target_detail_ids:
                collect_stats = collect(
                    target_detail_ids,
                    target_jsonl,
                    delay_seconds,
                    limit=detail_limit,
                    update_existing=update_existing,
                    headless=headless,
                    interactive_verification=interactive_verification,
                    driver_factory=detail_driver_factory,
                    prompt_fn=detail_prompt_fn,
                )
                collect_stats["detail_sampling_strategy"] = detail_sampling_strategy

    sync_stats = (
        sync_imdb_dual_sources(
            db_conn,
            tsv_dir=tsv_dir,
            list_jsonl=search_jsonl if search_jsonl.exists() else None,
            web_jsonl=target_jsonl if target_jsonl.exists() else None,
            min_year=min_year,
            max_year=max_year,
            web_snapshot_date=snapshot_date,
        )
        if (tsv_dir is not None or crawl_mode == "full" or skip_detail)
        else None
    )

    if target_jsonl.exists():
        ingest_stats = ingest_imdb_web_jsonl_to_db(
            target_jsonl,
            db_conn,
            snapshot_date=snapshot_date,
            export_sample=None,
            cohort_config=cohort_cfg,
        )
    else:
        ingest_stats = ingest_imdb_web_records_to_db([], db_conn, snapshot_date=snapshot_date)

    exported_path = sample_path or (
        settings.SAMPLE_DIR
        / (
            f"sample_imdb_web_{effective_export}.parquet"
            if effective_export
            else "imdb_full_dataset.parquet"
        )
    )
    exported_n = export_imdb_dataset_parquet(
        db_conn,
        exported_path,
        limit=effective_export,
        cohort_config=cohort_cfg,
        include_non_cohort=(effective_export is None and crawl_mode == "full"),
    )
    ingest_stats["sample_exported"] = exported_n
    ingest_stats["sample_path"] = str(exported_path) if exported_n > 0 else None

    coverage_stats = (
        evaluate_dataset_coverage(
            db_conn=db_conn,
            tsv_dir=tsv_dir,
            discovery_jsonl=search_jsonl,
            detail_jsonl=target_jsonl,
            min_year=min_year,
            max_year=max_year,
        )
        if tsv_dir is not None or search_jsonl.exists()
        else None
    )
    audit = summarize_imdb_web_dataset(
        db_conn, cohort_config=cohort_cfg, ingest_result=ingest_stats
    )
    full_report = {
        "pipeline_mode": "imdb_web_only",
        "crawl_mode": crawl_mode,
        "search_discovery": search_stats,
        "detail_collection": collect_stats,
        "sync_summary": sync_stats,
        "duckdb_ingest": ingest_stats,
        "coverage_audit": coverage_stats,
        "dataset_audit": audit,
    }
    target_report = report_path or (settings.REPORTS_DIR / "imdb_web_acquisition_stats.json")
    target_report.parent.mkdir(parents=True, exist_ok=True)
    target_report.write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return full_report


def run_demo_replay(
    db_conn: Any,
    *,
    chart_html_path: Path | None = None,
    search_html_path: Path | None = None,
    detail_json_path: Path | None = None,
    tsv_dir: Path | None = None,
    evidence_out: Path | None = None,
) -> dict[str, Any]:
    """Run deterministic 8-step defense replay from saved real IMDb assets & verify idempotency."""
    ensure_schema(db_conn)
    before_counts = {
        tbl: int(db_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        for tbl in ("movies_raw", "people_raw", "credits_raw", "rating_snapshots", "wiki_revisions")
    }
    chart_file = chart_html_path or Path("imdb_debug.html")
    chart_rows = parse_chart(chart_file.read_text(encoding="utf-8")) if chart_file.is_file() else []

    search_file = search_html_path or next(
        (p for p in (Path("film2.html"), Path("dist/film2.html")) if p.is_file()),
        None,
    )
    search_replay: dict[str, Any] | None = None
    if search_file is not None and search_file.is_file():
        import tempfile

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_dir = Path(tmpdir)
            search_replay = discover_search_pages(
                [build_full_discovery_plans(min_year=2023, max_year=2023)[0]],
                checkpoint_jsonl=tmp_dir / "replay_search.jsonl",
                csv_out=tmp_dir / "replay_search.csv",
                html_files=[search_file],
                crawl_mode="full",
                per_stratum_limit=None,
            )
            search_replay["duckdb_list_ingest"] = ingest_search_discovery_to_db(
                tmp_dir / "replay_search.jsonl", db_conn
            )

    detail_file = detail_json_path or Path("data/raw/imdb_web/pilot_shawshank_offline.json")
    raw_records: list[dict[str, Any]] = []
    if detail_file.is_file():
        loaded = json.loads(detail_file.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw_records.append(loaded)
        elif isinstance(loaded, list):
            raw_records.extend(loaded)

    first_ingest = ingest_imdb_web_records_to_db(
        raw_records,
        db_conn,
        snapshot_date=date(2026, 12, 7),
    )
    tsv_sync = None
    if tsv_dir is not None and (tsv_dir / "title.basics.tsv.gz").is_file():
        seed_tconsts = [r["tconst"] for r in raw_records] or [r["tconst"] for r in chart_rows[:5]]
        tsv_sync = sync_imdb_dual_sources(
            db_conn,
            tsv_dir=tsv_dir,
            min_year=1990,
            max_year=2025,
            tsv_tconsts=seed_tconsts,
        )
    second_ingest = ingest_imdb_web_records_to_db(
        raw_records,
        db_conn,
        snapshot_date=date(2026, 12, 7),
    )

    after_counts = {
        tbl: int(db_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        for tbl in ("movies_raw", "people_raw", "credits_raw", "rating_snapshots", "wiki_revisions")
    }
    audit = summarize_imdb_web_dataset(
        db_conn,
        cohort_config=CohortValidationConfig(min_year=1990, max_year=2025, min_votes=100),
        ingest_result=second_ingest,
    )
    dup_movies = int(
        db_conn.execute("SELECT COUNT(*) - COUNT(DISTINCT tconst) FROM movies_raw").fetchone()[0]
    )
    payload = {
        "demo_mode": "deterministic_offline_replay",
        "chart_html_exists": chart_file.is_file(),
        "chart_rows_parsed": len(chart_rows),
        "search_snapshot_file": str(search_file) if search_file else None,
        "search_snapshot_replay": search_replay,
        "detail_records_loaded": len(raw_records),
        "before_counts": before_counts,
        "after_first_ingest": first_ingest,
        "tsv_sync": tsv_sync,
        "after_second_ingest_idempotent": second_ingest,
        "after_counts": after_counts,
        "duplicates_in_movies_raw": dup_movies,
        "idempotent_db_counts": (
            first_ingest["accepted"] == second_ingest["accepted"] and dup_movies == 0
        ),
        "dataset_audit": audit,
    }
    if evidence_out is not None:
        evidence_out.parent.mkdir(parents=True, exist_ok=True)
        evidence_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _dir_storage_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return int(path.stat().st_size)
    return sum(int(p.stat().st_size) for p in path.rglob("*") if p.is_file())


def query_acquisition_status(
    db_conn: Any,
    *,
    raw_dir: Path,
    detail_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Query checkpoint states, DB row counts, disk storage size, and vote statistics."""
    ensure_schema(db_conn)
    search_state_path = raw_dir / "search_discovery.state.json"
    search_jsonl_path = raw_dir / "search_discovery.jsonl"
    det_jsonl = detail_jsonl or (raw_dir / "detail_v2.jsonl")
    det_state_path = det_jsonl.with_suffix(".state.json")

    search_state = (
        json.loads(search_state_path.read_text(encoding="utf-8"))
        if search_state_path.exists()
        else {"strata": {}}
    )
    det_state = (
        json.loads(det_state_path.read_text(encoding="utf-8"))
        if det_state_path.exists()
        else {"status_by_id": {}}
    )
    status_by_id = det_state.get("status_by_id", {})
    counts = {"completed": 0, "pending": 0, "processing": 0, "failed": 0, "blocked": 0}
    for st in status_by_id.values():
        key = st if st in counts else "pending"
        counts[key] += 1

    db_counts = {
        tbl: int(db_conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0])
        for tbl in ("movies_raw", "people_raw", "credits_raw", "rating_snapshots", "wiki_revisions")
    }
    vote_stats = db_conn.execute(
        """
        SELECT
            COUNT(*) FILTER (
                WHERE json_extract_string(payload_json, '$.num_votes_precision') = 'exact'
                   OR source_name = 'imdb_tsv'
            ) AS exact_votes,
            COUNT(*) FILTER (
                WHERE json_extract_string(payload_json, '$.num_votes_precision') = 'abbreviated'
            ) AS approx_votes
        FROM source_enrichment_raw
        """
    ).fetchone()
    expected_totals = [
        v.get("expected_total_results")
        for v in search_state.get("strata", {}).values()
        if isinstance(v.get("expected_total_results"), int)
    ]
    return {
        "checked_at": datetime.now(UTC).isoformat(),
        "raw_dir": str(raw_dir),
        "checkpoints": {
            "search_jsonl": str(search_jsonl_path),
            "search_state": str(search_state_path),
            "detail_jsonl": str(det_jsonl),
            "detail_state": str(det_state_path),
        },
        "expected_total_results": sum(expected_totals) if expected_totals else None,
        "discovered_ids_count": sum(
            int(v.get("total_unique_collected", 0)) for v in search_state.get("strata", {}).values()
        ),
        "detail_status_counts": counts,
        "db_table_counts": db_counts,
        "vote_precision_counts": {
            "exact": int(vote_stats[0]) if vote_stats else 0,
            "abbreviated_approximate": int(vote_stats[1]) if vote_stats else 0,
        },
        "raw_storage_bytes": _dir_storage_bytes(raw_dir),
    }


def _dispatch_detail_stage(
    args: argparse.Namespace,
    conn: Any,
    target_jsonl: Path,
    search_csv: Path,
) -> dict[str, Any]:
    if not args.authorized and not args.detail_html_dir:
        raise PermissionError(
            "Live Selenium detail acquisition requires explicit --authorized confirmation."
        )
    stage = args.stage
    if args.id:
        clean = imdb_id(args.id)
        if not clean:
            raise ValueError(f"Invalid IMDb ID: {args.id!r}")
        ids = [clean]
        strat = "single_id"
    elif stage == "detail-on-demand":
        cand_ids = (
            seed_ids(args.ids)
            if args.ids and args.ids.exists()
            else (seed_ids(search_csv) if search_csv.exists() else [])
        )
        enrichment_fields = tuple(
            f.strip() for f in str(args.enrichment_fields).split(",") if f.strip()
        )
        sel = select_detail_enrichment_candidates(
            conn,
            min_year=args.min_year,
            max_year=args.max_year,
            enrichment_fields=enrichment_fields,
            candidate_ids=cand_ids,
            force_update_ids=seed_ids(args.ids) if args.update_existing and args.ids else (),
            completed_detail_ids=existing_ids(target_jsonl),
            limit=args.limit,
        )
        ids = sel["selected_ids"]
        strat = "detail_on_demand_selected"
    else:
        src = args.ids or search_csv
        ids, strat = _select_detail_ids(src, args.limit)
    cap = (args.limit or 20) if stage == "pilot-detail" else args.limit
    c_stats = collect(
        ids,
        target_jsonl,
        args.delay,
        limit=cap,
        update_existing=args.update_existing,
        headless=args.headless,
        interactive_verification=getattr(args, "interactive_verification", False),
    )
    c_stats["detail_sampling_strategy"] = strat
    return c_stats


def _resolve_stage_work_dir(args: argparse.Namespace) -> Path:
    if args.raw_dir != settings.IMDB_WEB_RAW_DIR:
        return args.raw_dir
    is_pilot = args.stage.startswith("pilot") or (
        args.stage == "batch" and args.crawl_mode == "pilot"
    )
    return settings.IMDB_WEB_RAW_DIR / ("pilot" if is_pilot else "full")


def _dispatch_cli_stage(args: argparse.Namespace, conn: Any) -> dict[str, Any]:
    interactive = bool(getattr(args, "interactive_verification", False))
    assert_visible_for_interactive(interactive, bool(getattr(args, "headless", False)))
    work_dir = _resolve_stage_work_dir(args)
    target_jsonl = args.detail_jsonl or (work_dir / "detail_v2.jsonl")
    search_jsonl = work_dir / "search_discovery.jsonl"
    search_csv = work_dir / "search_cohort.csv"
    stage = args.stage

    if stage in {"demo-replay", "offline-replay"}:
        return run_demo_replay(conn, tsv_dir=args.tsv_dir, evidence_out=args.report_path)
    if stage == "status":
        return query_acquisition_status(conn, raw_dir=work_dir, detail_jsonl=target_jsonl)
    if stage == "sync":
        return sync_imdb_dual_sources(
            conn,
            tsv_dir=args.tsv_dir,
            list_jsonl=search_jsonl if search_jsonl.exists() else None,
            web_jsonl=target_jsonl if target_jsonl.exists() else None,
            min_year=args.min_year,
            max_year=args.max_year,
            web_snapshot_date=args.snapshot_date,
        )
    if stage == "coverage-audit":
        return evaluate_dataset_coverage(
            db_conn=conn,
            tsv_dir=args.tsv_dir,
            discovery_jsonl=search_jsonl,
            detail_jsonl=target_jsonl,
            min_year=args.min_year,
            max_year=args.max_year,
        )
    if stage == "export":
        exp_limit = None if args.export_full or args.export_sample is None else args.export_sample
        out_pq = args.sample_path or (
            settings.SAMPLE_DIR
            / (
                "imdb_full_dataset.parquet"
                if exp_limit is None
                else f"sample_imdb_{exp_limit}.parquet"
            )
        )
        exported = export_imdb_dataset_parquet(
            conn,
            out_pq,
            limit=exp_limit,
            cohort_config=CohortValidationConfig(
                min_year=args.min_year, max_year=args.max_year, min_votes=args.min_votes
            ),
            include_non_cohort=(exp_limit is None),
        )
        return {"stage": "export", "exported_rows": exported, "output_path": str(out_pq)}
    if stage in {"pilot-discovery", "full-discovery", "full-list"}:
        plans = (
            build_stratified_search_plans(
                min_year=args.min_year, max_year=args.max_year, min_votes=args.min_votes
            )
            if stage == "pilot-discovery" or args.stratified
            else build_full_discovery_plans(
                min_year=args.min_year, max_year=args.max_year, min_votes=args.discovery_min_votes
            )
        )
        disc_stats = discover_search_pages(
            plans,
            checkpoint_jsonl=search_jsonl,
            csv_out=search_csv,
            html_files=args.search_html,
            authorized=args.authorized,
            crawl_mode="pilot" if stage == "pilot-discovery" else "full",
            pagination_mode=args.pagination_mode,
            max_pages_per_query=args.max_search_pages,
            per_stratum_limit=args.per_stratum_limit,
            delay_seconds=args.delay,
            headless=args.headless,
            interactive_verification=interactive,
        )
        if stage == "full-list" and search_jsonl.exists():
            disc_stats["duckdb_list_ingest"] = ingest_search_discovery_to_db(
                search_jsonl, conn, snapshot_date=args.snapshot_date
            )
        return disc_stats
    if stage in {"pilot-detail", "detail-on-demand", "full-detail", "crawl-ids", "resume"}:
        return _dispatch_detail_stage(args, conn, target_jsonl, search_csv)
    eff_mode: Literal["pilot", "full"] = "full" if stage == "full-pipeline" else args.crawl_mode
    return run_imdb_only_batch_pipeline(
        conn,
        crawl_mode=eff_mode,
        raw_dir=work_dir,
        ids_path=args.ids,
        search_html_files=args.search_html,
        detail_html_dir=args.detail_html_dir,
        detail_jsonl=target_jsonl,
        report_path=args.report_path,
        min_year=args.min_year,
        max_year=args.max_year,
        min_votes=args.min_votes,
        discovery_min_votes=args.discovery_min_votes,
        stratified=args.stratified,
        pagination_mode=args.pagination_mode,
        max_search_pages=args.max_search_pages,
        per_stratum_limit=args.per_stratum_limit,
        detail_limit=args.limit,
        delay_seconds=args.delay,
        authorized=args.authorized,
        headless=args.headless,
        interactive_verification=interactive,
        update_existing=args.update_existing,
        tsv_dir=args.tsv_dir,
        enrichment_fields=tuple(
            f.strip() for f in str(args.enrichment_fields).split(",") if f.strip()
        ),
        skip_detail=args.skip_detail,
        export_sample=None if args.export_full else args.export_sample,
        sample_path=args.sample_path,
        snapshot_date=args.snapshot_date,
    )


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.imdb_web_runner."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description=(
            "IMDb-only one-command acquisition orchestrator (TV1). Separates: "
            "(1) Offline HTML replay (`--stage offline-replay|demo-replay` or `--search-html`), "
            "(2) Authorized live (`--authorized --stage pilot-discovery|full-list|full-pipeline`), "
            "(3) Detail-on-demand (`--authorized --stage detail-on-demand`), "
            "(4) Resume (`--authorized --stage resume` or re-running same command)."
        ),
        epilog=(
            "Pagination: `--pagination-mode load_more` is RECOMMENDED for IMDb search. "
            "`url_start` is legacy/UNVERIFIED on live IMDb `/search/title/`."
        ),
    )
    parser.add_argument(
        "--stage",
        choices=(
            "batch",
            "full-list",
            "detail-on-demand",
            "full-detail",
            "full-pipeline",
            "offline-replay",
            "pilot-discovery",
            "full-discovery",
            "pilot-detail",
            "crawl-ids",
            "resume",
            "sync",
            "coverage-audit",
            "export",
            "status",
            "demo-replay",
        ),
        default="batch",
    )
    parser.add_argument("--crawl-mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument(
        "--pagination-mode",
        choices=("load_more", "single_page", "url_start"),
        default="load_more",
        help=(
            "Recommended: `load_more` (cumulative Load More). "
            "`url_start` is UNVERIFIED on live IMDb search HTML."
        ),
    )
    parser.add_argument("--db-url", type=str, default=settings.IMDB_ONLY_DATABASE_URL)
    parser.add_argument("--raw-dir", type=Path, default=settings.IMDB_WEB_RAW_DIR)
    parser.add_argument("--tsv-dir", type=Path, default=None)
    parser.add_argument("--ids", type=Path, default=None, help="Existing seed CSV/TXT")
    parser.add_argument("--id", type=str, default=None, help="Single IMDb ID to crawl")
    parser.add_argument(
        "--search-html",
        type=Path,
        nargs="+",
        default=None,
        help="Offline saved search HTML snapshot(s) (never marked verified live).",
    )
    parser.add_argument("--detail-html-dir", type=Path, default=None)
    parser.add_argument("--detail-jsonl", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    parser.add_argument("--snapshot-date", type=date.fromisoformat, default=None)
    parser.add_argument("--min-year", type=int, default=settings.MIN_RELEASE_YEAR)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--min-votes", type=int, default=settings.MIN_NUM_VOTES)
    parser.add_argument("--discovery-min-votes", type=int, default=None)
    parser.add_argument("--stratified", action="store_true", default=None)
    parser.add_argument(
        "--enrichment-fields",
        type=str,
        default="budget,plot_summary,countries,production_companies",
        help="Comma-separated metadata fields triggering detail-on-demand enrichment.",
    )
    parser.add_argument("--skip-detail", action="store_true")
    parser.add_argument("--max-search-pages", type=int, default=None)
    parser.add_argument("--per-stratum-limit", type=int, default=None)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on PENDING detail IDs (default: unlimited in full mode)",
    )
    parser.add_argument("--delay", type=float, default=settings.IMDB_WEB_DELAY_SECONDS)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--interactive-verification",
        action="store_true",
        help="Keep visible Chrome open on access challenge so user can verify or abort safely",
    )
    parser.add_argument("--update-existing", action="store_true")
    parser.add_argument("--export-sample", type=int, default=None)
    parser.add_argument("--export-full", action="store_true")
    parser.add_argument("--sample-path", type=Path, default=None)
    args = parser.parse_args()
    if args.interactive_verification and args.headless:
        parser.error("Cannot combine --interactive-verification with --headless")

    init_db(args.db_url)
    conn = get_connection(args.db_url)
    try:
        report = _dispatch_cli_stage(args, conn)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
