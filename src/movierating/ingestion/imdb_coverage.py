"""IMDb TSV vs Selenium Web Discovery & Detail Coverage Audit (Task E - TV1)."""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from movierating.config import settings
from movierating.ingestion.crawl_imdb_detail import load_jsonl_records
from movierating.ingestion.imdb_web_storage import _build_missingness_report
from movierating.storage.db import ensure_schema, get_connection


def _load_tsv_reference_from_files(
    tsv_dir: Path,
    *,
    min_year: int = 2015,
    max_year: int = 2025,
    title_type: str = "movie",
    exclude_adult: bool = True,
    min_votes: int | None = None,
) -> dict[str, int | None]:
    basics = tsv_dir / "title.basics.tsv.gz"
    ratings = tsv_dir / "title.ratings.tsv.gz"
    if not basics.is_file():
        raise FileNotFoundError(f"Missing IMDb basics TSV: {basics}")

    import duckdb

    conn = duckdb.connect(":memory:")
    try:
        read_opts = "delim='\\t', header=true, nullstr='\\\\N', quote=''"
        clauses = [
            "b.titleType = ?",
            "TRY_CAST(b.startYear AS INTEGER) BETWEEN ? AND ?",
            "b.tconst IS NOT NULL",
        ]
        params: list[Any] = [str(basics), title_type, min_year, max_year]
        if exclude_adult:
            clauses.append("TRY_CAST(b.isAdult AS INTEGER) = 0")
        if min_votes is not None and ratings.is_file():
            join_sql = f"LEFT JOIN read_csv(?, {read_opts}) AS r ON b.tconst = r.tconst"
            params = [str(basics), str(ratings), title_type, min_year, max_year]
            clauses.append("COALESCE(TRY_CAST(r.numVotes AS INTEGER), 0) >= ?")
            params.append(min_votes)
        else:
            join_sql = ""

        rows = conn.execute(
            f"""
            SELECT b.tconst, TRY_CAST(b.startYear AS INTEGER) AS start_year
            FROM read_csv(?, {read_opts}) AS b
            {join_sql}
            WHERE {" AND ".join(clauses)}
            """,
            params,
        ).fetchall()
        return {str(r[0]): r[1] for r in rows}
    finally:
        conn.close()


def _load_tsv_reference_from_db(
    db_conn: Any,
    *,
    min_year: int = 2015,
    max_year: int = 2025,
) -> dict[str, int | None]:
    ensure_schema(db_conn)
    rows = db_conn.execute(
        """
        SELECT DISTINCT m.tconst, m.start_year
        FROM movies_raw AS m
        INNER JOIN source_enrichment_raw AS s
            ON m.tconst = s.tconst_hint AND s.source_name = 'imdb_tsv'
        WHERE m.start_year BETWEEN ? AND ?
        """,
        [min_year, max_year],
    ).fetchall()
    return {str(r[0]): r[1] for r in rows}


def _read_jsonl_id_years(
    jsonl_path: Path | None,
) -> tuple[dict[str, int | None], int, dict[str, Any]]:
    if jsonl_path is None or not jsonl_path.exists():
        return {}, 0, {}
    id_years: dict[str, int | None] = {}
    dup_count = 0
    for rec in load_jsonl_records(jsonl_path):
        pid = str(rec["tconst"])
        if pid in id_years:
            dup_count += 1
        year_val = rec.get("start_year")
        id_years[pid] = int(year_val) if isinstance(year_val, int) else None
    state_path = jsonl_path.with_suffix(".state.json")
    state = dict(json.loads(state_path.read_text(encoding="utf-8"))) if state_path.exists() else {}
    return id_years, dup_count, state


def _set_comparison(ref_ids: set[str], web_ids: set[str]) -> dict[str, Any]:
    both = ref_ids & web_ids
    tsv_only = ref_ids - web_ids
    web_only = web_ids - ref_ids
    ref_n = len(ref_ids)
    cov_pct = round((len(both) / ref_n) * 100.0, 4) if ref_n else 0.0
    return {
        "reference_total": ref_n,
        "web_total": len(web_ids),
        "both_count": len(both),
        "tsv_only_count": len(tsv_only),
        "web_only_count": len(web_only),
        "coverage_pct": cov_pct,
    }


def _yearly_breakdown(
    ref_map: dict[str, int | None],
    disc_map: dict[str, int | None],
    detail_map: dict[str, int | None],
) -> dict[str, dict[str, Any]]:
    years: set[int | None] = (
        set(ref_map.values()) | set(disc_map.values()) | set(detail_map.values())
    )
    out: dict[str, dict[str, Any]] = {}
    for yr in sorted(years, key=lambda v: (v is None, v or 0)):
        y_key = str(yr) if yr is not None else "missing_year"
        ref_y = {k for k, v in ref_map.items() if v == yr}
        disc_y = {k for k, v in disc_map.items() if v == yr}
        det_y = {k for k, v in detail_map.items() if v == yr}
        ref_n = len(ref_y)
        both_disc = len(ref_y & disc_y)
        both_det = len(ref_y & det_y)
        out[y_key] = {
            "tsv_count": ref_n,
            "discovered_count": len(disc_y),
            "detail_count": len(det_y),
            "both_discovery_count": both_disc,
            "both_detail_count": both_det,
            "discovery_coverage_pct": round((both_disc / ref_n) * 100.0, 4) if ref_n else 0.0,
            "detail_coverage_pct": round((both_det / ref_n) * 100.0, 4) if ref_n else 0.0,
        }
    return out


def _compute_detail_missingness(detail_records: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (
        "start_year",
        "runtime_minutes",
        "genres",
        "average_rating",
        "num_votes",
        "budget_amount",
        "plot_summary",
        "countries",
        "production_companies",
        "directors",
        "cast",
    )
    total = len(detail_records)
    denom = max(total, 1)
    report: dict[str, Any] = {}
    for field in fields:
        missing = sum(1 for rec in detail_records if rec.get(field) in (None, "", []))
        report[field] = {
            "missing_count": missing,
            "missing_rate": round(missing / denom, 4),
        }
    return report


def evaluate_dataset_coverage(
    *,
    db_conn: Any | None = None,
    tsv_dir: Path | None = None,
    discovery_jsonl: Path | None = None,
    detail_jsonl: Path | None = None,
    min_year: int = 2015,
    max_year: int = 2025,
    min_votes: int | None = None,
) -> dict[str, Any]:
    """Compare IMDb TSV reference vs Independent Web Discovery vs Detail Crawling by ID."""
    if tsv_dir is not None:
        ref_map = _load_tsv_reference_from_files(
            tsv_dir, min_year=min_year, max_year=max_year, min_votes=min_votes
        )
        ref_source = f"tsv_files:{tsv_dir}"
    elif db_conn is not None:
        ref_map = _load_tsv_reference_from_db(db_conn, min_year=min_year, max_year=max_year)
        ref_source = "duckdb:imdb_tsv"
    else:
        raise ValueError("Provide either tsv_dir or db_conn to resolve reference IMDb IDs")

    disc_map, disc_dups, disc_state = _read_jsonl_id_years(discovery_jsonl)
    detail_map, detail_dups, detail_state = _read_jsonl_id_years(detail_jsonl)
    detail_recs = (
        load_jsonl_records(detail_jsonl)
        if detail_jsonl is not None and detail_jsonl.exists()
        else []
    )
    dedup_detail = list({str(r["tconst"]): r for r in detail_recs}.values())

    ref_ids = set(ref_map)
    disc_ids = set(disc_map)
    detail_ids = set(detail_map)

    status_by_id = detail_state.get("status_by_id", {})
    failed_ids = sorted(pid for pid, st in status_by_id.items() if st == "failed")
    blocked_ids = sorted(pid for pid, st in status_by_id.items() if st == "blocked")

    # Separate TSV-seeded details vs independently discovered details
    from_discovery_detail = detail_ids & disc_ids if disc_ids else set()
    tsv_seeded_detail = (detail_ids & ref_ids) - disc_ids if disc_ids else (detail_ids & ref_ids)
    disc_target_n = len(disc_ids)
    detail_completion_on_discovery = (
        round((len(from_discovery_detail) / disc_target_n) * 100.0, 4) if disc_target_n else 0.0
    )

    strata = disc_state.get("strata", {})
    incomplete_strata = sorted(
        lbl for lbl, info in strata.items() if info.get("status") != "exhausted"
    )
    duplicate_strata = sorted(
        lbl for lbl, info in strata.items() if info.get("status") == "stopped_duplicate_page"
    )

    db_missingness = (
        _build_missingness_report(
            db_conn,
            int(db_conn.execute("SELECT COUNT(*) FROM movies_raw").fetchone()[0]),
        )
        if db_conn is not None
        else None
    )
    db_duplicates = None
    if db_conn is not None:
        db_duplicates = {
            "movies_raw": int(
                db_conn.execute(
                    "SELECT COUNT(*) - COUNT(DISTINCT tconst) FROM movies_raw"
                ).fetchone()[0]
            ),
            "people_raw": int(
                db_conn.execute(
                    "SELECT COUNT(*) - COUNT(DISTINCT nconst) FROM people_raw"
                ).fetchone()[0]
            ),
            "wiki_revisions": int(
                db_conn.execute(
                    "SELECT COUNT(*) - COUNT(DISTINCT tconst) FROM wiki_revisions"
                ).fetchone()[0]
            ),
        }

    return {
        "generated_at": datetime.now(UTC).isoformat(),
        "reference_source": ref_source,
        "scope": {"min_year": min_year, "max_year": max_year, "min_votes": min_votes},
        "counts": {
            "reference_tsv_total_ids": len(ref_ids),
            "web_discovered_total_ids": len(disc_ids),
            "detail_succeeded_ids": len(detail_ids),
            "detail_from_web_discovery": len(from_discovery_detail),
            "detail_from_tsv_seed_only": len(tsv_seeded_detail),
            "detail_completion_rate_on_discovery_pct": detail_completion_on_discovery,
        },
        "independent_web_discovery_vs_reference": _set_comparison(ref_ids, disc_ids),
        "detail_collection_vs_reference": _set_comparison(ref_ids, detail_ids),
        "coverage_by_year": _yearly_breakdown(ref_map, disc_map, detail_map),
        "field_missingness_detail_jsonl": _compute_detail_missingness(dedup_detail),
        "field_missingness_duckdb": db_missingness,
        "duplicates": {
            "discovery_jsonl_duplicate_ids": disc_dups,
            "detail_jsonl_duplicate_ids": detail_dups,
            "duckdb": db_duplicates,
        },
        "failed_and_blocked": {
            "detail_failed_count": len(failed_ids),
            "detail_blocked_count": len(blocked_ids),
            "detail_failed_ids": failed_ids,
            "detail_blocked_ids": blocked_ids,
            "discovery_duplicate_page_strata": duplicate_strata,
            "discovery_incomplete_strata_count": len(incomplete_strata),
        },
    }


def main() -> None:
    """CLI entrypoint for dataset coverage evaluation report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-url", type=str, default=settings.IMDB_ONLY_DATABASE_URL)
    parser.add_argument("--tsv-dir", type=Path, default=None)
    parser.add_argument(
        "--discovery-jsonl",
        type=Path,
        default=Path("data/raw/imdb_web/search_discovery.jsonl"),
    )
    parser.add_argument(
        "--detail-jsonl",
        type=Path,
        default=Path("data/raw/imdb_web/detail_v2.jsonl"),
    )
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    conn = get_connection(args.db_url) if args.db_url else None
    try:
        report = evaluate_dataset_coverage(
            db_conn=conn,
            tsv_dir=args.tsv_dir,
            discovery_jsonl=args.discovery_jsonl,
            detail_jsonl=args.detail_jsonl,
            min_year=args.min_year,
            max_year=args.max_year,
            min_votes=args.min_votes,
        )
    finally:
        if conn is not None:
            conn.close()

    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
