"""Bounded, explicitly authorized IMDb web refresh; never download bulk TSV files."""

import argparse
import json
import math
import re
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from movierating.config import settings
from movierating.ingestion.crawl_imdb_detail import collect as collect_movies
from movierating.ingestion.crawl_imdb_person import collect as collect_people
from movierating.ingestion.crawl_imdb_person import read_jsonl
from movierating.ingestion.imdb_web_common import AccessBlockedError
from movierating.ingestion.imdb_web_storage import (
    check_imdb_only_isolation,
    ingest_imdb_web_records_to_db,
)
from movierating.storage.db import ensure_schema, get_connection


def select_tracked_ids(db_conn: Any, *, limit: int = 20, interval_days: int = 1) -> list[str]:
    """Choose oldest due tracked titles, including titles that do not yet have ratings."""
    if not 1 <= limit <= 100 or interval_days < 1:
        raise ValueError("limit must be 1..100 and interval_days must be positive")
    ensure_schema(db_conn)
    cutoff = datetime.now(UTC).date() - timedelta(days=interval_days)
    rows = db_conn.execute(
        """
        WITH tracked AS (
            SELECT DISTINCT tconst FROM predictions WHERE tconst IS NOT NULL
        ), web AS (
            SELECT tconst_hint, MAX(as_of_date) AS last_seen
            FROM source_enrichment_raw
            WHERE source_name = 'imdb_web' AND NOT supports_as_of
              AND json_extract_string(payload_json, '$.observation_mode') = 'live_selenium'
              AND json_extract_string(payload_json, '$.observed_at') IS NOT NULL
              AND COALESCE(json_extract_string(payload_json, '$.acquisition_stage'), '')
                  <> 'list_discovery'
            GROUP BY tconst_hint
        )
        SELECT t.tconst FROM tracked t LEFT JOIN web w ON t.tconst = w.tconst_hint
        WHERE regexp_full_match(t.tconst, 'tt[0-9]+')
          AND (w.last_seen IS NULL OR w.last_seen <= ?)
        ORDER BY w.last_seen ASC NULLS FIRST, t.tconst
        LIMIT ?
        """,
        [cutoff, limit],
    ).fetchall()
    return [row[0] for row in rows]


def is_fresh_observation(
    record: dict, expected_ids: set[str], key: str, started: datetime, ended: datetime
) -> bool:
    """Reject replay, unknown capture times, wrong IDs and non-live data."""
    ident = record.get(key)
    if (
        not isinstance(ident, str)
        or ident not in expected_ids
        or record.get("data_source") != "imdb_web"
        or record.get("observation_mode") != "live_selenium"
        or record.get("supports_as_of") is not False
    ):
        return False
    try:
        stamp = datetime.fromisoformat(record["observed_at"])
        return stamp.tzinfo is not None and started <= stamp <= ended
    except (KeyError, TypeError, ValueError):
        return False


def clean_rating(record: dict) -> dict:
    """Do not create a label from missing or abbreviated vote counts."""
    result = record.copy()
    rating, votes = result.get("average_rating"), result.get("num_votes")
    if not (
        type(rating) in (int, float)
        and math.isfinite(rating)
        and 1 <= rating <= 10
        and type(votes) is int
        and 0 <= votes <= 2_147_483_647
    ):
        result["average_rating"] = None
        result["num_votes"] = None
    return result


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _person_seeds(db_conn: Any, records: list[dict], path: Path) -> set[str]:
    """Limit person work to first director, first writer and first three cast per title."""
    wanted: set[str] = set()
    seeds = []
    for record in records:
        seed: dict[str, Any] = {"tconst": record["tconst"]}
        for role, limit in (("directors", 1), ("writers", 1), ("cast", 3)):
            people = []
            for person in (record.get(role) or [])[:limit]:
                pid = person.get("nconst")
                if not isinstance(pid, str) or not re.fullmatch(r"nm\d+", pid):
                    continue
                if pid in wanted:
                    continue
                existing = db_conn.execute(
                    "SELECT birth_year, primary_profession FROM people_raw WHERE nconst = ?",
                    [pid],
                ).fetchone()
                if existing and all(value is not None for value in existing):
                    continue
                wanted.add(pid)
                people.append(person)
            seed[role] = people
        seeds.append(seed)
    with path.open("w", encoding="utf-8") as stream:
        for seed in seeds:
            stream.write(json.dumps(seed, ensure_ascii=False) + "\n")
    return wanted


def _sync_people(db_conn: Any, records: list[dict]) -> int:
    rows = []
    for record in records:
        name = record.get("primary_name")
        if not isinstance(name, str) or not name.strip():
            continue
        birth = record.get("birth_year")
        if type(birth) is not int or not 1800 <= birth <= datetime.now(UTC).year:
            birth = None
        profession = record.get("primary_profession")
        if not isinstance(profession, str) or not profession.strip():
            profession = None
        rows.append((record["nconst"], name, birth, profession))
    if rows:
        db_conn.execute("BEGIN TRANSACTION")
        try:
            db_conn.executemany(
                """
                INSERT INTO people_raw (nconst, primary_name, birth_year, primary_profession)
                VALUES (?, ?, ?, ?)
                ON CONFLICT (nconst) DO UPDATE SET
                    primary_name = excluded.primary_name,
                    birth_year = COALESCE(excluded.birth_year, people_raw.birth_year),
                    primary_profession = COALESCE(
                        excluded.primary_profession, people_raw.primary_profession
                    )
                """,
                rows,
            )
            db_conn.execute("COMMIT")
        except Exception:
            db_conn.execute("ROLLBACK")
            raise
    return len(rows)


def refresh_movies(
    db_conn: Any,
    ids: list[str],
    *,
    authorized: bool = False,
    raw_dir: Path | None = None,
    delay: float = 3.0,
    headless: bool = True,
    interactive_verification: bool = False,
    person_limit: int = 0,
) -> dict[str, Any]:
    """Re-crawl explicit IMDb IDs and ingest only fresh observations from this run."""
    if not authorized:
        raise PermissionError("Web refresh requires explicitly authorized automated access")
    if headless and interactive_verification:
        raise ValueError("Interactive verification requires a visible browser")
    if not math.isfinite(delay) or delay < 3 or not 0 <= person_limit <= 100:
        raise ValueError("delay must be >= 3s and person_limit must be 0..100")
    ids = list(dict.fromkeys(ids))
    if len(ids) > 100 or any(not re.fullmatch(r"tt\d+", pid) for pid in ids):
        raise ValueError("Provide at most 100 valid IMDb title IDs per run")
    if not ids:
        return {"requested": 0, "collected": 0, "rating_snapshots": 0, "status": "no_due"}
    check_imdb_only_isolation(db_conn)
    root = raw_dir or settings.IMDB_WEB_RAW_DIR / "refresh"
    run_dir = Path(root) / uuid4().hex
    run_dir.mkdir(parents=True, exist_ok=False)
    detail_path = run_dir / "details.jsonl"
    started = datetime.now(UTC)
    report = {"requested": len(ids), "run_dir": str(run_dir), "status": "running"}
    _write_json(run_dir / "report.json", report)
    try:
        stats = collect_movies(
            ids,
            detail_path,
            delay,
            update_existing=True,
            max_retries=0,
            stop_on_failure=True,
            headless=headless,
            interactive_verification=interactive_verification,
        )
        ended = datetime.now(UTC)
        records = [
            clean_rating(record)
            for record in (read_jsonl(detail_path) if detail_path.exists() else [])
            if is_fresh_observation(record, set(ids), "tconst", started, ended)
            and record.get("title_type") == "movie"
            and record.get("is_adult") is False
        ]
        # Normalize validated live timestamps to UTC before deriving the snapshot date.
        for record in records:
            record["observed_at"] = (
                datetime.fromisoformat(record["observed_at"]).astimezone(UTC).isoformat()
            )
        # Never supply snapshot_date: storage derives it from actual observed_at.
        ingest = ingest_imdb_web_records_to_db(records, db_conn)
        stopped = stats.get("stopped_reason") or stats.get("blocked") or stats.get("failed")
        complete = (
            not stopped
            and len(records) == len(ids)
            and ingest.get("accepted", 0) == len(ids)
            and ingest.get("rejected", 0) == 0
            and ingest.get("skipped_stale_updates", 0) == 0
        )
        report.update(
            collected=len(records),
            crawl=stats,
            ingest=ingest,
            rating_snapshots=ingest.get("rating_snapshots", 0),
            people_updated=0,
            status="ok" if complete else "partial_or_stopped",
        )
        if person_limit and complete and records:
            seed_path = run_dir / "person_seeds.jsonl"
            wanted = _person_seeds(db_conn, records, seed_path)
            if wanted:
                time.sleep(delay)
                person_path = run_dir / "persons.jsonl"
                person_start = datetime.now(UTC)
                try:
                    collect_people(
                        seed_path,
                        person_path,
                        person_limit,
                        delay,
                        headless,
                        interactive_verification=interactive_verification,
                    )
                except AccessBlockedError:
                    report["status"] = "partial_or_stopped"
                person_end = datetime.now(UTC)
                persons = [
                    record
                    for record in (read_jsonl(person_path) if person_path.exists() else [])
                    if is_fresh_observation(record, wanted, "nconst", person_start, person_end)
                ]
                report["people_updated"] = _sync_people(db_conn, persons)
                report["people_requested"] = min(person_limit, len(wanted))
                if report["people_updated"] < report["people_requested"]:
                    report["status"] = "partial_or_stopped"
        return report
    except Exception as exc:
        report.update(status="error", error=str(exc))
        raise
    finally:
        _write_json(run_dir / "report.json", report)


def run_web_snapshot_job(
    db_conn: Any,
    *,
    authorized: bool = False,
    limit: int = 20,
    interval_days: int = 1,
    raw_dir: Path | None = None,
    headless: bool = True,
    interactive_verification: bool = False,
) -> dict[str, Any]:
    if not authorized:
        raise PermissionError("Web snapshots require authorized access")
    ids = select_tracked_ids(db_conn, limit=limit, interval_days=interval_days)
    return refresh_movies(
        db_conn,
        ids,
        authorized=authorized,
        raw_dir=raw_dir,
        headless=headless,
        interactive_verification=interactive_verification,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db-url", required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--authorized", action="store_true")
    parser.add_argument("--visible", action="store_true")
    parser.add_argument("--interactive-verification", action="store_true")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--interval-days", type=int, default=1)
    parser.add_argument("--id", action="append", default=[])
    parser.add_argument("--person-limit", type=int, default=0)
    args = parser.parse_args()
    if not args.authorized:
        parser.error("Confirm permission with --authorized")
    if args.interactive_verification and not args.visible:
        parser.error("Interactive verification requires --visible")
    if args.person_limit and not args.id:
        parser.error("--person-limit applies only with explicit --id")
    conn = get_connection(args.db_url)
    try:
        if args.id:
            result = refresh_movies(
                conn,
                args.id,
                authorized=True,
                raw_dir=args.raw_dir,
                headless=not args.visible,
                interactive_verification=args.interactive_verification,
                person_limit=args.person_limit,
            )
        else:
            result = run_web_snapshot_job(
                conn,
                authorized=True,
                limit=args.limit,
                interval_days=args.interval_days,
                raw_dir=args.raw_dir,
                headless=not args.visible,
                interactive_verification=args.interactive_verification,
            )
        print(json.dumps(result, indent=2, default=str))
    finally:
        conn.close()
    if result["status"] not in {"ok", "no_due"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
