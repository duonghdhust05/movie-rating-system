"""IMDb detail crawler: offline parser, authorized Selenium capture, JSONL checkpoint (TV1).

Current observations only (`supports_as_of = False`): never treat these as historical pre-release
snapshots without verified historical provenance.
"""

import argparse
import csv
import json
import re
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal

from bs4 import BeautifulSoup

from movierating.ingestion.imdb_web_common import (
    AccessBlockedError,
    PageLoadError,
    VerificationAbortedError,
    assert_visible_for_interactive,
    capture_page_with_verification,
    clean_text,
    create_chrome_driver,
    detect_access_block,
    dig,
    imdb_id,
    items,
    json_objects,
    minutes,
    number,
    save_block_diagnostics,
    validate_imdb_url,
)


def text_links(soup: BeautifulSoup, testid: str) -> list[str]:
    """Extract deduplicated non-empty anchor texts inside a `data-testid` container."""
    node = soup.select_one(f'[data-testid="{testid}"]')
    if node is None:
        return []
    return list(
        dict.fromkeys(
            text for anchor in node.select("a") if (text := anchor.get_text(" ", strip=True))
        )
    )


def people(value: Any) -> list[dict[str, str | None]]:
    """Extract deduplicated `{nconst, primary_name}` entries from JSON-LD Person objects."""
    result: list[dict[str, str | None]] = []
    for obj in items(value):
        if not isinstance(obj, dict) or obj.get("@type") != "Person":
            continue
        pid = imdb_id(obj.get("url") or obj.get("@id"), "nm")
        if pid and not any(person["nconst"] == pid for person in result):
            result.append({"nconst": pid, "primary_name": clean_text(obj.get("name"))})
    return result


def nd_locale(node: Any) -> str | None:
    """Read `<html lang=...>` surrounding the Next.js JSON script tag."""
    if node is None:
        return None
    html_root = node.find_parent("html")
    return html_root.get("lang") if html_root else None


def _texts(rows: Any, key: str = "text") -> list[str]:
    return list(
        dict.fromkeys(
            clean_text(row[key]) for row in items(rows) if isinstance(row, dict) and row.get(key)
        )
    )


def _extract_ld_movie(soup: BeautifulSoup, expected_id: str) -> dict[str, Any]:
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            data = json.loads(script.get_text())
        except (ValueError, TypeError):
            continue
        for obj in json_objects(data):
            if (
                "Movie" in items(obj.get("@type"))
                and imdb_id(obj.get("url") or obj.get("@id")) == expected_id
            ):
                return obj
    return {}


def _texts_by_group(
    groups: Any,
    labels: set[str],
) -> tuple[list[dict[str, str | None]], int | None]:
    out: list[dict[str, str | None]] = []
    total: int | None = None
    for grp in items(groups):
        if not isinstance(grp, dict) or str(dig(grp, "grouping", "text")).lower() not in labels:
            continue
        if grp.get("totalCredits") is not None:
            total = grp["totalCredits"] if total is None else max(total, grp["totalCredits"])
        for credit in items(grp.get("credits")):
            name_obj = dig(credit, "name") or {}
            pid = name_obj.get("id")
            if (
                isinstance(pid, str)
                and re.fullmatch(r"nm\d+", pid)
                and not any(entry["nconst"] == pid for entry in out)
            ):
                out.append(
                    {"nconst": pid, "primary_name": clean_text(dig(name_obj, "nameText", "text"))}
                )
    return out, total


def _extract_dom_writers(soup: BeautifulSoup) -> list[dict[str, str | None]]:
    writers: list[dict[str, str | None]] = []
    for block in soup.select('[data-testid="title-pc-principal-credit"]'):
        label = block.select_one(".ipc-metadata-list-item__label")
        if not label or label.get_text(" ", strip=True).lower() not in {"writer", "writers"}:
            continue
        for link in block.select('a[href*="/name/nm"]'):
            pid = imdb_id(link.get("href"), "nm")
            if pid and not any(entry["nconst"] == pid for entry in writers):
                writers.append({"nconst": pid, "primary_name": link.get_text(" ", strip=True)})
    return writers


def _extract_credits_from_next_data(
    above: dict[str, Any],
    main_col: dict[str, Any],
    soup: BeautifulSoup,
    ld_movie: dict[str, Any],
) -> tuple[
    list[dict[str, str | None]],
    list[dict[str, str | None]],
    list[dict[str, str | None]],
    int | None,
    int | None,
    int | None,
]:
    crew = main_col.get("crewV2") or above.get("principalCreditsV2")
    directors, director_total = _texts_by_group(crew, {"director", "directors"})
    writers, writer_total = _texts_by_group(crew, {"writer", "writers"})
    cast, cast_total = _texts_by_group(
        main_col.get("castV2") or above.get("castV2"),
        {"top cast", "cast", "stars"},
    )
    if not cast:
        cast, cast_total = _texts_by_group(above.get("principalCreditsV2"), {"stars", "cast"})
    directors = directors or people(ld_movie.get("director"))
    cast = cast or people(ld_movie.get("actor"))
    writers = writers or _extract_dom_writers(soup)
    return directors, writers, cast, director_total, writer_total, cast_total


def _parse_next_data_props(soup: BeautifulSoup, expected_id: str) -> tuple[Any, dict, dict, dict]:
    node = soup.select_one("#__NEXT_DATA__")
    page_props: dict[str, Any] = {}
    if node:
        try:
            page_props = dig(json.loads(node.get_text()), "props", "pageProps") or {}
        except (ValueError, TypeError):
            page_props = {}
    above = page_props.get("aboveTheFoldData") or {}
    main_col = page_props.get("mainColumnData") or {}
    for ident in (page_props.get("tconst"), above.get("id"), main_col.get("id")):
        if ident and ident != expected_id:
            raise ValueError("Title identity mismatch")
    return node, page_props, above, main_col


def _parse_release_date(
    rel_date: dict[str, Any], movie: dict[str, Any]
) -> tuple[str | None, int | None]:
    release_date = None
    for candidate in (
        (rel_date.get("year"), rel_date.get("month"), rel_date.get("day")),
        movie.get("datePublished"),
    ):
        try:
            release_date = (
                date(*candidate)
                if isinstance(candidate, tuple)
                else date.fromisoformat(str(candidate))
            ).isoformat()
            break
        except (ValueError, TypeError):
            pass
    year_fallback = int(release_date[:4]) if release_date else None
    return release_date, year_fallback


def _parse_rating_and_votes(
    above: dict[str, Any], movie: dict[str, Any]
) -> tuple[float | None, int | None]:
    rating = number(dig(above, "ratingsSummary", "aggregateRating"))
    if rating is None:
        rating = number(dig(movie, "aggregateRating", "ratingValue"))
    if rating is not None and not 1 <= rating <= 10:
        rating = None
    votes = number(dig(above, "ratingsSummary", "voteCount"), integer=True)
    if votes is None:
        votes = number(dig(movie, "aggregateRating", "ratingCount"), integer=True)
    return rating, (int(votes) if votes is not None else None)


def _extract_companies(main_col: dict[str, Any]) -> list[dict[str, Any]]:
    companies: list[dict[str, Any]] = []
    for edge in items(dig(main_col, "production", "edges")):
        company = dig(edge, "node", "company") or {}
        name = clean_text(dig(company, "companyText", "text"))
        if name:
            companies.append({"company_id": company.get("id"), "name": name})
    return companies


def parse_movie(
    html: str,
    expected_id: str,
    observed_at: str | None = None,
    *,
    observation_mode: Literal["live_selenium", "saved_html"] = "live_selenium",
) -> dict[str, Any]:
    """Parse IMDb title snapshot keeping `observed_at`, `parsed_at`, and `as_of_date` distinct."""
    detect_access_block(html)
    if not re.fullmatch(r"tt\d+", expected_id):
        raise ValueError("Invalid IMDb ID")
    soup = BeautifulSoup(html, "html.parser")
    movie = _extract_ld_movie(soup, expected_id)
    node, page_props, above, main_col = _parse_next_data_props(soup, expected_id)

    is_next_movie = (
        page_props.get("tconst") == expected_id and dig(above, "titleType", "id") == "movie"
    )
    if not movie and not is_next_movie:
        raise ValueError(f"Movie metadata missing or ID mismatch: {expected_id}")
    if dig(above, "titleType", "id") not in (None, "movie"):
        raise ValueError("Not a feature movie")

    directors, writers, cast, director_total, writer_total, cast_total = (
        _extract_credits_from_next_data(above, main_col, soup, movie)
    )
    rel_date = above.get("releaseDate") or main_col.get("releaseDate") or {}
    release_date, year_fallback = _parse_release_date(rel_date, movie)
    year = dig(above, "releaseYear", "year") or year_fallback
    seconds = number(dig(above, "runtime", "seconds"), integer=True)
    runtime = seconds // 60 if seconds is not None else minutes(movie.get("duration"))
    genres = _texts(dig(above, "genres", "genres")) or [
        clean_text(g)
        for v in items(movie.get("genre"))
        if isinstance(v, str)
        for g in v.split(",")
        if g.strip()
    ]

    countries_rows = dig(main_col, "countriesDetails", "countries") or dig(
        above, "countriesOfOrigin", "countries"
    )
    languages_rows = dig(main_col, "spokenLanguages", "spokenLanguages")
    companies = _extract_companies(main_col)
    budget = dig(main_col, "productionBudget", "budget") or {}
    amount, currency = number(budget.get("amount")), budget.get("currency")
    rating, votes = _parse_rating_and_votes(above, movie)
    keywords = _texts([dig(edge, "node") for edge in items(dig(above, "keywords", "edges"))])
    if not keywords and isinstance(movie.get("keywords"), str):
        keywords = [clean_text(k) for k in movie["keywords"].split(",") if k.strip()]

    now_iso = datetime.now(UTC).isoformat()
    effective_observed_at = (
        observed_at if observation_mode == "saved_html" else (observed_at or now_iso)
    )
    title = clean_text(
        dig(above, "titleText", "text") or movie.get("alternateName") or movie.get("name")
    )
    if not title:
        raise ValueError("Missing title")

    def money(*path: str) -> dict[str, Any] | None:
        val = dig(main_col, *path) or {}
        if not val:
            return None
        return {"amount": number(val.get("amount")), "currency": val.get("currency")}

    return {
        "tconst": expected_id,
        "primary_title": title,
        "original_title": clean_text(dig(above, "originalTitleText", "text") or movie.get("name")),
        "page_language": nd_locale(node),
        "title_type": dig(above, "titleType", "id") or "movie",
        "is_adult": above.get("isAdult"),
        "start_year": year,
        "release_date": release_date,
        "release_country": dig(rel_date, "country", "text"),
        "runtime_minutes": runtime,
        "genres": genres,
        "plot_summary": clean_text(
            dig(above, "plot", "plotText", "plainText") or movie.get("description")
        ),
        "age_rating": dig(above, "certificate", "rating") or movie.get("contentRating"),
        "average_rating": rating,
        "num_votes": votes,
        "directors": directors,
        "writers": writers,
        "cast": cast,
        "director_nconsts": [person["nconst"] for person in directors],
        "writer_nconsts": [person["nconst"] for person in writers],
        "cast_nconsts": [person["nconst"] for person in cast],
        "cast_total": cast_total,
        "cast_extracted": len(cast),
        "cast_complete": len(cast) == cast_total if cast_total is not None else None,
        "director_total": director_total,
        "writer_total": writer_total,
        "countries": _texts(countries_rows) or text_links(soup, "title-details-origin"),
        "country_codes": _texts(countries_rows, "id"),
        "languages": _texts(languages_rows) or text_links(soup, "title-details-languages"),
        "language_codes": _texts(languages_rows, "id"),
        "production_companies": (
            [comp["name"] for comp in companies] or text_links(soup, "title-details-companies")
        ),
        "production_company_details": companies,
        "budget_raw": f"{currency} {amount:,.0f}" if currency and amount is not None else None,
        "budget_amount": amount,
        "budget_currency": currency,
        "keywords": keywords,
        "keywords_total": dig(above, "keywords", "total"),
        "filming_locations": _texts(
            [dig(edge, "node") for edge in items(dig(main_col, "filmingLocations", "edges"))]
        ),
        "filming_locations_total": dig(main_col, "filmingLocations", "total"),
        "domestic_gross": money("lifetimeGross", "total"),
        "opening_weekend_gross": money("openingWeekendGross", "gross", "total"),
        "worldwide_gross": money("worldwideGross", "total"),
        "award_wins": dig(main_col, "wins", "total"),
        "award_nominations_excluding_wins": dig(main_col, "nominationsExcludeWins", "total"),
        "data_source": "imdb_web",
        "observation_mode": observation_mode,
        "observed_at": effective_observed_at,
        "parsed_at": now_iso,
        "as_of_date": effective_observed_at[:10] if effective_observed_at else None,
        "supports_as_of": False,
        "url": f"https://www.imdb.com/title/{expected_id}/",
    }


def seed_ids(path: Path) -> list[str]:
    """Read deduplicated IMDb IDs (`tt...`) from a TXT or CSV seed file."""
    with path.open(encoding="utf-8-sig", newline="") as fh:
        if path.suffix.lower() == ".csv":
            values = (
                row.get("tconst") or row.get("imdb_id") or row.get("url")
                for row in csv.DictReader(fh)
            )
            return list(dict.fromkeys(pid for value in values if (pid := imdb_id(value))))
        return list(dict.fromkeys(pid for value in fh if (pid := imdb_id(value))))


def append_record(path: Path, record: dict[str, Any]) -> None:
    """Append one parsed JSON record line and flush immediately for checkpoint durability."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        fh.flush()


def load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL checkpoint records with explicit line-number validation errors."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Corrupted JSONL checkpoint at {path}:{line_no}: {exc}") from exc
            if not isinstance(parsed, dict) or not parsed.get("tconst"):
                raise ValueError(f"Missing 'tconst' in checkpoint record at {path}:{line_no}")
            records.append(parsed)
    return records


def existing_ids(path: Path) -> set[str]:
    """Return the set of IMDb IDs already checkpointed in JSONL output."""
    return {str(record["tconst"]) for record in load_jsonl_records(path)}


def _build_selenium_driver(
    driver_factory: Any,
    *,
    headless: bool = False,
) -> tuple[Any, type[Exception], bool]:
    return create_chrome_driver(driver_factory, headless=headless)


def _collect_single_title(
    driver: Any,
    pid: str,
    timeout_exc: type[Exception],
    is_mock: bool,
    *,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    url = f"https://www.imdb.com/title/{pid}/"
    driver.get(url)
    record = capture_page_with_verification(
        driver,
        target_url=url,
        css_selectors=("script#__NEXT_DATA__", "h1"),
        timeout=30,
        timeout_exc=timeout_exc,
        is_mock=is_mock,
        interactive_verification=interactive_verification,
        validator=lambda html: parse_movie(html, pid, observation_mode="live_selenium"),
        prompt_fn=prompt_fn,
    )
    validate_imdb_url(driver.current_url)
    return dict(record)


def _detail_state_path(output: Path) -> Path:
    return output.with_suffix(".state.json")


def _load_detail_state(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"status_by_id": {}, "failures": {}, "updated_at": None}
    state = dict(json.loads(path.read_text(encoding="utf-8")))
    # Recover any orphaned 'processing' status after unexpected termination -> 'pending'
    status_by_id = state.setdefault("status_by_id", {})
    for pid, status in list(status_by_id.items()):
        if status == "processing":
            status_by_id[pid] = "pending"
    return state


def _save_detail_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(UTC).isoformat()
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(path)


def _collect_with_retry(
    driver: Any,
    pid: str,
    timeout_exc: type[Exception],
    is_mock: bool,
    *,
    max_retries: int,
    retry_delay: float,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return _collect_single_title(
                driver,
                pid,
                timeout_exc,
                is_mock,
                interactive_verification=interactive_verification,
                prompt_fn=prompt_fn,
            )
        except AccessBlockedError:
            raise
        except (PageLoadError, timeout_exc, ValueError, OSError) as exc:
            last_exc = exc
            if attempt < max_retries and retry_delay > 0:
                time.sleep(retry_delay)
    assert last_exc is not None
    raise last_exc


def _summarize_detail_statuses(
    deduped_ids: list[str],
    state: dict[str, Any],
    done: set[str],
) -> dict[str, int]:
    status_by_id = state.get("status_by_id", {})
    counts = {"completed": 0, "pending": 0, "failed": 0, "blocked": 0}
    for pid in deduped_ids:
        if pid in done and status_by_id.get(pid) != "failed":
            counts["completed"] += 1
        else:
            st = status_by_id.get(pid, "pending")
            counts[st if st in counts else "pending"] += 1
    return counts


def _record_detail_success(
    *,
    idx: int,
    target_total: int,
    all_pending_total: int,
    pid: str,
    record: dict[str, Any],
    output: Path,
    done: set[str],
    status_by_id: dict[str, str],
    failures: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
    started_at: float,
) -> None:
    append_record(output, record)
    done.add(pid)
    status_by_id[pid] = "completed"
    failures.pop(pid, None)
    stats["collected"] += 1
    stats["remaining_pending"] = max(0, all_pending_total - stats["collected"] - stats["failed"])
    _save_detail_state(state_path, state)
    elapsed = max(time.monotonic() - started_at, 1e-6)
    rate = (stats["collected"] + stats["failed"]) / elapsed
    eta_s = (
        f"~{stats['remaining_pending'] / rate:.0f}s (estimate)"
        if rate > 0 and stats["remaining_pending"] > 0
        else "n/a"
    )
    print(
        f"[{idx}/{target_total}] {pid}: {record['primary_title']} | "
        f"ok={stats['collected']} fail={stats['failed']} "
        f"rem={stats['remaining_pending']} rate={rate:.2f}/s eta={eta_s}"
    )


def _record_detail_verification_abort(
    *,
    exc: Exception,
    pid: str,
    status_by_id: dict[str, str],
    stats: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
) -> bool:
    status_by_id[pid] = "pending"
    stats["stopped_reason"] = f"verification_aborted:{exc}"
    _save_detail_state(state_path, state)
    print(f"VERIFICATION ABORTED at {pid}; checkpoint safely saved.")
    return True


def _handle_detail_exception(
    *,
    exc: Exception,
    driver: Any,
    pid: str,
    idx: int,
    target_total: int,
    all_pending_total: int,
    max_retries: int,
    stop_on_failure: bool,
    output: Path,
    block_diag_dir: Path | None,
    status_by_id: dict[str, str],
    failures: dict[str, dict[str, Any]],
    stats: dict[str, Any],
    state: dict[str, Any],
    state_path: Path,
    started_at: float,
) -> bool:
    """Return True if loop must break (blocked/fatal), False to continue to next pending ID."""
    if isinstance(exc, VerificationAbortedError):
        return _record_detail_verification_abort(
            exc=exc,
            pid=pid,
            status_by_id=status_by_id,
            stats=stats,
            state=state,
            state_path=state_path,
        )
    if isinstance(exc, AccessBlockedError):
        diag_dir = block_diag_dir or (output.parent / "block_diagnostics")
        diag = save_block_diagnostics(
            driver,
            diag_dir,
            prefix=f"detail_{pid}",
            exc=exc,
            url=f"https://www.imdb.com/title/{pid}/",
        )
        status_by_id[pid] = "blocked"
        failures[pid] = {"status": "blocked", "error": str(exc), "diagnostics": diag}
        stats["blocked"] += 1
        stats["blocked_ids"].append(pid)
        stats["block_diagnostics"] = diag
        stats["stopped_reason"] = f"blocked:{exc}"
        _save_detail_state(state_path, state)
        print(f"BLOCKED at {pid}: {exc} (diag={diag.get('blocked_html_path')})")
        return True

    status_by_id[pid] = "failed"
    failures[pid] = {"status": "failed", "error": str(exc), "attempts": max_retries + 1}
    stats["failed"] += 1
    stats["failed_ids"].append(pid)
    stats["remaining_pending"] = max(0, all_pending_total - stats["collected"] - stats["failed"])
    _save_detail_state(state_path, state)
    print(
        f"[{idx}/{target_total}] FAILED {pid}: {exc} "
        f"(ok={stats['collected']} fail={stats['failed']} "
        f"elapsed={time.monotonic() - started_at:.1f}s)"
    )
    if stop_on_failure:
        stats["stopped_reason"] = str(exc)
        return True
    return False


def collect(
    ids: list[str],
    output: Path,
    delay: float,
    *,
    limit: int | None = None,
    update_existing: bool = False,
    max_retries: int = 2,
    retry_delay: float = 1.0,
    stop_on_failure: bool = False,
    headless: bool = False,
    interactive_verification: bool = False,
    block_diag_dir: Path | None = None,
    driver_factory: Any = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Collect detail pages via authorized Selenium with resume, status tracking & bounded retry."""
    assert_visible_for_interactive(interactive_verification, headless)
    if limit is not None and limit <= 0:
        raise ValueError(f"limit must be > 0 or None, got {limit}")
    if max_retries < 0 or max_retries > 5:
        raise ValueError(f"max_retries must be in [0, 5], got {max_retries}")

    started_at = time.monotonic()
    deduped_ids = list(dict.fromkeys(ids))
    done = existing_ids(output)
    state_path = _detail_state_path(output)
    state = _load_detail_state(state_path)
    status_by_id: dict[str, str] = state.setdefault("status_by_id", {})
    failures: dict[str, dict[str, Any]] = state.setdefault("failures", {})
    for pid in done:
        status_by_id.setdefault(pid, "completed")

    all_pending = (
        list(deduped_ids) if update_existing else [p for p in deduped_ids if p not in done]
    )
    target_batch = all_pending[:limit] if limit is not None else all_pending
    stats: dict[str, Any] = {
        "total_input": len(deduped_ids),
        "skipped_existing": 0 if update_existing else len(deduped_ids) - len(all_pending),
        "pending_before_run": len(all_pending),
        "batch_target": len(target_batch),
        "collected": 0,
        "failed": 0,
        "blocked": 0,
        "failed_ids": [],
        "blocked_ids": [],
        "remaining_pending": len(all_pending),
        "stopped_reason": None,
        "elapsed_seconds": 0.0,
        "output_path": str(output),
        "state_path": str(state_path),
    }
    if not target_batch:
        stats["status_counts"] = _summarize_detail_statuses(deduped_ids, state, done)
        print("No pending IDs")
        return stats

    driver, timeout_exc, is_mock = _build_selenium_driver(driver_factory, headless=headless)
    try:
        for idx, pid in enumerate(target_batch, start=1):
            status_by_id[pid] = "processing"
            _save_detail_state(state_path, state)
            try:
                record = _collect_with_retry(
                    driver,
                    pid,
                    timeout_exc,
                    is_mock,
                    max_retries=max_retries,
                    retry_delay=retry_delay,
                    interactive_verification=interactive_verification,
                    prompt_fn=prompt_fn,
                )
            except KeyboardInterrupt:
                status_by_id[pid] = "pending"
                stats["stopped_reason"] = "interrupted_ctrl_c"
                _save_detail_state(state_path, state)
                print(f"INTERRUPTED (Ctrl+C) at {pid}; checkpoint safely saved.")
                break
            except (AccessBlockedError, PageLoadError, timeout_exc, ValueError, OSError) as exc:
                if _handle_detail_exception(
                    exc=exc,
                    driver=driver,
                    pid=pid,
                    idx=idx,
                    target_total=len(target_batch),
                    all_pending_total=len(all_pending),
                    max_retries=max_retries,
                    stop_on_failure=stop_on_failure,
                    output=output,
                    block_diag_dir=block_diag_dir,
                    status_by_id=status_by_id,
                    failures=failures,
                    stats=stats,
                    state=state,
                    state_path=state_path,
                    started_at=started_at,
                ):
                    break
                continue

            _record_detail_success(
                idx=idx,
                target_total=len(target_batch),
                all_pending_total=len(all_pending),
                pid=pid,
                record=record,
                output=output,
                done=done,
                status_by_id=status_by_id,
                failures=failures,
                stats=stats,
                state=state,
                state_path=state_path,
                started_at=started_at,
            )
            if idx < len(target_batch) and delay > 0:
                time.sleep(delay)
    finally:
        driver.quit()

    stats["elapsed_seconds"] = round(time.monotonic() - started_at, 3)
    stats["status_counts"] = _summarize_detail_statuses(deduped_ids, state, done)
    _save_detail_state(state_path, state)
    return stats


def _run_offline_detail_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if not args.id or args.ids:
        parser.error("Offline mode requires --html and --id only")
    rec = parse_movie(
        args.html.read_text(encoding="utf-8"),
        args.id,
        observed_at=args.observed_at,
        observation_mode="saved_html",
    )
    rendered = json.dumps(rec, ensure_ascii=False, indent=2)
    if args.offline_out:
        args.offline_out.parent.mkdir(parents=True, exist_ok=True)
        args.offline_out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _resolve_cli_detail_ids(parser: argparse.ArgumentParser, args: argparse.Namespace) -> list[str]:
    if args.ids:
        ids = seed_ids(args.ids)
    else:
        clean = imdb_id(args.id)
        if not clean:
            parser.error(f"Invalid IMDb ID: {args.id!r}")
        ids = [clean]
    if not ids:
        parser.error("No valid IMDb IDs in input")
    return ids


def main() -> None:
    """CLI entrypoint for offline HTML detail parsing or authorized Selenium collection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ids", type=Path, help="TXT or CSV of movie IDs")
    parser.add_argument("--html", type=Path, help="Offline saved title HTML")
    parser.add_argument("--id", help="Single tt ID (offline HTML verification or live crawl)")
    parser.add_argument(
        "--observed-at",
        help="Optional ISO timestamp when saved HTML was actually captured (omit if unknown)",
    )
    parser.add_argument("--offline-out", type=Path, help="Optional separate offline JSON output")
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSONL (defaults isolate pilot vs full under data/raw/imdb_web/<mode>/)",
    )
    parser.add_argument("--mode", choices=("pilot", "full"), default="pilot")
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap on PENDING IDs to fetch (default: 5 in pilot mode, unlimited in full mode)",
    )
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--update-existing", action="store_true")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--interactive-verification",
        action="store_true",
        help="Keep visible Chrome open on CAPTCHA/challenge so user can verify or abort safely",
    )
    parser.add_argument(
        "--authorized",
        action="store_true",
        help="Confirm permission for automated access",
    )
    args = parser.parse_args()
    if args.html:
        _run_offline_detail_cli(parser, args)
        return
    if not args.authorized or (not args.ids and not args.id):
        parser.error(
            "Live mode requires (--ids or --id) and permission confirmed with --authorized"
        )
    effective_limit = 5 if (args.mode == "pilot" and args.limit is None) else args.limit
    if effective_limit is not None and effective_limit <= 0:
        parser.error("--limit must be positive")
    if args.delay < 3.0:
        parser.error("Use delay >= 3 seconds")
    if args.interactive_verification and args.headless:
        parser.error("Cannot combine --interactive-verification with --headless")
    ids = _resolve_cli_detail_ids(parser, args)
    out_path = args.out or (Path("data/raw/imdb_web") / args.mode / "detail_v2.jsonl")
    summary = collect(
        ids,
        out_path,
        args.delay,
        limit=effective_limit,
        update_existing=args.update_existing,
        max_retries=args.max_retries,
        headless=args.headless,
        interactive_verification=args.interactive_verification,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
