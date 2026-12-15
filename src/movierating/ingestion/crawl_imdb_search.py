"""IMDb Advanced Title Search discovery (stratified sampling, per-stratum resume, anti-bias) - TV1.

IMPORTANT HONESTY & READINESS NOTES:
- Offline parsing of `#__NEXT_DATA__`, JSON-LD `ItemList`, empty results, and duplicate-page
  detection has been tested against synthetic/representative HTML fixtures.
- Live `/search/title/` DOM & pagination behavior (specifically whether `start=` advances results
  or whether IMDb renders client-side "See more" pagination) has NOT yet been verified against an
  authorized saved `/search/title/` HTML snapshot from IMDb.
- Default `url_start` mode detects duplicate consecutive pages (`duplicate_page`) fail-closed and
  stops advancing a stratum immediately rather than assuming `start=` works blindly.
"""

import argparse
import csv
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlencode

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
    extract_next_data_props,
    imdb_id,
    items,
    json_objects,
    minutes,
    number,
    resolve_interactive_challenge,
    save_block_diagnostics,
    validate_imdb_url,
)

IMDB_ADVANCED_SEARCH_URL = "https://www.imdb.com/search/title/"

# Provisional stratified rating bands; cohort scope (min/max year & min_votes) remains configurable.
DEFAULT_RATING_STRATA: tuple[tuple[float, float], ...] = (
    (1.0, 4.9),
    (5.0, 6.4),
    (6.5, 7.4),
    (7.5, 10.0),
)

_EMPTY_SEARCH_MARKERS: tuple[str, ...] = (
    "no results found",
    "0 results",
    "no titles matched",
)


class SearchParserError(ValueError):
    """Raised when an unblocked search page lacks recognizable results or empty-state markers."""


class CheckpointConfigMismatchError(ValueError):
    """Raised when resuming a search checkpoint with incompatible cohort/query settings."""


@dataclass(frozen=True)
class SearchQueryConfig:
    """Configurable Advanced Title Search filters for representative cohort discovery."""

    title_type: str = "feature"
    min_year: int = 2015
    max_year: int = 2025
    min_votes: int | None = 100
    min_rating: float | None = None
    max_rating: float | None = None
    sort: str = "num_votes,desc"
    genres: tuple[str, ...] = ()
    exclude_adult: bool = True
    count: int = 50
    label: str = "default"


def build_advanced_search_url(config: SearchQueryConfig, *, start: int = 1) -> str:
    """Build a deterministic IMDb Advanced Title Search URL from filter settings."""
    if config.min_year > config.max_year:
        raise ValueError(f"min_year ({config.min_year}) must be <= max_year ({config.max_year})")
    if config.min_votes is not None and config.min_votes < 0:
        raise ValueError(f"min_votes must be >= 0, got {config.min_votes}")
    if config.count <= 0:
        raise ValueError(f"count must be > 0, got {config.count}")
    if start <= 0:
        raise ValueError(f"start must be >= 1, got {start}")

    params: list[tuple[str, str]] = [
        ("title_type", config.title_type),
        ("release_date", f"{config.min_year}-01-01,{config.max_year}-12-31"),
    ]
    if config.exclude_adult:
        params.append(("adult", "exclude"))
    if config.min_votes is not None:
        params.append(("num_votes", f"{config.min_votes},"))
    params.extend([("sort", config.sort), ("count", str(config.count))])
    if config.min_rating is not None or config.max_rating is not None:
        low = "" if config.min_rating is None else f"{config.min_rating:.1f}"
        high = "" if config.max_rating is None else f"{config.max_rating:.1f}"
        params.append(("user_rating", f"{low},{high}"))
    if config.genres:
        params.append(("genres", ",".join(config.genres)))
    if start > 1:
        params.append(("start", str(start)))
    return f"{IMDB_ADVANCED_SEARCH_URL}?{urlencode(params)}"


def build_stratified_search_plans(
    *,
    min_year: int = 2015,
    max_year: int = 2025,
    min_votes: int | None = 100,
    rating_strata: tuple[tuple[float, float], ...] = DEFAULT_RATING_STRATA,
    sort: str = "num_votes,desc",
    count: int = 50,
    per_year: bool = True,
    exclude_adult: bool = True,
) -> list[SearchQueryConfig]:
    """Build stratified queries across years & rating bands to prevent Top-250 selection bias."""
    if min_year > max_year:
        raise ValueError(f"min_year ({min_year}) must be <= max_year ({max_year})")
    year_ranges = (
        [(year, year) for year in range(min_year, max_year + 1)]
        if per_year
        else [(min_year, max_year)]
    )
    plans: list[SearchQueryConfig] = []
    for y_start, y_end in year_ranges:
        for r_low, r_high in rating_strata:
            plans.append(
                SearchQueryConfig(
                    min_year=y_start,
                    max_year=y_end,
                    min_votes=min_votes,
                    min_rating=r_low,
                    max_rating=r_high,
                    sort=sort,
                    exclude_adult=exclude_adult,
                    count=count,
                    label=f"y{y_start}_{y_end}_r{r_low:.1f}_{r_high:.1f}",
                )
            )
    return plans


def build_full_discovery_plans(
    *,
    min_year: int = 2015,
    max_year: int = 2025,
    title_type: str = "feature",
    exclude_adult: bool = True,
    min_votes: int | None = None,
    sort: str = "moviemeter,asc",
    count: int = 50,
    per_year: bool = True,
) -> list[SearchQueryConfig]:
    """Build unfiltered per-year feature-film discovery plans (no rating/vote exclusions)."""
    if min_year > max_year:
        raise ValueError(f"min_year ({min_year}) must be <= max_year ({max_year})")
    year_ranges = (
        [(year, year) for year in range(min_year, max_year + 1)]
        if per_year
        else [(min_year, max_year)]
    )
    return [
        SearchQueryConfig(
            title_type=title_type,
            min_year=y_start,
            max_year=y_end,
            min_votes=min_votes,
            min_rating=None,
            max_rating=None,
            sort=sort,
            exclude_adult=exclude_adult,
            count=count,
            label=f"full_y{y_start}" if y_start == y_end else f"full_y{y_start}_{y_end}",
        )
        for y_start, y_end in year_ranges
    ]


def _iter_next_data_title_nodes(node: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        title_id = node.get("titleId") or node.get("id")
        if isinstance(title_id, str) and imdb_id(title_id) == title_id:
            if any(
                key in node
                for key in (
                    "titleText",
                    "originalTitleText",
                    "primaryTitle",
                    "ratingsSummary",
                    "ratingSummary",
                )
            ):
                found.append(node)
                return found
        for child in node.values():
            found.extend(_iter_next_data_title_nodes(child))
    elif isinstance(node, list):
        for elem in node:
            found.extend(_iter_next_data_title_nodes(elem))
    return found


def _has_explicit_empty_search_state(soup: BeautifulSoup, next_props: dict[str, Any]) -> bool:
    if next_props:
        for key in ("searchResults", "advancedTitleSearch", "results"):
            block = next_props.get(key)
            if isinstance(block, dict):
                title_res = block.get("titleResults") or {}
                edges = title_res.get("edges")
                list_items = title_res.get("titleListItems")
                if isinstance(edges, list) and len(edges) == 0 and not list_items:
                    if title_res.get("total") in (None, 0):
                        return True
                if isinstance(list_items, list) and len(list_items) == 0:
                    return True
                if block.get("total") == 0 or title_res.get("total") == 0:
                    return True
    text_lower = soup.get_text(" ", strip=True).lower()
    return any(marker in text_lower for marker in _EMPTY_SEARCH_MARKERS)


def _parse_runtime_seconds_or_minutes(node: dict[str, Any]) -> int | None:
    """Normalize dict seconds, scalar int/float seconds, or `runtimeMinutes` into minutes."""
    for field in ("runtime", "originalRuntime"):
        val = node.get(field)
        if isinstance(val, dict) and isinstance(val.get("seconds"), (int, float)):
            sec = int(val["seconds"])
            if sec > 0:
                return sec // 60
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            return int(val) // 60
    return number(node.get("runtimeMinutes"), integer=True)


def _parse_vote_count_display(
    raw_text: str | None,
) -> tuple[int | None, int | None, str | None, str]:
    """Return `(exact_votes, estimated_votes, display_text, precision)` without conflating units."""
    clean = re.sub(r"[\s()]+", "", str(raw_text or "")).strip()
    if not clean:
        return None, None, None, "unavailable"
    if re.fullmatch(r"[\d,]+", clean):
        exact = int(clean.replace(",", ""))
        return exact, None, clean, "exact"
    abbr = re.fullmatch(r"([\d.]+)\s*([kmbKMB])", clean)
    if abbr:
        mult = {"k": 1_000, "m": 1_000_000, "b": 1_000_000_000}[abbr.group(2).lower()]
        return None, int(round(float(abbr.group(1)) * mult)), clean, "abbreviated"
    return None, None, clean, "unavailable"


def _row_from_next_node(
    node: dict[str, Any],
    *,
    observed_at: str | None,
    parsed_at: str,
    observation_mode: str,
) -> dict[str, Any] | None:
    pid = imdb_id(node.get("titleId") or node.get("id"))
    if not pid:
        return None
    title_text = node.get("titleText")
    title = (
        clean_text(title_text.get("text"))
        if isinstance(title_text, dict)
        else clean_text(title_text or node.get("primaryTitle"))
    )
    if not title:
        return None

    orig_obj = node.get("originalTitleText")
    original_title = (
        clean_text(orig_obj.get("text")) if isinstance(orig_obj, dict) else clean_text(orig_obj)
    )
    rel_year = node.get("releaseYear")
    start_year = rel_year.get("year") if isinstance(rel_year, dict) else rel_year
    ratings = node.get("ratingsSummary") or node.get("ratingSummary") or {}
    avg_rating = number(ratings.get("aggregateRating"))
    if avg_rating is not None and not 1.0 <= avg_rating <= 10.0:
        avg_rating = None

    exact_votes = number(ratings.get("voteCount"), integer=True)
    raw_genres = node.get("genres")
    if isinstance(raw_genres, dict):
        genres = [
            clean_text(g.get("text") or g.get("id"))
            for g in items(raw_genres.get("genres"))
            if isinstance(g, dict) and (g.get("text") or g.get("id"))
        ]
    elif isinstance(raw_genres, list):
        genres = [clean_text(g) for g in raw_genres if isinstance(g, str) and g.strip()]
    else:
        genres = []

    plot_obj = node.get("plot")
    plot_text = (
        clean_text((plot_obj.get("plotText") or {}).get("plainText"))
        if isinstance(plot_obj, dict)
        else clean_text(node.get("plot"))
    )
    cert_obj = node.get("certificate")
    age_rating = (
        clean_text(cert_obj.get("rating")) if isinstance(cert_obj, dict) else clean_text(cert_obj)
    )

    return {
        "tconst": pid,
        "primary_title": title,
        "original_title": original_title,
        "start_year": number(start_year, integer=True),
        "runtime_minutes": _parse_runtime_seconds_or_minutes(node),
        "genres": ", ".join(genres) or None,
        "average_rating": avg_rating,
        "num_votes": exact_votes,
        "num_votes_estimated": None,
        "num_votes_display": None,
        "num_votes_precision": "exact" if exact_votes is not None else "unavailable",
        "age_rating": age_rating,
        "plot_summary": plot_text,
        "url": f"https://www.imdb.com/title/{pid}/",
        "parser_mode": "next_data",
        "data_source": "imdb_web",
        "observation_mode": observation_mode,
        "observed_at": observed_at,
        "parsed_at": parsed_at,
    }


def _parse_itemlist_ld(
    soup: BeautifulSoup,
    *,
    observed_at: str | None,
    parsed_at: str,
    observation_mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            payload = json.loads(script.get_text())
        except (ValueError, TypeError):
            continue
        for obj in json_objects(payload):
            if obj.get("@type") != "ItemList":
                continue
            for elem in items(obj.get("itemListElement")):
                item_obj = elem.get("item") if isinstance(elem, dict) else None
                if not isinstance(item_obj, dict):
                    item_obj = elem if isinstance(elem, dict) else None
                if not item_obj:
                    continue
                pid = imdb_id(item_obj.get("url") or item_obj.get("@id"))
                title = clean_text(item_obj.get("name"))
                if not pid or not title or pid in seen:
                    continue
                seen.add(pid)
                agg = item_obj.get("aggregateRating") or {}
                avg_rating = number(agg.get("ratingValue"))
                if avg_rating is not None and not 1.0 <= avg_rating <= 10.0:
                    avg_rating = None
                raw_genres = [
                    clean_text(g)
                    for g in items(item_obj.get("genre"))
                    if isinstance(g, str) and g.strip()
                ]
                rows.append(
                    {
                        "tconst": pid,
                        "primary_title": title,
                        "start_year": None,
                        "runtime_minutes": minutes(item_obj.get("duration")),
                        "genres": ", ".join(raw_genres) or None,
                        "average_rating": avg_rating,
                        "num_votes": number(agg.get("ratingCount"), integer=True),
                        "plot_summary": clean_text(item_obj.get("description")),
                        "url": f"https://www.imdb.com/title/{pid}/",
                        "parser_mode": "json_ld",
                        "data_source": "imdb_web",
                        "observation_mode": observation_mode,
                        "observed_at": observed_at,
                        "parsed_at": parsed_at,
                    }
                )
    return rows


def _parse_card_metadata_items(card: BeautifulSoup) -> tuple[int | None, int | None, str | None]:
    start_year: int | None = None
    runtime_mins: int | None = None
    age_rating: str | None = None
    meta_nodes = card.select(
        ".dli-title-metadata li.ipc-inline-list__item, "
        ".dli-title-metadata span.dli-title-metadata-item"
    )
    for node in meta_nodes:
        token = clean_text(node.get_text(" ", strip=True))
        if not token:
            continue
        if start_year is None and re.fullmatch(r"\d{4}", token):
            yr = int(token)
            if 1888 <= yr <= 2100:
                start_year = yr
                continue
        if runtime_mins is None and (parsed_min := minutes(token)) is not None:
            runtime_mins = parsed_min
            continue
        if age_rating is None:
            age_rating = token
    return start_year, runtime_mins, age_rating


def _parse_rendered_search_cards(
    soup: BeautifulSoup,
    *,
    observed_at: str | None,
    parsed_at: str,
    observation_mode: str,
) -> list[dict[str, Any]]:
    """Extract movie rows strictly from rendered `li.ipc-metadata-list-summary-item` cards."""
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for card in soup.select("li.ipc-metadata-list-summary-item"):
        anchor = card.select_one('a.ipc-title-link-wrapper[href*="/title/tt"]') or card.select_one(
            'a[href*="/title/tt"]'
        )
        if anchor is None:
            continue
        pid = imdb_id(anchor.get("href"))
        raw_title = clean_text(anchor.get_text(" ", strip=True)) or ""
        title = re.sub(r"^\d+\.\s*", "", raw_title).strip()
        if not pid or not title or pid in seen:
            continue
        seen.add(pid)

        start_year, runtime_mins, age_rating = _parse_card_metadata_items(card)
        rating_node = card.select_one("span.ipc-rating-star--rating")
        avg_rating = number(rating_node.get_text(" ", strip=True)) if rating_node else None
        if avg_rating is not None and not 1.0 <= avg_rating <= 10.0:
            avg_rating = None

        vote_node = card.select_one("span.ipc-rating-star--voteCount")
        exact_v, est_v, disp_v, prec_v = _parse_vote_count_display(
            vote_node.get_text(" ", strip=True) if vote_node else None
        )
        plot_node = card.select_one(".ipc-html-content-inner-div")
        plot_text = clean_text(plot_node.get_text(" ", strip=True)) if plot_node else None

        rows.append(
            {
                "tconst": pid,
                "primary_title": title,
                "original_title": None,
                "start_year": start_year,
                "runtime_minutes": runtime_mins,
                "genres": None,
                "average_rating": avg_rating,
                "num_votes": exact_v,
                "num_votes_estimated": est_v,
                "num_votes_display": disp_v,
                "num_votes_precision": prec_v,
                "age_rating": age_rating,
                "plot_summary": plot_text,
                "url": f"https://www.imdb.com/title/{pid}/",
                "parser_mode": "dom_card",
                "data_source": "imdb_web",
                "observation_mode": observation_mode,
                "observed_at": observed_at,
                "parsed_at": parsed_at,
            }
        )
    return rows


def _merge_single_row(next_row: dict[str, Any], dom_row: dict[str, Any]) -> dict[str, Any]:
    combined = dict(next_row)
    for key in ("start_year", "runtime_minutes", "average_rating", "plot_summary", "age_rating"):
        if combined.get(key) is None and dom_row.get(key) is not None:
            combined[key] = dom_row[key]
    if dom_row.get("num_votes_display"):
        combined["num_votes_display"] = dom_row["num_votes_display"]
    if combined.get("num_votes") is not None:
        combined["num_votes_precision"] = "exact"
    elif dom_row.get("num_votes_precision") != "unavailable":
        combined["num_votes"] = dom_row.get("num_votes")
        combined["num_votes_estimated"] = dom_row.get("num_votes_estimated")
        combined["num_votes_precision"] = dom_row.get("num_votes_precision")
    combined["parser_mode"] = "next_data+dom_card"
    return combined


def _merge_next_and_dom_rows(
    next_rows: list[dict[str, Any]],
    dom_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge `__NEXT_DATA__` structured records with cumulative rendered DOM cards by `tconst`."""
    if not dom_rows:
        return next_rows
    if not next_rows:
        return dom_rows

    next_by_id = {row["tconst"]: row for row in next_rows}
    merged: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for dom_row in dom_rows:
        pid = dom_row["tconst"]
        used_ids.add(pid)
        merged.append(_merge_single_row(next_by_id[pid], dom_row) if pid in next_by_id else dom_row)

    for next_row in next_rows:
        if next_row["tconst"] not in used_ids:
            merged.append(next_row)
    return merged


def _extract_expected_total_results(soup: BeautifulSoup, next_props: dict[str, Any]) -> int | None:
    if next_props:
        for key in ("searchResults", "advancedTitleSearch", "results"):
            block = next_props.get(key)
            if isinstance(block, dict):
                total = dig_total(block)
                if total is not None:
                    return total
    range_match = re.search(r"\b\d+\s*-\s*\d+\s+of\s+([\d,]+)\b", soup.get_text(" ", strip=True))
    if range_match:
        return number(range_match.group(1), integer=True)
    return None


def dig_total(block: dict[str, Any]) -> int | None:
    title_res = block.get("titleResults")
    if isinstance(title_res, dict) and isinstance(title_res.get("total"), int):
        return int(title_res["total"])
    if isinstance(block.get("total"), int):
        return int(block["total"])
    return None


def _parse_anchor_fallback(
    soup: BeautifulSoup,
    *,
    observed_at: str | None,
    parsed_at: str,
    observation_mode: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for anchor in soup.select('a[href*="/title/tt"]'):
        pid = imdb_id(anchor.get("href"))
        title = clean_text(anchor.get_text(" ", strip=True))
        if not pid or not title or pid in seen:
            continue
        seen.add(pid)
        rows.append(
            {
                "tconst": pid,
                "primary_title": title,
                "original_title": None,
                "start_year": None,
                "runtime_minutes": None,
                "genres": None,
                "average_rating": None,
                "num_votes": None,
                "num_votes_estimated": None,
                "num_votes_display": None,
                "num_votes_precision": "unavailable",
                "age_rating": None,
                "plot_summary": None,
                "url": f"https://www.imdb.com/title/{pid}/",
                "parser_mode": "anchor_fallback",
                "data_source": "imdb_web",
                "observation_mode": observation_mode,
                "observed_at": observed_at,
                "parsed_at": parsed_at,
            }
        )
    return rows


def _collect_unique_rows(
    candidates: list[dict[str, Any]],
    seen: set[str],
    stratum_label: str | None,
) -> list[dict[str, Any]]:
    added: list[dict[str, Any]] = []
    for row in candidates:
        pid = row["tconst"]
        if pid in seen:
            continue
        seen.add(pid)
        if stratum_label:
            row["search_stratum"] = stratum_label
        added.append(row)
    return added


def parse_search_page(
    html: str,
    *,
    observed_at: str | None = None,
    stratum_label: str | None = None,
    observation_mode: Literal["live_selenium", "saved_html"] = "live_selenium",
) -> dict[str, Any]:
    """Parse search HTML merging `__NEXT_DATA__` + rendered cards cleanly (`ok`/`zero_results`)."""
    detect_access_block(html)
    soup = BeautifulSoup(html, "html.parser")
    parsed_at = datetime.now(UTC).isoformat()
    effective_observed = (
        observed_at if observation_mode == "saved_html" else (observed_at or parsed_at)
    )
    meta_kw = {
        "observed_at": effective_observed,
        "parsed_at": parsed_at,
        "observation_mode": observation_mode,
    }

    next_props = extract_next_data_props(soup)
    next_rows = (
        [
            row
            for node in _iter_next_data_title_nodes(next_props)
            if (row := _row_from_next_node(node, **meta_kw)) is not None
        ]
        if next_props
        else []
    )
    dom_rows = _parse_rendered_search_cards(soup, **meta_kw)

    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    if next_rows or dom_rows:
        merged = _merge_next_and_dom_rows(next_rows, dom_rows)
        rows.extend(_collect_unique_rows(merged, seen, stratum_label))
    if not rows:
        rows.extend(_collect_unique_rows(_parse_itemlist_ld(soup, **meta_kw), seen, stratum_label))
    if not rows:
        rows.extend(
            _collect_unique_rows(_parse_anchor_fallback(soup, **meta_kw), seen, stratum_label)
        )

    expected_total = _extract_expected_total_results(soup, next_props)
    has_load_more = bool(soup.select_one("button.ipc-see-more__button"))

    if rows:
        return {
            "status": "ok",
            "rows": rows,
            "page_tconsts": [r["tconst"] for r in rows],
            "parser_mode": rows[0]["parser_mode"],
            "embedded_json_count": len(next_rows),
            "rendered_result_count": len(dom_rows) if dom_rows else len(rows),
            "expected_total_results": expected_total,
            "has_load_more_button": has_load_more,
        }
    if _has_explicit_empty_search_state(soup, next_props):
        return {
            "status": "zero_results",
            "rows": [],
            "page_tconsts": [],
            "parser_mode": "empty_state",
            "embedded_json_count": 0,
            "rendered_result_count": 0,
            "expected_total_results": 0,
            "has_load_more_button": False,
        }
    raise SearchParserError(
        "Unrecognized IMDb search HTML: neither results nor zero-result state markers found."
    )


def parse_search_results(
    html: str,
    *,
    observed_at: str | None = None,
    stratum_label: str | None = None,
    observation_mode: Literal["live_selenium", "saved_html"] = "live_selenium",
) -> list[dict[str, Any]]:
    """Backward-compatible wrapper returning parsed search rows (empty list on zero_results)."""
    parsed = parse_search_page(
        html,
        observed_at=observed_at,
        stratum_label=stratum_label,
        observation_mode=observation_mode,
    )
    return list(parsed["rows"])


def _load_existing_search_ids(jsonl_path: Path) -> set[str]:
    if not jsonl_path.exists():
        return set()
    seen: set[str] = set()
    with jsonl_path.open(encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Corrupted search checkpoint at {jsonl_path}:{line_no}: {exc}"
                ) from exc
            if pid := rec.get("tconst"):
                seen.add(str(pid))
    return seen


def _load_search_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {"strata": {}, "sampling_strategy": None, "updated_at": None}
    return dict(json.loads(state_path.read_text(encoding="utf-8")))


def _save_search_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state["updated_at"] = datetime.now(UTC).isoformat()
    tmp_path = state_path.with_suffix(f"{state_path.suffix}.tmp")
    tmp_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp_path.replace(state_path)


def _append_search_records(jsonl_path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    with jsonl_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def export_search_cohort_csv(jsonl_path: Path, csv_path: Path) -> int:
    """Materialize deduplicated seed CSV from search discovery JSONL checkpoint."""
    if not jsonl_path.exists():
        raise FileNotFoundError(f"Missing discovery checkpoint JSONL: {jsonl_path}")
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    with jsonl_path.open(encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            pid = row.get("tconst")
            if pid and pid not in seen:
                seen.add(pid)
                deduped.append(row)
    if not deduped:
        return 0
    fieldnames = [
        "tconst",
        "primary_title",
        "original_title",
        "start_year",
        "runtime_minutes",
        "genres",
        "average_rating",
        "num_votes",
        "num_votes_estimated",
        "num_votes_display",
        "num_votes_precision",
        "age_rating",
        "search_stratum",
        "parser_mode",
        "observation_mode",
        "url",
        "data_source",
        "observed_at",
        "parsed_at",
    ]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(deduped)
    return len(deduped)


def _ingest_offline_html_files(
    html_files: list[Path],
    *,
    seen_ids: set[str],
    checkpoint_jsonl: Path,
    state: dict[str, Any],
    per_file_limit: int | None,
    stats: dict[str, Any],
) -> None:
    strata_map = state.setdefault("strata", {})
    total_rendered = 0
    total_extracted = 0
    expected_totals: list[int] = []
    any_load_more = False

    for file_idx, html_path in enumerate(html_files):
        label = f"offline_{file_idx}"
        parsed = parse_search_page(
            html_path.read_text(encoding="utf-8"),
            stratum_label=label,
            observation_mode="saved_html",
        )
        stats["pages_processed"] += 1
        rendered_n = int(parsed.get("rendered_result_count", len(parsed["rows"])))
        expected_n = parsed.get("expected_total_results")
        has_more = bool(parsed.get("has_load_more_button", False))
        any_load_more = any_load_more or has_more
        if isinstance(expected_n, int):
            expected_totals.append(expected_n)

        if parsed["status"] == "zero_results":
            strata_map[label] = {
                "mode": "saved_html_snapshot",
                "snapshot_file": str(html_path),
                "rendered_result_count": 0,
                "snapshot_extracted_count": 0,
                "expected_total_results": 0,
                "has_load_more_button": False,
                "total_unique_collected": 0,
                "status": "exhausted",
            }
            continue

        all_rows = list(parsed["rows"])
        total_rendered += rendered_n
        total_extracted += len(all_rows)
        fresh = [row for row in all_rows if row["tconst"] not in seen_ids]
        if per_file_limit is not None:
            fresh = fresh[:per_file_limit]
        for row in fresh:
            seen_ids.add(row["tconst"])
        _append_search_records(checkpoint_jsonl, fresh)
        stats["newly_discovered"] += len(fresh)

        is_full_cohort = (not has_more) and (expected_n is not None) and (rendered_n >= expected_n)
        strata_map[label] = {
            "mode": "saved_html_snapshot",
            "snapshot_file": str(html_path),
            "rendered_result_count": rendered_n,
            "snapshot_extracted_count": len(all_rows),
            "expected_total_results": expected_n,
            "has_load_more_button": has_more,
            "total_unique_collected": len(fresh),
            "status": "snapshot_complete" if is_full_cohort else "snapshot_only_incomplete",
        }

    expected_max = max(expected_totals) if expected_totals else None
    overall_complete = (
        (not any_load_more)
        and (expected_max is not None)
        and (len(seen_ids) >= expected_max)
        and (per_file_limit is None)
    )
    stats["pagination_verified_live"] = False
    stats["snapshot_extraction_completeness"] = {
        "rendered_cards": total_rendered,
        "extracted_records": total_extracted,
        "unique_ids_saved": len(seen_ids),
        "complete": (total_extracted >= total_rendered) and (per_file_limit is None),
    }
    stats["overall_discovery_completeness"] = {
        "discovered_ids": len(seen_ids),
        "expected_total_results": expected_max,
        "coverage_pct": (
            round((len(seen_ids) / expected_max) * 100.0, 4) if expected_max else None
        ),
        "has_load_more_remaining": any_load_more,
        "complete": overall_complete,
        "reason": "saved_html_snapshot_replay_only",
    }


def _build_search_driver(
    driver_factory: Any,
    *,
    headless: bool = False,
) -> tuple[Any, type[Exception], bool]:
    return create_chrome_driver(driver_factory, headless=headless)


def _wait_or_verify_load_more(
    driver: Any,
    label: str,
    prev_rendered_count: int,
    timeout_exc: type[Exception],
    *,
    interactive_verification: bool,
    prompt_fn: Callable[[str], str] | None,
) -> dict[str, Any]:
    from selenium.webdriver.common.by import By
    from selenium.webdriver.support.ui import WebDriverWait

    buttons = driver.find_elements(By.CSS_SELECTOR, "button.ipc-see-more__button")
    if not buttons:
        return dict(
            parse_search_page(
                driver.page_source, stratum_label=label, observation_mode="live_selenium"
            )
        )
    driver.execute_script("arguments[0].click();", buttons[0])

    def grew(browser: Any) -> dict[str, Any] | bool:
        detect_access_block(browser.page_source, browser.current_url)
        try:
            parsed = parse_search_page(
                browser.page_source, stratum_label=label, observation_mode="live_selenium"
            )
        except SearchParserError:
            return False
        return parsed if len(parsed["page_tconsts"]) > prev_rendered_count else False

    try:
        return dict(WebDriverWait(driver, 20).until(grew))
    except AccessBlockedError as exc:
        if not interactive_verification:
            raise
        return dict(
            resolve_interactive_challenge(
                driver,
                exc,
                target_url=getattr(driver, "current_url", None) or IMDB_ADVANCED_SEARCH_URL,
                css_selectors=("li.ipc-metadata-list-summary-item", "script#__NEXT_DATA__"),
                timeout=30,
                timeout_exc=timeout_exc,
                is_mock=False,
                validator=lambda h: parse_search_page(
                    h, stratum_label=label, observation_mode="live_selenium"
                ),
                prompt_fn=prompt_fn,
            )
        )
    except timeout_exc as exc:
        try:
            detect_access_block(driver.page_source, driver.current_url)
        except AccessBlockedError as block_exc:
            if not interactive_verification:
                raise
            return dict(
                resolve_interactive_challenge(
                    driver,
                    block_exc,
                    target_url=getattr(driver, "current_url", None) or IMDB_ADVANCED_SEARCH_URL,
                    css_selectors=("li.ipc-metadata-list-summary-item", "script#__NEXT_DATA__"),
                    timeout=30,
                    timeout_exc=timeout_exc,
                    is_mock=False,
                    validator=lambda h: parse_search_page(
                        h, stratum_label=label, observation_mode="live_selenium"
                    ),
                    prompt_fn=prompt_fn,
                )
            )
        raise timeout_exc("Load More button did not append additional results") from exc


def _advance_load_more_page(
    driver: Any,
    label: str,
    prev_rendered_count: int,
    timeout_exc: type[Exception],
    is_mock: bool,
    *,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    if is_mock and hasattr(driver, "click_load_more"):
        driver.click_load_more()
        return dict(
            capture_page_with_verification(
                driver,
                target_url=getattr(driver, "current_url", None) or IMDB_ADVANCED_SEARCH_URL,
                css_selectors=("li.ipc-metadata-list-summary-item", "script#__NEXT_DATA__"),
                timeout=30,
                timeout_exc=timeout_exc,
                is_mock=True,
                interactive_verification=interactive_verification,
                validator=lambda h: parse_search_page(
                    h, stratum_label=label, observation_mode="live_selenium"
                ),
                prompt_fn=prompt_fn,
            )
        )
    if not is_mock:
        return _wait_or_verify_load_more(
            driver,
            label,
            prev_rendered_count,
            timeout_exc,
            interactive_verification=interactive_verification,
            prompt_fn=prompt_fn,
        )
    return dict(
        parse_search_page(driver.page_source, stratum_label=label, observation_mode="live_selenium")
    )


def _capture_search_page(
    driver: Any,
    url: str,
    label: str,
    timeout_exc: type[Exception],
    is_mock: bool,
    *,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    driver.get(url)
    page_res = capture_page_with_verification(
        driver,
        target_url=url,
        css_selectors=("li.ipc-metadata-list-summary-item", "script#__NEXT_DATA__"),
        timeout=30,
        timeout_exc=timeout_exc,
        is_mock=is_mock,
        interactive_verification=interactive_verification,
        validator=lambda html: parse_search_page(
            html, stratum_label=label, observation_mode="live_selenium"
        ),
        prompt_fn=prompt_fn,
    )
    validate_imdb_url(driver.current_url)
    return dict(page_res)


def _classify_capture_exception(exc: Exception) -> str:
    if isinstance(exc, VerificationAbortedError):
        return "stopped_verification_aborted"
    if isinstance(exc, AccessBlockedError):
        return "stopped_blocked"
    if isinstance(exc, SearchParserError):
        return "stopped_parser_failure"
    return "stopped_timeout"


def _build_config_signature(
    plans: list[SearchQueryConfig],
    *,
    pagination_mode: str,
) -> dict[str, Any]:
    return {
        "pagination_mode": pagination_mode,
        "plans": [
            {
                "label": p.label,
                "title_type": p.title_type,
                "min_year": p.min_year,
                "max_year": p.max_year,
                "min_votes": p.min_votes,
                "min_rating": p.min_rating,
                "max_rating": p.max_rating,
                "sort": p.sort,
                "genres": list(p.genres),
                "exclude_adult": p.exclude_adult,
                "count": p.count,
            }
            for p in plans
        ],
    }


def _summarize_discovery_checkpoint(
    checkpoint_jsonl: Path,
    state: dict[str, Any],
) -> dict[str, Any]:
    counts_by_year: dict[str, int] = {}
    unrated_count = 0
    seen: set[str] = set()
    if checkpoint_jsonl.exists():
        with checkpoint_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                pid = row.get("tconst")
                if not pid or pid in seen:
                    continue
                seen.add(str(pid))
                year_val = row.get("start_year")
                y_key = str(year_val) if year_val is not None else "missing_year"
                counts_by_year[y_key] = counts_by_year.get(y_key, 0) + 1
                if row.get("average_rating") is None:
                    unrated_count += 1

    strata = state.get("strata", {})
    duplicate_strata = [
        lbl for lbl, info in strata.items() if info.get("status") == "stopped_duplicate_page"
    ]
    failed_strata = {
        lbl: info.get("last_error") or info.get("status")
        for lbl, info in strata.items()
        if str(info.get("status", "")).startswith("stopped_")
        and info.get("status") != "stopped_duplicate_page"
    }
    incomplete_strata = [lbl for lbl, info in strata.items() if info.get("status") != "exhausted"]
    return {
        "total_discovered": len(seen),
        "discovered_by_year": dict(sorted(counts_by_year.items())),
        "unrated_discovered_count": unrated_count,
        "duplicate_page_strata": duplicate_strata,
        "failed_strata": failed_strata,
        "incomplete_strata": incomplete_strata,
    }


def _validate_checkpoint_compatibility(
    state: dict[str, Any],
    current_sig: dict[str, Any],
) -> None:
    saved_sig = state.get("config_signature")
    if saved_sig is None:
        return
    mismatches: list[str] = []
    if saved_sig.get("pagination_mode") != current_sig["pagination_mode"]:
        mismatches.append(
            f"pagination_mode: saved={saved_sig.get('pagination_mode')!r} "
            f"vs current={current_sig['pagination_mode']!r}"
        )
    if saved_sig.get("plans") != current_sig["plans"]:
        saved_len = len(saved_sig.get("plans") or [])
        curr_len = len(current_sig["plans"])
        mismatches.append(
            f"query_plans: saved({saved_len} strata) != current({curr_len} strata) "
            "or year/votes/rating/count changed"
        )
    if mismatches:
        raise CheckpointConfigMismatchError(
            "Incompatible search checkpoint configuration ("
            + "; ".join(mismatches)
            + "). Use a new checkpoint/state path for changed query settings."
        )


def _apply_stratum_page(
    *,
    page_res: dict[str, Any],
    stratum_state: dict[str, Any],
    plan: SearchQueryConfig,
    seen_ids: set[str],
    checkpoint_jsonl: Path,
    per_stratum_limit: int | None,
    stats: dict[str, Any],
) -> tuple[bool, str | None]:
    if page_res["status"] == "zero_results":
        stratum_state["status"] = "exhausted"
        stratum_state["truncated_partial_page"] = False
        return True, "zero_results"

    page_tconsts = list(page_res["page_tconsts"])
    prev_tconsts = stratum_state.get("last_page_tconsts") or []
    stratum_state["rendered_result_count"] = int(
        page_res.get("rendered_result_count", len(page_tconsts))
    )
    stratum_state["expected_total_results"] = page_res.get("expected_total_results")
    stratum_state["has_load_more_button"] = bool(page_res.get("has_load_more_button", False))
    stratum_state["newly_discovered_total"] = int(stratum_state.get("total_unique_collected", 0))
    if prev_tconsts and page_tconsts == prev_tconsts:
        stratum_state["status"] = "stopped_duplicate_page"
        stats["pagination_verified_live"] = False
        return True, "duplicate_page"

    raw_fresh = [row for row in page_res["rows"] if row["tconst"] not in seen_ids]
    truncated_partial = False
    if per_stratum_limit is not None:
        remaining = max(0, per_stratum_limit - int(stratum_state["total_unique_collected"]))
        fresh = raw_fresh[:remaining]
        truncated_partial = len(raw_fresh) > len(fresh)
    else:
        fresh = raw_fresh

    for row in fresh:
        seen_ids.add(row["tconst"])
    _append_search_records(checkpoint_jsonl, fresh)
    if not raw_fresh:
        stratum_state["zero_new_pages"] = int(stratum_state.get("zero_new_pages", 0)) + 1

    stratum_state["total_unique_collected"] = int(stratum_state["total_unique_collected"]) + len(
        fresh
    )
    stratum_state["newly_discovered_total"] = int(stratum_state["total_unique_collected"])
    stats["pages_processed"] += 1
    stats["newly_discovered"] += len(fresh)

    if truncated_partial:
        # Keep next_start at this same page so pilot -> full collects the remaining IDs!
        stratum_state["truncated_partial_page"] = True
        stratum_state["last_page_tconsts"] = []
        stratum_state["status"] = "stratum_limit_reached"
        return True, "stratum_limit_reached"

    stratum_state["truncated_partial_page"] = False
    stratum_state["last_page_tconsts"] = page_tconsts
    stratum_state["pages_completed"] = int(stratum_state["pages_completed"]) + 1
    stratum_state["next_start"] = int(stratum_state["pages_completed"]) * plan.count + 1

    if (
        per_stratum_limit is not None
        and int(stratum_state["total_unique_collected"]) >= per_stratum_limit
    ):
        stratum_state["status"] = "stratum_limit_reached"
        return True, "stratum_limit_reached"
    return False, None


def _record_capture_error(
    driver: Any,
    exc: Exception,
    *,
    url: str,
    plan: SearchQueryConfig,
    stratum_state: dict[str, Any],
    checkpoint_jsonl: Path,
    block_diag_dir: Path | None,
    state: dict[str, Any],
    state_path: Path,
    stats: dict[str, Any],
) -> None:
    stop_status = _classify_capture_exception(exc)
    stratum_state["status"] = stop_status
    stratum_state["last_error"] = str(exc)
    stats["stopped_reason"] = f"{stop_status}:{exc}"
    if isinstance(exc, AccessBlockedError):
        diag_dir = block_diag_dir or (checkpoint_jsonl.parent / "block_diagnostics")
        diag = save_block_diagnostics(
            driver, diag_dir, prefix=f"search_{plan.label}", exc=exc, url=url
        )
        stratum_state["block_diagnostics"] = diag
        stats["block_diagnostics"] = diag
    _save_search_state(state_path, state)


def _evaluate_load_more_completion(
    stratum_state: dict[str, Any],
    page_res: dict[str, Any],
    plan: SearchQueryConfig,
    stats: dict[str, Any],
) -> str:
    expected = page_res.get("expected_total_results")
    rendered = int(stratum_state.get("rendered_result_count", len(page_res["page_tconsts"])))
    if expected is not None:
        if rendered >= expected:
            return "exhausted"
        stats["stopped_reason"] = (
            f"premature_end:{plan.label}(rendered={rendered}<expected={expected})"
        )
        return "stopped_premature_end"
    stats["stopped_reason"] = f"incomplete_unknown_total:{plan.label}"
    return "incomplete_unknown_total"


def _sync_restored_page_metadata(
    *,
    page_res: dict[str, Any],
    stratum_state: dict[str, Any],
    seen_ids: set[str],
    checkpoint_jsonl: Path,
    per_stratum_limit: int | None,
    stats: dict[str, Any],
) -> None:
    fresh = [row for row in page_res["rows"] if row["tconst"] not in seen_ids]
    if per_stratum_limit is not None:
        rem = max(0, per_stratum_limit - int(stratum_state.get("total_unique_collected", 0)))
        fresh = fresh[:rem]
    if fresh:
        for row in fresh:
            seen_ids.add(row["tconst"])
        _append_search_records(checkpoint_jsonl, fresh)
        stratum_state["total_unique_collected"] = int(
            stratum_state.get("total_unique_collected", 0)
        ) + len(fresh)
        stats["newly_discovered"] += len(fresh)
    stratum_state["rendered_result_count"] = int(
        page_res.get("rendered_result_count", len(page_res["page_tconsts"]))
    )
    stratum_state["expected_total_results"] = page_res.get("expected_total_results")
    stratum_state["has_load_more_button"] = bool(page_res.get("has_load_more_button", False))
    stratum_state["last_page_tconsts"] = list(page_res["page_tconsts"])
    stratum_state["newly_discovered_total"] = int(stratum_state.get("total_unique_collected", 0))


def _restore_load_more_session(
    driver: Any,
    plan: SearchQueryConfig,
    *,
    stratum_state: dict[str, Any],
    seen_ids: set[str],
    checkpoint_jsonl: Path,
    block_diag_dir: Path | None,
    per_stratum_limit: int | None,
    delay_seconds: float,
    state: dict[str, Any],
    state_path: Path,
    timeout_exc: type[Exception],
    is_mock: bool,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
    stats: dict[str, Any],
) -> tuple[bool, bool]:
    """Initialize fresh browser on `query_url` & restore prior Load More depth cleanly."""
    pages_done = int(stratum_state.get("pages_completed", 0))
    url1 = build_advanced_search_url(plan, start=1)
    try:
        page_res = _capture_search_page(
            driver,
            url1,
            plan.label,
            timeout_exc,
            is_mock,
            interactive_verification=interactive_verification,
            prompt_fn=prompt_fn,
        )
        if page_res["status"] == "zero_results":
            stratum_state["status"] = "exhausted"
            _save_search_state(state_path, state)
            return False, True
        _sync_restored_page_metadata(
            page_res=page_res,
            stratum_state=stratum_state,
            seen_ids=seen_ids,
            checkpoint_jsonl=checkpoint_jsonl,
            per_stratum_limit=per_stratum_limit,
            stats=stats,
        )
        for _ in range(1, pages_done):
            if not page_res.get("has_load_more_button", False):
                break
            if delay_seconds > 0:
                time.sleep(delay_seconds)
            prev_tconsts = list(page_res["page_tconsts"])
            page_res = _advance_load_more_page(
                driver,
                plan.label,
                int(stratum_state["rendered_result_count"]),
                timeout_exc,
                is_mock,
                interactive_verification=interactive_verification,
                prompt_fn=prompt_fn,
            )
            if page_res["page_tconsts"] == prev_tconsts:
                stratum_state["status"] = "stopped_stagnated_load_more"
                stats["stopped_reason"] = f"stagnated_load_more:{plan.label}"
                _save_search_state(state_path, state)
                return False, True
            _sync_restored_page_metadata(
                page_res=page_res,
                stratum_state=stratum_state,
                seen_ids=seen_ids,
                checkpoint_jsonl=checkpoint_jsonl,
                per_stratum_limit=per_stratum_limit,
                stats=stats,
            )
    except (AccessBlockedError, PageLoadError, SearchParserError, timeout_exc) as exc:
        _record_capture_error(
            driver,
            exc,
            url=url1,
            plan=plan,
            stratum_state=stratum_state,
            checkpoint_jsonl=checkpoint_jsonl,
            block_diag_dir=block_diag_dir,
            state=state,
            state_path=state_path,
            stats=stats,
        )
        return False, True

    if not page_res.get("has_load_more_button", False):
        stratum_state["status"] = _evaluate_load_more_completion(
            stratum_state, page_res, plan, stats
        )
        _save_search_state(state_path, state)
        return False, True

    _save_search_state(state_path, state)
    return True, False


def _fetch_stratum_step(
    driver: Any,
    plan: SearchQueryConfig,
    *,
    stratum_state: dict[str, Any],
    pages_done: int,
    pagination_mode: str,
    session_loaded: bool,
    timeout_exc: type[Exception],
    is_mock: bool,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
    checkpoint_jsonl: Path,
    block_diag_dir: Path | None,
    state: dict[str, Any],
    state_path: Path,
    stats: dict[str, Any],
) -> dict[str, Any] | None:
    url = build_advanced_search_url(plan, start=int(stratum_state["next_start"]))
    try:
        if pagination_mode == "load_more" and session_loaded and pages_done > 0:
            return _advance_load_more_page(
                driver,
                plan.label,
                int(stratum_state.get("rendered_result_count", 0)),
                timeout_exc,
                is_mock,
                interactive_verification=interactive_verification,
                prompt_fn=prompt_fn,
            )
        return _capture_search_page(
            driver,
            url,
            plan.label,
            timeout_exc,
            is_mock,
            interactive_verification=interactive_verification,
            prompt_fn=prompt_fn,
        )
    except (AccessBlockedError, PageLoadError, SearchParserError, timeout_exc) as exc:
        _record_capture_error(
            driver,
            exc,
            url=url,
            plan=plan,
            stratum_state=stratum_state,
            checkpoint_jsonl=checkpoint_jsonl,
            block_diag_dir=block_diag_dir,
            state=state,
            state_path=state_path,
            stats=stats,
        )
        return None


def _should_skip_stratum(stratum_state: dict[str, Any], per_stratum_limit: int | None) -> bool:
    if stratum_state["status"] == "exhausted":
        return True
    return (
        stratum_state["status"] == "stratum_limit_reached"
        and per_stratum_limit is not None
        and int(stratum_state.get("total_unique_collected", 0)) >= per_stratum_limit
    )


def _finalize_stratum_step(
    *,
    page_res: dict[str, Any],
    done_stratum: bool,
    stop_note: str | None,
    pagination_mode: str,
    stratum_state: dict[str, Any],
    state_path: Path,
    state: dict[str, Any],
    plan: SearchQueryConfig,
    seen_ids: set[str],
    stats: dict[str, Any],
    is_mock: bool,
) -> bool:
    if stop_note == "duplicate_page":
        if pagination_mode == "load_more":
            stratum_state["status"] = "stopped_stagnated_load_more"
        stats["stopped_reason"] = f"duplicate_page:{plan.label}"
    elif (
        not done_stratum
        and pagination_mode == "load_more"
        and not page_res.get("has_load_more_button", False)
    ):
        stratum_state["status"] = _evaluate_load_more_completion(
            stratum_state, page_res, plan, stats
        )
        done_stratum = True
    _save_search_state(state_path, state)
    print(
        f"[discovery:{plan.label}] status={stratum_state['status']} "
        f"pages={stratum_state['pages_completed']} "
        f"rendered={stratum_state['rendered_result_count']} "
        f"expected={stratum_state['expected_total_results']} "
        f"unique_in_stratum={stratum_state['total_unique_collected']} "
        f"total_discovered={len(seen_ids)}"
    )
    if not done_stratum and int(stratum_state["pages_completed"]) >= 2 and not is_mock:
        stats["pagination_verified_live"] = True
    return done_stratum


def _run_stratum_pages(
    driver: Any,
    plan: SearchQueryConfig,
    *,
    seen_ids: set[str],
    checkpoint_jsonl: Path,
    state: dict[str, Any],
    state_path: Path,
    max_pages_per_query: int | None,
    per_stratum_limit: int | None,
    pagination_mode: Literal["single_page", "url_start", "load_more"],
    delay_seconds: float,
    save_html_dir: Path | None,
    block_diag_dir: Path | None,
    timeout_exc: type[Exception],
    is_mock: bool,
    interactive_verification: bool = False,
    prompt_fn: Callable[[str], str] | None = None,
    stats: dict[str, Any],
) -> None:
    strata_map = state.setdefault("strata", {})
    stratum_state = strata_map.setdefault(
        plan.label,
        {
            "query_url": build_advanced_search_url(plan, start=1),
            "pages_completed": 0,
            "next_start": 1,
            "last_page_tconsts": [],
            "rendered_result_count": 0,
            "expected_total_results": None,
            "has_load_more_button": False,
            "newly_discovered_total": 0,
            "truncated_partial_page": False,
            "status": "in_progress",
            "zero_new_pages": 0,
            "total_unique_collected": 0,
            "last_error": None,
            "block_diagnostics": None,
        },
    )
    if _should_skip_stratum(stratum_state, per_stratum_limit):
        return

    stratum_state["status"] = "in_progress"
    stratum_state["last_error"] = None
    effective_max_pages = 1 if pagination_mode == "single_page" else max_pages_per_query
    session_loaded = False

    if pagination_mode == "load_more" and int(stratum_state["pages_completed"]) > 0:
        session_loaded, should_stop = _restore_load_more_session(
            driver,
            plan,
            stratum_state=stratum_state,
            seen_ids=seen_ids,
            checkpoint_jsonl=checkpoint_jsonl,
            block_diag_dir=block_diag_dir,
            per_stratum_limit=per_stratum_limit,
            delay_seconds=delay_seconds,
            state=state,
            state_path=state_path,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
            interactive_verification=interactive_verification,
            prompt_fn=prompt_fn,
            stats=stats,
        )
        if should_stop:
            return
        if delay_seconds > 0:
            time.sleep(delay_seconds)

    while True:
        pages_done = int(stratum_state["pages_completed"])
        if effective_max_pages is not None and pages_done >= effective_max_pages:
            stratum_state["status"] = "max_pages_reached"
            _save_search_state(state_path, state)
            return

        page_res = _fetch_stratum_step(
            driver,
            plan,
            stratum_state=stratum_state,
            pages_done=pages_done,
            pagination_mode=pagination_mode,
            session_loaded=session_loaded,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
            interactive_verification=interactive_verification,
            prompt_fn=prompt_fn,
            checkpoint_jsonl=checkpoint_jsonl,
            block_diag_dir=block_diag_dir,
            state=state,
            state_path=state_path,
            stats=stats,
        )
        if page_res is None:
            return
        session_loaded = True

        if save_html_dir is not None:
            save_html_dir.mkdir(parents=True, exist_ok=True)
            (save_html_dir / f"{plan.label}_p{pages_done + 1}.html").write_text(
                driver.page_source, encoding="utf-8"
            )

        done_stratum, stop_note = _apply_stratum_page(
            page_res=page_res,
            stratum_state=stratum_state,
            plan=plan,
            seen_ids=seen_ids,
            checkpoint_jsonl=checkpoint_jsonl,
            per_stratum_limit=per_stratum_limit,
            stats=stats,
        )
        if _finalize_stratum_step(
            page_res=page_res,
            done_stratum=done_stratum,
            stop_note=stop_note,
            pagination_mode=pagination_mode,
            stratum_state=stratum_state,
            state_path=state_path,
            state=state,
            plan=plan,
            seen_ids=seen_ids,
            stats=stats,
            is_mock=is_mock,
        ):
            return
        time.sleep(delay_seconds)


def _finalize_discovery_stats(
    checkpoint_jsonl: Path,
    csv_out: Path,
    seen_ids: set[str],
    state: dict[str, Any],
    stats: dict[str, Any],
    started_at: float,
) -> dict[str, Any]:
    if seen_ids:
        export_search_cohort_csv(checkpoint_jsonl, csv_out)
    diag = _summarize_discovery_checkpoint(checkpoint_jsonl, state)
    stats.update(diag)
    stats["elapsed_seconds"] = round(time.monotonic() - started_at, 3)
    stats["strata_summary"] = {k: v.get("status") for k, v in state.get("strata", {}).items()}
    return stats


def discover_search_pages(
    plans: list[SearchQueryConfig],
    *,
    checkpoint_jsonl: Path,
    csv_out: Path,
    state_path: Path | None = None,
    html_files: list[Path] | None = None,
    authorized: bool = False,
    crawl_mode: Literal["pilot", "full"] = "pilot",
    pagination_mode: Literal["single_page", "url_start", "load_more"] = "url_start",
    max_pages_per_query: int | None = None,
    per_stratum_limit: int | None = None,
    delay_seconds: float = 3.0,
    save_html_dir: Path | None = None,
    block_diag_dir: Path | None = None,
    headless: bool = False,
    interactive_verification: bool = False,
    driver_factory: Any = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Run stratified or full IMDb search discovery with per-stratum pagination resume."""
    assert_visible_for_interactive(interactive_verification, headless)
    started_at = time.monotonic()
    effective_per_stratum = (
        10 if (crawl_mode == "pilot" and per_stratum_limit is None) else per_stratum_limit
    )
    effective_max_pages = (
        2 if (crawl_mode == "pilot" and max_pages_per_query is None) else max_pages_per_query
    )
    target_state_path = state_path or checkpoint_jsonl.with_suffix(".state.json")
    seen_ids = _load_existing_search_ids(checkpoint_jsonl)
    state = _load_search_state(target_state_path)
    current_sig = _build_config_signature(plans, pagination_mode=pagination_mode)
    _validate_checkpoint_compatibility(state, current_sig)
    state["config_signature"] = current_sig
    has_rating_filter = any(p.min_rating is not None or p.max_rating is not None for p in plans)
    has_min_votes = any(p.min_votes is not None and p.min_votes > 0 for p in plans)
    sampling_strategy = {
        "crawl_mode": crawl_mode,
        "discovery_scope": (
            "stratified" if (crawl_mode == "pilot" or has_rating_filter) else "full_unfiltered"
        ),
        "pagination_mode": pagination_mode,
        "pagination_verified_live": bool(
            (state.get("sampling_strategy") or {}).get("pagination_verified_live", False)
        ),
        "includes_unrated": not has_rating_filter and not has_min_votes,
        "exclude_adult": all(p.exclude_adult for p in plans),
        "strata_count": len(plans),
        "per_stratum_limit": effective_per_stratum,
        "max_pages_per_query": effective_max_pages,
        "selection_bias_notes": (
            "Stratified by year and 4 rating bands (1.0-4.9, 5.0-6.4, 6.5-7.4, 7.5-10.0) "
            "to avoid Top-250 survivorship bias."
            if has_rating_filter
            else "Full discovery by release year with feature filter, adult exclusion, "
            "no rating band filter, and no default vote threshold (includes unrated titles)."
        ),
    }
    state["sampling_strategy"] = sampling_strategy

    stats: dict[str, Any] = {
        "crawl_mode": crawl_mode,
        "plans_count": len(plans),
        "skipped_existing": len(seen_ids),
        "newly_discovered": 0,
        "pages_processed": 0,
        "stopped_reason": None,
        "pagination_verified_live": sampling_strategy["pagination_verified_live"],
        "sampling_strategy": sampling_strategy,
        "checkpoint_jsonl": str(checkpoint_jsonl),
        "state_path": str(target_state_path),
        "csv_out": str(csv_out),
    }

    if html_files:
        _ingest_offline_html_files(
            html_files,
            seen_ids=seen_ids,
            checkpoint_jsonl=checkpoint_jsonl,
            state=state,
            per_file_limit=effective_per_stratum,
            stats=stats,
        )
        state["sampling_strategy"]["pagination_verified_live"] = False
        _save_search_state(target_state_path, state)
        return _finalize_discovery_stats(
            checkpoint_jsonl, csv_out, seen_ids, state, stats, started_at
        )

    if not authorized:
        raise PermissionError(
            "Live Advanced Title Search requires explicit --authorized confirmation "
            "or offline --html files."
        )
    if delay_seconds < 3.0:
        raise ValueError(f"delay_seconds must be >= 3.0, got {delay_seconds}")

    driver, timeout_exc, is_mock = _build_search_driver(driver_factory, headless=headless)
    driver.set_page_load_timeout(45)
    try:
        for plan in plans:
            if (
                crawl_mode == "pilot"
                and effective_per_stratum is not None
                and effective_per_stratum > 0
                and per_stratum_limit is None
                and len(seen_ids) >= effective_per_stratum * len(plans)
            ):
                break
            _run_stratum_pages(
                driver,
                plan,
                seen_ids=seen_ids,
                checkpoint_jsonl=checkpoint_jsonl,
                state=state,
                state_path=target_state_path,
                max_pages_per_query=effective_max_pages,
                per_stratum_limit=effective_per_stratum,
                pagination_mode=pagination_mode,
                delay_seconds=delay_seconds,
                save_html_dir=save_html_dir,
                block_diag_dir=block_diag_dir,
                timeout_exc=timeout_exc,
                is_mock=is_mock,
                interactive_verification=interactive_verification,
                prompt_fn=prompt_fn,
                stats=stats,
            )
            last_status = state["strata"][plan.label]["status"]
            if last_status in {
                "stopped_blocked",
                "stopped_verification_aborted",
                "stopped_timeout",
                "stopped_parser_failure",
            }:
                break
    except KeyboardInterrupt:
        stats["stopped_reason"] = "interrupted_ctrl_c"
        _save_search_state(target_state_path, state)
        print("INTERRUPTED (Ctrl+C); discovery checkpoint preserved.")
    finally:
        driver.quit()

    state["sampling_strategy"]["pagination_verified_live"] = stats["pagination_verified_live"]
    _save_search_state(target_state_path, state)
    return _finalize_discovery_stats(checkpoint_jsonl, csv_out, seen_ids, state, stats, started_at)


def main() -> None:
    """CLI entrypoint for offline HTML replay, authorized live discovery, or resume."""
    parser = argparse.ArgumentParser(
        description=(
            "IMDb Advanced Title Search discovery (TV1). "
            "Modes: Offline HTML replay (--html), Authorized live pilot/full discovery "
            "(--authorized --mode pilot|full), or Resume (re-run same --checkpoint)."
        ),
        epilog=(
            "Note: `--pagination-mode load_more` is RECOMMENDED for cumulative IMDb search pages. "
            "`--pagination-mode url_start` is UNVERIFIED on live IMDb `/search/title/` HTML."
        ),
    )
    parser.add_argument(
        "--html",
        type=Path,
        nargs="+",
        help="Offline HTML replay mode (parses saved snapshot only; never sets verified live).",
    )
    parser.add_argument(
        "--authorized",
        action="store_true",
        help="Required for authorized live Selenium discovery.",
    )
    parser.add_argument(
        "--mode",
        choices=("pilot", "full"),
        default="pilot",
        help="pilot=stratified sampling; full=unfiltered per-year discovery (including unrated).",
    )
    parser.add_argument(
        "--stratified",
        action="store_true",
        help="Use 4 rating-band strata in full mode (default full mode omits rating/vote filters)",
    )
    parser.add_argument("--include-adult", action="store_true")
    parser.add_argument(
        "--headless", action="store_true", help="Run Chrome headless (default: visible)"
    )
    parser.add_argument(
        "--interactive-verification",
        action="store_true",
        help="Keep visible Chrome open on CAPTCHA/challenge so user can verify or abort safely",
    )
    parser.add_argument(
        "--pagination-mode",
        choices=("load_more", "single_page", "url_start"),
        default="load_more",
        help=(
            "Recommended: `load_more` (cumulative Load More). "
            "`url_start` is unverified on live IMDb search and stops on duplicate pages."
        ),
    )
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--max-year", type=int, default=2025)
    parser.add_argument("--min-votes", type=int, default=None)
    parser.add_argument("--max-pages", type=int, default=None)
    parser.add_argument("--per-stratum-limit", type=int, default=None)
    parser.add_argument("--delay", type=float, default=3.0)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Checkpoint JSONL (defaults isolate pilot vs full under data/raw/imdb_web/<mode>/)",
    )
    parser.add_argument(
        "--state-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (defaults isolate pilot vs full under data/raw/imdb_web/<mode>/)",
    )
    parser.add_argument("--save-html-dir", type=Path, default=None)
    args = parser.parse_args()

    mode_dir = Path("data/raw/imdb_web") / args.mode
    if args.interactive_verification and args.headless:
        parser.error("Cannot combine --interactive-verification with --headless")
    checkpoint_path = args.checkpoint or (mode_dir / "search_discovery.jsonl")
    out_csv = args.out or (mode_dir / "search_cohort.csv")

    exclude_adult = not args.include_adult
    if args.mode == "pilot" or args.stratified:
        effective_votes = 100 if args.min_votes is None else args.min_votes
        plans = build_stratified_search_plans(
            min_year=args.min_year,
            max_year=args.max_year,
            min_votes=effective_votes,
            exclude_adult=exclude_adult,
        )
    else:
        plans = build_full_discovery_plans(
            min_year=args.min_year,
            max_year=args.max_year,
            exclude_adult=exclude_adult,
            min_votes=args.min_votes,
        )
    summary = discover_search_pages(
        plans,
        checkpoint_jsonl=checkpoint_path,
        csv_out=out_csv,
        state_path=args.state_path,
        html_files=args.html,
        authorized=args.authorized,
        crawl_mode=args.mode,
        pagination_mode=args.pagination_mode,
        max_pages_per_query=args.max_pages,
        per_stratum_limit=args.per_stratum_limit,
        delay_seconds=args.delay,
        save_html_dir=args.save_html_dir,
        headless=args.headless,
        interactive_verification=args.interactive_verification,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
