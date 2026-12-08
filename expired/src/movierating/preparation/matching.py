"""Multi-Source Entity Resolution (2-tier Exact ID -> Fuzzy ±1y) & Survivorship Policy (TV2)."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from rapidfuzz import fuzz

from movierating.preparation.cleaners import normalize_title

REQUIRED_MOVIE_COLUMNS: frozenset[str] = frozenset({"tconst", "primary_title", "start_year"})
AUDIT_COLUMNS: tuple[str, ...] = (
    "tconst",
    "primary_title",
    "start_year",
    "enwiki_title",
    "match_score",
)
_COMPLETENESS_PRIORITY_COLS: tuple[str, ...] = (
    "plot_summary",
    "budget_amount",
    "budget_raw",
    "enwiki_title",
    "wikidata_id",
    "countries",
    "production_companies",
)
RECONCILED_FIELDS: tuple[str, ...] = (
    "wikidata_id",
    "enwiki_title",
    "as_of_date",
    "rev_id",
    "budget_raw",
    "budget_amount",
    "budget_currency",
    "countries",
    "production_companies",
    "plot_summary",
    "infobox_json",
)
DEFAULT_FIELD_SURVIVORSHIP_PRIORITY: dict[str, tuple[str, ...]] = {
    "budget_amount": ("wikidata_wikipedia", "wikidata", "wikipedia", "tmdb_fallback"),
    "budget_currency": ("wikidata_wikipedia", "wikidata", "wikipedia", "tmdb_fallback"),
    "budget_raw": ("wikidata_wikipedia", "wikipedia", "wikidata", "tmdb_fallback"),
    "plot_summary": ("wikidata_wikipedia", "wikipedia", "tmdb_fallback"),
    "countries": ("wikidata_wikipedia", "wikidata", "wikipedia", "tmdb_fallback"),
    "production_companies": ("wikidata_wikipedia", "wikidata", "wikipedia", "tmdb_fallback"),
}
_TITLE_YEAR_RE = re.compile(r"\((\d{4})\b")
_ISO_YEAR_RE = re.compile(r"^(\d{4})")
_MIN_VALID_YEAR = 1800
_MAX_VALID_YEAR = 2100


@dataclass(frozen=True)
class SourceMatchSpec:
    """Cau hinh chuan hoa de match bat ky nguon ngoai nao vao bang phim chuan IMDb (ADR-0001)."""

    source_name: str
    id_col: str = "tconst"
    title_col: str = "title"
    year_col: str | None = "release_year"
    priority_cols: tuple[str, ...] = _COMPLETENESS_PRIORITY_COLS
    fuzzy_threshold: int = 92


def _has_value(value: Any) -> bool:
    """Return True when a cell holds a non-null, non-empty value without array-truthiness errors."""
    if value is None:
        return False
    if isinstance(value, list | tuple | dict | set):
        return len(value) > 0
    if isinstance(value, np.ndarray):
        return value.size > 0
    if isinstance(value, str):
        return bool(value.strip())
    return not bool(pd.isna(value))


def _clean_str(value: Any) -> str | None:
    """Convert scalar value to a stripped non-empty string or None."""
    if value is None or isinstance(value, list | tuple | dict | set | np.ndarray):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if pd.isna(value):
        return None
    stripped = str(value).strip()
    return stripped or None


def _parse_int_year(value: Any) -> int | None:
    """Parse a valid release year in [1800, 2100], rejecting bools and NaN/Inf."""
    if (
        value is None
        or isinstance(value, bool)
        or isinstance(value, list | tuple | dict | set | np.ndarray)
    ):
        return None
    if isinstance(value, int | float | np.integer | np.floating):
        num = float(value)
    elif isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            num = float(stripped)
        except ValueError:
            return None
    else:
        return None

    if not np.isfinite(num):
        return None
    year = round(num)
    if _MIN_VALID_YEAR <= year <= _MAX_VALID_YEAR:
        return int(year)
    return None


def _extract_year_from_title(raw_title: object) -> int | None:
    title = _clean_str(raw_title)
    if title is None:
        return None
    title_match = _TITLE_YEAR_RE.search(title)
    return _parse_int_year(title_match.group(1)) if title_match is not None else None


def _extract_year_from_as_of(as_of: object) -> int | None:
    if isinstance(as_of, date | datetime | pd.Timestamp):
        return _parse_int_year(as_of.year)
    as_of_str = _clean_str(as_of)
    if as_of_str is None:
        return None
    iso_match = _ISO_YEAR_RE.match(as_of_str)
    return _parse_int_year(iso_match.group(1)) if iso_match is not None else None


def _extract_source_year(
    row: dict[str, Any],
    *,
    title_col: str,
    year_col: str | None,
) -> int | None:
    """Extract release year from source record (year_col -> start/release -> title -> as_of)."""
    candidate_keys = dict.fromkeys(
        ([year_col] if year_col else []) + ["start_year", "release_year"]
    )
    for key in candidate_keys:
        parsed = _parse_int_year(row.get(key))
        if parsed is not None:
            return parsed

    title_year = _extract_year_from_title(row.get(title_col))
    if title_year is not None:
        return title_year
    return _extract_year_from_as_of(row.get("as_of_date"))


def _row_completeness_key(
    row: dict[str, Any],
    *,
    priority_cols: tuple[str, ...],
    title_col: str,
) -> tuple[int, int, str]:
    """Rank duplicate source rows with the same ID by field completeness."""
    priority_count = sum(1 for col in priority_cols if _has_value(row.get(col)))
    total_count = sum(1 for val in row.values() if _has_value(val))
    tie_breaker = _clean_str(row.get(title_col)) or ""
    return (priority_count, total_count, tie_breaker)


def _validate_inputs(
    movies_df: pd.DataFrame,
    source_df: pd.DataFrame,
    spec: SourceMatchSpec,
) -> None:
    """Fail-closed validation for threshold range and required DataFrame columns."""
    if isinstance(spec.fuzzy_threshold, bool) or not (0 <= spec.fuzzy_threshold <= 100):
        raise ValueError(f"fuzzy_threshold must be between 0 and 100, got {spec.fuzzy_threshold!r}")

    missing_movies = REQUIRED_MOVIE_COLUMNS - set(movies_df.columns)
    if missing_movies:
        raise ValueError(f"movies_df is missing required columns: {sorted(missing_movies)}")

    required_any = {spec.id_col, spec.title_col}
    if not source_df.empty and not (required_any & set(source_df.columns)):
        raise ValueError(
            f"source_df ({spec.source_name}) is missing required columns: "
            f"at least one of {sorted(required_any)}"
        )


def _split_and_dedup_source(
    source_df: pd.DataFrame,
    spec: SourceMatchSpec,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, dict[str, Any]]]]:
    """Split source rows into smart-deduplicated ID records and ID-less rows."""
    by_id: dict[str, dict[str, Any]] = {}
    without_id: list[tuple[int, dict[str, Any]]] = []

    for idx, row in enumerate(source_df.to_dict(orient="records")):
        tconst_id = _clean_str(row.get(spec.id_col))
        if tconst_id is not None:
            existing = by_id.get(tconst_id)
            if existing is None or _row_completeness_key(
                row, priority_cols=spec.priority_cols, title_col=spec.title_col
            ) > _row_completeness_key(
                existing, priority_cols=spec.priority_cols, title_col=spec.title_col
            ):
                by_id[tconst_id] = row
        else:
            without_id.append((idx, row))

    return by_id, without_id


def _build_year_index(
    unmatched_movies: list[dict[str, Any]],
) -> dict[int, list[tuple[str, tuple[str, ...]]]]:
    """Index unmatched IMDb movies by release year with deduplicated normalized titles."""
    movies_by_year: dict[int, list[tuple[str, tuple[str, ...]]]] = {}
    for movie in unmatched_movies:
        tconst = _clean_str(movie.get("tconst"))
        year = _parse_int_year(movie.get("start_year"))
        if tconst is None or year is None:
            continue

        norm_candidates: list[str] = []
        for title_col in ("primary_title", "original_title"):
            norm = normalize_title(_clean_str(movie.get(title_col)))
            if norm and norm not in norm_candidates:
                norm_candidates.append(norm)
        if not norm_candidates:
            continue

        movies_by_year.setdefault(year, []).append((tconst, tuple(norm_candidates)))
    return movies_by_year


def _score_source_candidates(
    src_norm: str,
    src_year: int,
    movies_by_year: dict[int, list[tuple[str, tuple[str, ...]]]],
    threshold: float,
) -> list[tuple[float, int, str]]:
    per_row: list[tuple[float, int, str]] = []
    for target_year in (src_year - 1, src_year, src_year + 1):
        for tconst, norm_titles in movies_by_year.get(target_year, ()):
            best_score = max(float(fuzz.token_sort_ratio(src_norm, title)) for title in norm_titles)
            if best_score >= threshold:
                per_row.append((best_score, abs(target_year - src_year), tconst))
    per_row.sort(key=lambda item: (-item[0], item[1], item[2]))
    return per_row


def _run_fuzzy_tier(
    unmatched_movies: list[dict[str, Any]],
    source_without_id: list[tuple[int, dict[str, Any]]],
    spec: SourceMatchSpec,
) -> tuple[dict[str, tuple[dict[str, Any], str, float]], int]:
    """Match ID-less source rows via year blocking (+-1) and all-pairs greedy 1-to-1 scoring."""
    if not unmatched_movies or not source_without_id:
        return {}, 0

    movies_by_year = _build_year_index(unmatched_movies)
    all_pairs: list[tuple[float, int, str, int, dict[str, Any]]] = []
    ambiguous_skipped = 0
    threshold = float(spec.fuzzy_threshold)

    for src_idx, src_row in source_without_id:
        src_norm = normalize_title(_clean_str(src_row.get(spec.title_col)))
        src_year = _extract_source_year(src_row, title_col=spec.title_col, year_col=spec.year_col)
        if not src_norm or src_year is None:
            continue

        per_row = _score_source_candidates(src_norm, src_year, movies_by_year, threshold)
        if not per_row:
            continue
        if len(per_row) >= 2 and per_row[0][0] == per_row[1][0] and per_row[0][1] == per_row[1][1]:
            ambiguous_skipped += 1
            continue

        for score, year_diff, tconst in per_row:
            all_pairs.append((score, year_diff, tconst, src_idx, src_row))

    all_pairs.sort(
        key=lambda item: (
            -item[0],
            item[1],
            item[2],
            _clean_str(item[4].get(spec.title_col)) or "",
        )
    )

    fuzzy_matches: dict[str, tuple[dict[str, Any], str, float]] = {}
    used_src: set[int] = set()
    used_tconsts: set[str] = set()
    for score, _year_diff, tconst, src_idx, src_row in all_pairs:
        if src_idx in used_src or tconst in used_tconsts:
            continue
        used_src.add(src_idx)
        used_tconsts.add(tconst)
        fuzzy_matches[tconst] = (src_row, "fuzzy", round(score, 2))

    return fuzzy_matches, ambiguous_skipped


def match_external_source(
    movies_df: pd.DataFrame,
    source_df: pd.DataFrame,
    *,
    spec: SourceMatchSpec,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ghep bang phim chuan IMDb voi BAT KY nguon ngoai nao theo 2 tang (Exact ID -> Fuzzy +-1y)."""
    _validate_inputs(movies_df, source_df, spec)

    payload_cols = [col for col in source_df.columns if col not in movies_df.columns]
    by_id, without_id = _split_and_dedup_source(source_df, spec)

    movie_records: list[dict[str, Any]] = []
    seen_movie_tconsts: set[str] = set()
    for row in movies_df.to_dict(orient="records"):
        tconst = _clean_str(row.get("tconst"))
        if tconst is None or tconst in seen_movie_tconsts:
            continue
        seen_movie_tconsts.add(tconst)
        movie_records.append(row)

    matched_payload: dict[str, tuple[dict[str, Any], str, float]] = {}
    matched_ids: set[str] = set()
    unmatched_movies: list[dict[str, Any]] = []

    for movie in movie_records:
        tconst = str(movie["tconst"]).strip()
        src_row = by_id.get(tconst)
        if src_row is not None:
            matched_payload[tconst] = (src_row, "exact_id", 100.0)
            matched_ids.add(tconst)
        else:
            unmatched_movies.append(movie)

    exact_count = len(matched_ids)
    with_id_unmatched = len(by_id) - exact_count

    fuzzy_payload, ambiguous_skipped = _run_fuzzy_tier(unmatched_movies, without_id, spec)
    matched_payload.update(fuzzy_payload)
    fuzzy_count = len(fuzzy_payload)

    merged_rows: list[dict[str, Any]] = []
    for movie in movie_records:
        tconst = str(movie["tconst"]).strip()
        merged = dict(movie)
        match_entry = matched_payload.get(tconst)
        if match_entry is not None:
            src_row, method, score = match_entry
            for col in payload_cols:
                merged[col] = src_row.get(col)
            merged["match_method"] = method
            merged["match_score"] = score
        else:
            for col in payload_cols:
                merged[col] = None
            merged["match_method"] = "unmatched"
            merged["match_score"] = None
        merged_rows.append(merged)

    output_columns = list(movies_df.columns) + payload_cols + ["match_method", "match_score"]
    matched_df = pd.DataFrame(merged_rows, columns=output_columns)

    total_imdb = len(movie_records)
    total_matched = exact_count + fuzzy_count
    funnel_stats: dict[str, Any] = {
        "source_name": spec.source_name,
        "total_imdb_movies": total_imdb,
        "total_source_records": len(source_df),
        "exact_id_matches": exact_count,
        "fuzzy_matches": fuzzy_count,
        "total_matched": total_matched,
        "unmatched_imdb": total_imdb - total_matched,
        "match_rate": round(total_matched / total_imdb, 4) if total_imdb > 0 else 0.0,
        "ambiguous_fuzzy_skipped": ambiguous_skipped,
        "source_with_id_unmatched": with_id_unmatched,
    }
    return matched_df, funnel_stats


def match_imdb_and_wiki(
    movies_df: pd.DataFrame,
    wiki_df: pd.DataFrame,
    fuzzy_threshold: int = 92,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Wrapper tuong thich nguoc ghep IMDb va Wikipedia qua match_external_source."""
    spec = SourceMatchSpec(
        source_name="wikidata_wikipedia",
        id_col="tconst",
        title_col="enwiki_title",
        year_col="start_year",
        priority_cols=_COMPLETENESS_PRIORITY_COLS,
        fuzzy_threshold=fuzzy_threshold,
    )
    matched_df, generic_stats = match_external_source(movies_df, wiki_df, spec=spec)
    legacy_funnel: dict[str, Any] = {
        "total_imdb_movies": generic_stats["total_imdb_movies"],
        "total_wiki_records": generic_stats["total_source_records"],
        "exact_id_matches": generic_stats["exact_id_matches"],
        "fuzzy_matches": generic_stats["fuzzy_matches"],
        "total_matched": generic_stats["total_matched"],
        "unmatched_imdb": generic_stats["unmatched_imdb"],
        "match_rate": generic_stats["match_rate"],
        "ambiguous_fuzzy_skipped": generic_stats["ambiguous_fuzzy_skipped"],
        "wiki_with_id_unmatched": generic_stats["source_with_id_unmatched"],
    }
    return matched_df, legacy_funnel


def _filter_as_of_rows(df: pd.DataFrame, *, require_as_of: bool) -> tuple[pd.DataFrame, int]:
    if not require_as_of or df.empty or "supports_as_of" not in df.columns:
        return df, 0
    keep_mask = df["supports_as_of"].fillna(False).astype(bool)
    dropped = int((~keep_mask).sum())
    return df.loc[keep_mask].copy(), dropped


def _ordered_sources_for_field(
    field: str,
    available_sources: list[str],
    field_priority: dict[str, Sequence[str]],
) -> list[str]:
    preferred = list(field_priority.get(field, DEFAULT_FIELD_SURVIVORSHIP_PRIORITY.get(field, ())))
    ordered = [src for src in preferred if src in available_sources]
    for src in available_sources:
        if src not in ordered:
            ordered.append(src)
    return ordered


def reconcile_sources(
    movies_df: pd.DataFrame,
    source_frames: dict[str, pd.DataFrame],
    *,
    specs: dict[str, SourceMatchSpec] | None = None,
    field_priority: dict[str, Sequence[str]] | None = None,
    require_as_of: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Match va hop nhat N nguon du lieu vao movies_df theo Field Survivorship Policy (ADR-0001).

    - Khi `require_as_of=True` (mac dinh cho train): tu dong loai cac dong co `supports_as_of=False`
      de chong ro ri du lieu tuong lai (Data Leakage).
    - Tra ve DataFrame da hop nhat (kem cot `field_provenance_json`, `matched_sources`) va bao cao.
    """
    active_specs = specs or {}
    active_priority = field_priority or {}
    source_names = list(source_frames.keys())

    matched_by_source: dict[str, dict[str, dict[str, Any]]] = {}
    per_source_stats: dict[str, dict[str, Any]] = {}
    dropped_non_as_of: dict[str, int] = {}

    for src_name, raw_src_df in source_frames.items():
        filtered_df, dropped = _filter_as_of_rows(raw_src_df, require_as_of=require_as_of)
        dropped_non_as_of[src_name] = dropped
        spec = active_specs.get(
            src_name,
            SourceMatchSpec(
                source_name=src_name,
                id_col="tconst" if "tconst" in filtered_df.columns else "tconst_hint",
                title_col=("enwiki_title" if "enwiki_title" in filtered_df.columns else "title"),
            ),
        )
        matched_src_df, src_stats = match_external_source(movies_df, filtered_df, spec=spec)
        per_source_stats[src_name] = src_stats
        matched_by_source[src_name] = {
            str(row["tconst"]).strip(): row
            for row in matched_src_df.to_dict(orient="records")
            if _clean_str(row.get("tconst")) is not None
        }

    reconciled_rows: list[dict[str, Any]] = []
    seen_tconsts: set[str] = set()
    for movie in movies_df.to_dict(orient="records"):
        tconst = _clean_str(movie.get("tconst"))
        if tconst is None or tconst in seen_tconsts:
            continue
        seen_tconsts.add(tconst)
        out_row = dict(movie)
        provenance: dict[str, str] = {}
        winning_sources: list[str] = []

        for field in RECONCILED_FIELDS:
            chosen_val: Any = None
            chosen_src: str | None = None
            for src_name in _ordered_sources_for_field(field, source_names, active_priority):
                src_row = matched_by_source[src_name].get(tconst)
                if src_row is None or src_row.get("match_method") == "unmatched":
                    continue
                val = src_row.get(field)
                if _has_value(val):
                    chosen_val = val
                    chosen_src = src_name
                    break
            out_row[field] = chosen_val
            if chosen_src is not None:
                provenance[field] = chosen_src
                if chosen_src not in winning_sources:
                    winning_sources.append(chosen_src)

        out_row["field_provenance_json"] = json.dumps(
            provenance, ensure_ascii=False, sort_keys=True
        )
        out_row["matched_sources"] = ",".join(winning_sources)
        reconciled_rows.append(out_row)

    result_df = pd.DataFrame(reconciled_rows)
    n_total = max(len(result_df), 1)
    fill_rates = {
        field: round(
            sum(1 for r in reconciled_rows if _has_value(r.get(field))) / n_total,
            4,
        )
        for field in ("budget_amount", "budget_raw", "plot_summary", "countries")
    }
    report = {
        "require_as_of": require_as_of,
        "sources": source_names,
        "per_source_stats": per_source_stats,
        "dropped_non_as_of_rows": dropped_non_as_of,
        "reconciled_fill_rates": fill_rates,
    }
    return result_df, report


def export_fuzzy_audit_sample(
    matched_df: pd.DataFrame,
    output_path: Path,
    sample_size: int = 200,
    random_state: int = 42,
) -> Path:
    """Xuat toi da sample_size dong fuzzy match ngau nhien (co dinh seed) ra CSV de audit."""
    if "match_method" not in matched_df.columns:
        raise ValueError("matched_df is missing required column: 'match_method'")
    if isinstance(sample_size, bool) or sample_size < 0:
        raise ValueError(f"sample_size must be a non-negative integer, got {sample_size!r}")

    fuzzy_df = matched_df.loc[matched_df["match_method"] == "fuzzy"]
    audit_cols = [col for col in AUDIT_COLUMNS if col in fuzzy_df.columns]
    audit_source = fuzzy_df[audit_cols]

    if len(audit_source) > sample_size:
        audit_df = audit_source.sample(n=sample_size, random_state=random_state)
    else:
        audit_df = audit_source.copy()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    audit_df.to_csv(output_path, index=False)
    return output_path
