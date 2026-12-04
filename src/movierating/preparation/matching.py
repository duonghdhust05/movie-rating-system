"""Entity Resolution 2 tang (Exact ID P345 -> Fuzzy title + year) (Owner: TV2)."""

import re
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
_TITLE_YEAR_RE = re.compile(r"\((\d{4})\b")
_ISO_YEAR_RE = re.compile(r"^(\d{4})")
_MIN_VALID_YEAR = 1800
_MAX_VALID_YEAR = 2100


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


def _extract_wiki_year(row: dict[str, Any]) -> int | None:
    """Extract release year from wiki record: start_year -> release_year -> title -> as_of_date."""
    for key in ("start_year", "release_year"):
        parsed = _parse_int_year(row.get(key))
        if parsed is not None:
            return parsed

    enwiki_title = _clean_str(row.get("enwiki_title"))
    if enwiki_title is not None:
        title_match = _TITLE_YEAR_RE.search(enwiki_title)
        if title_match is not None:
            parsed = _parse_int_year(title_match.group(1))
            if parsed is not None:
                return parsed

    as_of = row.get("as_of_date")
    if isinstance(as_of, date | datetime | pd.Timestamp):
        return _parse_int_year(as_of.year)
    as_of_str = _clean_str(as_of)
    if as_of_str is not None:
        iso_match = _ISO_YEAR_RE.match(as_of_str)
        if iso_match is not None:
            return _parse_int_year(iso_match.group(1))
    return None


def _row_completeness_key(row: dict[str, Any]) -> tuple[int, int, str]:
    """Rank duplicate wiki rows with the same tconst by field completeness."""
    priority_count = sum(1 for col in _COMPLETENESS_PRIORITY_COLS if _has_value(row.get(col)))
    total_count = sum(1 for val in row.values() if _has_value(val))
    tie_breaker = _clean_str(row.get("enwiki_title")) or ""
    return (priority_count, total_count, tie_breaker)


def _validate_inputs(
    movies_df: pd.DataFrame,
    wiki_df: pd.DataFrame,
    fuzzy_threshold: int,
) -> None:
    """Fail-closed validation for threshold range and required DataFrame columns."""
    if isinstance(fuzzy_threshold, bool) or not (0 <= fuzzy_threshold <= 100):
        raise ValueError(f"fuzzy_threshold must be between 0 and 100, got {fuzzy_threshold!r}")

    missing_movies = REQUIRED_MOVIE_COLUMNS - set(movies_df.columns)
    if missing_movies:
        raise ValueError(f"movies_df is missing required columns: {sorted(missing_movies)}")

    if not wiki_df.empty and not ({"tconst", "enwiki_title"} & set(wiki_df.columns)):
        raise ValueError(
            "wiki_df is missing required columns: at least one of ['tconst', 'enwiki_title']"
        )


def _split_and_dedup_wiki(
    wiki_df: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], list[tuple[int, dict[str, Any]]]]:
    """Split wiki rows into smart-deduplicated tconst records and ID-less rows."""
    wiki_by_tconst: dict[str, dict[str, Any]] = {}
    wiki_without_id: list[tuple[int, dict[str, Any]]] = []

    for idx, row in enumerate(wiki_df.to_dict(orient="records")):
        tconst_id = _clean_str(row.get("tconst"))
        if tconst_id is not None:
            existing = wiki_by_tconst.get(tconst_id)
            if existing is None or _row_completeness_key(row) > _row_completeness_key(existing):
                wiki_by_tconst[tconst_id] = row
        else:
            wiki_without_id.append((idx, row))

    return wiki_by_tconst, wiki_without_id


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


def _run_fuzzy_tier(
    unmatched_movies: list[dict[str, Any]],
    wiki_without_id: list[tuple[int, dict[str, Any]]],
    fuzzy_threshold: int,
) -> tuple[dict[str, tuple[dict[str, Any], str, float]], int]:
    """Match ID-less wiki rows via year blocking (+-1) and all-pairs greedy 1-to-1 scoring."""
    if not unmatched_movies or not wiki_without_id:
        return {}, 0

    movies_by_year = _build_year_index(unmatched_movies)
    all_pairs: list[tuple[float, int, str, int, dict[str, Any]]] = []
    ambiguous_skipped = 0
    threshold = float(fuzzy_threshold)

    for wiki_idx, wiki_row in wiki_without_id:
        wiki_norm = normalize_title(_clean_str(wiki_row.get("enwiki_title")))
        wiki_year = _extract_wiki_year(wiki_row)
        if not wiki_norm or wiki_year is None:
            continue

        per_wiki: list[tuple[float, int, str]] = []
        for target_year in (wiki_year - 1, wiki_year, wiki_year + 1):
            for tconst, norm_titles in movies_by_year.get(target_year, ()):
                best_score = max(
                    float(fuzz.token_sort_ratio(wiki_norm, title)) for title in norm_titles
                )
                if best_score >= threshold:
                    per_wiki.append((best_score, abs(target_year - wiki_year), tconst))

        if not per_wiki:
            continue

        per_wiki.sort(key=lambda item: (-item[0], item[1], item[2]))
        if (
            len(per_wiki) >= 2
            and per_wiki[0][0] == per_wiki[1][0]
            and per_wiki[0][1] == per_wiki[1][1]
        ):
            ambiguous_skipped += 1
            continue

        for score, year_diff, tconst in per_wiki:
            all_pairs.append((score, year_diff, tconst, wiki_idx, wiki_row))

    all_pairs.sort(
        key=lambda item: (-item[0], item[1], item[2], _clean_str(item[4].get("enwiki_title")) or "")
    )

    fuzzy_matches: dict[str, tuple[dict[str, Any], str, float]] = {}
    used_wiki: set[int] = set()
    used_tconsts: set[str] = set()
    for score, _year_diff, tconst, wiki_idx, wiki_row in all_pairs:
        if wiki_idx in used_wiki or tconst in used_tconsts:
            continue
        used_wiki.add(wiki_idx)
        used_tconsts.add(tconst)
        fuzzy_matches[tconst] = (wiki_row, "fuzzy", round(score, 2))

    return fuzzy_matches, ambiguous_skipped


def match_imdb_and_wiki(
    movies_df: pd.DataFrame,
    wiki_df: pd.DataFrame,
    fuzzy_threshold: int = 92,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Ghep IMDb va Wikipedia theo tang 1 (tconst) va tang 2 (fuzzy), tra ve DF + funnel stats."""
    _validate_inputs(movies_df, wiki_df, fuzzy_threshold)

    wiki_payload_cols = [col for col in wiki_df.columns if col not in movies_df.columns]
    wiki_by_tconst, wiki_without_id = _split_and_dedup_wiki(wiki_df)

    movie_records: list[dict[str, Any]] = []
    seen_movie_tconsts: set[str] = set()
    for row in movies_df.to_dict(orient="records"):
        tconst = _clean_str(row.get("tconst"))
        if tconst is None or tconst in seen_movie_tconsts:
            continue
        seen_movie_tconsts.add(tconst)
        movie_records.append(row)

    matched_payload: dict[str, tuple[dict[str, Any], str, float]] = {}
    matched_wiki_ids: set[str] = set()
    unmatched_movies: list[dict[str, Any]] = []

    for movie in movie_records:
        tconst = str(movie["tconst"]).strip()
        wiki_row = wiki_by_tconst.get(tconst)
        if wiki_row is not None:
            matched_payload[tconst] = (wiki_row, "exact_id", 100.0)
            matched_wiki_ids.add(tconst)
        else:
            unmatched_movies.append(movie)

    exact_count = len(matched_wiki_ids)
    wiki_with_id_unmatched = len(wiki_by_tconst) - exact_count

    fuzzy_payload, ambiguous_skipped = _run_fuzzy_tier(
        unmatched_movies,
        wiki_without_id,
        fuzzy_threshold,
    )
    matched_payload.update(fuzzy_payload)
    fuzzy_count = len(fuzzy_payload)

    merged_rows: list[dict[str, Any]] = []
    for movie in movie_records:
        tconst = str(movie["tconst"]).strip()
        merged = dict(movie)
        match_entry = matched_payload.get(tconst)
        if match_entry is not None:
            wiki_row, method, score = match_entry
            for col in wiki_payload_cols:
                merged[col] = wiki_row.get(col)
            merged["match_method"] = method
            merged["match_score"] = score
        else:
            for col in wiki_payload_cols:
                merged[col] = None
            merged["match_method"] = "unmatched"
            merged["match_score"] = None
        merged_rows.append(merged)

    output_columns = list(movies_df.columns) + wiki_payload_cols + ["match_method", "match_score"]
    matched_df = pd.DataFrame(merged_rows, columns=output_columns)

    total_imdb = len(movie_records)
    total_matched = exact_count + fuzzy_count
    funnel_stats: dict[str, Any] = {
        "total_imdb_movies": total_imdb,
        "total_wiki_records": len(wiki_df),
        "exact_id_matches": exact_count,
        "fuzzy_matches": fuzzy_count,
        "total_matched": total_matched,
        "unmatched_imdb": total_imdb - total_matched,
        "match_rate": round(total_matched / total_imdb, 4) if total_imdb > 0 else 0.0,
        "ambiguous_fuzzy_skipped": ambiguous_skipped,
        "wiki_with_id_unmatched": wiki_with_id_unmatched,
    }
    return matched_df, funnel_stats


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
