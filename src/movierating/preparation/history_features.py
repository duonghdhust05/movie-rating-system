"""Tinh dac trung lich su dao dien va dien vien as-of t0 (chong Data Leakage) (Owner: TV2)."""

from collections.abc import Sequence
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd

from movierating.config import settings

DIRECTOR_CATEGORIES: frozenset[str] = frozenset({"director"})
CAST_CATEGORIES: frozenset[str] = frozenset({"actor", "actress"})
DIRECTOR_OUTPUT_COLUMNS: tuple[str, ...] = (
    "tconst",
    "director_prev_movies_count",
    "director_prev_avg_rating",
    "is_debut_director",
)
CAST_OUTPUT_COLUMNS: tuple[str, ...] = (
    "tconst",
    "cast_top3_prev_movies_sum",
    "cast_top3_prev_avg_rating",
    "is_debut_cast",
)
_TIME_COLUMNS: tuple[str, ...] = ("as_of_date", "release_date", "start_year")
_DEFAULT_ORDERING = 999_999
_MIN_VALID_YEAR = 1800
_MAX_VALID_YEAR = 2100


def _resolve_min_num_votes(min_num_votes: int | None) -> int:
    resolved = settings.MIN_NUM_VOTES if min_num_votes is None else min_num_votes
    if isinstance(resolved, bool) or not isinstance(resolved, int) or resolved < 0:
        raise ValueError(f"min_num_votes must be a non-negative integer, got {resolved!r}")
    return resolved


def _validate_top_k(top_k: int) -> int:
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
        raise ValueError(f"top_k must be a positive integer, got {top_k!r}")
    return top_k


def _validate_history_df(df: pd.DataFrame) -> None:
    cols = set(df.columns)
    missing = sorted({"tconst", "nconst"} - cols)
    if missing:
        raise ValueError(f"history_df is missing required columns: {missing}")
    if not (cols & set(_TIME_COLUMNS)):
        raise ValueError(
            f"history_df is missing required columns: at least one of {list(_TIME_COLUMNS)}"
        )


def _clean_str(value: Any) -> str | None:
    if value is None or isinstance(value, list | tuple | dict | set | np.ndarray):
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    if pd.isna(value):
        return None
    stripped = str(value).strip()
    return stripped or None


def _parse_finite_float(value: Any) -> float | None:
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
    return num if np.isfinite(num) else None


def _parse_int_year(value: Any) -> int | None:
    num = _parse_finite_float(value)
    if num is None:
        return None
    year = round(num)
    if _MIN_VALID_YEAR <= year <= _MAX_VALID_YEAR:
        return int(year)
    return None


def _parse_date(value: Any) -> date | None:
    if (
        value is None
        or isinstance(value, bool)
        or isinstance(value, list | tuple | dict | set | np.ndarray)
    ):
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.date()
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if len(stripped) >= 10:
            try:
                return date.fromisoformat(stripped[:10])
            except ValueError:
                return None
    return None


def _parse_ordering(value: Any) -> int:
    num = _parse_finite_float(value)
    if num is None:
        return _DEFAULT_ORDERING
    return int(round(num))


def _extract_time_key(row: dict[str, Any], *, use_date_mode: bool) -> date | int | None:
    if use_date_mode:
        for col in ("as_of_date", "release_date"):
            parsed = _parse_date(row.get(col))
            if parsed is not None:
                return parsed
        year = _parse_int_year(row.get("start_year"))
        # Fail-closed fallback within date mode: end of year prevents same-year leakage.
        return date(year, 12, 31) if year is not None else None
    return _parse_int_year(row.get("start_year"))


def _qualifying_rating(
    row: dict[str, Any],
    *,
    has_votes_col: bool,
    min_votes: int,
) -> float | None:
    rating = _parse_finite_float(row.get("average_rating"))
    if rating is None or rating <= 0.0:
        return None
    if has_votes_col:
        votes = _parse_finite_float(row.get("num_votes"))
        if votes is None or votes < min_votes:
            return None
    return rating


def _filter_by_category(df: pd.DataFrame, categories: frozenset[str]) -> pd.DataFrame:
    if "category" not in df.columns:
        return df
    normalized = df["category"].astype("string").str.strip().str.lower()
    return df.loc[normalized.isin(categories)]


def _deduplicate_credit_rows(
    df: pd.DataFrame,
    *,
    use_date_mode: bool,
    has_votes_col: bool,
    min_votes: int,
) -> list[dict[str, Any]]:
    """Deduplicate (tconst, nconst) deterministically independent of row order."""
    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for raw_row in df.to_dict(orient="records"):
        tconst = _clean_str(raw_row.get("tconst"))
        nconst = _clean_str(raw_row.get("nconst"))
        if tconst is None or nconst is None:
            continue

        time_key = _extract_time_key(raw_row, use_date_mode=use_date_mode)
        qual_rating = _qualifying_rating(
            raw_row,
            has_votes_col=has_votes_col,
            min_votes=min_votes,
        )
        ordering = _parse_ordering(raw_row.get("ordering"))
        normalized_row = {
            "tconst": tconst,
            "nconst": nconst,
            "ordering": ordering,
            "time_key": time_key,
            "qual_rating": qual_rating,
        }

        pair = (tconst, nconst)
        existing = deduped.get(pair)
        if existing is None or _credit_priority(normalized_row) < _credit_priority(existing):
            deduped[pair] = normalized_row

    return list(deduped.values())


def _credit_priority(row: dict[str, Any]) -> tuple[int, int, int]:
    has_rating = 0 if row["qual_rating"] is not None else 1
    has_time = 0 if row["time_key"] is not None else 1
    return (row["ordering"], has_rating, has_time)


def _compute_person_movie_stats(
    rows: list[dict[str, Any]],
) -> dict[tuple[str, str], tuple[int, float | None]]:
    """Compute strictly-prior (prev_count, prev_avg_rating) via Emit-First Prefix Sum."""
    by_person: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_person.setdefault(row["nconst"], []).append(row)

    stats: dict[tuple[str, str], tuple[int, float | None]] = {}
    for nconst, person_rows in by_person.items():
        buckets: dict[Any, list[dict[str, Any]]] = {}
        for row in person_rows:
            time_key = row["time_key"]
            if time_key is None:
                stats[(row["tconst"], nconst)] = (0, None)
            else:
                buckets.setdefault(time_key, []).append(row)

        running_count = 0
        running_rating_sum = 0.0
        for time_key in sorted(buckets):
            bucket = buckets[time_key]
            # Emit BEFORE accumulating so same-time films never leak into each other.
            prev_avg = running_rating_sum / running_count if running_count > 0 else None
            for row in bucket:
                stats[(row["tconst"], nconst)] = (running_count, prev_avg)

            for row in bucket:
                qual_rating = row["qual_rating"]
                if qual_rating is not None:
                    running_count += 1
                    running_rating_sum += qual_rating

    return stats


def _aggregate_role_stats(
    person_stats: Sequence[tuple[int, float | None]],
) -> tuple[int, float | None, int]:
    total_count = sum(count for count, _avg in person_stats)
    valid_avgs = [avg for _count, avg in person_stats if avg is not None]
    avg_rating = float(sum(valid_avgs) / len(valid_avgs)) if valid_avgs else None
    is_debut = 1 if total_count == 0 else 0
    return total_count, avg_rating, is_debut


def _format_history_output(
    rows: list[dict[str, Any]],
    columns: tuple[str, ...],
    count_col: str,
    avg_col: str,
    debut_col: str,
) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=list(columns))
    out = pd.DataFrame(rows, columns=list(columns))
    out[count_col] = out[count_col].astype("int64")
    out[avg_col] = pd.to_numeric(out[avg_col], errors="coerce").astype("float64")
    out[debut_col] = out[debut_col].astype("int64")
    return out


def compute_director_history_asof(
    df: pd.DataFrame,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Tinh director_prev_movies_count va director_prev_avg_rating chi tu phim truoc t0.

    Khi co cot num_votes, chi tinh lich su tu cac phim dat >= min_num_votes
    (mac dinh settings.MIN_NUM_VOTES = 100).
    """
    _validate_history_df(df)
    min_votes = _resolve_min_num_votes(min_num_votes)
    filtered = _filter_by_category(df, DIRECTOR_CATEGORIES)
    if filtered.empty:
        return pd.DataFrame(columns=list(DIRECTOR_OUTPUT_COLUMNS))

    use_date_mode = "as_of_date" in filtered.columns or "release_date" in filtered.columns
    has_votes_col = "num_votes" in filtered.columns
    deduped_rows = _deduplicate_credit_rows(
        filtered,
        use_date_mode=use_date_mode,
        has_votes_col=has_votes_col,
        min_votes=min_votes,
    )
    pair_stats = _compute_person_movie_stats(deduped_rows)

    by_movie: dict[str, list[dict[str, Any]]] = {}
    for row in deduped_rows:
        by_movie.setdefault(row["tconst"], []).append(row)

    output_rows: list[dict[str, Any]] = []
    for tconst in sorted(by_movie):
        movie_stats = [pair_stats[(tconst, row["nconst"])] for row in by_movie[tconst]]
        total_count, avg_rating, is_debut = _aggregate_role_stats(movie_stats)
        output_rows.append(
            {
                "tconst": tconst,
                "director_prev_movies_count": total_count,
                "director_prev_avg_rating": avg_rating,
                "is_debut_director": is_debut,
            }
        )

    return _format_history_output(
        output_rows,
        DIRECTOR_OUTPUT_COLUMNS,
        "director_prev_movies_count",
        "director_prev_avg_rating",
        "is_debut_director",
    )


def compute_cast_history_asof(
    df: pd.DataFrame,
    top_k: int = 3,
    min_num_votes: int | None = None,
) -> pd.DataFrame:
    """Tinh cast_top3_prev_avg_rating va cast_top3_prev_movies_sum chi tu phim truoc t0."""
    _validate_history_df(df)
    valid_top_k = _validate_top_k(top_k)
    min_votes = _resolve_min_num_votes(min_num_votes)
    filtered = _filter_by_category(df, CAST_CATEGORIES)
    if filtered.empty:
        return pd.DataFrame(columns=list(CAST_OUTPUT_COLUMNS))

    use_date_mode = "as_of_date" in filtered.columns or "release_date" in filtered.columns
    has_votes_col = "num_votes" in filtered.columns
    deduped_rows = _deduplicate_credit_rows(
        filtered,
        use_date_mode=use_date_mode,
        has_votes_col=has_votes_col,
        min_votes=min_votes,
    )
    # Compute full career stats BEFORE slicing top_k billing order.
    pair_stats = _compute_person_movie_stats(deduped_rows)

    by_movie: dict[str, list[dict[str, Any]]] = {}
    for row in deduped_rows:
        by_movie.setdefault(row["tconst"], []).append(row)

    output_rows: list[dict[str, Any]] = []
    for tconst in sorted(by_movie):
        top_cast = sorted(
            by_movie[tconst],
            key=lambda r: (r["ordering"], r["nconst"]),
        )[:valid_top_k]
        movie_stats = [pair_stats[(tconst, row["nconst"])] for row in top_cast]
        total_count, avg_rating, is_debut = _aggregate_role_stats(movie_stats)
        output_rows.append(
            {
                "tconst": tconst,
                "cast_top3_prev_movies_sum": total_count,
                "cast_top3_prev_avg_rating": avg_rating,
                "is_debut_cast": is_debut,
            }
        )

    return _format_history_output(
        output_rows,
        CAST_OUTPUT_COLUMNS,
        "cast_top3_prev_movies_sum",
        "cast_top3_prev_avg_rating",
        "is_debut_cast",
    )


def _normalize_nconst_sequence(nconsts: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in nconsts:
        val = _clean_str(item)
        if val is not None and val not in seen:
            seen.add(val)
            cleaned.append(val)
    return cleaned


def _lookup_role_stats(
    history_df: pd.DataFrame,
    target_nconsts: list[str],
    *,
    as_of: date | int,
    categories: frozenset[str],
    min_votes: int,
) -> tuple[int, float | None, int]:
    if not target_nconsts or history_df.empty:
        return 0, None, 1

    role_df = _filter_by_category(history_df, categories)
    if role_df.empty:
        return 0, None, 1

    role_df = role_df.loc[role_df["nconst"].astype("string").str.strip().isin(target_nconsts)]
    if role_df.empty:
        return 0, None, 1

    has_date_cols = "as_of_date" in role_df.columns or "release_date" in role_df.columns
    use_date_mode = isinstance(as_of, date) or has_date_cols
    cutoff: date | int = (
        as_of if isinstance(as_of, date) else date(as_of, 1, 1) if use_date_mode else as_of
    )

    has_votes_col = "num_votes" in role_df.columns
    deduped_rows = _deduplicate_credit_rows(
        role_df,
        use_date_mode=use_date_mode,
        has_votes_col=has_votes_col,
        min_votes=min_votes,
    )

    per_person_ratings: dict[str, list[float]] = {nc: [] for nc in target_nconsts}
    for row in deduped_rows:
        time_key = row["time_key"]
        qual_rating = row["qual_rating"]
        if time_key is None or qual_rating is None:
            continue
        if time_key < cutoff:
            per_person_ratings[row["nconst"]].append(qual_rating)

    person_stats: list[tuple[int, float | None]] = []
    for nc in target_nconsts:
        ratings = per_person_ratings[nc]
        if ratings:
            person_stats.append((len(ratings), sum(ratings) / len(ratings)))
        else:
            person_stats.append((0, None))

    return _aggregate_role_stats(person_stats)


def lookup_people_history_asof(
    history_df: pd.DataFrame,
    director_nconsts: Sequence[str],
    cast_nconsts: Sequence[str],
    as_of: date | int,
    top_k: int = 3,
    min_num_votes: int | None = None,
) -> dict[str, float | int | None]:
    """Tra cuu lich su dao dien va top-K dien vien strictly < as_of cho 1 phim moi."""
    valid_top_k = _validate_top_k(top_k)
    min_votes = _resolve_min_num_votes(min_num_votes)

    parsed_as_of: date | int
    if isinstance(as_of, pd.Timestamp):
        if pd.isna(as_of):
            raise ValueError("as_of must not be NaT")
        parsed_as_of = as_of.date()
    elif isinstance(as_of, datetime):
        parsed_as_of = as_of.date()
    elif isinstance(as_of, date):
        parsed_as_of = as_of
    elif not isinstance(as_of, bool) and isinstance(as_of, int):
        parsed_as_of = as_of
    else:
        raise ValueError(f"as_of must be a date or int year, got {as_of!r}")

    if not history_df.empty:
        _validate_history_df(history_df)

    clean_directors = _normalize_nconst_sequence(director_nconsts)
    clean_cast = _normalize_nconst_sequence(cast_nconsts)[:valid_top_k]

    dir_count, dir_avg, dir_debut = _lookup_role_stats(
        history_df,
        clean_directors,
        as_of=parsed_as_of,
        categories=DIRECTOR_CATEGORIES,
        min_votes=min_votes,
    )
    cast_count, cast_avg, cast_debut = _lookup_role_stats(
        history_df,
        clean_cast,
        as_of=parsed_as_of,
        categories=CAST_CATEGORIES,
        min_votes=min_votes,
    )

    return {
        "director_prev_movies_count": dir_count,
        "director_prev_avg_rating": dir_avg,
        "is_debut_director": dir_debut,
        "cast_top3_prev_movies_sum": cast_count,
        "cast_top3_prev_avg_rating": cast_avg,
        "is_debut_cast": cast_debut,
    }
