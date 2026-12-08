"""Tinh dac trung lich su dao dien va dien vien as-of t0 (vectorized, chong Data Leakage) - TV2."""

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
_DEFAULT_ORDERING = 2_147_483_647
_MIN_VALID_YEAR = 1800
_MAX_VALID_YEAR = 2100
_MIN_VALID_RATING = 1.0
_MAX_VALID_RATING = 10.0

PersonMeta = tuple[str | None, int | None, str | None]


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


def _clean_id_series(series: pd.Series) -> pd.Series:
    """Vectorized clean for identifier columns (tconst / nconst), rejecting containers."""
    if pd.api.types.is_string_dtype(series):
        cleaned = series.astype("string").str.strip()
        return cleaned.mask(cleaned == "", pd.NA)
    values = [_clean_str(v) for v in series.tolist()]
    return pd.Series(values, index=series.index, dtype="string")


def _to_finite_float_array(series: pd.Series) -> np.ndarray:
    """Vectorized float64 conversion rejecting bools, containers, and NaN/Inf."""
    if pd.api.types.is_bool_dtype(series):
        return np.full(len(series), np.nan, dtype=np.float64)
    if pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    else:
        sanitized = [
            None if isinstance(v, bool | list | tuple | dict | set | np.ndarray) else v
            for v in series.tolist()
        ]
        arr = pd.to_numeric(pd.Series(sanitized), errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    return np.where(np.isfinite(arr), arr, np.nan)


def _parse_year_array(series: pd.Series) -> np.ndarray:
    """Return float64 array of valid integer years in [1800, 2100] (NaN otherwise)."""
    arr = _to_finite_float_array(series)
    valid = np.isfinite(arr)
    rounded = np.full(len(arr), np.nan, dtype=np.float64)
    if valid.any():
        r = np.rint(arr[valid])
        in_range = (r >= _MIN_VALID_YEAR) & (r <= _MAX_VALID_YEAR)
        valid_idx = np.flatnonzero(valid)[in_range]
        rounded[valid_idx] = r[in_range]
    return rounded


def _date_series_to_yyyymmdd(series: pd.Series) -> np.ndarray:
    """Convert a Series of dates/datetimes/ISO strings into float64 YYYYMMDD keys (NaN on bad)."""
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = series
    else:
        raw_vals = series.tolist()
        cleaned_vals: list[Any] = []
        for val in raw_vals:
            if val is None or isinstance(val, bool | list | tuple | dict | set | np.ndarray):
                cleaned_vals.append(None)
            elif isinstance(val, pd.Timestamp):
                cleaned_vals.append(None if pd.isna(val) else val.date())
            elif isinstance(val, datetime):
                cleaned_vals.append(val.date())
            elif isinstance(val, date):
                cleaned_vals.append(val)
            elif isinstance(val, str):
                s = val.strip()
                cleaned_vals.append(s[:10] if len(s) >= 10 else None)
            else:
                cleaned_vals.append(None)
        dt = pd.to_datetime(pd.Series(cleaned_vals), format="%Y-%m-%d", errors="coerce")

    out = np.full(len(series), np.nan, dtype=np.float64)
    valid = dt.notna().to_numpy()
    if valid.any():
        dt_valid = dt.loc[valid]
        out[valid] = (
            dt_valid.dt.year.to_numpy(dtype=np.float64) * 10_000.0
            + dt_valid.dt.month.to_numpy(dtype=np.float64) * 100.0
            + dt_valid.dt.day.to_numpy(dtype=np.float64)
        )
    return out


def _extract_time_key_array(df: pd.DataFrame, *, use_date_mode: bool) -> np.ndarray:
    """Build sortable numeric time keys: YYYYMMDD in date mode, YYYY in year mode."""
    n = len(df)
    if not use_date_mode:
        if "start_year" not in df.columns:
            return np.full(n, np.nan, dtype=np.float64)
        return _parse_year_array(df["start_year"])

    time_keys = np.full(n, np.nan, dtype=np.float64)
    for col in ("as_of_date", "release_date"):
        if col not in df.columns:
            continue
        missing = np.isnan(time_keys)
        if not missing.any():
            break
        parsed = _date_series_to_yyyymmdd(df[col])
        time_keys = np.where(missing, parsed, time_keys)

    # Fail-closed fallback within date mode: end of year (YYYY1231) prevents same-year leakage.
    missing = np.isnan(time_keys)
    if missing.any() and "start_year" in df.columns:
        years = _parse_year_array(df["start_year"])
        fallback = np.where(np.isfinite(years), years * 10_000.0 + 1231.0, np.nan)
        time_keys = np.where(missing, fallback, time_keys)

    return time_keys


def _filter_by_category(df: pd.DataFrame, categories: frozenset[str]) -> pd.DataFrame:
    if "category" not in df.columns:
        return df
    normalized = df["category"].astype("string").str.strip().str.lower()
    return df.loc[normalized.isin(categories)]


def _prepare_deduped_credits_frame(
    df: pd.DataFrame,
    *,
    use_date_mode: bool,
    min_votes: int,
) -> pd.DataFrame:
    """Vectorized clean, qualifying-rating mask, and order-independent (tconst, nconst) dedup."""
    tconst_s = _clean_id_series(df["tconst"])
    nconst_s = _clean_id_series(df["nconst"])
    valid_ids = tconst_s.notna() & nconst_s.notna()
    if not valid_ids.any():
        return pd.DataFrame(columns=["tconst", "nconst", "ordering", "time_key", "qual_rating"])

    sub = df.loc[valid_ids]
    n = len(sub)

    if "ordering" in sub.columns:
        ord_float = _to_finite_float_array(sub["ordering"])
        ordering = np.where(np.isfinite(ord_float), np.rint(ord_float), _DEFAULT_ORDERING).astype(
            np.int64
        )
    else:
        ordering = np.full(n, _DEFAULT_ORDERING, dtype=np.int64)

    time_key = _extract_time_key_array(sub, use_date_mode=use_date_mode)

    if "average_rating" in sub.columns:
        ratings = _to_finite_float_array(sub["average_rating"])
        qual_mask = (
            np.isfinite(ratings) & (ratings >= _MIN_VALID_RATING) & (ratings <= _MAX_VALID_RATING)
        )
        if "num_votes" in sub.columns:
            votes = _to_finite_float_array(sub["num_votes"])
            qual_mask &= np.isfinite(votes) & (votes >= float(min_votes))
        qual_rating = np.where(qual_mask, ratings, np.nan)
    else:
        qual_rating = np.full(n, np.nan, dtype=np.float64)

    work = pd.DataFrame(
        {
            "tconst": tconst_s.loc[valid_ids].to_numpy(dtype=object),
            "nconst": nconst_s.loc[valid_ids].to_numpy(dtype=object),
            "ordering": ordering,
            "time_key": time_key,
            "qual_rating": qual_rating,
            "_has_rating": np.where(np.isfinite(qual_rating), 0, 1).astype(np.int8),
            "_has_time": np.where(np.isfinite(time_key), 0, 1).astype(np.int8),
        }
    )
    deduped = (
        work.sort_values(
            ["tconst", "nconst", "ordering", "_has_rating", "_has_time"],
            kind="mergesort",
        )
        .drop_duplicates(subset=["tconst", "nconst"], keep="first")
        .drop(columns=["_has_rating", "_has_time"])
        .reset_index(drop=True)
    )
    return deduped


def _attach_strictly_prior_person_stats(deduped: pd.DataFrame) -> pd.DataFrame:
    """Vectorized Emit-First Prefix Sum per (nconst, time_key): strictly prior movies only."""
    if deduped.empty:
        return deduped.assign(
            prev_count=pd.Series(dtype="int64"),
            prev_sum=pd.Series(dtype="float64"),
            prev_avg=pd.Series(dtype="float64"),
        )

    out = deduped.copy()
    has_time = out["time_key"].notna()
    if not has_time.any():
        out["prev_count"] = np.int64(0)
        out["prev_sum"] = 0.0
        out["prev_avg"] = np.nan
        return out

    timed = out.loc[has_time, ["nconst", "time_key", "qual_rating"]].copy()
    timed["_is_qual"] = timed["qual_rating"].notna().astype(np.int64)
    timed["_qual_val"] = timed["qual_rating"].fillna(0.0)

    # Aggregate same-time-key bucket first so same-time films NEVER leak into each other.
    buckets = timed.groupby(["nconst", "time_key"], sort=True, as_index=False).agg(
        b_cnt=("_is_qual", "sum"), b_sum=("_qual_val", "sum")
    )
    grouped_person = buckets.groupby("nconst", sort=False)
    buckets["prev_count"] = grouped_person["b_cnt"].cumsum() - buckets["b_cnt"]
    buckets["prev_sum"] = grouped_person["b_sum"].cumsum() - buckets["b_sum"]
    prev_cnt_arr = buckets["prev_count"].to_numpy(dtype=np.float64)
    prev_sum_arr = buckets["prev_sum"].to_numpy(dtype=np.float64)
    buckets["prev_avg"] = np.where(
        prev_cnt_arr > 0.0,
        np.divide(
            prev_sum_arr,
            prev_cnt_arr,
            out=np.full_like(prev_sum_arr, np.nan),
            where=prev_cnt_arr > 0.0,
        ),
        np.nan,
    )

    merged = out.merge(
        buckets[["nconst", "time_key", "prev_count", "prev_sum", "prev_avg"]],
        on=["nconst", "time_key"],
        how="left",
    )
    merged["prev_count"] = merged["prev_count"].fillna(0).astype("int64")
    merged["prev_sum"] = merged["prev_sum"].fillna(0.0).astype("float64")
    merged["prev_avg"] = merged["prev_avg"].astype("float64")
    return merged


def _aggregate_movie_role_frame(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    count_col: str,
    avg_col: str,
    debut_col: str,
) -> pd.DataFrame:
    """Tong hop lich su theo phim bang trung binh co trong so sum(prev_sum)/sum(prev_n)."""
    if frame.empty:
        return pd.DataFrame(columns=list(columns))

    agg = frame.groupby("tconst", sort=True, as_index=False).agg(
        **{
            count_col: ("prev_count", "sum"),
            "_prev_sum": ("prev_sum", "sum"),
        }
    )
    agg[count_col] = agg[count_col].astype("int64")
    cnt_arr = agg[count_col].to_numpy(dtype=np.float64)
    sum_arr = agg["_prev_sum"].to_numpy(dtype=np.float64)
    agg[avg_col] = np.where(
        cnt_arr > 0.0,
        np.divide(sum_arr, cnt_arr, out=np.full_like(sum_arr, np.nan), where=cnt_arr > 0.0),
        np.nan,
    ).astype("float64")
    agg[debut_col] = (agg[count_col] == 0).astype("int64")
    return agg[list(columns)]


def compute_director_history_asof(
    df: pd.DataFrame,
    min_num_votes: int | None = None,
    top_k: int = 1,
) -> pd.DataFrame:
    """Tinh lich su dao dien (rank-1 theo ordering, nconst) chi tu phim truoc t0.

    Khi co cot num_votes, chi tinh lich su tu cac phim dat >= min_num_votes
    (mac dinh settings.MIN_NUM_VOTES = 100) va average_rating trong [1, 10].
    """
    _validate_history_df(df)
    valid_top_k = _validate_top_k(top_k)
    min_votes = _resolve_min_num_votes(min_num_votes)
    filtered = _filter_by_category(df, DIRECTOR_CATEGORIES)
    if filtered.empty:
        return pd.DataFrame(columns=list(DIRECTOR_OUTPUT_COLUMNS))

    use_date_mode = "as_of_date" in filtered.columns or "release_date" in filtered.columns
    deduped = _prepare_deduped_credits_frame(
        filtered,
        use_date_mode=use_date_mode,
        min_votes=min_votes,
    )
    # Compute full career stats BEFORE slicing credit_rank <= top_k (matches TV3 notebook Cell 6).
    with_stats = _attach_strictly_prior_person_stats(deduped)
    if with_stats.empty:
        return pd.DataFrame(columns=list(DIRECTOR_OUTPUT_COLUMNS))

    top_directors = (
        with_stats.sort_values(["tconst", "ordering", "nconst"], kind="mergesort")
        .groupby("tconst", sort=False)
        .head(valid_top_k)
    )
    return _aggregate_movie_role_frame(
        top_directors,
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
    deduped = _prepare_deduped_credits_frame(
        filtered,
        use_date_mode=use_date_mode,
        min_votes=min_votes,
    )
    # Compute full career stats BEFORE slicing top_k billing order.
    with_stats = _attach_strictly_prior_person_stats(deduped)
    if with_stats.empty:
        return pd.DataFrame(columns=list(CAST_OUTPUT_COLUMNS))

    top_cast = (
        with_stats.sort_values(["tconst", "ordering", "nconst"], kind="mergesort")
        .groupby("tconst", sort=False)
        .head(valid_top_k)
    )
    return _aggregate_movie_role_frame(
        top_cast,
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
    if use_date_mode:
        cutoff_date = as_of if isinstance(as_of, date) else date(as_of, 1, 1)
        cutoff_key = float(cutoff_date.year * 10_000 + cutoff_date.month * 100 + cutoff_date.day)
    else:
        cutoff_key = float(as_of)

    deduped = _prepare_deduped_credits_frame(
        role_df,
        use_date_mode=use_date_mode,
        min_votes=min_votes,
    )
    if deduped.empty:
        return 0, None, 1

    prior = deduped.loc[
        deduped["time_key"].notna()
        & deduped["qual_rating"].notna()
        & (deduped["time_key"] < cutoff_key)
    ]
    if prior.empty:
        return 0, None, 1

    total_count = int(len(prior))
    total_sum = float(prior["qual_rating"].sum())
    avg_rating = float(total_sum / total_count) if total_count > 0 else None
    is_debut = 1 if total_count == 0 else 0
    return total_count, avg_rating, is_debut


def _parse_as_of_cutoff(as_of: date | int) -> date | int:
    if isinstance(as_of, pd.Timestamp):
        if pd.isna(as_of):
            raise ValueError("as_of must not be NaT")
        return as_of.date()
    if isinstance(as_of, datetime):
        return as_of.date()
    if isinstance(as_of, date):
        return as_of
    if not isinstance(as_of, bool) and isinstance(as_of, int):
        return as_of
    raise ValueError(f"as_of must be a date or int year, got {as_of!r}")


def _build_role_lookup_dict(
    history_df: pd.DataFrame,
    *,
    categories: frozenset[str],
    has_date_cols: bool,
    min_votes: int,
) -> dict[str, list[tuple[float, float]]]:
    role_df = _filter_by_category(history_df, categories)
    if role_df.empty:
        return {}

    deduped = _prepare_deduped_credits_frame(
        role_df,
        use_date_mode=has_date_cols,
        min_votes=min_votes,
    )
    if deduped.empty:
        return {}

    valid = deduped.loc[deduped["time_key"].notna() & deduped["qual_rating"].notna()]
    if valid.empty:
        return {}

    index: dict[str, list[tuple[float, float]]] = {}
    for nconst, time_key, rating in zip(
        valid["nconst"].tolist(),
        valid["time_key"].tolist(),
        valid["qual_rating"].tolist(),
        strict=True,
    ):
        index.setdefault(str(nconst), []).append((float(time_key), float(rating)))
    return index


def _query_role_lookup_dict(
    role_index: dict[str, list[tuple[float, float]]],
    target_nconsts: list[str],
    *,
    cutoff_key: float,
    convert_year_to_date: bool,
) -> tuple[int, float | None, int]:
    if not target_nconsts or not role_index:
        return 0, None, 1

    total_count = 0
    total_sum = 0.0
    for nconst in target_nconsts:
        entries = role_index.get(nconst)
        if not entries:
            continue
        for tk, rating in entries:
            cmp_key = tk * 10_000.0 + 1231.0 if convert_year_to_date else tk
            if cmp_key < cutoff_key:
                total_sum += rating
                total_count += 1

    avg_rating = float(total_sum / total_count) if total_count > 0 else None
    is_debut = 1 if total_count == 0 else 0
    return total_count, avg_rating, is_debut


def _build_people_meta_dict(people_df: pd.DataFrame | None) -> dict[str, PersonMeta]:
    """Build O(1) nconst -> (primary_name, birth_year, primary_profession) lookup dict."""
    if people_df is None or people_df.empty or "nconst" not in people_df.columns:
        return {}

    nconsts = _clean_id_series(people_df["nconst"])
    valid_mask = nconsts.notna()
    if not valid_mask.any():
        return {}

    sub = people_df.loc[valid_mask]
    names = sub["primary_name"].tolist() if "primary_name" in sub.columns else [None] * len(sub)
    profs = (
        sub["primary_profession"].tolist()
        if "primary_profession" in sub.columns
        else [None] * len(sub)
    )
    birth_arr = (
        _parse_year_array(sub["birth_year"])
        if "birth_year" in sub.columns
        else np.full(len(sub), np.nan, dtype=np.float64)
    )

    meta: dict[str, PersonMeta] = {}
    for nconst, raw_name, raw_birth, raw_prof in zip(
        nconsts.loc[valid_mask].tolist(),
        names,
        birth_arr.tolist(),
        profs,
        strict=True,
    ):
        clean_name = _clean_str(raw_name)
        clean_prof = _clean_str(raw_prof)
        if clean_name == r"\N":
            clean_name = None
        if clean_prof == r"\N":
            clean_prof = None
        birth_year = int(raw_birth) if np.isfinite(raw_birth) else None
        meta[str(nconst)] = (clean_name, birth_year, clean_prof)
    return meta


class PeopleHistoryIndex:
    """Chi muc RAM theo nconst (O(1) lookup) cho serving < 60ms (FR-DP-06 / NFR-PF-01)."""

    def __init__(
        self,
        director_index: dict[str, list[tuple[float, float]]],
        cast_index: dict[str, list[tuple[float, float]]],
        *,
        has_date_cols: bool,
        min_num_votes: int,
        people_meta: dict[str, PersonMeta] | None = None,
    ) -> None:
        self._director_index = director_index
        self._cast_index = cast_index
        self._people_meta: dict[str, PersonMeta] = people_meta or {}
        self.has_date_cols = has_date_cols
        self.min_num_votes = min_num_votes

    def get_person_meta(self, nconst: str) -> PersonMeta | None:
        """Tra cuu (primary_name, birth_year, primary_profession) trong O(1)."""
        return self._people_meta.get(nconst)

    @classmethod
    def from_dataframe(
        cls,
        history_df: pd.DataFrame,
        *,
        people_df: pd.DataFrame | None = None,
        min_num_votes: int | None = None,
    ) -> "PeopleHistoryIndex":
        min_votes = _resolve_min_num_votes(min_num_votes)
        people_meta = _build_people_meta_dict(people_df)
        if history_df.empty:
            return cls(
                {},
                {},
                has_date_cols=True,
                min_num_votes=min_votes,
                people_meta=people_meta,
            )

        _validate_history_df(history_df)
        has_date_cols = "as_of_date" in history_df.columns or "release_date" in history_df.columns
        director_index = _build_role_lookup_dict(
            history_df,
            categories=DIRECTOR_CATEGORIES,
            has_date_cols=has_date_cols,
            min_votes=min_votes,
        )
        cast_index = _build_role_lookup_dict(
            history_df,
            categories=CAST_CATEGORIES,
            has_date_cols=has_date_cols,
            min_votes=min_votes,
        )
        return cls(
            director_index,
            cast_index,
            has_date_cols=has_date_cols,
            min_num_votes=min_votes,
            people_meta=people_meta,
        )

    def lookup(
        self,
        director_nconsts: Sequence[str],
        cast_nconsts: Sequence[str],
        as_of: date | int,
        top_k: int = 3,
    ) -> dict[str, float | int | None]:
        """Tra cuu lich su dao dien (rank-1) & top-K dien vien strictly < as_of trong O(1)."""
        valid_top_k = _validate_top_k(top_k)
        parsed_as_of = _parse_as_of_cutoff(as_of)

        use_date_mode = isinstance(parsed_as_of, date) or self.has_date_cols
        if use_date_mode:
            cutoff_date = (
                parsed_as_of if isinstance(parsed_as_of, date) else date(parsed_as_of, 1, 1)
            )
            cutoff_key = float(
                cutoff_date.year * 10_000 + cutoff_date.month * 100 + cutoff_date.day
            )
        else:
            cutoff_key = float(parsed_as_of)

        convert_year_to_date = use_date_mode and not self.has_date_cols
        clean_directors = _normalize_nconst_sequence(director_nconsts)[:1]
        clean_cast = _normalize_nconst_sequence(cast_nconsts)[:valid_top_k]

        dir_count, dir_avg, dir_debut = _query_role_lookup_dict(
            self._director_index,
            clean_directors,
            cutoff_key=cutoff_key,
            convert_year_to_date=convert_year_to_date,
        )
        cast_count, cast_avg, cast_debut = _query_role_lookup_dict(
            self._cast_index,
            clean_cast,
            cutoff_key=cutoff_key,
            convert_year_to_date=convert_year_to_date,
        )
        return {
            "director_prev_movies_count": dir_count,
            "director_prev_avg_rating": dir_avg,
            "is_debut_director": dir_debut,
            "cast_top3_prev_movies_sum": cast_count,
            "cast_top3_prev_avg_rating": cast_avg,
            "is_debut_cast": cast_debut,
        }


def lookup_people_history_asof(
    history_df: pd.DataFrame,
    director_nconsts: Sequence[str],
    cast_nconsts: Sequence[str],
    as_of: date | int,
    top_k: int = 3,
    min_num_votes: int | None = None,
) -> dict[str, float | int | None]:
    """Tra cuu lich su dao dien (rank-1) va top-K dien vien strictly < as_of cho 1 phim moi."""
    valid_top_k = _validate_top_k(top_k)
    min_votes = _resolve_min_num_votes(min_num_votes)
    parsed_as_of = _parse_as_of_cutoff(as_of)

    if not history_df.empty:
        _validate_history_df(history_df)

    clean_directors = _normalize_nconst_sequence(director_nconsts)[:1]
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
