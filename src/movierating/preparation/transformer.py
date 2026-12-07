"""FeatureTransformer chuan sklearn fit/transform dung chung cho Train (TV3) & API (TV5) - TV2."""

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import joblib
import numpy as np
import pandas as pd

from movierating.config import settings
from movierating.preparation.akas_features import ImdbAkasFeatureBlock
from movierating.preparation.cleaners import (
    FX_TO_USD,
    IMDB_GENRES,
    MAX_RUNTIME_MINUTES,
    MIN_RUNTIME_MINUTES,
    parse_budget_to_usd,
    parse_string_list,
)
from movierating.preparation.cohort import (
    assert_no_forbidden_columns,
    assign_temporal_split,
    extract_feature_matrix,
    filter_valid_cohort,
)
from movierating.preparation.history_features import (
    PeopleHistoryIndex,
    compute_cast_history_asof,
    compute_director_history_asof,
)
from movierating.preparation.matching import export_fuzzy_audit_sample, match_imdb_and_wiki
from movierating.preparation.text_features import (
    build_plot_embeddings,
    fit_plot_pca,
    load_pca_model,
    save_pca_model,
    transform_plot_embeddings,
)
from movierating.preparation.wikidata_extended_features import WikidataExtendedFeatureBlock
from movierating.storage.db import get_connection

TOP_COUNTRIES: tuple[str, ...] = (
    "United States",
    "United Kingdom",
    "India",
    "France",
    "Canada",
    "Japan",
    "Germany",
    "South Korea",
    "China",
    "Italy",
)
_COUNTRY_INDEX_MAP: dict[str, int] = {
    country.lower(): idx for idx, country in enumerate(TOP_COUNTRIES)
}
_COUNTRY_OTHER_IDX = len(TOP_COUNTRIES)
COUNTRY_COLUMNS: tuple[str, ...] = tuple(
    f"country_{country.replace(' ', '_')}" for country in TOP_COUNTRIES
) + ("country_Other",)
GENRE_COLUMNS: tuple[str, ...] = tuple(f"genre_{genre.replace('-', '_')}" for genre in IMDB_GENRES)
_GENRE_INDEX_MAP: dict[str, int] = {genre.lower(): idx for idx, genre in enumerate(IMDB_GENRES)}
_FX_TO_USD_LOWER: dict[str, float] = {key.lower(): rate for key, rate in FX_TO_USD.items()}

METADATA_COLUMNS: tuple[str, ...] = (
    "tconst",
    "release_year",
    "split",
    "target_rating",
    "eval_num_votes",
)
HISTORY_COLUMNS: tuple[str, ...] = (
    "director_prev_movies_count",
    "director_prev_avg_rating",
    "is_debut_director",
    "cast_top3_prev_movies_sum",
    "cast_top3_prev_avg_rating",
    "is_debut_cast",
)
FLOAT_BASE_COLUMNS: frozenset[str] = frozenset(
    {
        "runtime_minutes",
        "release_month",
        "budget_usd",
        "log_budget_usd",
        "director_prev_avg_rating",
        "cast_top3_prev_avg_rating",
    }
)


@runtime_checkable
class FeatureBlock(Protocol):
    """O cam chuan OCP cho nhom dac trung moi tu nguon du lieu moi (ADR-0001)."""

    name: str
    output_columns: tuple[str, ...]

    def fit(self, df: pd.DataFrame, *, train_mask: pd.Series | None = None) -> "FeatureBlock": ...

    def transform(self, df: pd.DataFrame) -> pd.DataFrame: ...


def build_feature_column_order(
    n_pca_components: int,
    extra_columns: Sequence[str] = (),
) -> list[str]:
    """Tra ve danh sach va thu tu cot chuan cho ma tran dac trung X."""
    return [
        "runtime_minutes",
        "release_month",
        "budget_usd",
        "log_budget_usd",
        "is_budget_missing",
        "num_production_companies",
        *COUNTRY_COLUMNS,
        *GENRE_COLUMNS,
        *HISTORY_COLUMNS,
        "plot_char_len",
        *(f"plot_emb_{i}" for i in range(n_pca_components)),
        *extra_columns,
    ]


def _query_df(db_conn: Any, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    cursor = db_conn.execute(sql, params) if params is not None else db_conn.execute(sql)
    if hasattr(cursor, "fetchdf"):
        return cursor.fetchdf()
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    return pd.DataFrame(rows, columns=columns)


def _vectorized_clean_runtime(df: pd.DataFrame) -> np.ndarray:
    """Vectorized runtime cleaning keeping finite values rounded within [30, 360]."""
    n = len(df)
    if "runtime_minutes" not in df.columns or n == 0:
        return np.full(n, np.nan, dtype=np.float64)

    series = df["runtime_minutes"]
    if pd.api.types.is_bool_dtype(series):
        return np.full(n, np.nan, dtype=np.float64)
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

    out = np.full(n, np.nan, dtype=np.float64)
    finite = np.isfinite(arr)
    if finite.any():
        rounded = np.rint(arr[finite])
        valid = (rounded >= MIN_RUNTIME_MINUTES) & (rounded <= MAX_RUNTIME_MINUTES)
        out[np.flatnonzero(finite)[valid]] = rounded[valid]
    return out


def _extract_month_from_series(series: pd.Series) -> np.ndarray:
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if pd.api.types.is_datetime64_any_dtype(series):
        dt = series
    else:
        cleaned: list[Any] = []
        for val in series.tolist():
            if val is None or isinstance(val, bool | list | tuple | dict | set | np.ndarray):
                cleaned.append(None)
            elif isinstance(val, pd.Timestamp):
                cleaned.append(None if pd.isna(val) else val.date())
            elif isinstance(val, datetime):
                cleaned.append(val.date())
            elif isinstance(val, date):
                cleaned.append(val)
            elif isinstance(val, str):
                s = val.strip()
                cleaned.append(s[:10] if len(s) >= 10 else None)
            else:
                cleaned.append(None)
        dt = pd.to_datetime(pd.Series(cleaned), format="%Y-%m-%d", errors="coerce")
    return dt.dt.month.to_numpy(dtype=np.float64, na_value=np.nan)


def _vectorized_release_month(df: pd.DataFrame) -> np.ndarray:
    n = len(df)
    months = np.full(n, np.nan, dtype=np.float64)
    if n == 0:
        return months
    for col in ("as_of_date", "release_date"):
        if col not in df.columns:
            continue
        missing = np.isnan(months)
        if not missing.any():
            break
        parsed = _extract_month_from_series(df[col])
        months = np.where(missing, parsed, months)
    return months


def _coerce_budget_amounts(amt_series: pd.Series, n: int) -> np.ndarray:
    """Safely convert budget_amount series to float64, rejecting booleans and collections."""
    if pd.api.types.is_bool_dtype(amt_series):
        return np.full(n, np.nan, dtype=np.float64)
    if pd.api.types.is_numeric_dtype(amt_series):
        return pd.to_numeric(amt_series, errors="coerce").to_numpy(
            dtype=np.float64, na_value=np.nan
        )
    sanitized = [
        None if isinstance(v, bool | list | tuple | dict | set | np.ndarray) else v
        for v in amt_series.tolist()
    ]
    return pd.to_numeric(pd.Series(sanitized), errors="coerce").to_numpy(
        dtype=np.float64, na_value=np.nan
    )


def _resolve_currency_fx(df: pd.DataFrame, pos_mask: np.ndarray, n: int) -> np.ndarray:
    """Resolve USD FX multipliers for positive budget rows."""
    if "budget_currency" not in df.columns:
        return np.ones(n, dtype=np.float64)
    raw_curr = df["budget_currency"].tolist()
    fx = np.full(n, np.nan, dtype=np.float64)
    for idx in np.flatnonzero(pos_mask):
        curr = raw_curr[idx]
        if curr is None or (isinstance(curr, float) and np.isnan(curr)):
            fx[idx] = 1.0
        elif isinstance(curr, str):
            key = curr.strip().lower()
            fx[idx] = 1.0 if not key else _FX_TO_USD_LOWER.get(key, np.nan)
    return fx


def _vectorized_budget_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized budget resolution: structured (amount, currency) first, budget_raw fallback."""
    n = len(df)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return empty_f, empty_f.copy(), np.empty(0, dtype=np.int64)

    budget_usd = np.full(n, np.nan, dtype=np.float64)

    if "budget_amount" in df.columns:
        amounts = _coerce_budget_amounts(df["budget_amount"], n)
        pos_mask = np.isfinite(amounts) & (amounts > 0.0)
        if pos_mask.any():
            fx = _resolve_currency_fx(df, pos_mask, n)
            resolved = pos_mask & np.isfinite(fx)
            if resolved.any():
                budget_usd[resolved] = np.round(amounts[resolved] * fx[resolved], 2)

    missing_idx = np.flatnonzero(np.isnan(budget_usd))
    if len(missing_idx) > 0 and "budget_raw" in df.columns:
        raw_budgets = df["budget_raw"].tolist()
        for idx in missing_idx:
            parsed = parse_budget_to_usd(raw_budgets[idx])
            if parsed is not None:
                budget_usd[idx] = parsed

    valid_budget = np.isfinite(budget_usd) & (budget_usd > 0.0)
    log_budget_usd = np.full(n, np.nan, dtype=np.float64)
    if valid_budget.any():
        log_budget_usd[valid_budget] = np.log1p(budget_usd[valid_budget])
    is_budget_missing = (~valid_budget).astype(np.int64)
    return budget_usd, log_budget_usd, is_budget_missing


def _encode_multihot_matrix(
    df: pd.DataFrame,
    column: str,
    index_map: dict[str, int],
    n_cols: int,
    *,
    fallback_idx: int | None = None,
) -> np.ndarray:
    """Encode a list-valued column into a dense int64 multi-hot matrix."""
    n = len(df)
    matrix = np.zeros((n, n_cols), dtype=np.int64)
    if column not in df.columns or n == 0:
        return matrix
    for row_idx, raw_value in enumerate(df[column].tolist()):
        for token in parse_string_list(raw_value):
            col_idx = index_map.get(token.lower(), fallback_idx)
            if col_idx is not None:
                matrix[row_idx, col_idx] = 1
    return matrix


def _build_static_features_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized builder for all static pre-release features (shared by batch & single)."""
    n = len(df)
    runtime_arr = _vectorized_clean_runtime(df)
    month_arr = _vectorized_release_month(df)
    budget_usd, log_budget_usd, is_budget_missing = _vectorized_budget_features(df)

    if "production_companies" in df.columns and n > 0:
        num_companies = np.fromiter(
            (len(parse_string_list(val)) for val in df["production_companies"].tolist()),
            dtype=np.int64,
            count=n,
        )
    else:
        num_companies = np.zeros(n, dtype=np.int64)

    country_matrix = _encode_multihot_matrix(
        df, "countries", _COUNTRY_INDEX_MAP, len(COUNTRY_COLUMNS), fallback_idx=_COUNTRY_OTHER_IDX
    )
    genre_matrix = _encode_multihot_matrix(df, "genres", _GENRE_INDEX_MAP, len(GENRE_COLUMNS))

    data: dict[str, Any] = {
        "runtime_minutes": runtime_arr,
        "release_month": month_arr,
        "budget_usd": budget_usd,
        "log_budget_usd": log_budget_usd,
        "is_budget_missing": is_budget_missing,
        "num_production_companies": num_companies,
    }
    for idx, col in enumerate(COUNTRY_COLUMNS):
        data[col] = country_matrix[:, idx]
    for idx, col in enumerate(GENRE_COLUMNS):
        data[col] = genre_matrix[:, idx]

    return pd.DataFrame(data, index=df.index)


def _align_and_cast_feature_frame(
    df: pd.DataFrame,
    n_pca_components: int,
    extra_columns: Sequence[str] = (),
) -> pd.DataFrame:
    ordered_cols = build_feature_column_order(n_pca_components, extra_columns=extra_columns)
    float_cols = (
        FLOAT_BASE_COLUMNS | {f"plot_emb_{i}" for i in range(n_pca_components)} | set(extra_columns)
    )

    data: dict[str, Any] = {}
    n = len(df)
    for col in ordered_cols:
        if col in df.columns:
            series = df[col]
            if col in float_cols:
                data[col] = (
                    series.to_numpy(copy=False)
                    if series.dtype == np.float64
                    else pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                )
            else:
                data[col] = (
                    series.to_numpy(copy=False)
                    if series.dtype == np.int64
                    else pd.to_numeric(series, errors="coerce").fillna(0).to_numpy(dtype=np.int64)
                )
        else:
            data[col] = (
                np.full(n, np.nan, dtype=np.float64)
                if col in float_cols
                else np.zeros(n, dtype=np.int64)
            )

    aligned = pd.DataFrame(data, index=df.index)
    assert_no_forbidden_columns(aligned)
    return aligned


def _normalize_iso_date_series(series: pd.Series) -> list[str | None]:
    normalized: list[str | None] = []
    for val in series.tolist():
        if val is None or (isinstance(val, float) and np.isnan(val)):
            normalized.append(None)
        elif isinstance(val, pd.Timestamp):
            normalized.append(None if pd.isna(val) else val.date().isoformat())
        elif isinstance(val, datetime):
            normalized.append(val.date().isoformat())
        elif isinstance(val, date):
            normalized.append(val.isoformat())
        elif isinstance(val, str):
            stripped = val.strip()
            normalized.append(stripped[:10] if len(stripped) >= 10 else None)
        else:
            normalized.append(None)
    return normalized


def _resolve_as_of_cutoff(raw_movie: dict[str, Any]) -> date | int:
    for key in ("as_of_date", "release_date"):
        val = raw_movie.get(key)
        if isinstance(val, pd.Timestamp) and not pd.isna(val):
            return val.date()
        if isinstance(val, datetime):
            return val.date()
        if isinstance(val, date):
            return val
        if isinstance(val, str) and len(val.strip()) >= 10:
            try:
                return date.fromisoformat(val.strip()[:10])
            except ValueError:
                pass

    for key in ("release_year", "start_year"):
        year_val = raw_movie.get(key)
        if (
            year_val is not None
            and not isinstance(year_val, bool)
            and isinstance(year_val, int | float)
            and np.isfinite(float(year_val))
        ):
            return int(round(float(year_val)))

    return date.today()


def _resolve_movie_credits(
    raw_movie: dict[str, Any],
    db_conn: Any | None,
) -> tuple[list[str], list[str]]:
    directors = parse_string_list(raw_movie.get("director_nconsts"))
    cast = parse_string_list(raw_movie.get("cast_nconsts"))
    if directors or cast:
        return directors, cast

    tconst = raw_movie.get("tconst") or raw_movie.get("imdb_id")
    if not isinstance(tconst, str) or not tconst.strip() or db_conn is None:
        return [], []

    credits_df = _query_df(
        db_conn,
        """
        SELECT nconst, category, ordering
        FROM credits_raw
        WHERE tconst = ?
        ORDER BY COALESCE(ordering, 999999) ASC, nconst ASC
        """,
        [tconst.strip()],
    )
    if credits_df.empty:
        return [], []

    for nconst_raw, cat_raw in zip(
        credits_df["nconst"].tolist(),
        credits_df["category"].tolist(),
        strict=True,
    ):
        nconst = str(nconst_raw or "").strip()
        category = str(cat_raw or "").strip().lower()
        if not nconst:
            continue
        if category == "director" and nconst not in directors:
            directors.append(nconst)
        elif category in {"actor", "actress"} and nconst not in cast:
            cast.append(nconst)
    return directors, cast


def _extract_history_frame(
    df: pd.DataFrame,
    *,
    people_history: pd.DataFrame | None,
    min_num_votes: int,
) -> pd.DataFrame:
    """Resolve director/cast history columns cleanly for pure transform() calls."""
    n = len(df)
    if all(col in df.columns for col in HISTORY_COLUMNS):
        out = pd.DataFrame(index=df.index)
        for col, default in (
            ("director_prev_movies_count", 0),
            ("is_debut_director", 1),
            ("cast_top3_prev_movies_sum", 0),
            ("is_debut_cast", 1),
        ):
            out[col] = pd.to_numeric(df[col], errors="coerce").fillna(default).astype("int64")
        for col in ("director_prev_avg_rating", "cast_top3_prev_avg_rating"):
            out[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
        return out[list(HISTORY_COLUMNS)]

    if people_history is not None and not people_history.empty and "tconst" in df.columns:
        dir_hist = compute_director_history_asof(people_history, min_num_votes=min_num_votes)
        cast_hist = compute_cast_history_asof(
            people_history,
            top_k=3,
            min_num_votes=min_num_votes,
        )
        merged = (
            df[["tconst"]]
            .merge(dir_hist, on="tconst", how="left")
            .merge(cast_hist, on="tconst", how="left")
        )
        merged.index = df.index
        return _extract_history_frame(merged, people_history=None, min_num_votes=min_num_votes)

    return pd.DataFrame(
        {
            "director_prev_movies_count": np.zeros(n, dtype=np.int64),
            "director_prev_avg_rating": np.full(n, np.nan, dtype=np.float64),
            "is_debut_director": np.ones(n, dtype=np.int64),
            "cast_top3_prev_movies_sum": np.zeros(n, dtype=np.int64),
            "cast_top3_prev_avg_rating": np.full(n, np.nan, dtype=np.float64),
            "is_debut_cast": np.ones(n, dtype=np.int64),
        },
        index=df.index,
    )


class FeatureTransformer:
    """Dam bao khong co Train-Inference Skew giua batch training va on-demand prediction.

    Tach biet ranh gioi chuan sklearn:
    - `fit(df)` / `transform(df)` / `fit_transform(df)`: thuan in-memory, zero side-effect.
    - `save_artifacts()` / `load_artifacts()`: luu/nap PCA & people_history.
    - `fit_transform_batch(db_conn)` & `transform_single_movie(raw_movie, db_conn)`: orchestration.
    """

    def __init__(
        self,
        *,
        processed_dir: Path | None = None,
        models_dir: Path | None = None,
        reports_dir: Path | None = None,
        n_pca_components: int = 16,
        min_num_votes: int | None = None,
        encoder: Any | None = None,
        extra_blocks: Sequence[FeatureBlock] = (),
    ) -> None:
        self.processed_dir = processed_dir or settings.PROCESSED_DIR
        self.models_dir = models_dir or settings.MODELS_DIR
        self.reports_dir = reports_dir or settings.REPORTS_DIR
        self.n_pca_components = n_pca_components
        self.min_num_votes = settings.MIN_NUM_VOTES if min_num_votes is None else min_num_votes
        self.encoder = encoder
        self.extra_blocks: tuple[FeatureBlock, ...] = tuple(extra_blocks)
        self._pca_model: Any | None = None
        self._people_history: pd.DataFrame | None = None
        self._people_history_index: PeopleHistoryIndex | None = None
        self._is_fitted: bool = False

    def _extra_column_names(self) -> tuple[str, ...]:
        cols: list[str] = []
        for block in self.extra_blocks:
            cols.extend(block.output_columns)
        return tuple(cols)

    def fit(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
        train_mask: pd.Series | None = None,
    ) -> "FeatureTransformer":
        """Hoc state (PCA + extra FeatureBlocks + people_history) thuan in-memory."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a pandas DataFrame")

        self._pca_model = fit_plot_pca(
            df,
            n_components=self.n_pca_components,
            train_mask=train_mask,
            encoder=self.encoder,
        )
        for block in self.extra_blocks:
            block.fit(df, train_mask=train_mask)
        if people_history is not None:
            self._people_history = people_history.copy()
            self._people_history_index = None
        self._is_fitted = True
        return self

    def _assemble_features(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None,
        text_df: pd.DataFrame,
        n_comp: int,
    ) -> pd.DataFrame:
        static_df = _build_static_features_frame(df)
        active_history = people_history if people_history is not None else self._people_history
        history_df = _extract_history_frame(
            df,
            people_history=active_history,
            min_num_votes=self.min_num_votes,
        )
        parts = [static_df, history_df, text_df]
        for block in self.extra_blocks:
            block_df = block.transform(df)
            block_df.index = df.index
            parts.append(block_df)

        raw_x = pd.concat(parts, axis=1)
        return _align_and_cast_feature_frame(
            raw_x,
            n_pca_components=n_comp,
            extra_columns=self._extra_column_names(),
        )

    def transform(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Bien doi thuan in-memory bang state da fit, khong doi state va khong ghi dia."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a pandas DataFrame")

        pca_model = self._ensure_pca_model()
        n_comp = int(getattr(pca_model, "n_components_", self.n_pca_components))

        if df.empty:
            return _align_and_cast_feature_frame(
                pd.DataFrame(index=df.index),
                n_pca_components=n_comp,
                extra_columns=self._extra_column_names(),
            )

        text_df = transform_plot_embeddings(df, pca_model, encoder=self.encoder)
        return self._assemble_features(
            df,
            people_history=people_history,
            text_df=text_df,
            n_comp=n_comp,
        )

    def fit_transform(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
        train_mask: pd.Series | None = None,
    ) -> pd.DataFrame:
        """Sklearn-style in-memory fit() + transform() (single-pass text encode, 0 disk I/O)."""
        if not isinstance(df, pd.DataFrame):
            raise ValueError("df must be a pandas DataFrame")

        text_df, pca_model = build_plot_embeddings(
            df,
            n_components=self.n_pca_components,
            train_mask=train_mask,
            encoder=self.encoder,
        )
        self._pca_model = pca_model
        for block in self.extra_blocks:
            block.fit(df, train_mask=train_mask)
        if people_history is not None:
            self._people_history = people_history.copy()
            self._people_history_index = None
        self._is_fitted = True

        n_comp = int(getattr(pca_model, "n_components_", self.n_pca_components))
        return self._assemble_features(
            df,
            people_history=people_history,
            text_df=text_df,
            n_comp=n_comp,
        )

    def save_artifacts(self) -> None:
        """Luu PCA model, people_history_latest va RAM index cache ra `models_dir`."""
        if self._pca_model is None:
            raise RuntimeError("Cannot save artifacts before fit(): pca_model is not fitted")
        self.models_dir.mkdir(parents=True, exist_ok=True)
        save_pca_model(self._pca_model, self.models_dir / "pca_model.joblib")
        if self._people_history is not None:
            self._people_history.to_parquet(
                self.models_dir / "people_history_latest.parquet", index=False
            )
            self._people_history_index = PeopleHistoryIndex.from_dataframe(
                self._people_history,
                min_num_votes=self.min_num_votes,
            )
            joblib.dump(
                self._people_history_index,
                self.models_dir / "people_history_index.joblib",
            )

    def _load_or_build_history_index(self) -> PeopleHistoryIndex | None:
        history_path = self.models_dir / "people_history_latest.parquet"
        index_path = self.models_dir / "people_history_index.joblib"
        if index_path.is_file() and (
            not history_path.is_file() or index_path.stat().st_mtime >= history_path.stat().st_mtime
        ):
            cached = joblib.load(index_path)
            if (
                isinstance(cached, PeopleHistoryIndex)
                and cached.min_num_votes == self.min_num_votes
            ):
                return cached
        if history_path.is_file():
            self._people_history = pd.read_parquet(history_path)
            return PeopleHistoryIndex.from_dataframe(
                self._people_history,
                min_num_votes=self.min_num_votes,
            )
        return None

    def load_artifacts(self) -> "FeatureTransformer":
        """Nap PCA model, people_history_latest va pre-index RAM tu `models_dir`."""
        self._pca_model = load_pca_model(self.models_dir / "pca_model.joblib")
        self._people_history_index = self._load_or_build_history_index()
        for block in self.extra_blocks:
            ensure_map = getattr(block, "_ensure_lookup_map", None)
            if callable(ensure_map):
                ensure_map()
        self._is_fitted = True
        return self

    def _load_raw_tables(
        self,
        db_conn: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        movies_df = _query_df(
            db_conn,
            "SELECT tconst, primary_title, original_title, start_year, runtime_minutes, genres "
            "FROM movies_raw",
        )
        wiki_df = _query_df(
            db_conn,
            "SELECT tconst, wikidata_id, enwiki_title, as_of_date, rev_id, budget_raw, "
            "budget_amount, budget_currency, countries, production_companies, plot_summary "
            "FROM wiki_revisions",
        )
        credits_df = _query_df(
            db_conn,
            "SELECT tconst, nconst, ordering, category FROM credits_raw",
        )
        latest_ratings_df = _query_df(
            db_conn,
            """
            SELECT tconst, average_rating, num_votes
            FROM (
                SELECT
                    tconst,
                    average_rating,
                    num_votes,
                    ROW_NUMBER() OVER (PARTITION BY tconst ORDER BY snapshot_date DESC) AS rn
                FROM rating_snapshots
            ) AS ranked
            WHERE rn = 1
            """,
        )
        return movies_df, wiki_df, credits_df, latest_ratings_df

    def _build_people_history(
        self,
        credits_df: pd.DataFrame,
        matched_with_ratings: pd.DataFrame,
    ) -> pd.DataFrame:
        movie_cols = ["tconst", "start_year", "as_of_date", "average_rating", "num_votes"]
        available = [col for col in movie_cols if col in matched_with_ratings.columns]
        merged = credits_df.merge(matched_with_ratings[available], on="tconst", how="left")
        if "as_of_date" in merged.columns:
            merged["as_of_date"] = _normalize_iso_date_series(merged["as_of_date"])
        return merged

    def fit_transform_batch(self, db_conn: Any) -> pd.DataFrame:
        """Tao full feature_table.parquet va luu cac artifact phu tro (PCA, lookup)."""
        if db_conn is None:
            raise ValueError("db_conn must not be None")

        movies_df, wiki_df, credits_df, latest_ratings_df = self._load_raw_tables(db_conn)
        matched_df, funnel_stats = match_imdb_and_wiki(movies_df, wiki_df)

        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        export_fuzzy_audit_sample(matched_df, self.processed_dir / "fuzzy_audit_sample.csv")

        matched_with_ratings = matched_df.merge(latest_ratings_df, on="tconst", how="left")
        people_history = self._build_people_history(credits_df, matched_with_ratings)

        dir_hist = compute_director_history_asof(people_history, min_num_votes=self.min_num_votes)
        cast_hist = compute_cast_history_asof(
            people_history,
            top_k=3,
            min_num_votes=self.min_num_votes,
        )

        cohort_df = filter_valid_cohort(matched_with_ratings, min_num_votes=self.min_num_votes)
        if "average_rating" in cohort_df.columns and "target_rating" not in cohort_df.columns:
            cohort_df = cohort_df.rename(columns={"average_rating": "target_rating"})
        cohort_df = assign_temporal_split(cohort_df).reset_index(drop=True)

        cohort_df = cohort_df.merge(dir_hist, on="tconst", how="left").merge(
            cast_hist, on="tconst", how="left"
        )

        train_mask = cohort_df["split"].eq("train")
        aligned_x = self.fit_transform(
            cohort_df,
            people_history=people_history,
            train_mask=train_mask,
        )
        self.save_artifacts()

        metadata_df = pd.DataFrame(
            {
                "tconst": cohort_df["tconst"].astype("string"),
                "release_year": cohort_df["release_year"].astype("int64"),
                "split": cohort_df["split"].astype("object"),
                "target_rating": pd.to_numeric(cohort_df["target_rating"], errors="coerce").astype(
                    "float64"
                ),
                "eval_num_votes": cohort_df["eval_num_votes"].astype("int64"),
            },
            index=cohort_df.index,
        )
        feature_table = pd.concat([metadata_df[list(METADATA_COLUMNS)], aligned_x], axis=1)

        feature_table.to_parquet(self.processed_dir / "feature_table.parquet", index=False)
        funnel_payload = {
            **funnel_stats,
            "cohort_after_filter": int(len(feature_table)),
            "splits": {str(k): int(v) for k, v in feature_table["split"].value_counts().items()},
        }
        (self.reports_dir / "data_funnel.json").write_text(
            json.dumps(funnel_payload, indent=2),
            encoding="utf-8",
        )
        return feature_table

    def _ensure_pca_model(self) -> Any:
        if self._pca_model is None:
            self._pca_model = load_pca_model(self.models_dir / "pca_model.joblib")
            self._is_fitted = True
        return self._pca_model

    def _ensure_people_history(self, db_conn: Any | None) -> pd.DataFrame:
        if self._people_history is not None:
            return self._people_history

        history_path = self.models_dir / "people_history_latest.parquet"
        if history_path.is_file():
            self._people_history = pd.read_parquet(history_path)
            return self._people_history

        if db_conn is not None:
            movies_df, wiki_df, credits_df, latest_ratings_df = self._load_raw_tables(db_conn)
            matched_df, _ = match_imdb_and_wiki(movies_df, wiki_df)
            matched_with_ratings = matched_df.merge(latest_ratings_df, on="tconst", how="left")
            self._people_history = self._build_people_history(credits_df, matched_with_ratings)
            return self._people_history

        return pd.DataFrame(
            columns=["tconst", "nconst", "ordering", "category", "start_year", "as_of_date"]
        )

    def _ensure_people_history_index(self, db_conn: Any | None) -> PeopleHistoryIndex:
        if self._people_history_index is not None:
            return self._people_history_index
        if self._people_history is not None:
            self._people_history_index = PeopleHistoryIndex.from_dataframe(
                self._people_history,
                min_num_votes=self.min_num_votes,
            )
            return self._people_history_index
        cached = self._load_or_build_history_index()
        if cached is not None:
            self._people_history_index = cached
            return self._people_history_index
        people_history = self._ensure_people_history(db_conn)
        self._people_history_index = PeopleHistoryIndex.from_dataframe(
            people_history,
            min_num_votes=self.min_num_votes,
        )
        return self._people_history_index

    def transform_single_movie(
        self,
        raw_movie: dict[str, Any],
        db_conn: Any | None = None,
    ) -> pd.DataFrame:
        """Bien doi 1 phim moi tu fetch_movie_ondemand thanh dung 1 dong vector X chuan."""
        if not isinstance(raw_movie, dict):
            raise ValueError("raw_movie must be a dict matching Raw Data Contract")

        self._ensure_pca_model()
        history_index = self._ensure_people_history_index(db_conn)

        directors, cast = _resolve_movie_credits(raw_movie, db_conn)
        as_of = _resolve_as_of_cutoff(raw_movie)
        hist_feats = history_index.lookup(
            directors,
            cast,
            as_of=as_of,
            top_k=3,
        )

        single_row = {**raw_movie, **hist_feats}
        return self.transform(pd.DataFrame([single_row]))


def build_clean_extra_blocks(
    db_conn: Any,
    *,
    include_wikidata_extended: bool = True,
    include_imdb_akas: bool = True,
) -> list[FeatureBlock]:
    """Khoi tao bo FeatureBlock sach mac dinh cho CLI rebuild (WD 19 cot + AKAs 7 cot)."""
    blocks: list[FeatureBlock] = []
    if include_wikidata_extended:
        blocks.append(
            WikidataExtendedFeatureBlock.from_db(
                db_conn,
                include_distributor_features=False,
            )
        )
    if include_imdb_akas:
        blocks.append(
            ImdbAkasFeatureBlock.from_db(
                db_conn,
                include_count_features=False,
            )
        )
    return blocks


def write_feature_schema_artifact(
    feature_table: pd.DataFrame,
    *,
    out_path: Path,
    extra_blocks: Sequence[FeatureBlock] = (),
    n_pca_components: int = 16,
) -> dict[str, Any]:
    """Luu schema chuan (`feature_schema.json`) de dong bo TV2 -> TV3/TV5."""
    feature_cols = list(extract_feature_matrix(feature_table).columns)
    schema_payload: dict[str, Any] = {
        "n_rows": int(len(feature_table)),
        "n_features": int(len(feature_cols)),
        "n_pca_components": int(n_pca_components),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": feature_cols,
        "extra_blocks": [
            {"name": block.name, "columns": list(block.output_columns)} for block in extra_blocks
        ],
        "dtypes": {col: str(feature_table[col].dtype) for col in feature_table.columns},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
    return schema_payload


def main(argv: Sequence[str] | None = None) -> None:
    """CLI rebuild `feature_table.parquet`, `feature_schema.json`, PCA & people_history."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Rebuild full feature_table.parquet with clean extra FeatureBlocks (TV2)."
    )
    parser.add_argument("--db-url", type=str, default=None, help="DuckDB URL/path override.")
    parser.add_argument("--n-pca-components", type=int, default=16)
    parser.add_argument("--no-wikidata-extended", action="store_true")
    parser.add_argument("--no-imdb-akas", action="store_true")
    args = parser.parse_args(argv)

    conn = get_connection(args.db_url)
    try:
        extra_blocks = build_clean_extra_blocks(
            conn,
            include_wikidata_extended=not args.no_wikidata_extended,
            include_imdb_akas=not args.no_imdb_akas,
        )
        transformer = FeatureTransformer(
            n_pca_components=args.n_pca_components,
            extra_blocks=extra_blocks,
        )
        feature_table = transformer.fit_transform_batch(conn)
        schema = write_feature_schema_artifact(
            feature_table,
            out_path=transformer.processed_dir / "feature_schema.json",
            extra_blocks=extra_blocks,
            n_pca_components=args.n_pca_components,
        )
        logging.getLogger(__name__).info(
            "Rebuilt feature_table.parquet: rows=%d, n_features=%d, extra_blocks=%s",
            schema["n_rows"],
            schema["n_features"],
            [b["name"] for b in schema["extra_blocks"]],
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
