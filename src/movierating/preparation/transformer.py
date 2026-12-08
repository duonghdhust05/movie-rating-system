"""FeatureTransformer chuan IMDb TV2->TV3 (38 tabular + 2 text cols) dong bo Notebook Jina+TabM."""

import argparse
import json
import logging
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from movierating.config import settings
from movierating.preparation.cleaners import (
    IMDB_GENRES,
    MAX_RUNTIME_MINUTES,
    MIN_RUNTIME_MINUTES,
    parse_string_list,
)
from movierating.preparation.cohort import (
    TEST_YEAR,
    assert_no_forbidden_columns,
    assign_temporal_split,
    extract_feature_matrix,
    filter_valid_cohort,
)
from movierating.preparation.history_features import (
    PeopleHistoryIndex,
    PersonMeta,
    compute_cast_history_asof,
    compute_director_history_asof,
)
from movierating.storage.db import get_connection

logger = logging.getLogger(__name__)

MIN_VALID_AGE = 0
MAX_VALID_AGE = 110
_DEFAULT_CREDIT_ORDERING = 2_147_483_647

GENRE_COLUMNS: tuple[str, ...] = tuple(f"genre_{genre.replace('-', '_')}" for genre in IMDB_GENRES)
_GENRE_INDEX_MAP: dict[str, int] = {genre.lower(): idx for idx, genre in enumerate(IMDB_GENRES)}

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
AGE_COLUMNS: tuple[str, ...] = (
    "director_age",
    "writer_age",
    "cast_top3_avg_age",
    "cast_top3_min_age",
    "cast_top3_max_age",
)
FEATURE_COLUMNS: tuple[str, ...] = (
    "runtime_minutes",
    *GENRE_COLUMNS,
    *HISTORY_COLUMNS,
    *AGE_COLUMNS,
)
TEXT_COLUMNS: tuple[str, ...] = (
    "primary_title",
    "movie_text",
)
SERVING_COLUMNS: tuple[str, ...] = (
    *FEATURE_COLUMNS,
    *TEXT_COLUMNS,
)
FLOAT_COLUMNS: frozenset[str] = frozenset(
    {
        "runtime_minutes",
        "director_prev_avg_rating",
        "cast_top3_prev_avg_rating",
        *AGE_COLUMNS,
    }
)


def build_feature_column_order() -> list[str]:
    """Tra ve thu tu 38 cot tabular feature IMDb co dinh (khop Cell 6 Notebook TV3)."""
    return list(FEATURE_COLUMNS)


def _query_df(db_conn: Any, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    cursor = db_conn.execute(sql, params) if params is not None else db_conn.execute(sql)
    if hasattr(cursor, "fetchdf"):
        return cursor.fetchdf()
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    return pd.DataFrame(rows, columns=columns)


def _clean_optional_text(value: Any) -> str | None:
    """Chuan hoa gia tri van ban tuy chon: None/NaN/rong/\\N -> None."""
    if value is None or isinstance(value, bool | dict | set):
        return None
    if isinstance(value, list | tuple):
        tokens = [
            str(item).strip()
            for item in value
            if item is not None and str(item).strip() and str(item).strip() != r"\N"
        ]
        return ",".join(tokens) if tokens else None
    if isinstance(value, float) and np.isnan(value):
        return None
    if pd.isna(value):
        return None
    text = str(value)
    if not text.strip() or text.strip() == r"\N":
        return None
    return text


def _coalesce_text(value: Any) -> str:
    """Thay the gia tri thieu bang 'Unknown' dung theo logic coalesce(..., 'Unknown') cua TV3."""
    cleaned = _clean_optional_text(value)
    return cleaned if cleaned is not None else "Unknown"


def format_person_text(primary_name: Any, primary_profession: Any) -> str:
    """Dinh dang nhan su: `primaryName (primaryProfession)` hoac `Unknown` (khop Cell 6)."""
    name = _coalesce_text(primary_name)
    prof = _clean_optional_text(primary_profession)
    return f"{name} ({prof})" if prof is not None else name


def build_movie_text(
    primary_title: Any,
    original_title: Any,
    genres: Any,
    director_text: Any,
    writer_text: Any,
    cast_text: Any,
) -> str:
    """Ghep chuoi `movie_text` theo dung mau Cell 6 de nap vao Jina v5 Nano (E02_Jina_TabM)."""
    return (
        f"Title: {_coalesce_text(primary_title)}"
        f" | Original title: {_coalesce_text(original_title)}"
        f" | Genres: {_coalesce_text(genres)}"
        f" | Director: {_coalesce_text(director_text)}"
        f" | Writer: {_coalesce_text(writer_text)}"
        f" | Cast: {_coalesce_text(cast_text)}"
    )


def _compute_valid_age(release_year: Any, birth_year: Any) -> float:
    """Tinh tuoi nhan su `release_year - birth_year` trong [0, 110]; ngoai khoang -> NaN."""
    if (
        release_year is None
        or birth_year is None
        or isinstance(release_year, bool)
        or isinstance(birth_year, bool)
    ):
        return float("nan")
    try:
        rel_f = float(release_year)
        birth_f = float(birth_year)
    except (TypeError, ValueError):
        return float("nan")
    if not (np.isfinite(rel_f) and np.isfinite(birth_f)):
        return float("nan")
    age = float(int(round(rel_f)) - int(round(birth_f)))
    if MIN_VALID_AGE <= age <= MAX_VALID_AGE:
        return age
    return float("nan")


def compute_personnel_features(
    movies_df: pd.DataFrame,
    credits_df: pd.DataFrame,
    people_df: pd.DataFrame,
) -> pd.DataFrame:
    """Tinh 5 cot tuoi (`AGE_COLUMNS`) + 3 chuoi nhan su (`director/writer/cast_text`)."""
    out_cols = ["tconst", "director_text", "writer_text", "cast_text", *AGE_COLUMNS]
    if movies_df.empty or credits_df.empty:
        return pd.DataFrame(columns=out_cols)

    year_col = "release_year" if "release_year" in movies_df.columns else "start_year"
    movie_years = movies_df[["tconst", year_col]].drop_duplicates(subset=["tconst"]).copy()
    movie_years = movie_years.rename(columns={year_col: "release_year"})
    movie_years["tconst"] = movie_years["tconst"].astype("string").str.strip()

    cred = credits_df.copy()
    cred["tconst"] = cred["tconst"].astype("string").str.strip()
    cred["nconst"] = cred["nconst"].astype("string").str.strip()
    cred["category"] = cred["category"].astype("string").str.strip().str.lower()
    cred = cred.loc[
        cred["tconst"].notna()
        & cred["nconst"].notna()
        & cred["category"].isin({"director", "writer", "actor", "actress"})
    ]
    if cred.empty:
        return pd.DataFrame(columns=out_cols)

    cred = cred.merge(movie_years, on="tconst", how="inner")
    if cred.empty:
        return pd.DataFrame(columns=out_cols)

    cred["role"] = np.where(cred["category"].isin({"actor", "actress"}), "cast", cred["category"])
    ord_num = pd.to_numeric(cred["ordering"], errors="coerce")
    cred["credit_order"] = (
        ord_num.where(np.isfinite(ord_num), _DEFAULT_CREDIT_ORDERING)
        .fillna(_DEFAULT_CREDIT_ORDERING)
        .astype(np.int64)
    )

    dedup = (
        cred.groupby(["tconst", "nconst", "role"], sort=False, as_index=False)
        .agg(credit_order=("credit_order", "min"), release_year=("release_year", "first"))
        .sort_values(["tconst", "role", "credit_order", "nconst"], kind="mergesort")
        .reset_index(drop=True)
    )
    dedup["credit_rank"] = dedup.groupby(["tconst", "role"], sort=False).cumcount() + 1

    is_selected = (dedup["role"].isin({"director", "writer"}) & (dedup["credit_rank"] == 1)) | (
        (dedup["role"] == "cast") & (dedup["credit_rank"] <= 3)
    )
    selected = dedup.loc[is_selected].copy()
    if selected.empty:
        return pd.DataFrame(columns=out_cols)

    if not people_df.empty and "nconst" in people_df.columns:
        ppl = people_df[["nconst", "primary_name", "birth_year", "primary_profession"]].copy()
        ppl["nconst"] = ppl["nconst"].astype("string").str.strip()
        ppl = ppl.drop_duplicates(subset=["nconst"], keep="first")
        selected = selected.merge(ppl, on="nconst", how="left")
    else:
        selected["primary_name"] = None
        selected["birth_year"] = np.nan
        selected["primary_profession"] = None

    rel_y = pd.to_numeric(selected["release_year"], errors="coerce").to_numpy(dtype=np.float64)
    birth_y = pd.to_numeric(selected["birth_year"], errors="coerce").to_numpy(dtype=np.float64)
    raw_age = rel_y - birth_y
    valid_age = np.isfinite(raw_age) & (raw_age >= MIN_VALID_AGE) & (raw_age <= MAX_VALID_AGE)
    selected["age"] = np.where(valid_age, raw_age, np.nan)
    selected["person_text"] = [
        format_person_text(name, prof)
        for name, prof in zip(
            selected["primary_name"].tolist(),
            selected["primary_profession"].tolist(),
            strict=True,
        )
    ]

    tconst_index = pd.Index(selected["tconst"].unique(), name="tconst")
    result = pd.DataFrame(index=tconst_index)

    dir_sub = selected.loc[selected["role"] == "director"].set_index("tconst")
    result["director_text"] = dir_sub["person_text"].reindex(tconst_index)
    result["director_age"] = dir_sub["age"].reindex(tconst_index).astype(np.float64)

    wri_sub = selected.loc[selected["role"] == "writer"].set_index("tconst")
    result["writer_text"] = wri_sub["person_text"].reindex(tconst_index)
    result["writer_age"] = wri_sub["age"].reindex(tconst_index).astype(np.float64)

    cast_sub = selected.loc[selected["role"] == "cast"]
    if not cast_sub.empty:
        cast_text = cast_sub.groupby("tconst", sort=False)["person_text"].agg("; ".join)
        cast_ages = cast_sub.groupby("tconst", sort=False)["age"].agg(
            cast_top3_avg_age="mean",
            cast_top3_min_age="min",
            cast_top3_max_age="max",
        )
        result["cast_text"] = cast_text.reindex(tconst_index)
        for col in ("cast_top3_avg_age", "cast_top3_min_age", "cast_top3_max_age"):
            result[col] = cast_ages[col].reindex(tconst_index).astype(np.float64)
    else:
        result["cast_text"] = None
        for col in ("cast_top3_avg_age", "cast_top3_min_age", "cast_top3_max_age"):
            result[col] = np.nan

    return result.reset_index()[out_cols]


def _vectorized_clean_runtime(df: pd.DataFrame) -> np.ndarray:
    """Lam sach runtime_minutes: giu gia tri trong [30, 360] phut va lam tron."""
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
        vals = arr[finite]
        valid = (vals >= MIN_RUNTIME_MINUTES) & (vals <= MAX_RUNTIME_MINUTES)
        out[np.flatnonzero(finite)[valid]] = np.rint(vals[valid])
    return out


def _encode_genre_matrix(df: pd.DataFrame) -> np.ndarray:
    """Multi-hot encode cot `genres` thanh ma tran N x 26 theo danh muc IMDB_GENRES."""
    n = len(df)
    matrix = np.zeros((n, len(GENRE_COLUMNS)), dtype=np.int64)
    if "genres" not in df.columns or n == 0:
        return matrix
    for row_idx, raw_value in enumerate(df["genres"].tolist()):
        for token in parse_string_list(raw_value):
            col_idx = _GENRE_INDEX_MAP.get(token.lower())
            if col_idx is not None:
                matrix[row_idx, col_idx] = 1
    return matrix


def _build_text_columns(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Xay dung cap cot `primary_title` va `movie_text` (dtype='string', 0% null)."""
    n = len(df)
    if n == 0:
        return pd.Series(dtype="string"), pd.Series(dtype="string")

    if "primary_title" in df.columns:
        raw_pt = df["primary_title"].tolist()
    elif "title" in df.columns:
        raw_pt = df["title"].tolist()
    else:
        raw_pt = [None] * n
    primary_titles = [_coalesce_text(val) for val in raw_pt]

    if "movie_text" in df.columns:
        raw_mt = df["movie_text"].tolist()
        movie_texts = [_coalesce_text(val) for val in raw_mt]
    else:
        raw_ot = df["original_title"].tolist() if "original_title" in df.columns else [None] * n
        raw_gr = df["genres"].tolist() if "genres" in df.columns else [None] * n
        raw_dt = df["director_text"].tolist() if "director_text" in df.columns else [None] * n
        raw_wt = df["writer_text"].tolist() if "writer_text" in df.columns else [None] * n
        raw_ct = df["cast_text"].tolist() if "cast_text" in df.columns else [None] * n
        movie_texts = [
            build_movie_text(pt, ot, gr, dt, wt, ct)
            for pt, ot, gr, dt, wt, ct in zip(
                raw_pt, raw_ot, raw_gr, raw_dt, raw_wt, raw_ct, strict=True
            )
        ]

    return (
        pd.Series(primary_titles, index=df.index, dtype="string"),
        pd.Series(movie_texts, index=df.index, dtype="string"),
    )


def _align_and_cast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Can chinh dung thu tu 38 cot tabular + 2 cot text va ep kieu chuan."""
    n = len(df)
    data: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        if col in df.columns:
            series = df[col]
            if col in FLOAT_COLUMNS:
                data[col] = (
                    series.to_numpy(copy=False)
                    if series.dtype == np.float64
                    else pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64)
                )
            else:
                fill_val = 1 if col in ("is_debut_director", "is_debut_cast") else 0
                data[col] = (
                    series.to_numpy(copy=False)
                    if series.dtype == np.int64
                    else pd.to_numeric(series, errors="coerce")
                    .fillna(fill_val)
                    .to_numpy(dtype=np.int64)
                )
        elif col in FLOAT_COLUMNS:
            data[col] = np.full(n, np.nan, dtype=np.float64)
        elif col in ("is_debut_director", "is_debut_cast"):
            data[col] = np.ones(n, dtype=np.int64)
        else:
            data[col] = np.zeros(n, dtype=np.int64)

    for txt_col in TEXT_COLUMNS:
        if txt_col in df.columns:
            data[txt_col] = df[txt_col].astype("string")
        else:
            data[txt_col] = pd.Series(["Unknown"] * n, index=df.index, dtype="string")

    aligned = pd.DataFrame(data, index=df.index)
    assert_no_forbidden_columns(aligned)
    return aligned


def _resolve_movie_credits(
    raw_movie: dict[str, Any],
    db_conn: Any | None,
) -> tuple[list[str], list[str], list[str]]:
    """Tra ve `(directors, writers, cast)` sap xep theo `ORDER BY ordering, nconst`."""
    has_explicit_credits = any(
        key in raw_movie for key in ("director_nconsts", "writer_nconsts", "cast_nconsts")
    )
    directors = parse_string_list(raw_movie.get("director_nconsts"))
    writers = parse_string_list(raw_movie.get("writer_nconsts"))
    cast = parse_string_list(raw_movie.get("cast_nconsts"))
    if has_explicit_credits or directors or writers or cast:
        return directors, writers, cast

    tconst = raw_movie.get("tconst")
    if db_conn is None or not isinstance(tconst, str) or not tconst.strip():
        return [], [], []

    credits_df = _query_df(
        db_conn,
        """
        SELECT nconst, ordering, category
        FROM credits_raw
        WHERE tconst = ?
        ORDER BY COALESCE(ordering, 2147483647) ASC, nconst ASC
        """,
        [tconst.strip()],
    )
    if credits_df.empty:
        return [], [], []

    dir_list: list[str] = []
    wri_list: list[str] = []
    cast_list: list[str] = []
    for row in credits_df.itertuples(index=False):
        nconst = str(row.nconst).strip() if row.nconst is not None else ""
        cat = str(row.category).strip().lower() if row.category is not None else ""
        if not nconst:
            continue
        if cat == "director" and nconst not in dir_list:
            dir_list.append(nconst)
        elif cat == "writer" and nconst not in wri_list:
            wri_list.append(nconst)
        elif cat in ("actor", "actress") and nconst not in cast_list:
            cast_list.append(nconst)
    return dir_list, wri_list, cast_list


def _resolve_people_meta(
    nconsts: Sequence[str],
    raw_movie: dict[str, Any],
    history_index: PeopleHistoryIndex,
    db_conn: Any | None,
) -> dict[str, PersonMeta]:
    """Tra cuu `(primary_name, birth_year, primary_profession)` uu tien raw -> RAM index -> DB."""
    resolved: dict[str, PersonMeta] = {}
    raw_meta = raw_movie.get("people_meta")
    if isinstance(raw_meta, dict):
        for nid in nconsts:
            entry = raw_meta.get(nid)
            if isinstance(entry, dict):
                resolved[nid] = (
                    _clean_optional_text(entry.get("primary_name")),
                    entry.get("birth_year"),
                    _clean_optional_text(entry.get("primary_profession")),
                )
            elif isinstance(entry, tuple | list) and len(entry) == 3:
                resolved[nid] = (
                    _clean_optional_text(entry[0]),
                    entry[1],
                    _clean_optional_text(entry[2]),
                )

    missing_ids: list[str] = []
    for nid in nconsts:
        if nid in resolved:
            continue
        cached = history_index.get_person_meta(nid)
        if cached is not None:
            resolved[nid] = cached
        else:
            missing_ids.append(nid)

    if missing_ids and db_conn is not None:
        unique_missing = list(dict.fromkeys(missing_ids))
        placeholders = ", ".join("?" for _ in unique_missing)
        people_df = _query_df(
            db_conn,
            f"""
            SELECT nconst, primary_name, birth_year, primary_profession
            FROM people_raw
            WHERE nconst IN ({placeholders})
            """,
            unique_missing,
        )
        for row in people_df.itertuples(index=False):
            nid = str(row.nconst).strip()
            birth_val = None if pd.isna(row.birth_year) else int(row.birth_year)
            resolved[nid] = (
                _clean_optional_text(row.primary_name),
                birth_val,
                _clean_optional_text(row.primary_profession),
            )

    return resolved


def _resolve_as_of_cutoff(raw_movie: dict[str, Any]) -> date | int:
    as_of_val = raw_movie.get("as_of_date")
    if isinstance(as_of_val, datetime):
        return as_of_val.date()
    if isinstance(as_of_val, date):
        return as_of_val
    if isinstance(as_of_val, str) and len(as_of_val.strip()) >= 10:
        try:
            return date.fromisoformat(as_of_val.strip()[:10])
        except ValueError:
            pass

    for year_key in ("start_year", "release_year"):
        val = raw_movie.get(year_key)
        if val is not None and not isinstance(val, bool):
            try:
                return int(float(val))
            except (TypeError, ValueError):
                continue
    return date.today().year


def _resolve_release_year(raw_movie: dict[str, Any], as_of: date | int) -> int:
    for year_key in ("release_year", "start_year"):
        val = raw_movie.get(year_key)
        if val is not None and not isinstance(val, bool):
            try:
                fval = float(val)
                if np.isfinite(fval):
                    return int(round(fval))
            except (TypeError, ValueError):
                continue
    return as_of.year if isinstance(as_of, date) else int(as_of)


class FeatureTransformer:
    """Pipeline bien doi IMDb (38 tabular + 2 text) dong bo Notebook TV3 cho Batch & Serving."""

    def __init__(
        self,
        *,
        min_num_votes: int | None = None,
        processed_dir: Path | None = None,
        models_dir: Path | None = None,
        reports_dir: Path | None = None,
    ) -> None:
        self.min_num_votes = settings.MIN_NUM_VOTES if min_num_votes is None else min_num_votes
        self.processed_dir = processed_dir or settings.PROCESSED_DIR
        self.models_dir = models_dir or settings.MODELS_DIR
        self.reports_dir = reports_dir or settings.REPORTS_DIR

        self._people_history: pd.DataFrame | None = None
        self._people_history_index: PeopleHistoryIndex | None = None

    @property
    def feature_columns(self) -> list[str]:
        return build_feature_column_order()

    @property
    def serving_columns(self) -> list[str]:
        return list(SERVING_COLUMNS)

    def _index_path(self) -> Path:
        return self.models_dir / "people_history_index.joblib"

    def _history_path(self) -> Path:
        return self.models_dir / "people_history_latest.parquet"

    def _load_or_build_history_index(self) -> PeopleHistoryIndex | None:
        idx_path = self._index_path()
        if idx_path.is_file():
            loaded = joblib.load(idx_path)
            if isinstance(loaded, PeopleHistoryIndex):
                return loaded
        return None

    def fit(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
        people_df: pd.DataFrame | None = None,
    ) -> "FeatureTransformer":
        """Luu chi muc lich su + metadata nhan su (as-of t0) cho suy luan truc tuyen O(1)."""
        _ = df
        if people_history is not None:
            self._people_history = people_history.copy()
            self._people_history_index = PeopleHistoryIndex.from_dataframe(
                self._people_history,
                people_df=people_df,
                min_num_votes=self.min_num_votes,
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bien doi DataFrame phim IMDb thanh 40 cot (38 tabular + primary_title + movie_text)."""
        runtime_arr = _vectorized_clean_runtime(df)
        genre_matrix = _encode_genre_matrix(df)

        data: dict[str, Any] = {"runtime_minutes": runtime_arr}
        for idx, col in enumerate(GENRE_COLUMNS):
            data[col] = genre_matrix[:, idx]

        n = len(df)
        for col in (*HISTORY_COLUMNS, *AGE_COLUMNS):
            if col in df.columns:
                data[col] = df[col].to_numpy(copy=False)
            elif col in FLOAT_COLUMNS:
                data[col] = np.full(n, np.nan, dtype=np.float64)
            elif col in ("is_debut_director", "is_debut_cast"):
                data[col] = np.ones(n, dtype=np.int64)
            else:
                data[col] = np.zeros(n, dtype=np.int64)

        primary_title_s, movie_text_s = _build_text_columns(df)
        data["primary_title"] = primary_title_s
        data["movie_text"] = movie_text_s

        frame = pd.DataFrame(data, index=df.index)
        return _align_and_cast_features(frame)

    def fit_transform(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
        people_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        self.fit(df, people_history=people_history, people_df=people_df)
        return self.transform(df)

    def save_artifacts(self) -> None:
        """Luu people_history_latest.parquet va people_history_index.joblib cho serving."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        if self._people_history is not None:
            self._people_history.to_parquet(self._history_path(), index=False)
        if self._people_history_index is not None:
            joblib.dump(self._people_history_index, self._index_path())

    def load_artifacts(self) -> "FeatureTransformer":
        """Nap lai people_history_index.joblib / people_history_latest.parquet da luu."""
        cached_idx = self._load_or_build_history_index()
        if cached_idx is not None:
            self._people_history_index = cached_idx
        if self._history_path().is_file():
            self._people_history = pd.read_parquet(self._history_path())
        return self

    def _load_imdb_tables(
        self,
        db_conn: Any,
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        movies_df = _query_df(
            db_conn,
            """
            SELECT tconst, primary_title, original_title, start_year, runtime_minutes, genres
            FROM movies_raw
            """,
        )
        credits_df = _query_df(
            db_conn,
            "SELECT tconst, nconst, ordering, category FROM credits_raw",
        )
        people_df = _query_df(
            db_conn,
            "SELECT nconst, primary_name, birth_year, primary_profession FROM people_raw",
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
        return movies_df, credits_df, people_df, latest_ratings_df

    def _build_people_history(
        self,
        credits_df: pd.DataFrame,
        movies_with_ratings: pd.DataFrame,
    ) -> pd.DataFrame:
        movie_cols = ["tconst", "start_year", "average_rating", "num_votes"]
        available = [col for col in movie_cols if col in movies_with_ratings.columns]
        return credits_df.merge(movies_with_ratings[available], on="tconst", how="left")

    def fit_transform_batch(
        self,
        db_conn: Any,
        *,
        export_csv: bool = True,
        demo_limit: int = 0,
    ) -> pd.DataFrame:
        """Tao `imdb_processed.parquet` (+ `.csv`) 45 cot (5 meta + 38 tabular + 2 text)."""
        if db_conn is None:
            raise ValueError("db_conn must not be None")
        if isinstance(demo_limit, bool) or not isinstance(demo_limit, int) or demo_limit < 0:
            raise ValueError(f"demo_limit must be a non-negative integer, got {demo_limit!r}")

        movies_df, credits_df, people_df, latest_ratings_df = self._load_imdb_tables(db_conn)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        movies_with_ratings = movies_df.merge(latest_ratings_df, on="tconst", how="inner")
        people_history = self._build_people_history(credits_df, movies_with_ratings)

        dir_hist = compute_director_history_asof(
            people_history,
            min_num_votes=self.min_num_votes,
            top_k=1,
        )
        cast_hist = compute_cast_history_asof(
            people_history,
            top_k=3,
            min_num_votes=self.min_num_votes,
        )

        cohort_df = filter_valid_cohort(movies_with_ratings, min_num_votes=self.min_num_votes)
        if cohort_df.empty:
            raise ValueError("Empty cohort after filtering: no valid train rows remain")
        if "average_rating" in cohort_df.columns and "target_rating" not in cohort_df.columns:
            cohort_df = cohort_df.rename(columns={"average_rating": "target_rating"})
        cohort_df = assign_temporal_split(cohort_df)
        if not cohort_df["split"].eq("train").any():
            raise ValueError("Empty train split after temporal assignment")

        if demo_limit > 0:
            eligible_ids = set(cohort_df["tconst"].astype("string"))
            all_joined = movies_df.merge(latest_ratings_df, on="tconst", how="left")
            years = pd.to_numeric(all_joined["start_year"], errors="coerce")
            demo_candidates = all_joined.loc[
                (~all_joined["tconst"].astype("string").isin(eligible_ids)) & (years > TEST_YEAR)
            ].copy()
            if not demo_candidates.empty:
                demo_candidates["release_year"] = np.rint(
                    pd.to_numeric(demo_candidates["start_year"], errors="coerce")
                ).astype("int64")
                demo_candidates = (
                    demo_candidates.sort_values(["release_year", "tconst"], kind="mergesort")
                    .head(demo_limit)
                    .copy()
                )
                demo_candidates["split"] = "demo"
                demo_candidates["target_rating"] = np.nan
                demo_candidates["eval_num_votes"] = pd.to_numeric(
                    demo_candidates["num_votes"], errors="coerce"
                )
                demo_candidates = demo_candidates.drop(
                    columns=["average_rating", "num_votes"], errors="ignore"
                )
                cohort_df = pd.concat([cohort_df, demo_candidates], ignore_index=True)

        cohort_df = cohort_df.sort_values(["release_year", "tconst"], kind="mergesort").reset_index(
            drop=True
        )

        personnel_df = compute_personnel_features(cohort_df, credits_df, people_df)
        cohort_df = (
            cohort_df.merge(dir_hist, on="tconst", how="left")
            .merge(cast_hist, on="tconst", how="left")
            .merge(personnel_df, on="tconst", how="left")
        )

        aligned_serving = self.fit_transform(
            cohort_df,
            people_history=people_history,
            people_df=people_df,
        )
        self.save_artifacts()

        eval_votes_series = (
            cohort_df["eval_num_votes"].astype("int64")
            if demo_limit == 0
            else pd.to_numeric(cohort_df["eval_num_votes"], errors="coerce").astype("float64")
        )
        metadata_df = pd.DataFrame(
            {
                "tconst": cohort_df["tconst"].astype("string"),
                "release_year": cohort_df["release_year"].astype("int64"),
                "split": cohort_df["split"].astype("object"),
                "target_rating": pd.to_numeric(cohort_df["target_rating"], errors="coerce").astype(
                    "float64"
                ),
                "eval_num_votes": eval_votes_series,
            },
            index=cohort_df.index,
        )
        processed_table = pd.concat(
            [metadata_df[list(METADATA_COLUMNS)], aligned_serving[list(SERVING_COLUMNS)]],
            axis=1,
        )

        parquet_path = self.processed_dir / "imdb_processed.parquet"
        processed_table.to_parquet(parquet_path, index=False)
        if export_csv:
            processed_table.to_csv(self.processed_dir / "imdb_processed.csv", index=False)

        funnel_payload = {
            "movies_raw_total": int(len(movies_df)),
            "movies_with_rating": int(len(movies_with_ratings)),
            "min_num_votes": int(self.min_num_votes),
            "cohort_after_filter": int(len(processed_table)),
            "n_features": int(len(FEATURE_COLUMNS)),
            "n_text_columns": int(len(TEXT_COLUMNS)),
            "splits": {str(k): int(v) for k, v in processed_table["split"].value_counts().items()},
        }
        (self.reports_dir / "imdb_data_funnel.json").write_text(
            json.dumps(funnel_payload, indent=2),
            encoding="utf-8",
        )
        return processed_table

    def _ensure_people_history(self, db_conn: Any | None) -> tuple[pd.DataFrame, pd.DataFrame]:
        if self._people_history is not None:
            return self._people_history, pd.DataFrame()
        if self._history_path().is_file():
            self._people_history = pd.read_parquet(self._history_path())
            return self._people_history, pd.DataFrame()
        if db_conn is not None:
            movies_df, credits_df, people_df, latest_ratings_df = self._load_imdb_tables(db_conn)
            movies_with_ratings = movies_df.merge(latest_ratings_df, on="tconst", how="inner")
            self._people_history = self._build_people_history(credits_df, movies_with_ratings)
            return self._people_history, people_df
        return (
            pd.DataFrame(
                columns=["tconst", "nconst", "ordering", "category", "start_year", "average_rating"]
            ),
            pd.DataFrame(),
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
        people_history, people_df = self._ensure_people_history(db_conn)
        self._people_history_index = PeopleHistoryIndex.from_dataframe(
            people_history,
            people_df=people_df,
            min_num_votes=self.min_num_votes,
        )
        return self._people_history_index

    def transform_single_movie(
        self,
        raw_movie: dict[str, Any],
        db_conn: Any | None = None,
    ) -> pd.DataFrame:
        """Bien doi 1 phim moi thanh 1 dong 40 cot (38 tabular + primary_title + movie_text)."""
        if not isinstance(raw_movie, dict):
            raise ValueError("raw_movie must be a dict")

        history_index = self._ensure_people_history_index(db_conn)
        directors, writers, cast = _resolve_movie_credits(raw_movie, db_conn)
        as_of = _resolve_as_of_cutoff(raw_movie)
        release_year = _resolve_release_year(raw_movie, as_of)

        hist_feats = history_index.lookup(
            directors,
            cast,
            as_of=as_of,
            top_k=3,
        )

        selected_dir = directors[:1]
        selected_wri = writers[:1]
        selected_cast = cast[:3]
        selected_nconsts = list(dict.fromkeys([*selected_dir, *selected_wri, *selected_cast]))
        people_meta = _resolve_people_meta(selected_nconsts, raw_movie, history_index, db_conn)

        def _person_text_and_age(nconst: str) -> tuple[str, float]:
            meta = people_meta.get(nconst)
            if meta is None:
                return "Unknown", float("nan")
            p_name, p_birth, p_prof = meta
            return format_person_text(p_name, p_prof), _compute_valid_age(release_year, p_birth)

        if selected_dir:
            director_text, director_age = _person_text_and_age(selected_dir[0])
        else:
            director_text, director_age = None, float("nan")

        if selected_wri:
            writer_text, writer_age = _person_text_and_age(selected_wri[0])
        else:
            writer_text, writer_age = None, float("nan")

        if selected_cast:
            cast_pairs = [_person_text_and_age(nid) for nid in selected_cast]
            cast_text: str | None = "; ".join(txt for txt, _ in cast_pairs)
            valid_cast_ages = [age for _, age in cast_pairs if np.isfinite(age)]
            if valid_cast_ages:
                cast_avg_age = float(np.mean(valid_cast_ages))
                cast_min_age = float(np.min(valid_cast_ages))
                cast_max_age = float(np.max(valid_cast_ages))
            else:
                cast_avg_age = cast_min_age = cast_max_age = float("nan")
        else:
            cast_text = None
            cast_avg_age = cast_min_age = cast_max_age = float("nan")

        primary_title = (
            raw_movie.get("primary_title")
            if "primary_title" in raw_movie
            else raw_movie.get("title")
        )
        movie_text = build_movie_text(
            primary_title,
            raw_movie.get("original_title"),
            raw_movie.get("genres"),
            director_text,
            writer_text,
            cast_text,
        )

        single_row = {
            **raw_movie,
            **hist_feats,
            "director_age": director_age,
            "writer_age": writer_age,
            "cast_top3_avg_age": cast_avg_age,
            "cast_top3_min_age": cast_min_age,
            "cast_top3_max_age": cast_max_age,
            "primary_title": _coalesce_text(primary_title),
            "movie_text": movie_text,
        }
        return self.transform(pd.DataFrame([single_row]))


def write_feature_schema_artifact(
    processed_table: pd.DataFrame,
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Luu schema chuan (`imdb_feature_schema.json`) dong bo TV2 -> TV3/TV4/TV5."""
    feature_cols = list(extract_feature_matrix(processed_table).columns)
    text_cols = [col for col in TEXT_COLUMNS if col in processed_table.columns]
    schema_payload: dict[str, Any] = {
        "dataset": "imdb_processed",
        "n_rows": int(len(processed_table)),
        "n_features": int(len(feature_cols)),
        "n_text_columns": int(len(text_cols)),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": feature_cols,
        "text_columns": text_cols,
        "dtypes": {col: str(processed_table[col].dtype) for col in processed_table.columns},
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(schema_payload, indent=2), encoding="utf-8")
    return schema_payload


def main(argv: Sequence[str] | None = None) -> None:
    """CLI rebuild `imdb_processed.{parquet,csv}`, schema & `people_history` artifacts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(
        description="Rebuild IMDb 38-tabular + 2-text dataset (imdb_processed.parquet & .csv)."
    )
    parser.add_argument("--db-url", type=str, default=None, help="DuckDB URL/path override.")
    parser.add_argument("--no-csv", action="store_true", help="Skip writing CSV alongside parquet.")
    parser.add_argument(
        "--demo-limit",
        type=int,
        default=0,
        help="Optional number of unrated >2025 demo rows to append (default: 0).",
    )
    args = parser.parse_args(argv)

    conn = get_connection(args.db_url)
    try:
        transformer = FeatureTransformer()
        processed_table = transformer.fit_transform_batch(
            conn,
            export_csv=not args.no_csv,
            demo_limit=args.demo_limit,
        )
        schema = write_feature_schema_artifact(
            processed_table,
            out_path=transformer.processed_dir / "imdb_feature_schema.json",
        )
        logger.info(
            "Rebuilt imdb_processed: rows=%d, n_features=%d, n_text_columns=%d",
            schema["n_rows"],
            schema["n_features"],
            schema["n_text_columns"],
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
