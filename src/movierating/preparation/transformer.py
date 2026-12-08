"""FeatureTransformer chuan 1-config IMDb (33 features sach) cho TV2 -> TV3/TV4/TV5."""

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
from movierating.storage.db import get_connection

logger = logging.getLogger(__name__)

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
FEATURE_COLUMNS: tuple[str, ...] = (
    "runtime_minutes",
    *GENRE_COLUMNS,
    *HISTORY_COLUMNS,
)
FLOAT_COLUMNS: frozenset[str] = frozenset(
    {
        "runtime_minutes",
        "director_prev_avg_rating",
        "cast_top3_prev_avg_rating",
    }
)


def build_feature_column_order() -> list[str]:
    """Tra ve thu tu 33 cot feature IMDb co dinh dung chung cho Train (TV3) & API (TV5)."""
    return list(FEATURE_COLUMNS)


def _query_df(db_conn: Any, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    cursor = db_conn.execute(sql, params) if params is not None else db_conn.execute(sql)
    if hasattr(cursor, "fetchdf"):
        return cursor.fetchdf()
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    return pd.DataFrame(rows, columns=columns)


def _vectorized_clean_runtime(df: pd.DataFrame) -> np.ndarray:
    """Lam sach runtime_minutes: ep so, lam tron va giu gia tri trong [30, 360] phut."""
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


def _align_and_cast_features(df: pd.DataFrame) -> pd.DataFrame:
    """Can chinh dung thu tu 33 cot va ep kieu chuan float64 / int64."""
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

    aligned = pd.DataFrame(data, index=df.index)
    assert_no_forbidden_columns(aligned)
    return aligned


def _resolve_movie_credits(
    raw_movie: dict[str, Any],
    db_conn: Any | None,
) -> tuple[list[str], list[str]]:
    directors = parse_string_list(raw_movie.get("director_nconsts"))
    cast = parse_string_list(raw_movie.get("cast_nconsts"))
    if directors or cast:
        return directors, cast

    tconst = raw_movie.get("tconst")
    if db_conn is None or not isinstance(tconst, str) or not tconst.strip():
        return [], []

    credits_df = _query_df(
        db_conn,
        """
        SELECT nconst, ordering, category
        FROM credits_raw
        WHERE tconst = ?
        ORDER BY COALESCE(ordering, 999999) ASC
        """,
        [tconst.strip()],
    )
    if credits_df.empty:
        return [], []

    dir_list: list[str] = []
    cast_list: list[str] = []
    for row in credits_df.itertuples(index=False):
        nconst = str(row.nconst).strip() if row.nconst is not None else ""
        cat = str(row.category).strip().lower() if row.category is not None else ""
        if not nconst:
            continue
        if cat == "director" and nconst not in dir_list:
            dir_list.append(nconst)
        elif cat in ("actor", "actress") and nconst not in cast_list:
            cast_list.append(nconst)
    return dir_list, cast_list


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


class FeatureTransformer:
    """Pipeline bien doi 1-config IMDb (33 features sach) dung chung cho Batch & Single Serving."""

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
    ) -> "FeatureTransformer":
        """Luu chi muc lich su dao dien / dien vien (as-of t0) cho suy luan truc tuyen."""
        if people_history is not None:
            self._people_history = people_history.copy()
            self._people_history_index = PeopleHistoryIndex.from_dataframe(
                self._people_history,
                min_num_votes=self.min_num_votes,
            )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Bien doi DataFrame phim IMDb thanh ma tran 33 cot feature sach."""
        runtime_arr = _vectorized_clean_runtime(df)
        genre_matrix = _encode_genre_matrix(df)

        data: dict[str, Any] = {"runtime_minutes": runtime_arr}
        for idx, col in enumerate(GENRE_COLUMNS):
            data[col] = genre_matrix[:, idx]

        n = len(df)
        for col in HISTORY_COLUMNS:
            if col in df.columns:
                data[col] = df[col].to_numpy(copy=False)
            elif col in FLOAT_COLUMNS:
                data[col] = np.full(n, np.nan, dtype=np.float64)
            elif col in ("is_debut_director", "is_debut_cast"):
                data[col] = np.ones(n, dtype=np.int64)
            else:
                data[col] = np.zeros(n, dtype=np.int64)

        frame = pd.DataFrame(data, index=df.index)
        return _align_and_cast_features(frame)

    def fit_transform(
        self,
        df: pd.DataFrame,
        *,
        people_history: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        self.fit(df, people_history=people_history)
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
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
        return movies_df, credits_df, latest_ratings_df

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
    ) -> pd.DataFrame:
        """Tao `imdb_processed.parquet` (+ `.csv`) 33 features sach va luu artifacts."""
        if db_conn is None:
            raise ValueError("db_conn must not be None")

        movies_df, credits_df, latest_ratings_df = self._load_imdb_tables(db_conn)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.reports_dir.mkdir(parents=True, exist_ok=True)

        movies_with_ratings = movies_df.merge(latest_ratings_df, on="tconst", how="inner")
        people_history = self._build_people_history(credits_df, movies_with_ratings)

        dir_hist = compute_director_history_asof(people_history, min_num_votes=self.min_num_votes)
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
        cohort_df = assign_temporal_split(cohort_df).reset_index(drop=True)
        if not cohort_df["split"].eq("train").any():
            raise ValueError("Empty train split after temporal assignment")
        cohort_df = cohort_df.merge(dir_hist, on="tconst", how="left").merge(
            cast_hist, on="tconst", how="left"
        )

        aligned_x = self.fit_transform(cohort_df, people_history=people_history)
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
        processed_table = pd.concat([metadata_df[list(METADATA_COLUMNS)], aligned_x], axis=1)

        parquet_path = self.processed_dir / "imdb_processed.parquet"
        processed_table.to_parquet(parquet_path, index=False)
        if export_csv:
            processed_table.to_csv(self.processed_dir / "imdb_processed.csv", index=False)

        funnel_payload = {
            "movies_raw_total": int(len(movies_df)),
            "movies_with_rating": int(len(movies_with_ratings)),
            "min_num_votes": int(self.min_num_votes),
            "cohort_after_filter": int(len(processed_table)),
            "n_features": int(len(aligned_x.columns)),
            "splits": {str(k): int(v) for k, v in processed_table["split"].value_counts().items()},
        }
        (self.reports_dir / "imdb_data_funnel.json").write_text(
            json.dumps(funnel_payload, indent=2),
            encoding="utf-8",
        )
        return processed_table

    def _ensure_people_history(self, db_conn: Any | None) -> pd.DataFrame:
        if self._people_history is not None:
            return self._people_history
        if self._history_path().is_file():
            self._people_history = pd.read_parquet(self._history_path())
            return self._people_history
        if db_conn is not None:
            movies_df, credits_df, latest_ratings_df = self._load_imdb_tables(db_conn)
            movies_with_ratings = movies_df.merge(latest_ratings_df, on="tconst", how="inner")
            self._people_history = self._build_people_history(credits_df, movies_with_ratings)
            return self._people_history
        return pd.DataFrame(
            columns=["tconst", "nconst", "ordering", "category", "start_year", "average_rating"]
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
        """Bien doi 1 phim moi thanh dung 1 dong vector 33 features IMDb chuan."""
        if not isinstance(raw_movie, dict):
            raise ValueError("raw_movie must be a dict")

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


def write_feature_schema_artifact(
    processed_table: pd.DataFrame,
    *,
    out_path: Path,
) -> dict[str, Any]:
    """Luu schema chuan (`imdb_feature_schema.json`) dong bo TV2 -> TV3/TV4/TV5."""
    feature_cols = list(extract_feature_matrix(processed_table).columns)
    schema_payload: dict[str, Any] = {
        "dataset": "imdb_processed",
        "n_rows": int(len(processed_table)),
        "n_features": int(len(feature_cols)),
        "metadata_columns": list(METADATA_COLUMNS),
        "feature_columns": feature_cols,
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
        description="Rebuild IMDb 33-feature dataset (imdb_processed.parquet & .csv)."
    )
    parser.add_argument("--db-url", type=str, default=None, help="DuckDB URL/path override.")
    parser.add_argument("--no-csv", action="store_true", help="Skip writing CSV alongside parquet.")
    args = parser.parse_args(argv)

    conn = get_connection(args.db_url)
    try:
        transformer = FeatureTransformer()
        processed_table = transformer.fit_transform_batch(conn, export_csv=not args.no_csv)
        schema = write_feature_schema_artifact(
            processed_table,
            out_path=transformer.processed_dir / "imdb_feature_schema.json",
        )
        logger.info(
            "Rebuilt imdb_processed: rows=%d, n_features=%d",
            schema["n_rows"],
            schema["n_features"],
        )
    finally:
        conn.close()


if __name__ == "__main__":
    main()
