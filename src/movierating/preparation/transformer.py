"""FeatureTransformer dung chung cho Train (TV3) va Inference API (TV5) (Owner: TV2)."""

import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from movierating.config import settings
from movierating.preparation.cleaners import (
    IMDB_GENRES,
    clean_runtime,
    encode_genres,
    extract_budget_features,
    parse_string_list,
)
from movierating.preparation.cohort import (
    assert_no_forbidden_columns,
    assign_temporal_split,
    filter_valid_cohort,
)
from movierating.preparation.history_features import (
    compute_cast_history_asof,
    compute_director_history_asof,
    lookup_people_history_asof,
)
from movierating.preparation.matching import export_fuzzy_audit_sample, match_imdb_and_wiki
from movierating.preparation.text_features import (
    build_plot_embeddings,
    load_pca_model,
    save_pca_model,
    transform_plot_embeddings,
)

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
_COUNTRY_KEY_MAP: dict[str, str] = {
    country.lower(): f"country_{country.replace(' ', '_')}" for country in TOP_COUNTRIES
}
COUNTRY_COLUMNS: tuple[str, ...] = tuple(_COUNTRY_KEY_MAP.values()) + ("country_Other",)
GENRE_COLUMNS: tuple[str, ...] = tuple(f"genre_{genre.replace('-', '_')}" for genre in IMDB_GENRES)
METADATA_COLUMNS: tuple[str, ...] = (
    "tconst",
    "release_year",
    "split",
    "target_rating",
    "eval_num_votes",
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


def build_feature_column_order(n_pca_components: int) -> list[str]:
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
        "director_prev_movies_count",
        "director_prev_avg_rating",
        "is_debut_director",
        "cast_top3_prev_movies_sum",
        "cast_top3_prev_avg_rating",
        "is_debut_cast",
        "plot_char_len",
        *(f"plot_emb_{i}" for i in range(n_pca_components)),
    ]


def _query_df(db_conn: Any, sql: str, params: list[Any] | None = None) -> pd.DataFrame:
    cursor = db_conn.execute(sql, params) if params is not None else db_conn.execute(sql)
    if hasattr(cursor, "fetchdf"):
        return cursor.fetchdf()
    rows = cursor.fetchall()
    columns = [desc[0] for desc in cursor.description] if cursor.description else []
    return pd.DataFrame(rows, columns=columns)


def _extract_release_month(row: dict[str, Any]) -> float:
    for key in ("as_of_date", "release_date"):
        val = row.get(key)
        if val is None:
            continue
        if isinstance(val, pd.Timestamp):
            if not pd.isna(val):
                return float(val.month)
            continue
        if isinstance(val, date | datetime):
            return float(val.month)
        if isinstance(val, str):
            stripped = val.strip()
            if len(stripped) >= 10:
                try:
                    return float(date.fromisoformat(stripped[:10]).month)
                except ValueError:
                    continue
    return float("nan")


def _encode_countries(countries_raw: Any) -> dict[str, int]:
    encoded: dict[str, int] = {col: 0 for col in COUNTRY_COLUMNS}
    for country in parse_string_list(countries_raw):
        col = _COUNTRY_KEY_MAP.get(country.lower(), "country_Other")
        encoded[col] = 1
    return encoded


def _build_static_features_row(row: dict[str, Any]) -> dict[str, Any]:
    runtime_val = clean_runtime(row.get("runtime_minutes"))
    budget_feats = extract_budget_features(
        row.get("budget_amount"),
        row.get("budget_currency"),
        row.get("budget_raw"),
    )
    companies = parse_string_list(row.get("production_companies"))
    country_feats = _encode_countries(row.get("countries"))
    genre_feats = encode_genres(row.get("genres"))

    return {
        "runtime_minutes": float(runtime_val) if runtime_val is not None else float("nan"),
        "release_month": _extract_release_month(row),
        "budget_usd": (
            float(budget_feats["budget_usd"])
            if budget_feats["budget_usd"] is not None
            else float("nan")
        ),
        "log_budget_usd": (
            float(budget_feats["log_budget_usd"])
            if budget_feats["log_budget_usd"] is not None
            else float("nan")
        ),
        "is_budget_missing": int(budget_feats["is_budget_missing"] or 0),
        "num_production_companies": len(companies),
        **country_feats,
        **genre_feats,
    }


def _align_and_cast_feature_frame(
    df: pd.DataFrame,
    n_pca_components: int,
) -> pd.DataFrame:
    ordered_cols = build_feature_column_order(n_pca_components)
    float_cols = FLOAT_BASE_COLUMNS | {f"plot_emb_{i}" for i in range(n_pca_components)}

    aligned = pd.DataFrame(index=df.index)
    for col in ordered_cols:
        series = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        if col in float_cols:
            aligned[col] = pd.to_numeric(series, errors="coerce").astype("float64")
        else:
            aligned[col] = pd.to_numeric(series, errors="coerce").fillna(0).astype("int64")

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

    for row in credits_df.to_dict(orient="records"):
        nconst = str(row.get("nconst") or "").strip()
        category = str(row.get("category") or "").strip().lower()
        if not nconst:
            continue
        if category == "director" and nconst not in directors:
            directors.append(nconst)
        elif category in {"actor", "actress"} and nconst not in cast:
            cast.append(nconst)
    return directors, cast


class FeatureTransformer:
    """Dam bao khong co Train-Inference Skew giua batch training va on-demand prediction."""

    def __init__(
        self,
        *,
        processed_dir: Path | None = None,
        models_dir: Path | None = None,
        reports_dir: Path | None = None,
        n_pca_components: int = 16,
        min_num_votes: int | None = None,
        encoder: Any | None = None,
    ) -> None:
        self.processed_dir = processed_dir or settings.PROCESSED_DIR
        self.models_dir = models_dir or settings.MODELS_DIR
        self.reports_dir = reports_dir or settings.REPORTS_DIR
        self.n_pca_components = n_pca_components
        self.min_num_votes = settings.MIN_NUM_VOTES if min_num_votes is None else min_num_votes
        self.encoder = encoder
        self._pca_model: Any | None = None
        self._people_history: pd.DataFrame | None = None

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
        self._people_history = people_history
        people_history.to_parquet(self.models_dir / "people_history_latest.parquet", index=False)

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
        for col, fill_val in (
            ("director_prev_movies_count", 0),
            ("is_debut_director", 1),
            ("cast_top3_prev_movies_sum", 0),
            ("is_debut_cast", 1),
        ):
            cohort_df[col] = pd.to_numeric(cohort_df[col], errors="coerce").fillna(fill_val)

        static_rows = [_build_static_features_row(r) for r in cohort_df.to_dict(orient="records")]
        static_df = pd.DataFrame(static_rows, index=cohort_df.index)

        train_mask = cohort_df["split"].eq("train")
        text_df, pca_model = build_plot_embeddings(
            cohort_df,
            n_components=self.n_pca_components,
            train_mask=train_mask,
            encoder=self.encoder,
        )
        self._pca_model = pca_model
        save_pca_model(pca_model, self.models_dir / "pca_model.joblib")

        history_cols = [
            "director_prev_movies_count",
            "director_prev_avg_rating",
            "is_debut_director",
            "cast_top3_prev_movies_sum",
            "cast_top3_prev_avg_rating",
            "is_debut_cast",
        ]
        raw_x = pd.concat(
            [static_df, cohort_df[history_cols], text_df.reset_index(drop=True)],
            axis=1,
        )
        aligned_x = _align_and_cast_feature_frame(raw_x, n_pca_components=self.n_pca_components)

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

    def transform_single_movie(
        self,
        raw_movie: dict[str, Any],
        db_conn: Any | None = None,
    ) -> pd.DataFrame:
        """Bien doi 1 phim moi tu fetch_movie_ondemand thanh dung 1 dong vector X chuan."""
        if not isinstance(raw_movie, dict):
            raise ValueError("raw_movie must be a dict matching Raw Data Contract")

        pca_model = self._ensure_pca_model()
        n_comp = int(getattr(pca_model, "n_components_", self.n_pca_components))
        people_history = self._ensure_people_history(db_conn)

        static_feats = _build_static_features_row(raw_movie)
        directors, cast = _resolve_movie_credits(raw_movie, db_conn)
        as_of = _resolve_as_of_cutoff(raw_movie)
        hist_feats = lookup_people_history_asof(
            people_history,
            directors,
            cast,
            as_of=as_of,
            top_k=3,
            min_num_votes=self.min_num_votes,
        )

        text_input = pd.DataFrame(
            [
                {
                    "primary_title": raw_movie.get("primary_title") or raw_movie.get("title"),
                    "genres": raw_movie.get("genres"),
                    "plot_summary": raw_movie.get("plot_summary"),
                }
            ]
        )
        text_df = transform_plot_embeddings(text_input, pca_model, encoder=self.encoder)

        combined_row = {
            **static_feats,
            **hist_feats,
            **text_df.iloc[0].to_dict(),
        }
        return _align_and_cast_feature_frame(pd.DataFrame([combined_row]), n_pca_components=n_comp)
