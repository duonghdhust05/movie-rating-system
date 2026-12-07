"""Tier 3 ML Invariants: Train-Serving Skew (Schema + Exact Numerical Value Parity)."""

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.history_features import (
    PeopleHistoryIndex,
    compute_cast_history_asof,
    compute_director_history_asof,
    lookup_people_history_asof,
)
from movierating.preparation.text_features import (
    build_plot_embeddings,
    load_pca_model,
    save_pca_model,
    transform_plot_embeddings,
)
from movierating.preparation.transformer import (
    FLOAT_BASE_COLUMNS,
    FeatureTransformer,
    build_feature_column_order,
)
from tests.conftest import (
    FakePlotEncoder,
    make_single_val_movie,
    make_text_probe_df,
    seed_transformer_db,
)

pytestmark = pytest.mark.ml_invariant


def test_single_movie_schema_and_values_match_batch(tmp_path: Path) -> None:
    """[SKEW-01][Batch-vs-Single-Value-Parity] Single inference matches batch schema AND values."""
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )
        batch_df = transformer.fit_transform_batch(conn)
        single_df = transformer.transform_single_movie(make_single_val_movie(), conn)
        batch_x = extract_feature_matrix(batch_df)

        assert len(single_df) == 1
        assert list(single_df.columns) == list(batch_x.columns)
        assert single_df.dtypes.equals(batch_x.dtypes)
        assert FORBIDDEN_LEAKAGE_COLUMNS.isdisjoint(set(single_df.columns))
        assert "eval_num_votes" not in single_df.columns
        assert "tt_noisy" not in set(batch_df["tconst"])
        assert batch_df.loc[batch_df["tconst"] == "tt_tr1", "target_rating"].iloc[0] == 8.2

        # Exact numerical value parity on the identical movie (tt_val_2024)
        val_row_x = batch_x.loc[batch_df["tconst"] == "tt_val_2024"].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            single_df.reset_index(drop=True),
            val_row_x,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )
    finally:
        conn.close()


def test_transformer_ac02_probe_cold_start_artifact_persistence(tmp_path: Path) -> None:
    """[AC-02][ColdStart-Artifact-Persistence] Fresh transformer loads saved PCA & history."""
    conn = seed_transformer_db()
    try:
        enc = FakePlotEncoder()
        t1 = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=enc,
        )
        t1.fit_transform_batch(conn)
        for path in (
            tmp_path / "processed" / "feature_table.parquet",
            tmp_path / "processed" / "fuzzy_audit_sample.csv",
            tmp_path / "models" / "pca_model.joblib",
            tmp_path / "models" / "people_history_latest.parquet",
            tmp_path / "reports" / "data_funnel.json",
        ):
            assert path.is_file()

        t2 = FeatureTransformer(models_dir=tmp_path / "models", n_pca_components=4, encoder=enc)
        pd.testing.assert_frame_equal(
            t1.transform_single_movie(make_single_val_movie(), conn),
            t2.transform_single_movie(make_single_val_movie(), conn),
        )
    finally:
        conn.close()


def test_hist_ac05_probe_batch_vs_single_parity_and_order_invariance() -> None:
    """[AC-05][Batch-Single-Parity] On-demand lookup matches batch history at exact as_of_date."""
    df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2020-05-01",
                "start_year": 2020,
                "average_rating": 7.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt3",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2021-06-01",
                "start_year": 2021,
                "average_rating": 8.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt4",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2024-07-01",
                "start_year": 2024,
                "average_rating": 3.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_dir",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
            {
                "tconst": "tt_target",
                "nconst": "nm_a2",
                "category": "actress",
                "ordering": 2,
                "as_of_date": "2022-11-15",
                "start_year": 2022,
                "average_rating": None,
                "num_votes": 0,
            },
        ]
    )

    batch_dir = compute_director_history_asof(df, min_num_votes=100).set_index("tconst")
    batch_dir_rev = compute_director_history_asof(df.iloc[::-1], min_num_votes=100).set_index(
        "tconst"
    )
    batch_cast = compute_cast_history_asof(df, top_k=3, min_num_votes=100).set_index("tconst")

    single = lookup_people_history_asof(
        df, ["nm_dir"], ["nm_a1", "nm_a2"], as_of=date(2022, 11, 15), top_k=3, min_num_votes=100
    )

    pd.testing.assert_frame_equal(batch_dir.sort_index(), batch_dir_rev.sort_index())
    assert single == {
        "director_prev_movies_count": int(batch_dir.loc["tt_target", "director_prev_movies_count"]),
        "director_prev_avg_rating": pytest.approx(
            float(batch_dir.loc["tt_target", "director_prev_avg_rating"])
        ),
        "is_debut_director": int(batch_dir.loc["tt_target", "is_debut_director"]),
        "cast_top3_prev_movies_sum": int(batch_cast.loc["tt_target", "cast_top3_prev_movies_sum"]),
        "cast_top3_prev_avg_rating": pytest.approx(
            float(batch_cast.loc["tt_target", "cast_top3_prev_avg_rating"])
        ),
        "is_debut_cast": int(batch_cast.loc["tt_target", "is_debut_cast"]),
    }


def test_text_ac03_probe_joblib_save_load_and_single_transform_parity(tmp_path: Path) -> None:
    """[AC-03][Joblib-Parity-SingleTransform] Saved PCA single transform matches batch output."""
    df = make_text_probe_df()
    enc = FakePlotEncoder()
    emb_batch, pca_model = build_plot_embeddings(df, n_components=4, encoder=enc)

    saved_path = save_pca_model(pca_model, tmp_path / "pca_model.joblib")
    loaded_pca = load_pca_model(saved_path)
    single_1 = transform_plot_embeddings(df.iloc[[7]], loaded_pca, encoder=enc)
    single_2 = transform_plot_embeddings(df.iloc[[7]], loaded_pca, encoder=enc)

    assert list(single_1.columns) == list(emb_batch.columns)
    assert np.allclose(single_1.to_numpy(), emb_batch.iloc[[7]].to_numpy(), atol=1e-12)
    pd.testing.assert_frame_equal(single_1, single_2)


def test_sklearn_fit_transform_separation_no_disk_side_effects_and_val_isolation(
    tmp_path: Path,
) -> None:
    """[REFACTOR-01][Sklearn-Fit-Transform] Pure fit/transform has zero disk I/O & frozen state."""
    conn = seed_transformer_db()
    try:
        train_df = pd.DataFrame(
            [
                {
                    "tconst": f"tt_tr{i}",
                    "primary_title": f"Train Film {i}",
                    "start_year": 2017 + i,
                    "release_year": 2017 + i,
                    "split": "train",
                    "runtime_minutes": 100 + i * 5,
                    "genres": "Drama,Sci-Fi",
                    "as_of_date": f"{2017 + i}-05-01",
                    "budget_amount": float((10 + i) * 1_000_000),
                    "budget_currency": "USD",
                    "budget_raw": f"${10 + i}M",
                    "countries": '["United States"]',
                    "production_companies": '["A24"]',
                    "plot_summary": f"Unique train plot number {i} in space.",
                }
                for i in range(1, 7)
            ]
        )
        val_df = pd.DataFrame([make_single_val_movie()])

        proc_dir = tmp_path / "processed"
        models_dir = tmp_path / "models"
        reports_dir = tmp_path / "reports"
        transformer = FeatureTransformer(
            processed_dir=proc_dir,
            models_dir=models_dir,
            reports_dir=reports_dir,
            n_pca_components=4,
            encoder=FakePlotEncoder(),
        )

        fitted = transformer.fit(train_df)
        assert fitted is transformer
        assert not proc_dir.exists()
        assert not models_dir.exists()
        assert not reports_dir.exists()

        pca_before = transformer._pca_model.components_.copy()  # type: ignore[union-attr]
        x_val_1 = transformer.transform(val_df)
        x_val_2 = transformer.transform(val_df)
        pca_after = transformer._pca_model.components_.copy()  # type: ignore[union-attr]

        assert np.array_equal(pca_before, pca_after)
        pd.testing.assert_frame_equal(x_val_1, x_val_2)
        assert not models_dir.exists()

        # transform(1-row DataFrame) must match transform_single_movie(dict) bit-for-bit
        single_x = transformer.transform_single_movie(make_single_val_movie(), db_conn=None)
        pd.testing.assert_frame_equal(
            x_val_1.reset_index(drop=True),
            single_x.reset_index(drop=True),
            check_exact=False,
            atol=1e-12,
        )

        # fit_transform(train_df) must match fit(train_df).transform(train_df) with 1 encode pass
        single_pass_enc = FakePlotEncoder()
        t_alt = FeatureTransformer(
            processed_dir=tmp_path / "p2",
            models_dir=tmp_path / "m2",
            reports_dir=tmp_path / "r2",
            n_pca_components=4,
            encoder=single_pass_enc,
        )
        pd.testing.assert_frame_equal(
            transformer.transform(train_df),
            t_alt.fit_transform(train_df),
            check_exact=False,
            atol=1e-12,
        )
        assert single_pass_enc.call_count == 1
    finally:
        conn.close()


def test_transform_before_fit_fails_closed(tmp_path: Path) -> None:
    """[REFACTOR-02][Unfitted-FailClosed] Calling transform() before fit() fails explicitly."""
    transformer = FeatureTransformer(
        models_dir=tmp_path / "empty_models",
        n_pca_components=4,
        encoder=FakePlotEncoder(),
    )
    with pytest.raises((RuntimeError, FileNotFoundError), match="fit|pca_model"):
        transformer.transform(pd.DataFrame([make_single_val_movie()]))


def test_transform_empty_dataframe_returns_valid_contract_schema(tmp_path: Path) -> None:
    """[REFACTOR-03][Empty-Transform-Contract] Empty DF transform preserves schema and dtypes."""
    n_pca = 4
    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=n_pca,
            encoder=FakePlotEncoder(),
        )
        transformer.fit_transform_batch(conn)
    finally:
        conn.close()

    empty_x = transformer.transform(pd.DataFrame())
    expected_cols = build_feature_column_order(n_pca)
    assert len(empty_x) == 0
    assert list(empty_x.columns) == expected_cols
    float_cols = FLOAT_BASE_COLUMNS | {f"plot_emb_{i}" for i in range(n_pca)}
    for col in expected_cols:
        expected_dtype = np.dtype("float64") if col in float_cols else np.dtype("int64")
        assert empty_x[col].dtype == expected_dtype


def test_feature_transformer_accepts_custom_feature_block_without_core_edits(
    tmp_path: Path,
) -> None:
    """[ADR-0001][OCP-FeatureBlock] Plugging a custom FeatureBlock works across batch & single."""

    class _TitleWordCountBlock:
        name = "title_word_count"
        output_columns = ("ext_title_word_count",)

        def fit(
            self, df: pd.DataFrame, *, train_mask: pd.Series | None = None
        ) -> "_TitleWordCountBlock":
            _ = (df, train_mask)
            return self

        def transform(self, df: pd.DataFrame) -> pd.DataFrame:
            titles = df["primary_title"] if "primary_title" in df.columns else df.get("title")
            counts = [
                float(len(str(t).split())) if t is not None and not pd.isna(t) else 0.0
                for t in (titles.tolist() if titles is not None else [None] * len(df))
            ]
            return pd.DataFrame({"ext_title_word_count": counts}, index=df.index)

    conn = seed_transformer_db()
    try:
        transformer = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
            extra_blocks=[_TitleWordCountBlock()],
        )
        batch_df = transformer.fit_transform_batch(conn)
        single_x = transformer.transform_single_movie(make_single_val_movie(), conn)
        batch_x = extract_feature_matrix(batch_df)

        assert "ext_title_word_count" in batch_x.columns
        assert list(single_x.columns) == list(batch_x.columns)
        val_row_x = batch_x.loc[batch_df["tconst"] == "tt_val_2024"].reset_index(drop=True)
        assert float(val_row_x.loc[0, "ext_title_word_count"]) == 2.0
        pd.testing.assert_frame_equal(
            single_x.reset_index(drop=True),
            val_row_x,
            check_exact=False,
            atol=1e-12,
        )
    finally:
        conn.close()


def test_people_history_index_matches_dataframe_lookup_and_persists(tmp_path: Path) -> None:
    """[FR-DP-06][NFR-PF-01] Pre-indexed RAM PeopleHistoryIndex matches DataFrame lookup."""
    date_df = pd.DataFrame(
        [
            {
                "tconst": "tt1",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2020-05-01",
                "start_year": 2020,
                "average_rating": 7.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt2",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 2,
                "as_of_date": "2022-03-10",
                "start_year": 2022,
                "average_rating": 9.0,
                "num_votes": 500,
            },
            {
                "tconst": "tt3",
                "nconst": "nm_a1",
                "category": "actor",
                "ordering": 1,
                "as_of_date": "2021-06-01",
                "start_year": 2021,
                "average_rating": 8.2,
                "num_votes": 500,
            },
            {
                "tconst": "tt4",
                "nconst": "nm_d1",
                "category": "director",
                "ordering": 1,
                "as_of_date": "2025-01-01",
                "start_year": 2025,
                "average_rating": 2.0,
                "num_votes": 500,
            },
        ]
    )
    year_only_df = date_df.drop(columns=["as_of_date"])

    for frame in (date_df, year_only_df):
        idx = PeopleHistoryIndex.from_dataframe(frame, min_num_votes=100)
        for cutoff in (date(2022, 11, 15), 2022):
            expected = lookup_people_history_asof(
                frame, ["nm_d1"], ["nm_a1", "nm_unknown"], as_of=cutoff, top_k=3, min_num_votes=100
            )
            actual = idx.lookup(["nm_d1"], ["nm_a1", "nm_unknown"], as_of=cutoff, top_k=3)
            assert actual == expected
            debut_exp = lookup_people_history_asof(
                frame, ["nm_new"], ["nm_new2"], as_of=cutoff, top_k=3, min_num_votes=100
            )
            assert idx.lookup(["nm_new"], ["nm_new2"], as_of=cutoff, top_k=3) == debut_exp

    # Verify save_artifacts persists people_history_index.joblib & load_artifacts uses it
    conn = seed_transformer_db()
    try:
        enc = FakePlotEncoder()
        t1 = FeatureTransformer(
            processed_dir=tmp_path / "processed",
            models_dir=tmp_path / "models",
            reports_dir=tmp_path / "reports",
            n_pca_components=4,
            encoder=enc,
        )
        t1.fit_transform_batch(conn)
        assert (tmp_path / "models" / "people_history_index.joblib").is_file()

        t2 = FeatureTransformer(
            models_dir=tmp_path / "models", n_pca_components=4, encoder=enc
        ).load_artifacts()
        assert t2._people_history_index is not None
        pd.testing.assert_frame_equal(
            t1.transform_single_movie(make_single_val_movie(), conn),
            t2.transform_single_movie(make_single_val_movie(), conn),
            check_exact=False,
            atol=1e-12,
        )
    finally:
        conn.close()


def test_people_history_index_lookup_meets_latency_budget_on_50k_credits() -> None:
    """[NFR-PF-01][RAM-Index-Latency] O(1) lookup on 50k credits completes well under 60ms."""
    from time import perf_counter

    n = 50_000
    large_df = pd.DataFrame(
        {
            "tconst": [f"tt{i:07d}" for i in range(n)],
            "nconst": [f"nm{i % 5000:07d}" for i in range(n)],
            "category": ["director" if i % 4 == 0 else "actor" for i in range(n)],
            "ordering": [1 + (i % 3) for i in range(n)],
            "as_of_date": [f"{2015 + (i % 10)}-06-15" for i in range(n)],
            "start_year": [2015 + (i % 10) for i in range(n)],
            "average_rating": [5.0 + (i % 40) * 0.1 for i in range(n)],
            "num_votes": [500] * n,
        }
    )
    idx = PeopleHistoryIndex.from_dataframe(large_df, min_num_votes=100)

    t0 = perf_counter()
    for _ in range(20):
        res = idx.lookup(
            ["nm0000000"], ["nm0000001", "nm0000002", "nm0000003"], as_of=date(2024, 1, 1)
        )
    avg_ms = ((perf_counter() - t0) / 20.0) * 1000.0

    assert res["director_prev_movies_count"] > 0
    assert res["cast_top3_prev_movies_sum"] > 0
    assert avg_ms < 5.0, f"Indexed lookup took {avg_ms:.2f}ms (budget: < 5ms)"
