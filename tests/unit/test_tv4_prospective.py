"""Tier 1 Unit Tests: Prospective Live Evaluation (TV4-6) tren DuckDB in-memory."""

import duckdb
import numpy as np
import pytest

from movierating.evaluation.prospective import (
    PROSPECTIVE_COLUMNS,
    evaluate_prospective_predictions,
    summarize_prospective,
)
from movierating.storage.db import ensure_schema

pytestmark = [pytest.mark.unit, pytest.mark.tv4]


def _insert_prediction(conn, pid, tconst, predicted_at, y_hat, lo, hi, title="Movie"):
    conn.execute(
        """
        INSERT INTO predictions (prediction_id, tconst, query_title, model_version,
            predicted_at, as_of_date, y_hat, ci_lower, ci_upper, explanation_json, data_source)
        VALUES (?, ?, ?, 'E02_Jina_TabM', CAST(? AS TIMESTAMP), CAST(? AS DATE), ?, ?, ?,
            NULL, 'test')
        """,
        [pid, tconst, title, predicted_at, predicted_at[:10], y_hat, lo, hi],
    )


def _insert_snapshot(conn, tconst, snap_date, rating, votes):
    conn.execute(
        "INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)",
        [tconst, snap_date, rating, votes],
    )


@pytest.fixture()
def conn():
    connection = duckdb.connect(":memory:")
    ensure_schema(connection)
    yield connection
    connection.close()


def test_prospective_hand_computed_with_all_filters(conn) -> None:
    # tt1: hop le; 2 snapshot -> lay snapshot moi nhat (7.0, 500 votes)
    _insert_prediction(conn, "p1", "tt1", "2026-01-05 10:00:00", 6.5, 5.3, 7.7)
    _insert_snapshot(conn, "tt1", "2026-02-01", 8.0, 90)
    _insert_snapshot(conn, "tt1", "2026-03-01", 7.0, 500)
    # tt2: hop le, nam ngoai khoang
    _insert_prediction(conn, "p2", "tt2", "2026-01-06 09:00:00", 7.5, 6.3, 8.7)
    _insert_snapshot(conn, "tt2", "2026-03-01", 5.0, 1200)
    # tt3: chua du 100 votes -> loai
    _insert_prediction(conn, "p3", "tt3", "2026-01-07 09:00:00", 6.0, 4.8, 7.2)
    _insert_snapshot(conn, "tt3", "2026-03-01", 6.1, 99)
    # tt4: du doan SAU snapshot -> khong phai prospective -> loai
    _insert_prediction(conn, "p4", "tt4", "2026-04-01 09:00:00", 6.0, 4.8, 7.2)
    _insert_snapshot(conn, "tt4", "2026-03-01", 6.0, 300)
    # tt5: chua co snapshot -> loai; du doan khong co tconst -> loai
    _insert_prediction(conn, "p5", "tt5", "2026-01-08 09:00:00", 6.0, 4.8, 7.2)
    _insert_prediction(conn, "p6", None, "2026-01-08 09:00:00", 6.0, 4.8, 7.2)

    df = evaluate_prospective_predictions(conn, min_num_votes=100)

    assert list(df.columns) == list(PROSPECTIVE_COLUMNS)
    assert df["tconst"].tolist() == ["tt1", "tt2"]
    assert np.allclose(df["actual_rating"], [7.0, 5.0])
    assert np.allclose(df["abs_error"], [0.5, 2.5])
    assert df["in_interval"].tolist() == [True, False]

    summary = summarize_prospective(df)
    assert summary["n"] == 2
    assert summary["mae"] == pytest.approx(1.5)
    assert summary["empirical_coverage"] == pytest.approx(0.5)


def test_prospective_keeps_latest_eligible_prediction_per_movie(conn) -> None:
    _insert_prediction(conn, "a", "tt9", "2026-01-01 08:00:00", 5.0, 3.8, 6.2)
    _insert_prediction(conn, "b", "tt9", "2026-01-10 08:00:00", 6.8, 5.6, 8.0)
    _insert_snapshot(conn, "tt9", "2026-02-01", 7.0, 150)
    df = evaluate_prospective_predictions(conn, min_num_votes=100)
    assert len(df) == 1
    assert df.loc[0, "y_hat"] == pytest.approx(6.8)


def test_prospective_empty_when_nothing_eligible(conn) -> None:
    df = evaluate_prospective_predictions(conn)
    assert df.empty and list(df.columns) == list(PROSPECTIVE_COLUMNS)
    assert summarize_prospective(df)["n"] == 0


def test_prospective_rejects_negative_threshold(conn) -> None:
    with pytest.raises(ValueError, match="min_num_votes"):
        evaluate_prospective_predictions(conn, min_num_votes=-1)
