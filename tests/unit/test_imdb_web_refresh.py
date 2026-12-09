"""Offline tests for refresh orchestration (no actual Selenium or IMDb requests)."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import pytest

from movierating.ingestion import imdb_web_refresh as refresh
from movierating.ingestion.ondemand import MovieNotFoundError, fetch_movie_ondemand
from movierating.storage.db import ensure_schema

pytestmark = pytest.mark.unit


def _record(pid: str, *, rated: bool = True) -> dict:
    return {
        "tconst": pid,
        "primary_title": "Test Movie",
        "title_type": "movie",
        "is_adult": False,
        "start_year": 2026,
        "runtime_minutes": 95,
        "genres": ["Drama"],
        "average_rating": 7.2 if rated else None,
        "num_votes": 123 if rated else None,
        "directors": [{"nconst": "nm123", "primary_name": "Test Director"}],
        "data_source": "imdb_web",
        "observation_mode": "live_selenium",
        "supports_as_of": False,
        "observed_at": datetime.now(UTC).isoformat(),
    }


def _track(conn, pid: str) -> None:
    conn.execute(
        """
        INSERT INTO predictions (
            prediction_id, tconst, query_title, model_version, predicted_at,
            as_of_date, y_hat, ci_lower, ci_upper
        ) VALUES (?, ?, 'Test', 'v1', CURRENT_TIMESTAMP, CURRENT_DATE, 7, 6, 8)
        """,
        [pid, pid],
    )


@pytest.fixture
def conn():
    db = duckdb.connect(":memory:")
    ensure_schema(db)
    try:
        yield db
    finally:
        db.close()


def test_tracked_refresh_and_same_day_skip(conn, tmp_path, monkeypatch):
    _track(conn, "tt123")
    _track(conn, "tt456")
    calls = []

    def fake_collect(ids, output, _delay, **kwargs):
        calls.append(ids)
        assert kwargs["update_existing"] is True
        assert kwargs["stop_on_failure"] is True
        output.write_text(
            "".join(json.dumps(_record(pid, rated=pid == "tt123")) + "\n" for pid in ids),
            encoding="utf-8",
        )
        return {"collected": len(ids), "blocked": 0, "failed": 0, "stopped_reason": None}

    monkeypatch.setattr(refresh, "collect_movies", fake_collect)
    result = refresh.run_web_snapshot_job(conn, authorized=True, raw_dir=tmp_path)
    assert result["status"] == "ok"
    assert result["rating_snapshots"] == 1
    rows = conn.execute(
        "SELECT tconst, snapshot_date, average_rating, num_votes FROM rating_snapshots"
    ).fetchall()
    assert rows == [("tt123", datetime.now(UTC).date(), 7.2, 123)]
    second = refresh.run_web_snapshot_job(conn, authorized=True, raw_dir=tmp_path)
    assert second["status"] == "no_due"
    assert calls == [["tt123", "tt456"]]


def test_blocked_run_preserves_completed_rows(conn, tmp_path, monkeypatch):
    def fake_collect(ids, output, _delay, **_kwargs):
        output.write_text(json.dumps(_record(ids[0])) + "\n", encoding="utf-8")
        return {"collected": 1, "blocked": 1, "stopped_reason": "blocked"}

    monkeypatch.setattr(refresh, "collect_movies", fake_collect)
    result = refresh.refresh_movies(conn, ["tt123", "tt456"], authorized=True, raw_dir=tmp_path)
    assert result["status"] == "partial_or_stopped"
    assert conn.execute("SELECT tconst FROM rating_snapshots").fetchall() == [("tt123",)]
    report = json.loads((Path(result["run_dir"]) / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "partial_or_stopped"


def test_reject_replay_and_nonexact_rating(conn, tmp_path, monkeypatch):
    def fake_collect(ids, output, _delay, **_kwargs):
        record = _record(ids[0])
        record["observed_at"] = (datetime.now(UTC) - timedelta(days=1)).isoformat()
        other = _record(ids[1])
        other["num_votes"] = "1.2K"
        output.write_text(json.dumps(record) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
        return {"collected": 2}

    monkeypatch.setattr(refresh, "collect_movies", fake_collect)
    result = refresh.refresh_movies(conn, ["tt123", "tt456"], authorized=True, raw_dir=tmp_path)
    assert result["status"] == "partial_or_stopped"
    assert conn.execute("SELECT COUNT(*) FROM rating_snapshots").fetchone() == (0,)
    assert conn.execute("SELECT tconst FROM movies_raw").fetchall() == [("tt456",)]


def test_ondemand_cache_and_authorization(conn, tmp_path, monkeypatch):
    calls = []

    def fake_collect(ids, output, _delay, **_kwargs):
        calls.append(ids)
        output.write_text(json.dumps(_record(ids[0])) + "\n", encoding="utf-8")
        return {"collected": 1}

    def fake_people(details, output, _limit, _delay, _headless, **_kwargs):
        assert details.exists()
        record = {
            "nconst": "nm123",
            "primary_name": "Test Director",
            "birth_year": 1980,
            "primary_profession": "director,writer",
            "data_source": "imdb_web",
            "observation_mode": "live_selenium",
            "supports_as_of": False,
            "observed_at": datetime.now(UTC).isoformat(),
        }
        output.write_text(json.dumps(record) + "\n", encoding="utf-8")
        return 1

    monkeypatch.setattr(refresh, "collect_movies", fake_collect)
    monkeypatch.setattr(refresh, "collect_people", fake_people)
    monkeypatch.setattr(refresh.time, "sleep", lambda _delay: None)
    with pytest.raises(MovieNotFoundError):
        fetch_movie_ondemand(imdb_id="tt123", db_conn=conn, allow_web=False)
    with pytest.raises(PermissionError):
        fetch_movie_ondemand(imdb_id="tt123", db_conn=conn, allow_web=True, web_authorized=False)
    first = fetch_movie_ondemand(
        imdb_id="tt123", db_conn=conn, allow_web=True, web_authorized=True, web_raw_dir=tmp_path
    )
    assert first["from_cache"] is False
    assert first["data_source"] == "imdb_web"
    assert first["director_nconsts"] == ["nm123"]
    birth = conn.execute("SELECT birth_year FROM people_raw WHERE nconst='nm123'").fetchone()
    assert birth == (1980,)
    second = fetch_movie_ondemand(imdb_id="tt123", db_conn=conn, allow_web=True)
    assert second["from_cache"] is True
    assert calls == [["tt123"]]


def test_live_fallback_does_not_backdate(conn):
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    with pytest.raises(MovieNotFoundError, match="historical"):
        fetch_movie_ondemand(
            imdb_id="tt123",
            as_of_date=yesterday,
            db_conn=conn,
            allow_web=True,
            web_authorized=True,
        )
