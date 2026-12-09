"""Tier 2 Contract Tests: Central config defaults & Pydantic v2 Raw/API schemas."""

from datetime import date

import pytest
from pydantic import ValidationError

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS, Settings, settings
from movierating.schemas import (
    ConfidenceInterval,
    PredictRequest,
    PredictResponse,
    ShapFactor,
    WikiMovieRecord,
)

pytestmark = pytest.mark.contract


def test_default_settings_pre_wave0() -> None:
    assert Settings(_env_file=None).DATABASE_URL == "duckdb:///data/processed/movierating.duckdb"
    assert settings.PREDICTION_OFFSET_DAYS == 0
    assert settings.MIN_NUM_VOTES == 100
    assert settings.ENABLE_TMDB_FALLBACK is False
    assert settings.tmdb_fallback_enabled is False
    assert "num_votes" in FORBIDDEN_LEAKAGE_COLUMNS
    assert "worldwide_gross" in FORBIDDEN_LEAKAGE_COLUMNS


def test_wiki_movie_record_validation() -> None:
    valid = WikiMovieRecord(
        tconst="tt0499549",
        as_of_date=date(2009, 12, 18),
        budget_amount=237_000_000.0,
    )
    assert valid.tconst == "tt0499549"
    assert valid.data_source == "wikidata_wikipedia"

    fallback_rec = WikiMovieRecord(
        tconst="tt15398776",
        as_of_date=date(2023, 7, 14),
        data_source="tmdb_fallback",
    )
    assert fallback_rec.data_source == "tmdb_fallback"

    with pytest.raises(ValidationError):
        WikiMovieRecord(tconst="invalid_id", as_of_date=date(2009, 12, 18))

    with pytest.raises(ValidationError):
        WikiMovieRecord(tconst="tt0499549", as_of_date=date(2009, 12, 18), budget_amount=-1.0)


def test_predict_request_requires_id_or_title() -> None:
    assert PredictRequest(imdb_id="tt15398776").imdb_id == "tt15398776"
    req_t7 = PredictRequest(
        title="Oppenheimer",
        release_year=2023,
        as_of_date=date(2023, 7, 14),
    )
    assert req_t7.title == "Oppenheimer"
    assert req_t7.as_of_date == date(2023, 7, 14)

    with pytest.raises(ValidationError):
        PredictRequest()


def test_predict_response_rating_and_interval_bounds() -> None:
    resp = PredictResponse(
        imdb_id="tt15398776",
        title="Oppenheimer",
        as_of_date=date(2023, 7, 21),
        predicted_rating=8.1,
        confidence_interval=ConfidenceInterval(lower=7.4, upper=8.8, coverage=0.80),
        top_factors=[ShapFactor(feature="runtime_minutes", value=180, shap_impact=0.3)],
        model_version="lgbm-v1",
        data_source="wikidata_wikipedia",
    )
    assert 1.0 <= resp.predicted_rating <= 10.0

    with pytest.raises(ValidationError):
        ConfidenceInterval(lower=0.5, upper=8.0, coverage=0.80)
    with pytest.raises(ValidationError):
        ConfidenceInterval(lower=5.0, upper=10.5, coverage=0.80)
    with pytest.raises(ValidationError):
        ConfidenceInterval(lower=5.0, upper=8.0, coverage=1.0)
    with pytest.raises(ValidationError):
        PredictResponse(
            imdb_id="tt15398776",
            title="Out of Bounds",
            as_of_date=date(2023, 7, 21),
            predicted_rating=10.5,
            confidence_interval=ConfidenceInterval(lower=7.0, upper=9.0, coverage=0.80),
            top_factors=[],
            model_version="lgbm-v1",
            data_source="wikidata_wikipedia",
        )
