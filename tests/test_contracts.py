"""Contract tests chay xanh ngay tu Day 0 cho toan bo 5 thanh vien."""

from datetime import date

import pytest
from pydantic import ValidationError

from movierating.config import FORBIDDEN_LEAKAGE_COLUMNS, settings
from movierating.schemas import PredictRequest, WikiMovieRecord


def test_default_settings_pre_wave0():
    assert settings.PREDICTION_OFFSET_DAYS == 0
    assert settings.MIN_NUM_VOTES == 100
    assert settings.ENABLE_TMDB_FALLBACK is False
    assert settings.tmdb_fallback_enabled is False
    assert "num_votes" in FORBIDDEN_LEAKAGE_COLUMNS
    assert "worldwide_gross" in FORBIDDEN_LEAKAGE_COLUMNS


def test_wiki_movie_record_validation():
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


def test_predict_request_requires_id_or_title():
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
