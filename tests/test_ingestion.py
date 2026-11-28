"""TDD suite cho TV1 - Data Engineering (Ingestion & Storage)."""

from datetime import date

import httpx
import pytest
from pydantic import ValidationError

from movierating.ingestion.wikidata import fetch_wikidata_batch
from movierating.schemas import WikiMovieRecord


def test_pydantic_rejects_invalid_tconst_and_negative_budget():
    with pytest.raises(ValidationError):
        WikiMovieRecord(tconst="bad_id", as_of_date=date(2023, 7, 21), budget_amount=-100.0)


@pytest.mark.skip(reason="TODO(TV1): go dong skip nay de bat dau chu trinh TDD Red->Green")
def test_wikidata_retries_on_429_and_sends_user_agent():
    attempts = {"count": 0}
    captured_headers: dict[str, str] = {}

    def mock_handler(request: httpx.Request) -> httpx.Response:
        attempts["count"] += 1
        captured_headers.update(dict(request.headers))
        if attempts["count"] < 3:
            return httpx.Response(429, headers={"Retry-After": "0"})
        return httpx.Response(
            200,
            json={
                "results": {
                    "bindings": [
                        {
                            "imdb_id": {"value": "tt0499549"},
                            "budget": {"value": "237000000"},
                            "countryLabel": {"value": "United States"},
                            "companyLabel": {"value": "20th Century Fox"},
                            "enwiki_url": {
                                "value": "https://en.wikipedia.org/wiki/Avatar_(2009_film)"
                            },
                        }
                    ]
                }
            },
        )

    transport = httpx.MockTransport(mock_handler)
    with httpx.Client(transport=transport) as client:
        records = fetch_wikidata_batch(["tt0499549"], client=client, sleep_seconds=0)

    assert attempts["count"] == 3
    assert "user-agent" in captured_headers
    assert "HUST-MovieRatingProject" in captured_headers["user-agent"]
    assert len(records) == 1
    assert records[0].tconst == "tt0499549"
    assert records[0].budget_amount == 237_000_000.0
