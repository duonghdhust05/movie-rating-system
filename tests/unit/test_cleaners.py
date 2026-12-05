"""Tier 1 Unit Tests: Title normalization, budget FX parsing, runtime, and category encoding."""

import math

import pytest

from movierating.preparation.cleaners import (
    IMDB_GENRES,
    clean_runtime,
    encode_genres,
    extract_budget_features,
    normalize_title,
    parse_budget_to_usd,
    parse_string_list,
    resolve_budget_to_usd,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw_title", "expected"),
    [
        pytest.param("The Dark Knight (2008)", "dark knight", id="leading-the-and-year"),
        pytest.param("Dark Knight, The", "dark knight", id="trailing-article"),
        pytest.param("Dune (2021 film)", "dune", id="wiki-disambiguation-year"),
        pytest.param("A Beautiful Mind", "beautiful mind", id="leading-a"),
        pytest.param(
            "An American Werewolf in London",
            "american werewolf in london",
            id="leading-an",
        ),
        pytest.param("Amélie", "amelie", id="unicode-accent-fold"),
        pytest.param("Spider-Man: No Way Home!", "spider man no way home", id="punctuation"),
        pytest.param("The", "the", id="article-only-preserved"),
        pytest.param(None, "", id="none-empty"),
        pytest.param("   ", "", id="whitespace-empty"),
    ],
)
def test_normalize_title_edge_cases(raw_title: str | None, expected: str) -> None:
    assert normalize_title(raw_title) == expected


@pytest.mark.parametrize(
    ("raw_budget", "expected_usd"),
    [
        pytest.param("$50 million", 50_000_000.0, id="usd-million"),
        pytest.param("12,500,000 USD", 12_500_000.0, id="usd-comma-integer"),
        pytest.param("EUR 10M", 10_800_000.0, id="eur-short-multiplier"),
        pytest.param("£5 million", 6_350_000.0, id="gbp-symbol"),
        pytest.param("¥500 million", 3_350_000.0, id="jpy-symbol"),
        pytest.param("₹100 million", 1_200_000.0, id="inr-symbol"),
        pytest.param("$10–15 million[1]", 12_500_000.0, id="en-dash-range-with-citation"),
        pytest.param("$10 to 15 million", 12_500_000.0, id="word-range"),
        pytest.param("unknown", None, id="non-numeric-unknown"),
        pytest.param("0 USD", None, id="zero-budget-rejected"),
        pytest.param("-$50 million", None, id="negative-budget-rejected"),
        pytest.param(None, None, id="none-budget"),
    ],
)
def test_parse_budget_to_usd_currencies_ranges_and_invalid(
    raw_budget: str | None,
    expected_usd: float | None,
) -> None:
    assert parse_budget_to_usd(raw_budget) == expected_usd


def test_resolve_budget_and_extract_features() -> None:
    assert resolve_budget_to_usd(50_000_000.0, "United States dollar") == 50_000_000.0
    assert resolve_budget_to_usd(10_000_000.0, "euro") == 10_800_000.0
    # Unrecognized Wikidata currency must fail closed and fall back to budget_raw
    assert resolve_budget_to_usd(10_000_000.0, "Zorkmid", "$8 million") == 8_000_000.0
    assert resolve_budget_to_usd(10_000_000.0, "Zorkmid", None) is None

    present = extract_budget_features(50_000_000.0, "USD", None)
    assert present["budget_usd"] == 50_000_000.0
    assert present["log_budget_usd"] == pytest.approx(math.log1p(50_000_000.0))
    assert present["is_budget_missing"] == 0

    missing = extract_budget_features(None, None, "unknown")
    assert missing == {
        "budget_usd": None,
        "log_budget_usd": None,
        "is_budget_missing": 1,
    }


@pytest.mark.parametrize(
    ("raw_runtime", "expected"),
    [
        pytest.param(30, 30, id="min-boundary"),
        pytest.param(360, 360, id="max-boundary"),
        pytest.param(148.0, 148, id="float-valid"),
        pytest.param(29, None, id="below-min"),
        pytest.param(361, None, id="above-max"),
        pytest.param(None, None, id="none"),
        pytest.param(float("nan"), None, id="nan"),
        pytest.param(float("inf"), None, id="inf"),
        pytest.param(True, None, id="bool-true-rejected"),
        pytest.param(False, None, id="bool-false-rejected"),
    ],
)
def test_clean_runtime_boundaries(raw_runtime: object, expected: int | None) -> None:
    assert clean_runtime(raw_runtime) == expected  # type: ignore[arg-type]


def test_encode_genres_deterministic_26() -> None:
    encoded = encode_genres("Action,Sci-Fi,Drama,UnknownGenre")
    assert len(IMDB_GENRES) == 26
    assert len(encoded) == 26
    assert encoded["genre_Action"] == 1
    assert encoded["genre_Sci_Fi"] == 1
    assert encoded["genre_Drama"] == 1
    assert encoded["genre_Comedy"] == 0

    assert sum(encode_genres(r"\N").values()) == 0
    assert sum(encode_genres(None).values()) == 0
    assert encode_genres(["comedy", "Film-Noir"])["genre_Comedy"] == 1
    assert encode_genres(["comedy", "Film-Noir"])["genre_Film_Noir"] == 1


def test_parse_string_list_formats() -> None:
    assert parse_string_list('["United States", "United Kingdom", "United States"]') == [
        "United States",
        "United Kingdom",
    ]
    assert parse_string_list(["Warner Bros.", "  ", "Warner Bros.", "A24"]) == [
        "Warner Bros.",
        "A24",
    ]
    assert parse_string_list("France, Germany, France") == ["France", "Germany"]
    assert parse_string_list(None) == []
    assert parse_string_list("") == []
    assert parse_string_list(r"\N") == []
    assert parse_string_list('["broken json') == []
