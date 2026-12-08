"""Tier 1 Unit Tests: IMDb runtime cleaning, string-list parsing, and 26-genre encoding."""

import pytest

from movierating.preparation.cleaners import (
    IMDB_GENRES,
    clean_runtime,
    encode_genres,
    parse_string_list,
)

pytestmark = pytest.mark.unit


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
