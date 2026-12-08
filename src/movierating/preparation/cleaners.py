"""Lam sach runtime, parse danh sach chuoi va ma hoa 26 the loai IMDb (Owner: TV2)."""

import json
import math

MIN_RUNTIME_MINUTES = 30
MAX_RUNTIME_MINUTES = 360

IMDB_GENRES: tuple[str, ...] = (
    "Action",
    "Adventure",
    "Animation",
    "Biography",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Family",
    "Fantasy",
    "Film-Noir",
    "Game-Show",
    "History",
    "Horror",
    "Music",
    "Musical",
    "Mystery",
    "News",
    "Romance",
    "Sci-Fi",
    "Short",
    "Sport",
    "Talk-Show",
    "Thriller",
    "War",
    "Western",
)

_GENRE_KEY_MAP: dict[str, str] = {
    genre.lower(): f"genre_{genre.replace('-', '_')}" for genre in IMDB_GENRES
}


def clean_runtime(runtime_minutes: int | float | None) -> int | None:
    """Giu runtime trong khoang hop le [30, 360] phut roi lam tron; ngoai khoang tra ve None."""
    if (
        runtime_minutes is None
        or isinstance(runtime_minutes, bool)
        or not isinstance(runtime_minutes, int | float)
    ):
        return None

    value = float(runtime_minutes)
    if not math.isfinite(value):
        return None
    if value < MIN_RUNTIME_MINUTES or value > MAX_RUNTIME_MINUTES:
        return None
    return round(value)


def _extract_raw_tokens(raw: str | list[str] | tuple[str, ...] | None) -> list[object]:
    """Extract raw candidate elements from list/tuple, JSON array string, or CSV string."""
    if raw is None:
        return []
    if isinstance(raw, list | tuple):
        return list(raw)
    if not isinstance(raw, str):
        return []
    text = raw.strip()
    if not text or text == r"\N":
        return []
    if not text.startswith("["):
        return text.split(",")
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def parse_string_list(raw: str | list[str] | tuple[str, ...] | None) -> list[str]:
    """Chuan hoa chuoi JSON list, chuoi phan tach dau phay, hoac list/tuple thanh list[str]."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for item in _extract_raw_tokens(raw):
        if item is None:
            continue
        val = str(item).strip()
        if not val or val == r"\N" or val in seen:
            continue
        seen.add(val)
        cleaned.append(val)
    return cleaned


def encode_genres(genres_raw: str | list[str] | None) -> dict[str, int]:
    """Ma hoa multi-hot cho 26 the loai chuan IMDb theo thu tu co dinh."""
    encoded: dict[str, int] = {key: 0 for key in _GENRE_KEY_MAP.values()}
    for token in parse_string_list(genres_raw):
        key = _GENRE_KEY_MAP.get(token.lower())
        if key is not None:
            encoded[key] = 1
    return encoded
