"""On-demand movie fetcher (< 15s) phuc vu FastAPI /predict khi nhap phim moi (Owner: TV1)."""

from typing import Any


class MovieNotFoundError(Exception):
    """Nem ra khi khong tim thay phim tren DB, Wikidata hay Wikipedia."""


def fetch_movie_ondemand(
    imdb_id: str | None = None,
    title: str | None = None,
    release_year: int | None = None,
) -> dict[str, Any]:
    """Tim phim trong DB hoac fetch truc tiep tu Wikidata/Wikipedia tra ve chuan Raw Contract."""
    raise NotImplementedError("TODO(TV1): Cai dat fetch_movie_ondemand")
