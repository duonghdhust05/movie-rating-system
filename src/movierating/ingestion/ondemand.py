"""On-demand movie fetcher (< 15s) phuc vu FastAPI /predict khi nhap phim moi (Owner: TV1)."""

from datetime import date
from typing import Any


class MovieNotFoundError(Exception):
    """Nem ra khi khong tim thay phim tren DB, Wikidata hay Wikipedia."""


def fetch_movie_ondemand(
    imdb_id: str | None = None,
    title: str | None = None,
    release_year: int | None = None,
    as_of_date: date | None = None,
) -> dict[str, Any]:
    """Tim phim trong DB hoac fetch truc tiep tu Wikidata/Wikipedia tra ve chuan Raw Contract.

    - Ho tro truyen `as_of_date` dong (mac dinh theo release_date + PREDICTION_OFFSET_DAYS,
      hoac T-7 khi TV4/TV5 chay Prospective Eval Wave 3).
    - Neu settings.tmdb_fallback_enabled == True va thieu du lieu, co the goi fetch_tmdb_fallback().
    """
    raise NotImplementedError("TODO(TV1): Cai dat fetch_movie_ondemand")
