"""Optional TMDB fallback connector (Owner: TV1 - kich hoat co dieu kien o Wave 2/3)."""

from datetime import date

import httpx

from movierating.config import settings
from movierating.schemas import WikiMovieRecord

TMDB_API_BASE = "https://api.themoviedb.org/3"


def fetch_tmdb_fallback(
    imdb_id: str | None = None,
    title: str | None = None,
    release_year: int | None = None,
    as_of_date: date | None = None,
    client: httpx.Client | None = None,
) -> WikiMovieRecord | None:
    """Lay du lieu du phong tu TMDB khi Wikidata/Wikipedia thieu budget hoac miss phim moi 2026.

    Mac dinh Wave 1 KHONG bat (chi chay khi settings.tmdb_fallback_enabled == True).
    """
    if not settings.tmdb_fallback_enabled:
        return None
    raise NotImplementedError(
        "TODO(TV1 - Wave 2/3 Fallback): Cai dat fetch_tmdb_fallback tra ve WikiMovieRecord "
        "voi data_source='tmdb_fallback'"
    )
