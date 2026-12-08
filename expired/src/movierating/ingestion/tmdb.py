"""Optional TMDB fallback connector (Owner: TV1 - kich hoat co dieu kien o Wave 2/3)."""

from datetime import date
from typing import Any

import httpx

from movierating.config import settings
from movierating.schemas import WikiMovieRecord

TMDB_API_BASE = "https://api.themoviedb.org/3"


def _tmdb_get(
    client: httpx.Client,
    path: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    merged_params = {"api_key": settings.TMDB_API_KEY}
    if params:
        merged_params.update(params)
    response = client.get(f"{TMDB_API_BASE}{path}", params=merged_params)
    response.raise_for_status()
    payload: dict[str, Any] = response.json()
    return payload


def _resolve_tmdb_movie(
    client: httpx.Client,
    imdb_id: str | None,
    title: str | None,
    release_year: int | None,
) -> tuple[int | None, str | None]:
    if imdb_id:
        find_payload = _tmdb_get(
            client,
            f"/find/{imdb_id}",
            params={"external_source": "imdb_id"},
        )
        results = find_payload.get("movie_results", [])
        if results:
            return int(results[0]["id"]), imdb_id

    if title:
        search_params: dict[str, Any] = {"query": title}
        if release_year is not None:
            search_params["year"] = release_year
        search_payload = _tmdb_get(client, "/search/movie", params=search_params)
        results = search_payload.get("results", [])
        if results:
            tmdb_id = int(results[0]["id"])
            ext_payload = _tmdb_get(client, f"/movie/{tmdb_id}/external_ids")
            found_imdb = ext_payload.get("imdb_id")
            return tmdb_id, found_imdb if isinstance(found_imdb, str) else imdb_id

    return None, imdb_id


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
    if not imdb_id and not title:
        return None

    def _run(http_client: httpx.Client) -> WikiMovieRecord | None:
        tmdb_id, resolved_imdb = _resolve_tmdb_movie(
            http_client, imdb_id=imdb_id, title=title, release_year=release_year
        )
        if tmdb_id is None or not resolved_imdb or not resolved_imdb.startswith("tt"):
            return None

        details = _tmdb_get(http_client, f"/movie/{tmdb_id}")
        raw_budget = details.get("budget")
        budget_amount = (
            float(raw_budget)
            if isinstance(raw_budget, int | float) and raw_budget > 0
            else None
        )
        countries = [
            str(item["name"])
            for item in details.get("production_countries", [])
            if isinstance(item, dict) and item.get("name")
        ]
        companies = [
            str(item["name"])
            for item in details.get("production_companies", [])
            if isinstance(item, dict) and item.get("name")
        ]
        overview = details.get("overview")
        plot_summary = (
            overview.strip()
            if isinstance(overview, str) and overview.strip()
            else None
        )
        return WikiMovieRecord(
            tconst=resolved_imdb,
            as_of_date=as_of_date or date.today(),
            budget_raw=f"{int(budget_amount)} USD" if budget_amount is not None else None,
            budget_amount=budget_amount,
            budget_currency="USD" if budget_amount is not None else None,
            countries=countries,
            production_companies=companies,
            plot_summary=plot_summary,
            data_source="tmdb_fallback",
            supports_as_of=False,
        )

    if client is not None:
        return _run(client)
    with httpx.Client(timeout=float(settings.REQUEST_TIMEOUT)) as owned_client:
        return _run(owned_client)
