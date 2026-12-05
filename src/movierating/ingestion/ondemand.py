"""On-demand movie fetcher (< 15s) phuc vu FastAPI /predict khi nhap phim moi (Owner: TV1)."""

import argparse
import json
import logging
from datetime import date, timedelta
from typing import Any

import httpx

from movierating.config import settings
from movierating.ingestion.pipeline import (
    EnrichmentPipeline,
    MovieQuery,
    build_default_pipeline,
)
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import (
    DuckDBMovieRepository,
    MovieRepository,
    get_connection,
)

logger = logging.getLogger(__name__)

ONDEMAND_HTTP_TIMEOUT = 8.0


class MovieNotFoundError(Exception):
    """Nem ra khi khong tim thay phim tren DB, Wikidata hay Wikipedia."""


def _resolve_target_as_of(
    as_of_date: date | None,
    release_year: int | None,
) -> date:
    if as_of_date is not None:
        return as_of_date
    base_date = date(release_year, 12, 31) if release_year is not None else date.today()
    return min(base_date, date.today()) + timedelta(days=settings.PREDICTION_OFFSET_DAYS)


def _record_to_contract_dict(
    record: WikiMovieRecord,
    *,
    title: str | None,
    release_year: int | None,
    runtime_minutes: int | None = None,
    genres: str | None = None,
) -> dict[str, Any]:
    return {
        "tconst": record.tconst,
        "title": title or record.enwiki_title or record.tconst,
        "release_year": release_year,
        "runtime_minutes": runtime_minutes,
        "genres": genres,
        "wikidata_id": record.wikidata_id,
        "enwiki_title": record.enwiki_title,
        "as_of_date": record.as_of_date,
        "rev_id": record.rev_id,
        "budget_raw": record.budget_raw,
        "budget_amount": record.budget_amount,
        "budget_currency": record.budget_currency,
        "countries": record.countries,
        "production_companies": record.production_companies,
        "plot_summary": record.plot_summary,
        "infobox_json": record.infobox_json,
        "data_source": record.data_source,
        "from_cache": False,
    }


def fetch_movie_ondemand(
    imdb_id: str | None = None,
    title: str | None = None,
    release_year: int | None = None,
    as_of_date: date | None = None,
    *,
    db_conn: Any = None,
    wikidata_client: httpx.Client | None = None,
    wiki_client: httpx.Client | None = None,
    tmdb_client: httpx.Client | None = None,
    pipeline: EnrichmentPipeline | None = None,
    repository: MovieRepository | None = None,
) -> dict[str, Any]:
    """Tim phim trong DB hoac fetch qua EnrichmentPipeline tra ve chuan Raw Contract.

    - Ho tro truyen `as_of_date` dong (mac dinh theo release_date + PREDICTION_OFFSET_DAYS,
      hoac T-7 khi TV4/TV5 chay Prospective Eval Wave 3).
    - Nhan `pipeline` va `repository` qua Dependency Injection de de mo rong theo SOLID.
    """
    clean_id = imdb_id.strip() if imdb_id and imdb_id.strip() else None
    clean_title = title.strip() if title and title.strip() else None
    if not clean_id and not clean_title:
        raise ValueError("Must provide at least 'imdb_id' or 'title'")

    owned_conn = db_conn is None and repository is None
    conn = get_connection() if owned_conn else db_conn
    repo: MovieRepository = repository or DuckDBMovieRepository(conn)

    own_wd = (
        None
        if pipeline is not None or wikidata_client is not None
        else httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT)
    )
    own_wiki = (
        None
        if pipeline is not None or wiki_client is not None
        else httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT)
    )
    own_tmdb = (
        None
        if pipeline is not None or tmdb_client is not None
        else httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT)
    )
    active_pipeline = pipeline or build_default_pipeline(
        wikidata_client=wikidata_client or own_wd,
        wiki_client=wiki_client or own_wiki,
        tmdb_client=tmdb_client or own_tmdb,
        sleep_seconds=0.0,
    )

    try:
        cached = repo.find_cached_movie(
            imdb_id=clean_id,
            title=clean_title,
            release_year=release_year,
            as_of_date=as_of_date,
        )
        if cached is not None:
            return cached

        target_as_of = _resolve_target_as_of(as_of_date, release_year)
        resolved_wiki_title: str | None = None
        if clean_id is None and clean_title is not None:
            clean_id, resolved_wiki_title = active_pipeline.resolve_identity(
                clean_title, release_year
            )

        query = MovieQuery(
            tconst=clean_id,
            title=clean_title,
            release_year=release_year,
            as_of_date=target_as_of,
            enwiki_title=resolved_wiki_title,
        )
        record = active_pipeline.enrich_one(query)
        if record is None:
            raise MovieNotFoundError(
                f"Movie not found for imdb_id={imdb_id!r}, title={title!r}"
            )

        if active_pipeline.last_source_records and hasattr(repo, "save_source_records"):
            repo.save_source_records(active_pipeline.last_source_records)
        repo.save_wiki_records([record])
        movie_meta = repo.get_movie_metadata(record.tconst)
        return _record_to_contract_dict(
            record,
            title=(movie_meta[0] if movie_meta else None) or clean_title,
            release_year=(movie_meta[1] if movie_meta else None) or release_year,
            runtime_minutes=movie_meta[2] if movie_meta else None,
            genres=movie_meta[3] if movie_meta else None,
        )
    finally:
        for client in (own_wd, own_wiki, own_tmdb):
            if client is not None:
                client.close()
        if owned_conn and conn is not None:
            conn.close()


def main() -> None:
    """CLI entrypoint: uv run python -m movierating.ingestion.ondemand --imdb-id tt15398776."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Fetch a single movie on-demand")
    parser.add_argument("--imdb-id", type=str, default=None)
    parser.add_argument("--title", type=str, default=None)
    parser.add_argument("--release-year", type=int, default=None)
    parser.add_argument("--as-of-date", type=date.fromisoformat, default=None)
    args = parser.parse_args()

    result = fetch_movie_ondemand(
        imdb_id=args.imdb_id,
        title=args.title,
        release_year=args.release_year,
        as_of_date=args.as_of_date,
    )
    print(json.dumps(result, indent=2, default=str, ensure_ascii=False))


if __name__ == "__main__":
    main()
