"""On-demand movie fetcher (< 15s) phuc vu FastAPI /predict khi nhap phim moi (Owner: TV1)."""

import argparse
import json
import logging
from datetime import date, timedelta
from typing import Any

import httpx

from movierating.config import settings
from movierating.ingestion.tmdb import fetch_tmdb_fallback
from movierating.ingestion.wikidata import fetch_wikidata_batch
from movierating.ingestion.wikipedia import MEDIAWIKI_API_ENDPOINT, fetch_wiki_revision_asof
from movierating.schemas import WikiMovieRecord
from movierating.storage.db import ensure_schema, get_connection, upsert_wiki_records

logger = logging.getLogger(__name__)

ONDEMAND_HTTP_TIMEOUT = 8.0
WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"


class MovieNotFoundError(Exception):
    """Nem ra khi khong tim thay phim tren DB, Wikidata hay Wikipedia."""


def _parse_json_list(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    try:
        parsed = json.loads(raw_value)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if item]
    except json.JSONDecodeError:
        pass
    return [part.strip() for part in raw_value.split(",") if part.strip()]


def _resolve_target_as_of(
    as_of_date: date | None,
    release_year: int | None,
) -> date:
    if as_of_date is not None:
        return as_of_date
    base_date = date(release_year, 12, 31) if release_year is not None else date.today()
    return min(base_date, date.today()) + timedelta(days=settings.PREDICTION_OFFSET_DAYS)


def _lookup_cached_movie(
    db_conn: Any,
    imdb_id: str | None,
    title: str | None,
    release_year: int | None,
    as_of_date: date | None,
) -> dict[str, Any] | None:
    """Return Raw Data Contract dict from local DB if sufficient cached data exists."""
    ensure_schema(db_conn)
    params: list[Any] = []
    if imdb_id:
        where_clause = "w.tconst = ?"
        params.append(imdb_id)
    elif title:
        if release_year is not None:
            where_clause = "LOWER(m.primary_title) = LOWER(?) AND m.start_year = ?"
            params.extend([title.strip(), release_year])
        else:
            where_clause = "LOWER(m.primary_title) = LOWER(?)"
            params.append(title.strip())
    else:
        return None

    row = db_conn.execute(
        f"""
        SELECT
            w.tconst,
            m.primary_title,
            m.start_year,
            m.runtime_minutes,
            m.genres,
            w.wikidata_id,
            w.enwiki_title,
            w.as_of_date,
            w.rev_id,
            w.budget_raw,
            w.budget_amount,
            w.budget_currency,
            w.countries,
            w.production_companies,
            w.plot_summary,
            w.infobox_json,
            w.data_source
        FROM wiki_revisions AS w
        LEFT JOIN movies_raw AS m ON w.tconst = m.tconst
        WHERE {where_clause}
        LIMIT 1
        """,
        params,
    ).fetchone()
    if row is None:
        return None

    stored_as_of = row[7]
    if (
        as_of_date is not None
        and stored_as_of is not None
        and str(stored_as_of) != as_of_date.isoformat()
    ):
        return None
    if row[5] is None and row[6] is None:
        return None

    return {
        "tconst": row[0],
        "title": row[1] or title or row[6],
        "release_year": row[2] if row[2] is not None else release_year,
        "runtime_minutes": row[3],
        "genres": row[4],
        "wikidata_id": row[5],
        "enwiki_title": row[6],
        "as_of_date": stored_as_of,
        "rev_id": row[8],
        "budget_raw": row[9],
        "budget_amount": row[10],
        "budget_currency": row[11],
        "countries": _parse_json_list(row[12]),
        "production_companies": _parse_json_list(row[13]),
        "plot_summary": row[14],
        "infobox_json": row[15],
        "data_source": row[16] or "db_cache",
        "from_cache": True,
    }


def _resolve_imdb_id_from_title(
    title: str,
    release_year: int | None,
    client: httpx.Client,
) -> tuple[str | None, str | None]:
    """Search Wikidata entities (and MediaWiki opensearch) to resolve (tconst, enwiki_title)."""
    search_query = f"{title} {release_year}" if release_year else title
    headers = {"User-Agent": settings.WIKIDATA_USER_AGENT}

    # Try Wikidata entity search -> read P345 (IMDb ID) & enwiki sitelink
    wd_resp = client.get(
        WIKIDATA_API_ENDPOINT,
        params={
            "action": "wbsearchentities",
            "search": search_query,
            "language": "en",
            "type": "item",
            "limit": 5,
            "format": "json",
        },
        headers=headers,
    )
    wd_resp.raise_for_status()
    candidates = [
        item["id"]
        for item in wd_resp.json().get("search", [])
        if isinstance(item, dict) and item.get("id")
    ]
    if not candidates and release_year is not None:
        wd_resp = client.get(
            WIKIDATA_API_ENDPOINT,
            params={
                "action": "wbsearchentities",
                "search": title,
                "language": "en",
                "type": "item",
                "limit": 5,
                "format": "json",
            },
            headers=headers,
        )
        wd_resp.raise_for_status()
        candidates = [
            item["id"]
            for item in wd_resp.json().get("search", [])
            if isinstance(item, dict) and item.get("id")
        ]

    if candidates:
        ent_resp = client.get(
            WIKIDATA_API_ENDPOINT,
            params={
                "action": "wbgetentities",
                "ids": "|".join(candidates),
                "props": "claims|sitelinks",
                "sitefilter": "enwiki",
                "format": "json",
            },
            headers=headers,
        )
        ent_resp.raise_for_status()
        entities = ent_resp.json().get("entities", {})
        for qid in candidates:
            entity = entities.get(qid, {})
            p345_claims = entity.get("claims", {}).get("P345", [])
            for claim in p345_claims:
                imdb_val = (
                    claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                )
                if isinstance(imdb_val, str) and imdb_val.startswith("tt"):
                    enwiki_title = (
                        entity.get("sitelinks", {}).get("enwiki", {}).get("title")
                    )
                    return imdb_val, enwiki_title

    # Secondary lookup via MediaWiki opensearch just for an enwiki title
    mw_resp = client.get(
        MEDIAWIKI_API_ENDPOINT,
        params={
            "action": "opensearch",
            "search": title,
            "limit": 3,
            "namespace": 0,
            "format": "json",
        },
        headers=headers,
    )
    mw_resp.raise_for_status()
    mw_payload = mw_resp.json()
    if isinstance(mw_payload, list) and len(mw_payload) >= 2 and mw_payload[1]:
        return None, str(mw_payload[1][0])

    return None, None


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
) -> dict[str, Any]:
    """Tim phim trong DB hoac fetch truc tiep tu Wikidata/Wikipedia tra ve chuan Raw Contract.

    - Ho tro truyen `as_of_date` dong (mac dinh theo release_date + PREDICTION_OFFSET_DAYS,
      hoac T-7 khi TV4/TV5 chay Prospective Eval Wave 3).
    - Neu settings.tmdb_fallback_enabled == True va thieu du lieu, co the goi fetch_tmdb_fallback().
    """
    clean_id = imdb_id.strip() if imdb_id and imdb_id.strip() else None
    clean_title = title.strip() if title and title.strip() else None
    if not clean_id and not clean_title:
        raise ValueError("Must provide at least 'imdb_id' or 'title'")

    owned_conn = db_conn is None
    conn = get_connection() if owned_conn else db_conn
    try:
        cached = _lookup_cached_movie(conn, clean_id, clean_title, release_year, as_of_date)
        if cached is not None:
            return cached

        target_as_of = _resolve_target_as_of(as_of_date, release_year)
        resolved_title_from_search: str | None = None

        if clean_id is None and clean_title is not None:
            if wikidata_client is not None:
                clean_id, resolved_title_from_search = _resolve_imdb_id_from_title(
                    clean_title, release_year, wikidata_client
                )
            else:
                with httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT) as search_client:
                    clean_id, resolved_title_from_search = _resolve_imdb_id_from_title(
                        clean_title, release_year, search_client
                    )

        record: WikiMovieRecord | None = None
        if clean_id is not None:
            if wikidata_client is not None:
                wd_records = fetch_wikidata_batch(
                    [clean_id],
                    client=wikidata_client,
                    sleep_seconds=0.0,
                    as_of_date=target_as_of,
                )
            else:
                with httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT) as wd_client:
                    wd_records = fetch_wikidata_batch(
                        [clean_id],
                        client=wd_client,
                        sleep_seconds=0.0,
                        as_of_date=target_as_of,
                    )
            record = wd_records[0] if wd_records else None

        enwiki_title = (
            (record.enwiki_title if record else None) or resolved_title_from_search
        )
        if enwiki_title:
            if wiki_client is not None:
                wiki_data = fetch_wiki_revision_asof(
                    enwiki_title, target_as_of, client=wiki_client
                )
            else:
                with httpx.Client(timeout=ONDEMAND_HTTP_TIMEOUT) as owned_wiki:
                    wiki_data = fetch_wiki_revision_asof(
                        enwiki_title, target_as_of, client=owned_wiki
                    )
            if record is not None:
                record = record.model_copy(
                    update={
                        "enwiki_title": enwiki_title,
                        "rev_id": wiki_data.get("rev_id"),
                        "plot_summary": wiki_data.get("plot_summary"),
                        "infobox_json": wiki_data.get("infobox_json"),
                        "budget_raw": record.budget_raw or wiki_data.get("budget_raw"),
                    }
                )
            elif clean_id is not None:
                record = WikiMovieRecord(
                    tconst=clean_id,
                    enwiki_title=enwiki_title,
                    as_of_date=target_as_of,
                    rev_id=wiki_data.get("rev_id"),
                    budget_raw=wiki_data.get("budget_raw"),
                    plot_summary=wiki_data.get("plot_summary"),
                    infobox_json=wiki_data.get("infobox_json"),
                )

        if settings.tmdb_fallback_enabled and (
            record is None or (record.budget_amount is None and record.budget_raw is None)
        ):
            tmdb_rec = fetch_tmdb_fallback(
                imdb_id=clean_id,
                title=clean_title,
                release_year=release_year,
                as_of_date=target_as_of,
                client=tmdb_client,
            )
            if tmdb_rec is not None:
                if record is None:
                    record = tmdb_rec
                else:
                    record = record.model_copy(
                        update={
                            "budget_amount": record.budget_amount or tmdb_rec.budget_amount,
                            "budget_currency": record.budget_currency or tmdb_rec.budget_currency,
                            "budget_raw": record.budget_raw or tmdb_rec.budget_raw,
                            "plot_summary": record.plot_summary or tmdb_rec.plot_summary,
                            "countries": record.countries or tmdb_rec.countries,
                            "production_companies": (
                                record.production_companies or tmdb_rec.production_companies
                            ),
                        }
                    )

        if record is None:
            raise MovieNotFoundError(
                f"Movie not found for imdb_id={imdb_id!r}, title={title!r}"
            )

        upsert_wiki_records(conn, [record])

        movie_meta = conn.execute(
            """
            SELECT primary_title, start_year, runtime_minutes, genres
            FROM movies_raw
            WHERE tconst = ?
            LIMIT 1
            """,
            [record.tconst],
        ).fetchone()

        return _record_to_contract_dict(
            record,
            title=(movie_meta[0] if movie_meta else None) or clean_title,
            release_year=(movie_meta[1] if movie_meta else None) or release_year,
            runtime_minutes=movie_meta[2] if movie_meta else None,
            genres=movie_meta[3] if movie_meta else None,
        )
    finally:
        if owned_conn:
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
