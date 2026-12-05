"""Lop trung gian chuan SOLID (Adapter + Pipeline + DIP) cho da nguon du lieu (Owner: TV1)."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol, runtime_checkable

import httpx

from movierating.config import settings
from movierating.ingestion.tmdb import fetch_tmdb_fallback
from movierating.ingestion.wikidata import fetch_wikidata_batch
from movierating.ingestion.wikipedia import MEDIAWIKI_API_ENDPOINT, fetch_wiki_revision_asof
from movierating.schemas import WikiMovieRecord

logger = logging.getLogger(__name__)

WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"


@dataclass(frozen=True)
class MovieQuery:
    """Input chuan hoa de truy van mot bo phim qua bat ky nguon nao."""

    tconst: str | None = None
    title: str | None = None
    release_year: int | None = None
    as_of_date: date = field(default_factory=date.today)
    enwiki_title: str | None = None


@runtime_checkable
class SingleMovieSource(Protocol):
    """O cam chuan cho nguon lay du lieu tung phim (Wikipedia, TMDB, v.v.)."""

    name: str

    def is_enabled(self) -> bool: ...

    def fetch_one(
        self,
        query: MovieQuery,
        current: WikiMovieRecord | None = None,
    ) -> WikiMovieRecord | None: ...


@runtime_checkable
class BatchMovieSource(Protocol):
    """O cam chuan cho nguon ho tro truy van theo lo nhieu phim (Wikidata SPARQL)."""

    name: str

    def is_enabled(self) -> bool: ...

    def fetch_batch(
        self,
        queries: Sequence[MovieQuery],
    ) -> dict[str, WikiMovieRecord]: ...


@runtime_checkable
class TitleResolver(Protocol):
    """O cam chuan cho nguon ho tro tim tconst / enwiki_title tu ten phim."""

    name: str

    def resolve_identity(
        self,
        title: str,
        release_year: int | None = None,
    ) -> tuple[str | None, str | None]: ...


def merge_wiki_records(
    base: WikiMovieRecord | None,
    incoming: WikiMovieRecord | None,
) -> WikiMovieRecord | None:
    """Gop 2 ban ghi theo uu tien: giu truong da co o `base`, dien khuyet tu `incoming`."""
    if base is None:
        return incoming
    if incoming is None:
        return base

    return base.model_copy(
        update={
            "wikidata_id": base.wikidata_id or incoming.wikidata_id,
            "enwiki_title": base.enwiki_title or incoming.enwiki_title,
            "rev_id": base.rev_id if base.rev_id is not None else incoming.rev_id,
            "budget_raw": base.budget_raw or incoming.budget_raw,
            "budget_amount": (
                base.budget_amount
                if base.budget_amount is not None
                else incoming.budget_amount
            ),
            "budget_currency": base.budget_currency or incoming.budget_currency,
            "countries": base.countries or incoming.countries,
            "production_companies": (
                base.production_companies or incoming.production_companies
            ),
            "plot_summary": base.plot_summary or incoming.plot_summary,
            "infobox_json": base.infobox_json or incoming.infobox_json,
        }
    )


def _search_wikidata_candidates(
    client: httpx.Client,
    search_text: str,
    headers: dict[str, str],
) -> list[str]:
    resp = client.get(
        WIKIDATA_API_ENDPOINT,
        params={
            "action": "wbsearchentities",
            "search": search_text,
            "language": "en",
            "type": "item",
            "limit": 5,
            "format": "json",
        },
        headers=headers,
    )
    resp.raise_for_status()
    return [
        str(item["id"])
        for item in resp.json().get("search", [])
        if isinstance(item, dict) and item.get("id")
    ]


class WikidataSource:
    """Adapter cho Wikidata SPARQL (Batch + Single) va Entity Search (TitleResolver)."""

    name = "wikidata"

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        sleep_seconds: float = 0.0,
    ) -> None:
        self._client = client
        self._sleep_seconds = sleep_seconds

    def is_enabled(self) -> bool:
        return True

    def fetch_batch(self, queries: Sequence[MovieQuery]) -> dict[str, WikiMovieRecord]:
        tconsts = [q.tconst for q in queries if q.tconst]
        if not tconsts:
            return {}
        as_of_by_tconst = {q.tconst: q.as_of_date for q in queries if q.tconst}
        records = fetch_wikidata_batch(
            tconsts,
            client=self._client,
            sleep_seconds=self._sleep_seconds,
        )
        result: dict[str, WikiMovieRecord] = {}
        for rec in records:
            target_as_of = as_of_by_tconst.get(rec.tconst, rec.as_of_date)
            result[rec.tconst] = rec.model_copy(update={"as_of_date": target_as_of})
        return result

    def fetch_one(
        self,
        query: MovieQuery,
        current: WikiMovieRecord | None = None,
    ) -> WikiMovieRecord | None:
        _ = current
        if not query.tconst:
            return None
        records = fetch_wikidata_batch(
            [query.tconst],
            client=self._client,
            sleep_seconds=0.0,
            as_of_date=query.as_of_date,
        )
        return records[0] if records else None

    def resolve_identity(
        self,
        title: str,
        release_year: int | None = None,
    ) -> tuple[str | None, str | None]:
        headers = {"User-Agent": settings.WIKIDATA_USER_AGENT}
        search_text = f"{title} {release_year}" if release_year else title

        def _resolve(http_client: httpx.Client) -> tuple[str | None, str | None]:
            candidates = _search_wikidata_candidates(http_client, search_text, headers)
            if not candidates and release_year is not None:
                candidates = _search_wikidata_candidates(http_client, title, headers)

            if candidates:
                ent_resp = http_client.get(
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
                    for claim in entity.get("claims", {}).get("P345", []):
                        imdb_val = (
                            claim.get("mainsnak", {}).get("datavalue", {}).get("value")
                        )
                        if isinstance(imdb_val, str) and imdb_val.startswith("tt"):
                            enwiki_title = (
                                entity.get("sitelinks", {}).get("enwiki", {}).get("title")
                            )
                            return imdb_val, enwiki_title

            mw_resp = http_client.get(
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

        if self._client is not None:
            return _resolve(self._client)
        with httpx.Client(timeout=8.0) as owned_client:
            return _resolve(owned_client)


class WikipediaSource:
    """Adapter cho MediaWiki Revisions API lay infobox va plot dung thoi diem t0."""

    name = "wikipedia"

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        enabled: bool = True,
    ) -> None:
        self._client = client
        self._enabled = enabled

    def is_enabled(self) -> bool:
        return self._enabled

    def fetch_one(
        self,
        query: MovieQuery,
        current: WikiMovieRecord | None = None,
    ) -> WikiMovieRecord | None:
        tconst = (current.tconst if current else None) or query.tconst
        enwiki_title = (current.enwiki_title if current else None) or query.enwiki_title
        if not tconst or not enwiki_title:
            return None

        wiki_data = fetch_wiki_revision_asof(
            enwiki_title,
            as_of_date=query.as_of_date,
            client=self._client,
        )
        return WikiMovieRecord(
            tconst=tconst,
            enwiki_title=enwiki_title,
            as_of_date=query.as_of_date,
            rev_id=wiki_data.get("rev_id"),
            budget_raw=wiki_data.get("budget_raw"),
            plot_summary=wiki_data.get("plot_summary"),
            infobox_json=wiki_data.get("infobox_json"),
            data_source="wikidata_wikipedia",
        )


class TmdbFallbackSource:
    """Adapter cho TMDB fallback — chi chay khi bat co va con thieu du lieu."""

    name = "tmdb_fallback"

    def __init__(self, *, client: httpx.Client | None = None) -> None:
        self._client = client

    def is_enabled(self) -> bool:
        return settings.tmdb_fallback_enabled

    def fetch_one(
        self,
        query: MovieQuery,
        current: WikiMovieRecord | None = None,
    ) -> WikiMovieRecord | None:
        if current is not None:
            has_budget = current.budget_amount is not None or current.budget_raw is not None
            has_plot = bool(current.plot_summary)
            if has_budget and has_plot:
                return None

        return fetch_tmdb_fallback(
            imdb_id=(current.tconst if current else None) or query.tconst,
            title=query.title,
            release_year=query.release_year,
            as_of_date=query.as_of_date,
            client=self._client,
        )


class EnrichmentPipeline:
    """Dieu phoi qua danh sach nguon theo thu tu uu tien (OCP + DIP)."""

    def __init__(
        self,
        sources: Sequence[SingleMovieSource | BatchMovieSource],
        resolvers: Sequence[TitleResolver] = (),
    ) -> None:
        self._sources = list(sources)
        self._resolvers = list(resolvers)

    def resolve_identity(
        self,
        title: str,
        release_year: int | None = None,
    ) -> tuple[str | None, str | None]:
        for resolver in self._resolvers:
            imdb_id, enwiki_title = resolver.resolve_identity(title, release_year)
            if imdb_id or enwiki_title:
                return imdb_id, enwiki_title
        return None, None

    def enrich_one(self, query: MovieQuery) -> WikiMovieRecord | None:
        current: WikiMovieRecord | None = None
        for source in self._sources:
            if not source.is_enabled():
                continue
            incoming: WikiMovieRecord | None = None
            if isinstance(source, SingleMovieSource):
                incoming = source.fetch_one(query, current=current)
            elif isinstance(source, BatchMovieSource):
                batch_map = source.fetch_batch([query])
                if query.tconst:
                    incoming = batch_map.get(query.tconst)
            current = merge_wiki_records(current, incoming)
        return current

    def enrich_batch(
        self,
        queries: Sequence[MovieQuery],
    ) -> tuple[dict[str, WikiMovieRecord], int]:
        if not queries:
            return {}, 0

        records_by_tconst: dict[str, WikiMovieRecord] = {}
        query_by_tconst = {q.tconst: q for q in queries if q.tconst}
        http_errors = 0

        for source in self._sources:
            if not source.is_enabled():
                continue

            if isinstance(source, BatchMovieSource):
                batch_map = source.fetch_batch(queries)
                for tconst, incoming in batch_map.items():
                    merged = merge_wiki_records(records_by_tconst.get(tconst), incoming)
                    if merged is not None:
                        records_by_tconst[tconst] = merged
                continue

            if isinstance(source, SingleMovieSource):
                for tconst, query in query_by_tconst.items():
                    current = records_by_tconst.get(tconst)
                    try:
                        incoming = source.fetch_one(query, current=current)
                    except httpx.HTTPError as exc:
                        http_errors += 1
                        logger.warning(
                            "Source '%s' HTTP error for %s: %s",
                            source.name,
                            tconst,
                            exc,
                        )
                        continue
                    merged = merge_wiki_records(current, incoming)
                    if merged is not None:
                        records_by_tconst[tconst] = merged

        return records_by_tconst, http_errors


def build_default_pipeline(
    *,
    wikidata_client: httpx.Client | None = None,
    wiki_client: httpx.Client | None = None,
    tmdb_client: httpx.Client | None = None,
    sleep_seconds: float = 0.0,
    fetch_wikipedia: bool = True,
    include_tmdb_fallback: bool = True,
) -> EnrichmentPipeline:
    """Lap rap pipeline mac dinh [Wikidata -> Wikipedia as-of t0 -> TMDB fallback]."""
    wikidata_src = WikidataSource(client=wikidata_client, sleep_seconds=sleep_seconds)
    sources: list[SingleMovieSource | BatchMovieSource] = [
        wikidata_src,
        WikipediaSource(client=wiki_client, enabled=fetch_wikipedia),
    ]
    if include_tmdb_fallback:
        sources.append(TmdbFallbackSource(client=tmdb_client))
    return EnrichmentPipeline(sources=sources, resolvers=[wikidata_src])
