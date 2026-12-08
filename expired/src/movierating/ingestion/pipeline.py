"""Lop trung gian chuan SOLID (Protocol + Registry + Provenance + Fault Isolation) - ADR-0001."""

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol, runtime_checkable

import httpx

from movierating.config import settings
from movierating.ingestion.tmdb import fetch_tmdb_fallback
from movierating.ingestion.wikidata import fetch_wikidata_batch
from movierating.ingestion.wikipedia import MEDIAWIKI_API_ENDPOINT, fetch_wiki_revision_asof
from movierating.schemas import SourceEnrichmentRecord, WikiMovieRecord

logger = logging.getLogger(__name__)

WIKIDATA_API_ENDPOINT = "https://www.wikidata.org/w/api.php"
_MERGEABLE_FIELDS: tuple[str, ...] = (
    "wikidata_id",
    "enwiki_title",
    "rev_id",
    "budget_raw",
    "budget_amount",
    "budget_currency",
    "countries",
    "production_companies",
    "plot_summary",
    "infobox_json",
)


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
    """O cam chuan cho nguon lay du lieu tung phim (Wikipedia, TMDB, OMDb, v.v.)."""

    name: str
    supports_as_of: bool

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
    supports_as_of: bool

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


def _is_field_populated(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list | tuple | dict | set):
        return len(value) > 0
    return True


def _initial_provenance(record: WikiMovieRecord) -> dict[str, str]:
    prov = dict(record.field_provenance)
    for field_name in _MERGEABLE_FIELDS:
        if field_name not in prov and _is_field_populated(getattr(record, field_name)):
            prov[field_name] = record.data_source
    return prov


def _combine_source_labels(base_source: str, incoming_source: str) -> str:
    parts = [p for p in base_source.split("+") if p]
    for token in incoming_source.split("+"):
        if token and token not in parts:
            parts.append(token)
    return "+".join(parts)


def merge_wiki_records(
    base: WikiMovieRecord | None,
    incoming: WikiMovieRecord | None,
) -> WikiMovieRecord | None:
    """Gop 2 ban ghi theo uu tien: giu truong `base`, dien khuyet tu `incoming` + luu provenance."""
    if base is None:
        if incoming is None:
            return None
        return incoming.model_copy(update={"field_provenance": _initial_provenance(incoming)})
    if incoming is None:
        return base.model_copy(update={"field_provenance": _initial_provenance(base)})

    merged_prov = _initial_provenance(base)
    incoming_prov = _initial_provenance(incoming)
    updates: dict[str, Any] = {}
    used_incoming = False

    for field_name in _MERGEABLE_FIELDS:
        base_val = getattr(base, field_name)
        inc_val = getattr(incoming, field_name)
        if not _is_field_populated(base_val) and _is_field_populated(inc_val):
            updates[field_name] = inc_val
            merged_prov[field_name] = incoming_prov.get(field_name, incoming.data_source)
            used_incoming = True

    updates["field_provenance"] = merged_prov
    if used_incoming:
        updates["data_source"] = _combine_source_labels(base.data_source, incoming.data_source)
        updates["supports_as_of"] = bool(base.supports_as_of and incoming.supports_as_of)

    return base.model_copy(update=updates)


def _to_bronze_record(
    source_name: str,
    supports_as_of: bool,
    record: WikiMovieRecord,
    query: MovieQuery | None = None,
) -> SourceEnrichmentRecord:
    payload = record.model_dump(mode="json", exclude={"field_provenance"})
    return SourceEnrichmentRecord(
        source_name=source_name,
        source_record_id=record.wikidata_id or record.tconst,
        tconst_hint=record.tconst,
        title=(query.title if query else None) or record.enwiki_title,
        release_year=query.release_year if query else None,
        as_of_date=record.as_of_date,
        supports_as_of=supports_as_of and record.supports_as_of,
        payload=payload,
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
    supports_as_of = True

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
            result[rec.tconst] = rec.model_copy(
                update={"as_of_date": target_as_of, "supports_as_of": True}
            )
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
                        imdb_val = claim.get("mainsnak", {}).get("datavalue", {}).get("value")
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
    supports_as_of = True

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
            supports_as_of=True,
        )


class TmdbFallbackSource:
    """Adapter cho TMDB fallback — khong ho tro as-of t0 (supports_as_of=False)."""

    name = "tmdb_fallback"
    supports_as_of = False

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


SourceFactory = Callable[..., SingleMovieSource | BatchMovieSource]


class SourceRegistry:
    """Registry cau hinh dong cho cac connector da nguon (OCP, khong sua core khi them nguon)."""

    def __init__(self) -> None:
        self._factories: dict[str, SourceFactory] = {}

    def register(self, name: str, factory: SourceFactory) -> None:
        key = name.strip()
        if not key:
            raise ValueError("Source name cannot be empty")
        self._factories[key] = factory

    def list_registered(self) -> tuple[str, ...]:
        return tuple(self._factories.keys())

    def create(self, name: str, **kwargs: Any) -> SingleMovieSource | BatchMovieSource:
        if name not in self._factories:
            raise KeyError(f"Unknown source '{name}'. Registered: {sorted(self._factories)}")
        return self._factories[name](**kwargs)


DEFAULT_SOURCE_REGISTRY = SourceRegistry()
DEFAULT_SOURCE_REGISTRY.register(
    "wikidata",
    lambda **kw: WikidataSource(
        client=kw.get("wikidata_client"),
        sleep_seconds=float(kw.get("sleep_seconds", 0.0)),
    ),
)
DEFAULT_SOURCE_REGISTRY.register(
    "wikipedia",
    lambda **kw: WikipediaSource(
        client=kw.get("wiki_client"),
        enabled=bool(kw.get("fetch_wikipedia", True)),
    ),
)
DEFAULT_SOURCE_REGISTRY.register(
    "tmdb_fallback",
    lambda **kw: TmdbFallbackSource(client=kw.get("tmdb_client")),
)


class EnrichmentPipeline:
    """Dieu phoi da nguon co Fault Isolation, Bronze recording va Field Provenance (ADR-0001)."""

    def __init__(
        self,
        sources: Sequence[SingleMovieSource | BatchMovieSource],
        resolvers: Sequence[TitleResolver] = (),
    ) -> None:
        self._sources = list(sources)
        self._resolvers = list(resolvers)
        self.last_errors_by_source: dict[str, int] = {}
        self.last_source_records: list[SourceEnrichmentRecord] = []

    def _record_error(self, source_name: str, context: str, exc: Exception) -> None:
        self.last_errors_by_source[source_name] = self.last_errors_by_source.get(source_name, 0) + 1
        logger.warning("Source '%s' HTTP error (%s): %s", source_name, context, exc)

    def resolve_identity(
        self,
        title: str,
        release_year: int | None = None,
    ) -> tuple[str | None, str | None]:
        for resolver in self._resolvers:
            try:
                imdb_id, enwiki_title = resolver.resolve_identity(title, release_year)
            except httpx.HTTPError as exc:
                self._record_error(resolver.name, f"resolve:{title}", exc)
                continue
            if imdb_id or enwiki_title:
                return imdb_id, enwiki_title
        return None, None

    def enrich_one(self, query: MovieQuery) -> WikiMovieRecord | None:
        self.last_errors_by_source = {}
        self.last_source_records = []
        current: WikiMovieRecord | None = None

        for source in self._sources:
            if not source.is_enabled():
                continue
            incoming = self._fetch_from_source_single(source, query, current)
            if incoming is not None:
                supports_as_of = bool(getattr(source, "supports_as_of", False))
                self.last_source_records.append(
                    _to_bronze_record(source.name, supports_as_of, incoming, query=query)
                )
            current = merge_wiki_records(current, incoming)
        return current

    def _fetch_from_source_single(
        self,
        source: SingleMovieSource | BatchMovieSource,
        query: MovieQuery,
        current: WikiMovieRecord | None,
    ) -> WikiMovieRecord | None:
        try:
            if isinstance(source, SingleMovieSource):
                return source.fetch_one(query, current=current)
            if isinstance(source, BatchMovieSource):
                batch_map = source.fetch_batch([query])
                return batch_map.get(query.tconst) if query.tconst else None
        except httpx.HTTPError as exc:
            self._record_error(source.name, query.tconst or query.title or "unknown", exc)
        return None

    def _apply_batch_source(
        self,
        source: BatchMovieSource,
        queries: Sequence[MovieQuery],
        query_by_tconst: dict[str, MovieQuery],
        records_by_tconst: dict[str, WikiMovieRecord],
    ) -> int:
        try:
            batch_map = source.fetch_batch(queries)
        except httpx.HTTPError as exc:
            self._record_error(source.name, f"batch(size={len(queries)})", exc)
            return 1

        supports_as_of = bool(getattr(source, "supports_as_of", False))
        for tconst, incoming in batch_map.items():
            self.last_source_records.append(
                _to_bronze_record(
                    source.name,
                    supports_as_of,
                    incoming,
                    query=query_by_tconst.get(tconst),
                )
            )
            merged = merge_wiki_records(records_by_tconst.get(tconst), incoming)
            if merged is not None:
                records_by_tconst[tconst] = merged
        return 0

    def _apply_single_source_over_batch(
        self,
        source: SingleMovieSource,
        query_by_tconst: dict[str, MovieQuery],
        records_by_tconst: dict[str, WikiMovieRecord],
    ) -> int:
        errors = 0
        supports_as_of = bool(getattr(source, "supports_as_of", False))
        for tconst, query in query_by_tconst.items():
            current = records_by_tconst.get(tconst)
            try:
                incoming = source.fetch_one(query, current=current)
            except httpx.HTTPError as exc:
                self._record_error(source.name, tconst, exc)
                errors += 1
                continue
            if incoming is not None:
                self.last_source_records.append(
                    _to_bronze_record(source.name, supports_as_of, incoming, query=query)
                )
            merged = merge_wiki_records(current, incoming)
            if merged is not None:
                records_by_tconst[tconst] = merged
        return errors

    def enrich_batch(
        self,
        queries: Sequence[MovieQuery],
    ) -> tuple[dict[str, WikiMovieRecord], int]:
        self.last_errors_by_source = {}
        self.last_source_records = []
        if not queries:
            return {}, 0

        records_by_tconst: dict[str, WikiMovieRecord] = {}
        query_by_tconst = {q.tconst: q for q in queries if q.tconst}
        http_errors = 0

        for source in self._sources:
            if not source.is_enabled():
                continue
            if isinstance(source, BatchMovieSource):
                http_errors += self._apply_batch_source(
                    source, queries, query_by_tconst, records_by_tconst
                )
            elif isinstance(source, SingleMovieSource):
                http_errors += self._apply_single_source_over_batch(
                    source, query_by_tconst, records_by_tconst
                )

        return records_by_tconst, http_errors


def build_default_pipeline(
    *,
    wikidata_client: httpx.Client | None = None,
    wiki_client: httpx.Client | None = None,
    tmdb_client: httpx.Client | None = None,
    sleep_seconds: float = 0.0,
    fetch_wikipedia: bool = True,
    include_tmdb_fallback: bool = True,
    enabled_sources: Sequence[str] | None = None,
    registry: SourceRegistry = DEFAULT_SOURCE_REGISTRY,
) -> EnrichmentPipeline:
    """Lap rap pipeline tu SourceRegistry (mac dinh: wikidata -> wikipedia -> tmdb_fallback)."""
    source_names = (
        list(enabled_sources)
        if enabled_sources is not None
        else ["wikidata", "wikipedia", *(["tmdb_fallback"] if include_tmdb_fallback else [])]
    )
    kwargs = {
        "wikidata_client": wikidata_client,
        "wiki_client": wiki_client,
        "tmdb_client": tmdb_client,
        "sleep_seconds": sleep_seconds,
        "fetch_wikipedia": fetch_wikipedia,
    }
    sources = [registry.create(name, **kwargs) for name in source_names]
    resolvers = [src for src in sources if isinstance(src, TitleResolver)]
    return EnrichmentPipeline(sources=sources, resolvers=resolvers)
