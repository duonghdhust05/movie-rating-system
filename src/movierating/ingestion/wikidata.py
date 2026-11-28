"""Wikidata SPARQL batch crawler qua P345 (IMDb ID) (Owner: TV1)."""

import httpx

from movierating.schemas import WikiMovieRecord

WIKIDATA_SPARQL_ENDPOINT = "https://query.wikidata.org/sparql"


def build_sparql_query(tconst_list: list[str]) -> str:
    """Tao cau truy van SPARQL VALUES ?imdb_id de lay P345, P2130, P495, P272, enwiki_url."""
    raise NotImplementedError("TODO(TV1): Cai dat build_sparql_query")


def fetch_wikidata_batch(
    tconst_list: list[str],
    client: httpx.Client | None = None,
    sleep_seconds: float = 1.5,
) -> list[WikiMovieRecord]:
    """Gui query SPARQL theo batch co User-Agent, rate-limit, retry tenacity va Pydantic."""
    raise NotImplementedError("TODO(TV1): Cai dat fetch_wikidata_batch")
