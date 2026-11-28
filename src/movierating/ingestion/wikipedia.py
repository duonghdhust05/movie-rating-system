"""MediaWiki Revisions API lay infobox & plot summary dung thoi diem t0 (Owner: TV1)."""

from datetime import date
from typing import Any

MEDIAWIKI_API_ENDPOINT = "https://en.wikipedia.org/w/api.php"


def fetch_wiki_revision_asof(enwiki_title: str, as_of_date: date) -> dict[str, Any]:
    """Goi MediaWiki API voi rvdir=older & rvstart=<as_of_date> de lay ban revision as-of t0."""
    raise NotImplementedError("TODO(TV1): Cai dat fetch_wiki_revision_asof")
