"""Full batch crawler runner co checkpoint/resume qua DB (Owner: TV1)."""

from pathlib import Path
from typing import Any


def run_full_batch_crawl(db_conn: Any, report_path: Path | None = None) -> dict[str, Any]:
    """Chay crawl hang loat cho cac tconst chua co trong wiki_revisions va xuat thong ke."""
    raise NotImplementedError("TODO(TV1): Cai dat run_full_batch_crawl")
