"""IMDb chart-list parser and optional authorized Selenium capture (TV1 smoke pilot).

Note: Top 250 is strictly a parser smoke-test cohort, not representative training data.

Usage:
  uv run python -m movierating.ingestion.crawl_imdb_list --html imdb_debug.html
  uv run python -m movierating.ingestion.crawl_imdb_list --authorized
"""

import argparse
import csv
import json
import re
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

from bs4 import BeautifulSoup

from movierating.ingestion.imdb_web_common import (
    assert_visible_for_interactive,
    capture_page_with_verification,
    create_chrome_driver,
    detect_access_block,
    dig,
)

URL = "https://www.imdb.com/chart/top/"


def parse_chart(html: str) -> list[dict[str, Any]]:
    """Parse structured chart rows from IMDb `#__NEXT_DATA__` JSON."""
    detect_access_block(html)
    soup = BeautifulSoup(html, "html.parser")
    tag = soup.select_one("script#__NEXT_DATA__")
    if tag is None:
        raise ValueError("IMDb chart JSON missing; page changed or access unavailable")
    data = json.loads(tag.get_text())
    props = dig(data, "props", "pageProps") or {}
    edges = dig(props, "pageData", "chartTitles", "edges")
    if not isinstance(edges, list) or not edges:
        raise ValueError("Chart entries unavailable")
    observed_at = dig(props, "requestContext", "timestamp")
    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for edge in edges:
        node = edge.get("node") or {}
        pid = node.get("id")
        if not re.fullmatch(r"tt\d+", str(pid or "")) or pid in seen:
            raise ValueError(f"Invalid or duplicate ID: {pid}")
        seen.add(pid)
        title = dig(node, "titleText", "text")
        if not title:
            raise ValueError(f"Missing title for {pid}")
        rel = node.get("releaseDate") or {}
        try:
            release_date = date(rel.get("year"), rel.get("month"), rel.get("day")).isoformat()
        except (ValueError, TypeError):
            release_date = None
        seconds = dig(node, "runtime", "seconds")
        genres = [
            genre_name
            for entry in (dig(node, "titleGenres", "genres") or [])
            if (genre_name := dig(entry, "genre", "text"))
        ]
        result.append(
            {
                "rank": edge.get("currentRank"),
                "tconst": pid,
                "primary_title": title,
                "original_title": dig(node, "originalTitleText", "text"),
                "title_type": dig(node, "titleType", "id"),
                "start_year": dig(node, "releaseYear", "year"),
                "release_date": release_date,
                "runtime_minutes": seconds // 60 if isinstance(seconds, int) else None,
                "genres": ", ".join(genres) or None,
                "age_rating": dig(node, "certificate", "rating"),
                "average_rating": dig(node, "ratingsSummary", "aggregateRating"),
                "num_votes": dig(node, "ratingsSummary", "voteCount"),
                "plot_summary": dig(node, "plot", "plotText", "plainText"),
                "production_status": dig(node, "productionStatus", "currentProductionStage", "id"),
                "poster_url": dig(node, "primaryImage", "url"),
                "url": f"https://www.imdb.com/title/{pid}/",
                "data_source": "imdb_web",
                "observed_at": observed_at,
            }
        )
    return result


def capture_chart(
    *,
    headless: bool = False,
    interactive_verification: bool = False,
    driver_factory: Any = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> str:
    """Capture Top 250 chart HTML using simple Selenium setup with optional interactive pause."""
    assert_visible_for_interactive(interactive_verification, headless)
    driver, timeout_exc, is_mock = create_chrome_driver(driver_factory, headless=headless)
    try:
        driver.get(URL)
        capture_page_with_verification(
            driver,
            target_url=URL,
            css_selectors=("script#__NEXT_DATA__", "li.ipc-metadata-list-summary-item"),
            timeout=30,
            timeout_exc=timeout_exc,
            is_mock=is_mock,
            interactive_verification=interactive_verification,
            validator=parse_chart,
            prompt_fn=prompt_fn,
        )
        return str(driver.page_source)
    finally:
        driver.quit()


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    """Write parsed chart rows to UTF-8 BOM CSV."""
    if not rows:
        raise ValueError("Cannot write empty chart rows")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    """CLI entrypoint for chart-list parsing or authorized Selenium capture."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, help="Previously saved chart HTML")
    parser.add_argument(
        "--authorized",
        action="store_true",
        help="Confirm IMDb permission for automated access",
    )
    parser.add_argument("--out", type=Path, default=Path("data/raw/imdb_web/pilot_top250.csv"))
    parser.add_argument("--save-html", type=Path, default=None)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--interactive-verification",
        action="store_true",
        help="Keep visible Chrome open on access challenge so user can verify or abort safely",
    )
    args = parser.parse_args()
    if not args.html and not args.authorized:
        parser.error("Provide --html or confirm authorized automated access with --authorized")
    if args.interactive_verification and args.headless:
        parser.error("Cannot combine --interactive-verification with --headless")
    html = (
        args.html.read_text(encoding="utf-8")
        if args.html
        else capture_chart(
            headless=args.headless,
            interactive_verification=args.interactive_verification,
        )
    )
    rows = parse_chart(html)
    if args.save_html:
        args.save_html.parent.mkdir(parents=True, exist_ok=True)
        args.save_html.write_text(html, encoding="utf-8")
    write_csv(rows, args.out)
    print(f"Saved {len(rows)} unique films to {args.out}")
    for key in rows[0]:
        missing = sum(row[key] is None or row[key] == "" for row in rows)
        print(f"{key}: {len(rows) - missing}/{len(rows)} present")


if __name__ == "__main__":
    main()
