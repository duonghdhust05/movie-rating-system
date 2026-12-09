"""Collect public IMDb person metadata from authorized browser observations only."""

import argparse
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from bs4 import BeautifulSoup

from movierating.ingestion.imdb_web_common import (
    AccessBlockedError,
    assert_visible_for_interactive,
    capture_page_with_verification,
    clean_text,
    create_chrome_driver,
    detect_access_block,
    dig,
    extract_next_data_props,
    imdb_id,
    items,
    json_objects,
    validate_imdb_url,
)


def parse_person(html: str, nconst: str) -> dict:
    """Parse identity-matched Person JSON-LD / Next data; leave missing fields null."""
    if not re.fullmatch(r"nm\d+", nconst):
        raise ValueError("Invalid person ID")
    detect_access_block(html)
    soup = BeautifulSoup(html, "html.parser")
    props = extract_next_data_props(soup)
    above = props.get("aboveTheFoldData") or {}
    main = props.get("mainColumnData") or {}
    for identity in (props.get("nconst"), above.get("id"), main.get("id")):
        if identity and identity != nconst:
            raise ValueError("Person identity mismatch")
    ld = {}
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            for obj in json_objects(json.loads(script.get_text())):
                if (
                    "Person" in items(obj.get("@type"))
                    and imdb_id(obj.get("url") or obj.get("@id"), "nm") == nconst
                ):
                    ld = obj
                    break
        except (ValueError, TypeError):
            continue
        if ld:
            break
    if not ld and nconst not in (props.get("nconst"), above.get("id"), main.get("id")):
        raise ValueError("No identity-matched person metadata")
    name = clean_text(
        dig(above, "nameText", "text") or dig(main, "nameText", "text") or ld.get("name")
    )
    if not isinstance(name, str) or not name:
        raise ValueError("Missing person name")
    raw_year = (
        dig(above, "birthDate", "dateComponents", "year")
        or dig(main, "birthDate", "dateComponents", "year")
        or dig(above, "birthDate", "year")
        or str(ld.get("birthDate") or "")[:4]
    )
    year = int(raw_year) if re.fullmatch(r"\d{4}", str(raw_year)) else None
    if year is not None and not 1800 <= year <= datetime.now(UTC).year:
        year = None
    professions = []
    raw = dig(above, "primaryProfessions") or dig(main, "primaryProfessions") or []
    if isinstance(raw, dict):
        raw = raw.get("professions") or []
    for obj in items(raw):
        val = obj.get("id") or obj.get("text") if isinstance(obj, dict) else obj
        if isinstance(val, str) and re.fullmatch(r"[A-Za-z_ ]+", val):
            professions.append(val.strip().lower().replace(" ", "_"))
    # JSON-LD jobTitle is not necessarily IMDb's primaryProfession. Keep unknown null.
    return {
        "nconst": nconst,
        "primary_name": name,
        "birth_year": year,
        "primary_profession": ",".join(dict.fromkeys(professions)) or None,
        "url": f"https://www.imdb.com/name/{nconst}/",
    }


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                obj = json.loads(line)
                if not isinstance(obj, dict):
                    raise ValueError(f"Expected object at {path}:{i}")
                yield obj


def person_ids(details):
    return list(
        dict.fromkeys(
            p["nconst"]
            for r in read_jsonl(details)
            for role in ("directors", "writers", "cast")
            for p in (r.get(role) or [])
            if isinstance(p, dict) and re.fullmatch(r"nm\d+", str(p.get("nconst", "")))
        )
    )


def collect(details, output, limit, delay=3.0, headless=False, *, interactive_verification=False):
    assert_visible_for_interactive(interactive_verification, headless)
    if limit < 1 or delay < 3:
        raise ValueError("Positive limit and delay >= 3 seconds required")
    output = Path(output)
    existing = {r["nconst"] for r in read_jsonl(output)} if output.exists() else set()
    pending = [p for p in person_ids(details) if p not in existing][:limit]
    if not pending:
        return 0
    output.parent.mkdir(parents=True, exist_ok=True)
    driver, timeout_exc, is_mock = create_chrome_driver(headless=headless)
    count = 0
    try:
        with output.open("a", encoding="utf-8") as f:
            for pid in pending:
                url = f"https://www.imdb.com/name/{pid}/"
                driver.get(url)
                rec = capture_page_with_verification(
                    driver,
                    target_url=url,
                    css_selectors=("h1",),
                    timeout_exc=timeout_exc,
                    is_mock=is_mock,
                    interactive_verification=interactive_verification,
                    validator=lambda html, pid=pid: parse_person(html, pid),
                )
                validate_imdb_url(driver.current_url)
                rec.update(
                    data_source="imdb_web",
                    observation_mode="live_selenium",
                    observed_at=datetime.now(UTC).isoformat(),
                    supports_as_of=False,
                )
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                count += 1
                time.sleep(delay)
    finally:
        driver.quit()
    return count


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--delay", type=float, default=3)
    p.add_argument("--headless", action="store_true")
    p.add_argument(
        "--interactive-verification",
        action="store_true",
        help="Pause for permitted interactive verification; never solve challenges automatically",
    )
    p.add_argument(
        "--authorized", action="store_true", help="Confirm automated access is permitted"
    )
    a = p.parse_args()
    if not a.authorized:
        p.error("Confirm source permission with --authorized before browser access")
    if a.headless and a.interactive_verification:
        p.error("Cannot combine --interactive-verification with --headless")
    try:
        print(
            "New person observations:",
            collect(
                a.details,
                a.output,
                a.limit,
                a.delay,
                a.headless,
                interactive_verification=a.interactive_verification,
            ),
        )
    except AccessBlockedError as e:
        p.exit(2, f"Access blocked; stopped, saved observations retained: {e}\n")


if __name__ == "__main__":
    main()
