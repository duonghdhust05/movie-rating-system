"""Export TV2/3-compatible TSV.GZ from independently captured web detail observations.

Do not read merged catalog tables: their fields can originate from bulk IMDb files.
This export preserves source distinctions and is not byte-equivalent to official archives.
"""

import argparse
import gzip
import hashlib
import json
import math
import re
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path
from shutil import rmtree

from movierating.ingestion.crawl_imdb_person import read_jsonl

SCHEMA = {
    "title.basics.tsv.gz": (
        "tconst",
        "titleType",
        "primaryTitle",
        "originalTitle",
        "isAdult",
        "startYear",
        "runtimeMinutes",
        "genres",
    ),
    "title.ratings.tsv.gz": ("tconst", "averageRating", "numVotes"),
    "title.principals.tsv.gz": ("tconst", "ordering", "nconst", "category"),
    "name.basics.tsv.gz": ("nconst", "primaryName", "birthYear", "primaryProfession"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def live_records(path, key, prefix):
    latest = {}
    for r in read_jsonl(path):
        if (
            r.get("data_source") != "imdb_web"
            or r.get("observation_mode") != "live_selenium"
            or r.get("supports_as_of") is not False
        ):
            raise ValueError(f"Non-live or ambiguous observation in {path}: {r.get(key)}")
        ident = r.get(key)
        if not re.fullmatch(prefix + r"\d+", str(ident)):
            raise ValueError(f"Invalid ID in {path}: {ident}")
        stamp = datetime.fromisoformat(r["observed_at"])
        if stamp.tzinfo is None:
            raise ValueError("Observation timestamp must include timezone")
        if ident not in latest or stamp >= latest[ident][0]:
            latest[ident] = (stamp, r)
    return {k: v[1] for k, v in latest.items()}


def cell(value):
    if value is None or value == "":
        return r"\N"
    # Notebook deliberately disables quote/escape. Prevent embedded row separators.
    v = str(value).replace("\t", " ").replace("\r", " ").replace("\n", " ")
    if v == r"\N":
        raise ValueError("Literal null sentinel in non-null field")
    return v


def write_tsv(path, header, rows):
    n = 0
    with gzip.open(path, "wt", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for row in rows:
            f.write("\t".join(map(cell, row)) + "\n")
            n += 1
    return n


def export(details, persons, output):
    details, persons, output = Path(details), Path(persons), Path(output)
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    movies = live_records(details, "tconst", "tt")
    people = live_records(persons, "nconst", "nm")
    basics, ratings, credits = [], [], []
    used = {}
    skipped = Counter()
    years = Counter()
    missing = Counter()
    for mid, r in sorted(movies.items()):
        if r.get("title_type") != "movie" or r.get("is_adult") is not False:
            skipped["not_verified_nonadult_movie"] += 1
            continue
        year = r.get("start_year")
        if type(year) is not int or year < 2015 or year > 2100 or not r.get("primary_title"):
            skipped["invalid_year_or_title"] += 1
            continue
        genres = r.get("genres") or []
        basics.append(
            (
                mid,
                "movie",
                r["primary_title"],
                r.get("original_title"),
                0,
                year,
                r.get("runtime_minutes"),
                ",".join(genres) if isinstance(genres, list) else genres,
            )
        )
        years[str(year)] += 1
        score, votes = r.get("average_rating"), r.get("num_votes")
        # Detail parser obtains exact counts from structured fields, not abbreviations.
        if (
            type(votes) is int
            and votes >= 0
            and type(score) in (int, float)
            and math.isfinite(score)
            and 1 <= score <= 10
        ):
            ratings.append((mid, score, votes))
        else:
            missing["exact_rating_or_votes"] += 1
        if not genres:
            missing["genres"] += 1
        if not r.get("runtime_minutes"):
            missing["runtime"] += 1
        order = 0
        for role, category in [("directors", "director"), ("writers", "writer"), ("cast", "actor")]:
            seen = set()
            for p in r.get(role) or []:
                pid = p.get("nconst")
                if not re.fullmatch(r"nm\d+", str(pid)) or pid in seen:
                    continue
                seen.add(pid)
                order += 1
                # 'actor' is the notebook's combined cast role; not a gender inference.
                credits.append((mid, order, pid, category))
                used.setdefault(pid, p.get("primary_name"))
                if not used[pid] and p.get("primary_name"):
                    used[pid] = p["primary_name"]
            if not seen:
                missing["no_" + role] += 1
    if not basics:
        raise ValueError("No verified non-adult feature movies; no export written")
    people_rows = []
    for pid, credit_name in sorted(used.items()):
        rec = people.get(pid, {})
        birth = rec.get("birth_year")
        if type(birth) is not int or not 1800 <= birth <= datetime.now().year:
            birth = None
            missing["person_birth_year"] += 1
        people_rows.append(
            (pid, rec.get("primary_name") or credit_name, birth, rec.get("primary_profession"))
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".web_export_", dir=output.parent))
    try:
        files = {}
        for (name, cols), rows in zip(
            SCHEMA.items(), (basics, ratings, credits, people_rows), strict=True
        ):
            path = stage / name
            n = write_tsv(path, cols, rows)
            files[name] = {"rows": n, "sha256": sha256(path), "columns": list(cols)}
        manifest = {
            "schema_version": 1,
            "source": "imdb_web",
            "observation_mode": "live_selenium",
            "supports_as_of": False,
            "input_files": {
                "details": {"sha256": sha256(details)},
                "persons": {"sha256": sha256(persons)},
            },
            "files": files,
            "years": dict(years),
            "skipped": dict(skipped),
            "missing": dict(missing),
            "person_pages_observed": len(set(people) & set(used)),
            "notes": [
                "Schema-compatible subset, not official IMDb archives.",
                (
                    "Credit ordering is captured role order; "
                    "actor is combined cast code, not inferred gender."
                ),
                "Missing birth years remain null; no bulk fallback.",
                "Source labels are validated but are not cryptographic proof of browsing.",
            ],
        }
        (stage / "source_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        stage.rename(output)
    finally:
        if stage.exists():
            rmtree(stage)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--details", type=Path, required=True)
    p.add_argument("--persons", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    print(json.dumps(export(a.details, a.persons, a.output), indent=2))


if __name__ == "__main__":
    main()
