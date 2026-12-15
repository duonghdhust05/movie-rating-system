"""On-demand IMDb movie lookup tu DuckDB phuc vu FastAPI /predict (Ke hoach 1-config IMDb)."""

import logging
import os
import re
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from movierating.storage.db import get_connection

logger = logging.getLogger(__name__)


class MovieNotFoundError(Exception):
    """Nem ra khi khong tim thay phim trong bang IMDb (movies_raw)."""


def fetch_movie_ondemand(
    imdb_id: str | None = None,
    title: str | None = None,
    release_year: int | None = None,
    as_of_date: date | None = None,
    *,
    db_conn: Any = None,
    allow_web: bool | None = None,
    web_authorized: bool | None = None,
    web_raw_dir: Path | None = None,
) -> dict[str, Any]:
    """Tra cuu metadata IMDb + credits (director/writer/cast) + people cua 1 phim tu DuckDB.

    Phuc vu `FeatureTransformer.transform_single_movie()` theo contract 38 tabular + 2 text.
    Cache-first; optional web fallback for exact IMDb IDs only.
    Web access is disabled unless explicitly enabled and authorized by the operator.
    """
    clean_id = imdb_id.strip() if imdb_id and imdb_id.strip() else None
    clean_title = title.strip() if title and title.strip() else None
    if not clean_id and not clean_title:
        raise ValueError("Must provide at least 'imdb_id' or 'title'")

    if allow_web is None:
        allow_web = os.environ.get("IMDB_WEB_ONDEMAND") == "1"
    if web_authorized is None:
        web_authorized = os.environ.get("IMDB_WEB_AUTHORIZED") == "1"
    from_cache = True
    owned_conn = db_conn is None
    conn = get_connection() if owned_conn else db_conn
    try:
        row: tuple[Any, ...] | None = None
        if clean_id:
            row = conn.execute(
                """
                SELECT tconst, primary_title, original_title, start_year, runtime_minutes, genres
                FROM movies_raw
                WHERE tconst = ?
                LIMIT 1
                """,
                [clean_id],
            ).fetchone()

        if row is None and clean_title and not (allow_web and clean_id):
            if release_year is not None:
                row = conn.execute(
                    """
                    SELECT
                        tconst, primary_title, original_title, start_year, runtime_minutes, genres
                    FROM movies_raw
                    WHERE (LOWER(primary_title) = LOWER(?) OR LOWER(original_title) = LOWER(?))
                      AND start_year = ?
                    LIMIT 1
                    """,
                    [clean_title, clean_title, int(release_year)],
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT
                        tconst, primary_title, original_title, start_year, runtime_minutes, genres
                    FROM movies_raw
                    WHERE LOWER(primary_title) = LOWER(?) OR LOWER(original_title) = LOWER(?)
                    ORDER BY start_year DESC NULLS LAST
                    LIMIT 1
                    """,
                    [clean_title, clean_title],
                ).fetchone()

        if row is None and allow_web and clean_id:
            if not re.fullmatch(r"tt\d+", clean_id):
                raise ValueError("Web fallback requires a valid IMDb title ID")
            if not web_authorized:
                raise PermissionError("Web fallback requires authorized automated access")
            if as_of_date is not None and as_of_date != datetime.now(UTC).date():
                raise MovieNotFoundError("Live crawling cannot satisfy a historical as-of date")
            from movierating.ingestion.imdb_web_refresh import refresh_movies

            report = refresh_movies(
                conn,
                [clean_id],
                authorized=True,
                raw_dir=web_raw_dir,
                headless=True,
                person_limit=5,
            )
            if report["status"] != "ok":
                logger.warning("IMDb web fallback incomplete: %s", report["status"])
            row = conn.execute(
                """
                SELECT tconst, primary_title, original_title, start_year, runtime_minutes, genres
                FROM movies_raw WHERE tconst = ? LIMIT 1
                """,
                [clean_id],
            ).fetchone()
            from_cache = False

        if row is None:
            raise MovieNotFoundError(
                f"Movie not found in IMDb DB (imdb_id={clean_id!r}, title={clean_title!r}, "
                f"release_year={release_year!r})"
            )

        tconst, primary_title, original_title, start_year, runtime_minutes, genres = row
        credit_rows = conn.execute(
            """
            SELECT nconst, ordering, category
            FROM credits_raw
            WHERE tconst = ?
            ORDER BY COALESCE(ordering, 2147483647) ASC, nconst ASC
            """,
            [tconst],
        ).fetchall()

        director_nconsts: list[str] = []
        writer_nconsts: list[str] = []
        cast_nconsts: list[str] = []
        for nconst, _ordering, category in credit_rows:
            if not nconst:
                continue
            nid = str(nconst).strip()
            if not nid:
                continue
            cat = str(category).strip().lower()
            if cat == "director" and nid not in director_nconsts:
                director_nconsts.append(nid)
            elif cat == "writer" and nid not in writer_nconsts:
                writer_nconsts.append(nid)
            elif cat in ("actor", "actress") and nid not in cast_nconsts:
                cast_nconsts.append(nid)

        selected_nconsts = list(
            dict.fromkeys(director_nconsts[:1] + writer_nconsts[:1] + cast_nconsts[:3])
        )
        people_meta: dict[str, dict[str, Any]] = {}
        if selected_nconsts:
            placeholders = ", ".join("?" for _ in selected_nconsts)
            people_rows = conn.execute(
                f"""
                SELECT nconst, primary_name, birth_year, primary_profession
                FROM people_raw
                WHERE nconst IN ({placeholders})
                """,
                selected_nconsts,
            ).fetchall()
            for p_nconst, p_name, p_birth, p_prof in people_rows:
                people_meta[str(p_nconst).strip()] = {
                    "primary_name": p_name,
                    "birth_year": int(p_birth) if p_birth is not None else None,
                    "primary_profession": p_prof,
                }

        source_row = conn.execute(
            "SELECT data_source FROM wiki_revisions "
            "WHERE tconst = ? AND data_source IN ('imdb_tsv', 'imdb_web')",
            [tconst],
        ).fetchone()
        # Preserve the legacy source default for catalog rows without provenance.
        data_source = source_row[0] if source_row and source_row[0] else "imdb_tsv"
        return {
            "tconst": str(tconst),
            "title": str(primary_title),
            "primary_title": str(primary_title),
            "original_title": original_title,
            "release_year": int(start_year) if start_year is not None else release_year,
            "start_year": int(start_year) if start_year is not None else release_year,
            "runtime_minutes": runtime_minutes,
            "genres": genres,
            "director_nconsts": director_nconsts,
            "writer_nconsts": writer_nconsts,
            "cast_nconsts": cast_nconsts,
            "people_meta": people_meta,
            "as_of_date": as_of_date,
            "data_source": data_source,
            "from_cache": from_cache,
        }
    finally:
        if owned_conn:
            conn.close()
