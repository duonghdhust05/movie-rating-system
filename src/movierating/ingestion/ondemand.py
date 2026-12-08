"""On-demand IMDb movie lookup tu DuckDB phuc vu FastAPI /predict (Ke hoach 1-config IMDb)."""

import logging
from datetime import date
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
) -> dict[str, Any]:
    """Tra cuu metadata IMDb + credits (director/cast) cua 1 phim tu DuckDB.

    Phuc vu `FeatureTransformer.transform_single_movie()` theo contract 33 features IMDb sach.
    """
    clean_id = imdb_id.strip() if imdb_id and imdb_id.strip() else None
    clean_title = title.strip() if title and title.strip() else None
    if not clean_id and not clean_title:
        raise ValueError("Must provide at least 'imdb_id' or 'title'")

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

        if row is None and clean_title:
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
            ORDER BY COALESCE(ordering, 999999) ASC
            """,
            [tconst],
        ).fetchall()

        director_nconsts: list[str] = []
        cast_nconsts: list[str] = []
        for nconst, _ordering, category in credit_rows:
            if not nconst:
                continue
            cat = str(category).strip().lower()
            if cat == "director" and nconst not in director_nconsts:
                director_nconsts.append(str(nconst))
            elif cat in ("actor", "actress") and nconst not in cast_nconsts:
                cast_nconsts.append(str(nconst))

        return {
            "tconst": str(tconst),
            "title": str(primary_title),
            "original_title": original_title,
            "release_year": int(start_year) if start_year is not None else release_year,
            "start_year": int(start_year) if start_year is not None else release_year,
            "runtime_minutes": runtime_minutes,
            "genres": genres,
            "director_nconsts": director_nconsts,
            "cast_nconsts": cast_nconsts,
            "as_of_date": as_of_date,
            "data_source": "imdb_tsv",
            "from_cache": True,
        }
    finally:
        if owned_conn:
            conn.close()
