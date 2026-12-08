"""Shared offline fixtures and deterministic data builders for the 3-tier test suite."""

import gzip
import hashlib
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from movierating.storage.db import ensure_schema


class FakePlotEncoder:
    """Deterministic fake SentenceTransformer boundary for offline tests."""

    def __init__(self) -> None:
        self.last_texts: list[str] = []
        self.call_count: int = 0

    def encode(self, texts: list[str], **_kwargs: object) -> np.ndarray:
        self.call_count += 1
        self.last_texts = list(texts)
        rows = [
            [b / 255.0 for b in hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()]
            for t in texts
        ]
        return np.asarray(rows, dtype=np.float64)


def write_tsv_gz(path: Path, rows: list[str]) -> None:
    """Write tab-separated lines to a gzipped TSV fixture file."""
    content = "\n".join(rows) + "\n"
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(content)


def make_text_probe_df() -> pd.DataFrame:
    """Return an 8-row train/val/test text fixture for PCA & embedding probes."""
    return pd.DataFrame(
        [
            {
                "primary_title": "M1",
                "genres": "Drama",
                "split": "train",
                "plot_summary": "A space epic.",
            },
            {
                "primary_title": "M2",
                "genres": "Action",
                "split": "train",
                "plot_summary": "Heist in Paris.",
            },
            {
                "primary_title": "M3",
                "genres": "Comedy",
                "split": "train",
                "plot_summary": "Chef opens bistro.",
            },
            {
                "primary_title": "M4",
                "genres": "Sci-Fi",
                "split": "train",
                "plot_summary": "Time loop lab.",
            },
            {
                "primary_title": "M5",
                "genres": "Horror",
                "split": "train",
                "plot_summary": "Haunted lighthouse.",
            },
            {
                "primary_title": "M6",
                "genres": "Crime",
                "split": "train",
                "plot_summary": "Detective cold case.",
            },
            {
                "primary_title": "M7",
                "genres": "Drama",
                "split": "val",
                "plot_summary": "Val 2024 story.",
            },
            {
                "primary_title": "M8",
                "genres": "Action",
                "split": "test",
                "plot_summary": "Test 2025 story.",
            },
        ]
    )


def seed_transformer_db(
    future_rating_2025: float = 9.5,
    *,
    reverse_insert_order: bool = False,
) -> duckdb.DuckDBPyConnection:
    """Seed an in-memory DuckDB instance covering train (<=2023), val (2024), test (2025)."""
    conn = duckdb.connect(":memory:")
    ensure_schema(conn)
    movies = [
        ("tt_tr1", "Space Dawn", "Space Dawn", 2018, 120, "Action,Sci-Fi"),
        ("tt_tr2", "Paris Heist", "Paris Heist", 2019, 105, "Crime,Thriller"),
        ("tt_tr3", "Bistro Chef", "Bistro Chef", 2020, 98, "Comedy,Drama"),
        ("tt_tr4", "Time Loop", "Time Loop", 2021, 112, "Mystery,Sci-Fi"),
        ("tt_tr5", "Dark Lighthouse", "Dark Lighthouse", 2022, 95, "Horror"),
        ("tt_tr6", "Cold Trail", "Cold Trail", 2023, 130, "Crime,Drama"),
        ("tt_noisy", "Tiny Short", "Tiny Short", 2022, 90, "Drama"),
        ("tt_val_2024", "Horizon 2024", "Horizon 2024", 2024, 140, "Drama,Sci-Fi"),
        ("tt_test_2025", "Future 2025", "Future 2025", 2025, 135, "Action"),
    ]
    ratings = [
        ("tt_tr1", "2024-01-01", 5.0, 200),
        ("tt_tr1", "2025-01-01", 8.2, 500),
        ("tt_tr2", "2025-01-01", 7.1, 300),
        ("tt_tr3", "2025-01-01", 8.0, 400),
        ("tt_tr4", "2025-01-01", 7.4, 250),
        ("tt_tr5", "2025-01-01", 6.5, 220),
        ("tt_tr6", "2025-01-01", 7.8, 350),
        ("tt_noisy", "2025-01-01", 9.9, 40),
        ("tt_val_2024", "2025-01-01", 7.6, 300),
        ("tt_test_2025", "2025-01-01", future_rating_2025, 400),
    ]
    credits = [
        ("tt_tr3", "nm_dir", 1, "director"),
        ("tt_tr3", "nm_a1", 2, "actor"),
        ("tt_tr3", "nm_dir", 3, "writer"),
        ("tt_val_2024", "nm_dir", 1, "director"),
        ("tt_val_2024", "nm_a1", 2, "actor"),
        ("tt_val_2024", "nm_a2", 3, "actress"),
        ("tt_val_2024", "nm_w1", 4, "writer"),
        ("tt_test_2025", "nm_dir", 1, "director"),
    ]
    people = [
        ("nm_dir", "Christopher Nolan", 1970, "writer,director,producer"),
        ("nm_w1", "Jonathan Nolan", 1976, "writer,producer"),
        ("nm_a1", "Cillian Murphy", 1976, "actor"),
        ("nm_a2", "Emily Blunt", 1983, "actress"),
    ]
    wikis = [
        (
            "tt_tr1",
            "Q1",
            "Space Dawn",
            "2018-05-01",
            1,
            "$50M",
            50e6,
            "USD",
            '["United States"]',
            '["A24"]',
            "Space mission.",
            "{}",
        ),
        (
            "tt_tr2",
            "Q2",
            "Paris Heist",
            "2019-06-01",
            2,
            "EUR 10M",
            None,
            None,
            '["France"]',
            '["Pathé","Gaumont"]',
            "Heist plot.",
            "{}",
        ),
        (
            "tt_tr3",
            "Q3",
            "Bistro Chef",
            "2020-07-01",
            3,
            None,
            None,
            None,
            '["France"]',
            '["StudioX"]',
            "Chef story.",
            "{}",
        ),
        (
            "tt_tr4",
            "Q4",
            "Time Loop",
            "2021-08-01",
            4,
            "$12M",
            12e6,
            "USD",
            '["United Kingdom"]',
            '["BBC"]',
            "Loop lab.",
            "{}",
        ),
        (
            "tt_tr5",
            "Q5",
            "Dark Lighthouse",
            "2022-09-01",
            5,
            None,
            None,
            None,
            '["Canada"]',
            "[]",
            None,
            "{}",
        ),
        (
            "tt_tr6",
            "Q6",
            "Cold Trail",
            "2023-10-01",
            6,
            "$25M",
            25e6,
            "USD",
            '["Germany"]',
            '["UFA"]',
            "Cold trail.",
            "{}",
        ),
        (
            "tt_val_2024",
            "Q7",
            "Horizon 2024",
            "2024-06-15",
            7,
            "$80M",
            None,
            None,
            '["United States"]',
            '["Warner Bros.","Syncopy"]',
            "Horizon plot.",
            "{}",
        ),
        (
            "tt_test_2025",
            "Q8",
            "Future 2025",
            "2025-05-01",
            8,
            "$90M",
            90e6,
            "USD",
            '["Japan"]',
            '["Toho"]',
            "Future plot.",
            "{}",
        ),
    ]
    if reverse_insert_order:
        movies = list(reversed(movies))
        ratings = list(reversed(ratings))
        credits = list(reversed(credits))
        people = list(reversed(people))
        wikis = list(reversed(wikis))

    conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
    conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)
    conn.executemany("INSERT INTO credits_raw VALUES (?, ?, ?, ?)", credits)
    conn.executemany("INSERT INTO people_raw VALUES (?, ?, ?, ?)", people)
    conn.executemany(
        "INSERT INTO wiki_revisions VALUES "
        "(?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, 'wikidata_wikipedia')",
        wikis,
    )
    return conn


def make_single_val_movie() -> dict[str, Any]:
    """Return the Raw Data Contract dict matching `tt_val_2024` in `seed_transformer_db`."""
    return {
        "tconst": "tt_val_2024",
        "title": "Horizon 2024",
        "primary_title": "Horizon 2024",
        "original_title": "Horizon 2024",
        "release_year": 2024,
        "runtime_minutes": 140,
        "genres": "Drama,Sci-Fi",
        "as_of_date": date(2024, 6, 15),
        "budget_raw": "$80M",
        "budget_amount": None,
        "budget_currency": None,
        "countries": ["United States"],
        "production_companies": ["Warner Bros.", "Syncopy"],
        "plot_summary": "Horizon plot.",
    }


def seed_synthetic_signal_db(
    n_train: int = 48,
    seed: int = 42,
) -> duckdb.DuckDBPyConnection:
    """Seed an in-memory DuckDB with clean learnable rating signal for smoke & behavioral checks."""
    rng = np.random.default_rng(seed)
    conn = duckdb.connect(":memory:")
    ensure_schema(conn)

    movies: list[tuple[Any, ...]] = []
    ratings: list[tuple[Any, ...]] = []
    credits: list[tuple[Any, ...]] = []
    wikis: list[tuple[Any, ...]] = []

    genre_choices = ["Drama", "Action", "Comedy", "Sci-Fi,Drama", "Horror", "Crime,Thriller"]
    country_choices = ["United States", "United Kingdom", "France", "Japan", "Canada"]

    for i in range(n_train):
        tconst = f"tt{1000000 + i}"
        year = 2016 + (i % 8)  # 2016..2023 -> train split
        month = 1 + (i % 12)
        runtime = int(rng.integers(75, 190))
        budget_m = float(rng.uniform(2.0, 200.0))
        budget_usd = round(budget_m * 1_000_000.0, 2)
        genres = genre_choices[i % len(genre_choices)]
        is_drama = 1.0 if "Drama" in genres else 0.0
        country = country_choices[i % len(country_choices)]
        n_companies = 1 + (i % 3)
        companies_json = "[" + ", ".join(f'"Studio_{i}_{j}"' for j in range(n_companies)) + "]"

        # Strong deterministic pre-release signal + tiny noise so models must overfit cleanly.
        rating = float(
            np.clip(
                3.2
                + 0.022 * runtime
                + 0.14 * np.log1p(budget_m)
                + 0.55 * is_drama
                + rng.normal(0.0, 0.08),
                1.5,
                9.5,
            )
        )
        director_id = f"nm_dir_{i % 10}"
        actor_id = f"nm_act_{i % 12}"

        movies.append((tconst, f"Synth Film {i}", f"Synth Film {i}", year, runtime, genres))
        ratings.append((tconst, "2025-01-01", round(rating, 3), 500 + i * 10))
        credits.append((tconst, director_id, 1, "director"))
        credits.append((tconst, actor_id, 2, "actor"))
        credits.append((tconst, director_id, 3, "writer"))
        wikis.append(
            (
                tconst,
                f"Q{1000 + i}",
                f"Synth Film {i}",
                f"{year}-{month:02d}-15",
                1000 + i,
                f"${budget_m:.1f}M",
                budget_usd,
                "USD",
                f'["{country}"]',
                companies_json,
                f"Synthetic plot {i} with runtime {runtime} and genre {genres}.",
                "{}",
            )
        )

    conn.executemany("INSERT INTO movies_raw VALUES (?, ?, ?, ?, ?, ?)", movies)
    conn.executemany("INSERT INTO rating_snapshots VALUES (?, CAST(? AS DATE), ?, ?)", ratings)
    conn.executemany("INSERT INTO credits_raw VALUES (?, ?, ?, ?)", credits)
    synth_people = [
        (f"nm_dir_{k}", f"Director {k}", 1965 + k * 2, "director,writer") for k in range(10)
    ] + [(f"nm_act_{k}", f"Actor {k}", 1975 + k, "actor") for k in range(12)]
    conn.executemany("INSERT INTO people_raw VALUES (?, ?, ?, ?)", synth_people)
    conn.executemany(
        "INSERT INTO wiki_revisions VALUES "
        "(?, ?, ?, CAST(? AS DATE), ?, ?, ?, ?, ?, ?, ?, ?, 'wikidata_wikipedia')",
        wikis,
    )
    return conn
