"""Tier 3 ML Invariants: Determinism, Row-Order Invariance & Pipeline Idempotency."""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from movierating.ingestion.imdb_tsv import ingest_imdb_to_db
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import seed_transformer_db, write_tsv_gz

pytestmark = pytest.mark.ml_invariant


def test_ingest_imdb_to_db_filters_movies_and_exports_sample(tmp_path: Path) -> None:
    """[DET-01][Ingestion-Idempotency] Re-ingesting IMDb TSVs on same date produces zero dupes."""
    raw_dir = tmp_path / "raw"
    sample_dir = tmp_path / "sample"
    raw_dir.mkdir(parents=True)

    write_tsv_gz(
        raw_dir / "title.basics.tsv.gz",
        [
            (
                "tconst\ttitleType\tprimaryTitle\toriginalTitle\tisAdult"
                "\tstartYear\tendYear\truntimeMinutes\tgenres"
            ),
            (
                'tt15398776\tmovie\tOppenheimer "IMAX"\tOppenheimer'
                "\t0\t2023\t\\N\t180\tBiography,Drama"
            ),
            "tt0499549\tmovie\tAvatar\tAvatar\t0\t2009\t\\N\t162\tAction,Adventure",
            "tt9999991\tmovie\tAdult Movie\tAdult Movie\t1\t2023\t\\N\t90\tDrama",
            "tt9999992\ttvSeries\tSome Show\tSome Show\t0\t2023\t\\N\t45\tDrama",
            "tt9999993\tmovie\tNo Runtime Movie\tNo Runtime Movie\t0\t2024\t\\N\t\\N\tComedy",
        ],
    )
    write_tsv_gz(
        raw_dir / "title.ratings.tsv.gz",
        [
            "tconst\taverageRating\tnumVotes",
            "tt15398776\t8.3\t750000",
            "tt0499549\t7.9\t1400000",
            "tt9999993\t6.5\t120",
        ],
    )
    write_tsv_gz(
        raw_dir / "title.principals.tsv.gz",
        [
            "tconst\tordering\tnconst\tcategory\tjob\tcharacters",
            "tt15398776\t1\tnm0634240\tdirector\t\\N\t\\N",
            'tt15398776\t2\tnm0614165\tactor\t\\N\t["J. Robert Oppenheimer"]',
            "tt15398776\t3\tnm0000001\tcomposer\t\\N\t\\N",
            "tt0499549\t1\tnm0000116\tdirector\t\\N\t\\N",
        ],
    )
    write_tsv_gz(
        raw_dir / "name.basics.tsv.gz",
        [
            "nconst\tprimaryName\tbirthYear\tdeathYear\tprimaryProfession\tknownForTitles",
            "nm0634240\tChristopher Nolan\t1970\t\\N\twriter,director,producer\ttt15398776",
            "nm0614165\tCillian Murphy\t1976\t\\N\tactor\ttt15398776",
            "nm0000001\tFiltered Composer\t1980\t\\N\tcomposer\ttt15398776",
            "nm0000116\tJames Cameron\t1954\t\\N\tdirector\ttt0499549",
        ],
    )

    conn = duckdb.connect(":memory:")
    try:
        snap1 = date(2026, 12, 1)
        counts1 = ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=1,
            snapshot_date=snap1,
            sample_dir=sample_dir,
        )
        counts2 = ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=1,
            snapshot_date=snap1,
            sample_dir=sample_dir,
        )
        snap2 = date(2026, 12, 8)
        ingest_imdb_to_db(
            raw_dir=raw_dir,
            db_conn=conn,
            min_year=2015,
            export_sample=None,
            snapshot_date=snap2,
        )

        assert counts1 == counts2
        assert counts2 == {
            "movies_raw": 2,
            "people_raw": 2,
            "credits_raw": 2,
            "rating_snapshots": 2,
            "sample_exported": 1,
        }
        total_snapshots = conn.execute("SELECT COUNT(*) FROM rating_snapshots").fetchone()[0]
        assert total_snapshots == 4

        sample_file = sample_dir / "sample_1.parquet"
        assert sample_file.is_file()
        sample_rows = conn.execute(
            f"SELECT tconst, primary_title, num_votes FROM read_parquet('{sample_file.as_posix()}')"
        ).fetchall()
        assert sample_rows == [("tt15398776", 'Oppenheimer "IMAX"', 750000)]
    finally:
        conn.close()


def test_transformer_fit_transform_batch_is_deterministic_and_idempotent(tmp_path: Path) -> None:
    """[DET-03][EndToEnd-Determinism-Idempotency] Repeated & row-reversed runs match bit-for-bit."""
    conn_fwd = seed_transformer_db(reverse_insert_order=False)
    conn_rev = seed_transformer_db(reverse_insert_order=True)
    try:
        t_same = FeatureTransformer(
            processed_dir=tmp_path / "same_run" / "processed",
            models_dir=tmp_path / "same_run" / "models",
            reports_dir=tmp_path / "same_run" / "reports",
        )
        run_1 = t_same.fit_transform_batch(conn_fwd)
        run_2 = t_same.fit_transform_batch(conn_fwd)
        pd.testing.assert_frame_equal(run_1, run_2)

        t_rev = FeatureTransformer(
            processed_dir=tmp_path / "rev_run" / "processed",
            models_dir=tmp_path / "rev_run" / "models",
            reports_dir=tmp_path / "rev_run" / "reports",
        )
        run_rev = t_rev.fit_transform_batch(conn_rev)

        pd.testing.assert_frame_equal(
            run_1.sort_values("tconst").reset_index(drop=True),
            run_rev.sort_values("tconst").reset_index(drop=True),
        )
    finally:
        conn_fwd.close()
        conn_rev.close()
