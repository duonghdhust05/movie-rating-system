"""Unit + Integration Tests for ADR-0001 Source #4 (IMDb title.akas Bronze + FeatureBlock)."""

import gzip
from datetime import date
from pathlib import Path

import httpx
import numpy as np
import pandas as pd
import pytest

from movierating.ingestion.imdb_akas import (
    IMDB_AKAS_SOURCE_NAME,
    download_imdb_akas,
    ingest_imdb_akas_to_bronze,
)
from movierating.preparation.akas_features import (
    AKAS_CLEAN_OUTPUT_COLUMNS,
    AKAS_COUNT_PROXY_COLUMNS,
    AKAS_OUTPUT_COLUMNS,
    ImdbAkasFeatureBlock,
)
from movierating.preparation.cohort import extract_feature_matrix
from movierating.preparation.transformer import FeatureTransformer
from tests.conftest import (
    FakePlotEncoder,
    make_single_val_movie,
    seed_transformer_db,
    write_tsv_gz,
)

pytestmark = pytest.mark.unit


def test_download_imdb_akas_streams_and_skips_existing(tmp_path: Path) -> None:
    hits = {"count": 0}

    def handler(_request: httpx.Request) -> httpx.Response:
        hits["count"] += 1
        return httpx.Response(200, content=gzip.compress(b"titleId\tordering\ttitle\n"))

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        p1 = download_imdb_akas(tmp_path, client=client)
        p2 = download_imdb_akas(tmp_path, client=client)

    assert p1 == p2
    assert p1.is_file()
    assert hits["count"] == 1


def test_imdb_akas_bronze_ingestion_and_feature_block_batch_single_parity(tmp_path: Path) -> None:
    """[ADR-0001][Source4-E2E] Default block excludes count proxies; ablation mode includes all."""
    akas_path = tmp_path / "title.akas.tsv.gz"
    write_tsv_gz(
        akas_path,
        [
            "titleId\tordering\ttitle\tregion\tlanguage\ttypes\tattributes\tisOriginalTitle",
            "tt_val_2024\t1\tHorizon 2024\tUS\ten\timdbDisplay\t\\N\t0",
            "tt_val_2024\t2\tHorizon UK\tGB\ten\tfestival\t\\N\t0",
            "tt_val_2024\t3\tHorizon FR\tFR\tfr\timdbDisplay\t\\N\t0",
            "tt_tr1\t1\tSpace Dawn\tUS\ten\toriginal\t\\N\t1",
            "tt_tr1\t2\tSpace Dawn JP\tJP\tja\timdbDisplay\t\\N\t0",
            "tt_unknown_movie\t1\tIgnored\tUS\ten\toriginal\t\\N\t1",
        ],
    )

    conn = seed_transformer_db()
    try:
        counts1 = ingest_imdb_akas_to_bronze(akas_path, conn, snapshot_date=date(2026, 12, 5))
        counts2 = ingest_imdb_akas_to_bronze(akas_path, conn, snapshot_date=date(2026, 12, 5))
        assert counts1 == counts2
        assert counts1["imdb_akas_bronze_rows"] == 2

        # Verify honest temporal metadata in Bronze table (supports_as_of MUST be False)
        bronze_rows = conn.execute(
            """
            SELECT source_name, tconst_hint, supports_as_of
            FROM source_enrichment_raw
            WHERE source_name = ?
            ORDER BY tconst_hint
            """,
            [IMDB_AKAS_SOURCE_NAME],
        ).fetchall()
        assert bronze_rows == [
            ("imdb_akas", "tt_tr1", False),
            ("imdb_akas", "tt_val_2024", False),
        ]

        # 1) Default fail-closed mode: only clean geo/festival flags (no count proxies)
        safe_block = ImdbAkasFeatureBlock.from_db(conn)
        t_safe = FeatureTransformer(
            processed_dir=tmp_path / "safe_p",
            models_dir=tmp_path / "safe_m",
            reports_dir=tmp_path / "safe_r",
            n_pca_components=4,
            encoder=FakePlotEncoder(),
            extra_blocks=[safe_block],
        )
        safe_batch = t_safe.fit_transform_batch(conn)
        safe_single = t_safe.transform_single_movie(make_single_val_movie(), conn)
        safe_x = extract_feature_matrix(safe_batch)

        for col in AKAS_CLEAN_OUTPUT_COLUMNS:
            assert col in safe_x.columns
            assert col in safe_single.columns
        for proxy_col in AKAS_COUNT_PROXY_COLUMNS:
            assert proxy_col not in safe_x.columns

        val_row_safe = safe_x.loc[safe_batch["tconst"] == "tt_val_2024"].reset_index(drop=True)
        assert val_row_safe.loc[0, "akas_has_us"] == 1.0
        assert val_row_safe.loc[0, "akas_has_gb"] == 1.0
        assert val_row_safe.loc[0, "akas_has_fr"] == 1.0
        assert val_row_safe.loc[0, "akas_has_festival"] == 1.0
        assert val_row_safe.loc[0, "is_akas_missing"] == 0.0

        # Missing movie in AKAs preserves NaN + is_akas_missing=1 (no silent fillna(0))
        missing_row = safe_x.loc[safe_batch["tconst"] == "tt_tr2"].iloc[0]
        assert missing_row["is_akas_missing"] == 1.0
        assert np.isnan(missing_row["akas_has_festival"])

        # Zero train-serving skew between batch and single inference
        pd.testing.assert_frame_equal(
            safe_single.reset_index(drop=True),
            val_row_safe,
            check_exact=False,
            atol=1e-12,
        )

        # 2) Explicit ablation mode (include_count_features=True) exposes count columns too
        full_block = ImdbAkasFeatureBlock.from_db(conn, include_count_features=True)
        full_out = full_block.transform(pd.DataFrame([{"tconst": "tt_val_2024"}]))
        assert list(full_out.columns) == list(AKAS_OUTPUT_COLUMNS)
        assert full_out.loc[0, "akas_num_titles"] == 3.0
        assert full_out.loc[0, "akas_num_regions"] == 3.0
        assert full_out.loc[0, "akas_num_languages"] == 2.0
    finally:
        conn.close()
