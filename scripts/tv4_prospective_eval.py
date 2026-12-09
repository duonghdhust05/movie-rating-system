"""TV4-6: Prospective Live Evaluation (2026+) tu bang predictions + rating_snapshots.

Quy trinh thuc te:
  1. TV5 chay API that (USE_MOCK=false) va du doan 10-20 phim 2026 -> bang `predictions`.
  2. TV1 chay `uv run python -m movierating.ingestion.snapshot_job` -> `rating_snapshots`.
  3. Chay script nay (tat API truoc neu DuckDB dang bi khoa):
     uv run python scripts/tv4_prospective_eval.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb

from movierating.evaluation.prospective import (
    evaluate_prospective_predictions,
    summarize_prospective,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/processed/movierating.duckdb"))
    parser.add_argument("--min-num-votes", type=int, default=None)
    parser.add_argument("--reports-dir", type=Path, default=Path("docs/reports"))
    args = parser.parse_args()

    if not args.db.is_file():
        raise SystemExit(f"Khong tim thay DuckDB: {args.db}")
    conn = duckdb.connect(str(args.db), read_only=True)
    try:
        tables = {row[0] for row in conn.execute("SHOW TABLES").fetchall()}
        missing = {"predictions", "rating_snapshots"} - tables
        if missing:
            raise SystemExit(f"DuckDB thieu bang {sorted(missing)}: TV5/TV1 chua chay API/job.")
        n_pred = conn.execute("SELECT COUNT(*), COUNT(DISTINCT tconst) FROM predictions").fetchone()
        df = evaluate_prospective_predictions(conn, args.min_num_votes)
    finally:
        conn.close()

    summary = {
        "predictions_rows": int(n_pred[0]),
        "predictions_distinct_tconst": int(n_pred[1]),
        **summarize_prospective(df),
    }
    args.reports_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.reports_dir / "prospective_eval_2026.csv", index=False)
    (args.reports_dir / "prospective_summary_2026.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(df.to_string(index=False) if not df.empty else "Chua co phim nao du dieu kien cham.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
