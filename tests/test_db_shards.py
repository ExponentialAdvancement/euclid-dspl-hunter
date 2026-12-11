"""Tests for Git-friendly CSV shard persistence and deterministic SQLite materialization."""

from __future__ import annotations

import pandas as pd

from src.db import (
    load_all_results,
    next_shard_name,
    query_df,
    rebuild_sqlite,
    write_batch_shard,
)


def test_csv_shards_dedup_and_sqlite_rebuild(tmp_path):
    res_dir = tmp_path / "results"
    cat_csv = tmp_path / "eclipse_index.csv"
    known_csv = tmp_path / "known_dspls.csv"
    spec_csv = tmp_path / "spectroscopy_cache.csv"
    db_path = tmp_path / "dspl_watch.db"

    pd.DataFrame(
        [
            {"unique_identifier": "L001", "tile_id": "T1", "part_zip": "p1.zip", "ra_deg": 10.0, "dec_deg": -20.0, "grade": "A", "known_status": "novel", "priority_score": 150.0},
            {"unique_identifier": "L002", "tile_id": "T2", "part_zip": "p1.zip", "ra_deg": 11.0, "dec_deg": -21.0, "grade": "A", "known_status": "known_dr1_gold", "priority_score": 140.0},
            {"unique_identifier": "L003", "tile_id": "T3", "part_zip": "p1.zip", "ra_deg": 12.0, "dec_deg": -22.0, "grade": "B", "known_status": "novel", "priority_score": 90.0},
        ]
    ).to_csv(cat_csv, index=False)
    pd.DataFrame(
        [{"source_catalog": "arxiv_2611_20166", "tier": "known_dr1_gold", "name": "GoldTest", "ra_deg": 11.0, "dec_deg": -21.0}]
    ).to_csv(known_csv, index=False)

    assert next_shard_name("batch", res_dir) == "batch_0001.csv"
    write_batch_shard(
        [
            {"unique_identifier": "L001", "tile_id": "T1", "status": "failed_transient", "retry_count": 1, "scored_at": "2026-12-10T00:00:00Z", "dspl_score": None},
            {"unique_identifier": "L002", "tile_id": "T2", "status": "scored", "retry_count": 0, "scored_at": "2026-12-10T00:00:00Z", "dspl_score": 78.5},
        ],
        "batch_0001.csv",
        results_dir=res_dir,
    )
    assert next_shard_name("batch", res_dir) == "batch_0002.csv"
    # Retry L001 succeeds unvetoed, plus L003 scored but vetoed -> must be excluded from v_novel_leaderboard
    write_batch_shard(
        [
            {"unique_identifier": "L001", "tile_id": "T1", "status": "scored", "retry_count": 0, "scored_at": "2026-12-10T02:00:00Z", "dspl_score": 61.2, "veto_reason": ""},
            {"unique_identifier": "L003", "tile_id": "T3", "status": "scored", "retry_count": 0, "scored_at": "2026-12-10T02:00:00Z", "dspl_score": 21.0, "veto_reason": "high_core_residual"},
        ],
        "batch_0002.csv",
        results_dir=res_dir,
    )

    merged = load_all_results(res_dir)
    assert len(merged) == 3
    assert float(merged.loc[merged["unique_identifier"] == "L001", "dspl_score"].iloc[0]) == 61.2

    rebuild_sqlite(catalog_csv=cat_csv, known_csv=known_csv, results_dir=res_dir, spectro_csv=spec_csv, db_path=db_path)

    # Leaderboard must exclude BOTH known_dr1_gold (L002) AND vetoed novel (L003)!
    lb = query_df("SELECT unique_identifier, dspl_score FROM v_novel_leaderboard", db_path=db_path)
    assert list(lb["unique_identifier"]) == ["L001"]

    # Unscanned queue must be empty now
    q = query_df("SELECT unique_identifier FROM v_unscanned_queue", db_path=db_path)
    assert list(q["unique_identifier"]) == []

    # Benchmark recall view sees L002
    br = query_df("SELECT * FROM v_benchmark_recall WHERE known_status = 'known_dr1_gold'", db_path=db_path)
    assert int(br["n_scored"].iloc[0]) == 1
    assert float(br["max_score"].iloc[0]) == 78.5
