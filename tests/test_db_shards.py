"""Tests for Git-friendly CSV shard persistence and deterministic SQLite materialization."""

from __future__ import annotations

import pandas as pd

from src.db import (
    load_all_results,
    load_stage4_verdicts,
    next_shard_name,
    query_df,
    rebuild_sqlite,
    save_stage4_verdicts,
    write_batch_shard,
)


def test_csv_shards_dedup_and_sqlite_rebuild(tmp_path):
    res_dir = tmp_path / "results"
    cat_csv = tmp_path / "eclipse_index.csv"
    known_csv = tmp_path / "known_dspls.csv"
    spec_csv = tmp_path / "spectroscopy_cache.csv"
    s4_csv = tmp_path / "stage4_verdicts.csv"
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

    rebuild_sqlite(catalog_csv=cat_csv, known_csv=known_csv, results_dir=res_dir, spectro_csv=spec_csv, stage4_csv=s4_csv, db_path=db_path)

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


def test_stage4_verdicts_pin_survivors_and_quarantine_impostors(tmp_path):
    res_dir = tmp_path / "results"
    cat_csv = tmp_path / "eclipse_index.csv"
    known_csv = tmp_path / "known_dspls.csv"
    spec_csv = tmp_path / "spectroscopy_cache.csv"
    s4_csv = tmp_path / "stage4_verdicts.csv"
    db_path = tmp_path / "dspl_watch.db"

    pd.DataFrame(
        [
            {"unique_identifier": "L_UNREV", "tile_id": "T1", "part_zip": "", "ra_deg": 10.0, "dec_deg": -20.0, "grade": "A", "known_status": "novel", "priority_score": 150.0},
            {"unique_identifier": "L_IMP", "tile_id": "T2", "part_zip": "", "ra_deg": 11.0, "dec_deg": -21.0, "grade": "A", "known_status": "novel", "priority_score": 140.0},
            {"unique_identifier": "L_SURV", "tile_id": "T3", "part_zip": "", "ra_deg": 12.0, "dec_deg": -22.0, "grade": "A", "known_status": "novel", "priority_score": 130.0},
        ]
    ).to_csv(cat_csv, index=False)
    pd.DataFrame(columns=["source_catalog", "tier", "name", "ra_deg", "dec_deg"]).to_csv(known_csv, index=False)
    write_batch_shard(
        [
            {"unique_identifier": "L_UNREV", "tile_id": "T1", "status": "scored", "retry_count": 0, "scored_at": "2026-12-11T00:00:00Z", "dspl_score": 88.0, "veto_reason": ""},
            {"unique_identifier": "L_IMP", "tile_id": "T2", "status": "scored", "retry_count": 0, "scored_at": "2026-12-11T00:00:00Z", "dspl_score": 92.0, "veto_reason": ""},
            {"unique_identifier": "L_SURV", "tile_id": "T3", "status": "scored", "retry_count": 0, "scored_at": "2026-12-11T00:00:00Z", "dspl_score": 76.5, "veto_reason": ""},
        ],
        "batch_0001.csv",
        results_dir=res_dir,
    )
    save_stage4_verdicts(
        pd.DataFrame(
            [
                {"unique_identifier": "L_IMP", "verdict": "REJECT_IMPOSTOR", "primary_failure_mode": "single_band_artifact", "band_consistency": "single_band_only", "confidence": 0.96, "session_id": "review_1", "reviewed_at": "2026-12-11T01:00:00Z", "reasoning": "Detector scar"},
                {"unique_identifier": "L_SURV", "verdict": "SURVIVES_POSSIBLE", "primary_failure_mode": "none", "band_consistency": "both_rings_multiband", "confidence": 0.65, "session_id": "review_1", "reviewed_at": "2026-12-11T01:00:00Z", "reasoning": "Plausible R1/R2"},
            ]
        ),
        s4_csv,
    )
    loaded = load_stage4_verdicts(s4_csv)
    assert len(loaded) == 2

    rebuild_sqlite(catalog_csv=cat_csv, known_csv=known_csv, results_dir=res_dir, spectro_csv=spec_csv, stage4_csv=s4_csv, db_path=db_path)

    # Survivor pinned FIRST despite lower auto score; impostor excluded; none re-queued
    lb = query_df("SELECT unique_identifier, stage4_verdict FROM v_novel_leaderboard", db_path=db_path)
    assert list(lb["unique_identifier"]) == ["L_SURV", "L_UNREV"]
    imp = query_df("SELECT unique_identifier, stage4_failure_mode FROM v_stage4_impostors", db_path=db_path)
    assert list(imp["unique_identifier"]) == ["L_IMP"]
    q = query_df("SELECT unique_identifier FROM v_unscanned_queue", db_path=db_path)
    assert list(q["unique_identifier"]) == []
