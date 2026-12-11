"""CLI Orchestrator for Calibrated Pilot Batch 0 & Resumable Automated Batch Scans.

Modes:
- `--pilot`: Runs calibrated Pilot Batch 0: ALL known ECLIPSE DR1 DSPL benchmarks (7 Gold +
  61 Silver + 8 ECLIPSE-tagged = 76) + stratified negative controls (single-plane rings, quads,
  disk deflectors, unsure/multi-galaxy lenses) + top novel priority lenses -> ~150 lenses total.
  Prints ROC-AUC and Recall metrics separating known Gold/Silver DSPLs from controls, builds
  `reports/` and `Candidates/` dossiers.
- `--batch-size N`: Resumable batch scan of the next `N` unscanned lenses in physics-priority
  order, with per-lens retry states, soft runtime guard (`--max-minutes`), text CSV shard write,
  top-250 `.npz` cache, and clean no-op exit once all 15,072 lenses are scored.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import time
from typing import Any

import numpy as np
import pandas as pd

from src.build_digest import build_digest
from src.config import CATALOG_COMPACT_CSV, NPZ_CACHE_DIR, RESULTS_DIR, SCORER_VERSION, SQLITE_DB_PATH
from src.db import (
    load_all_results,
    next_shard_name,
    query_df,
    rebuild_sqlite,
    write_batch_shard,
)
from src.dspl_scorer import score_lens_bundle
from src.fetch_euclid import HybridEuclidFetcher, load_compact_npz, save_compact_npz
from src.ingest_eclipse import ingest_eclipse_catalog
from src.sersic_subtract import subtract_deflector_bundle


def _score_one(row_dict: dict[str, Any], fetcher: HybridEuclidFetcher, cache_threshold: float) -> dict[str, Any]:
    uid = str(row_dict["unique_identifier"])
    tile_id = str(row_dict.get("tile_id") or "")
    prev_retries = int(row_dict.get("retry_count") or 0)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        bundle = load_compact_npz(uid, NPZ_CACHE_DIR)
        if bundle is None:
            bundle = fetcher.fetch(row_dict)
        subs = subtract_deflector_bundle(bundle, lens_meta=row_dict)
        sc_out = score_lens_bundle(bundle, subs, lens_meta=row_dict)
        feat = sc_out.features
        # Cache compact .npz (~60-120 KB) for known benchmarks & unvetoed/high-scoring novel candidates
        is_unvetoed = not str(feat.get("veto_reason") or "").strip()
        if is_unvetoed or float(feat.get("dspl_score") or 0.0) >= cache_threshold or row_dict.get("known_status") != "novel":
            save_compact_npz(bundle, NPZ_CACHE_DIR)
        return feat
    except Exception as exc:
        err = str(exc)[:240]
        is_edge = ("No cutout bands" in err and not row_dict.get("part_zip")) or prev_retries >= 2
        return {
            "unique_identifier": uid,
            "tile_id": tile_id,
            "status": "unavailable_edge" if is_edge else "failed_transient",
            "retry_count": prev_retries + 1,
            "data_source": "none",
            "scorer_version": SCORER_VERSION,
            "scored_at": now_iso,
            "dspl_score": None,
            "error_msg": err,
        }


def select_pilot_batch(db_path=SQLITE_DB_PATH, n_controls: int = 30, n_novel: int = 40) -> pd.DataFrame:
    """Build calibrated Pilot Batch 0: all known DR1/ECLIPSE DSPLs + stratified controls + top novel."""
    # 1. All unscanned known DSPL benchmarks (7 Gold + 61 Silver + 8 ECLIPSE-tagged = 76)
    known_df = query_df(
        "SELECT * FROM v_unscanned_queue WHERE known_status != 'novel' ORDER BY known_status, priority_score DESC",
        db_path=db_path,
    )
    # 2. Stratified negative controls: single-plane Grade A Success + low-n spiral disks + Multi Galaxy / Unsure
    ctrl_a = query_df(
        f"SELECT * FROM v_unscanned_queue WHERE known_status = 'novel' AND grade = 'A' "
        f"AND inspection_consensus_75 = 'Success' AND eclipse_dspl_votes = 0 AND lens_sersic_n >= 2.5 "
        f"ORDER BY unique_identifier LIMIT {n_controls // 2}",
        db_path=db_path,
    )
    ctrl_imp = query_df(
        f"SELECT * FROM v_unscanned_queue WHERE known_status = 'novel' "
        f"AND (lens_sersic_n < 1.8 OR inspection_consensus_75 IN ('Multi Galaxy Lens', 'Unsure If Lens')) "
        f"AND eclipse_dspl_votes = 0 AND part_zip != '' "
        f"ORDER BY unique_identifier LIMIT {n_controls - (n_controls // 2)}",
        db_path=db_path,
    )
    # 3. Top novel priority lenses (including highest lensing cross-section Grade A candidates!)
    novel_top = query_df(
        f"SELECT * FROM v_unscanned_queue WHERE known_status = 'novel' AND part_zip != '' "
        f"ORDER BY priority_score DESC LIMIT {n_novel}",
        db_path=db_path,
    )
    pilot = pd.concat([known_df, ctrl_a, ctrl_imp, novel_top], ignore_index=True)
    pilot = pilot.drop_duplicates(subset=["unique_identifier"]).reset_index(drop=True)
    return pilot


def compute_roc_auc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Compute exact Mann-Whitney U ROC-AUC without requiring scikit-learn."""
    if pos_scores.size == 0 or neg_scores.size == 0:
        return float("nan")
    gt = np.sum(pos_scores[:, None] > neg_scores[None, :])
    eq = np.sum(pos_scores[:, None] == neg_scores[None, :])
    return float((gt + 0.5 * eq) / (pos_scores.size * neg_scores.size))


def run_scan_batch(
    queue_df: pd.DataFrame,
    shard_name: str,
    workers: int = 4,
    max_minutes: float = 45.0,
    allow_esa_fallback: bool = True,
    cache_threshold: float = 35.0,
) -> list[dict[str, Any]]:
    if queue_df.empty:
        print("Queue is empty — all lenses completed! Exiting cleanly as no-op.")
        return []

    fetcher = HybridEuclidFetcher(allow_esa_fallback=allow_esa_fallback)
    # Pre-warm remote ZIP central directory indices once per unique part_zip (avoids race/duplicate downloads)
    unique_parts = sorted({str(p) for p in queue_df["part_zip"].dropna().unique() if str(p).strip()})
    print(f"Pre-warming ZIP central directories for {len(unique_parts)} ECLIPSE part(s)...")
    for pz in unique_parts:
        try:
            fetcher.zip_index.get_index(pz)
        except Exception as exc:
            print(f"  Warning: could not index {pz}: {exc}")

    t0 = time.monotonic()
    deadline = t0 + max_minutes * 60.0
    rows_in = [r.to_dict() for _, r in queue_df.iterrows()]
    results: list[dict[str, Any]] = []

    print(f"Scanning {len(rows_in)} lenses with {workers} workers -> shard `{shard_name}`...")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {}
        for idx, rdict in enumerate(rows_in):
            if time.monotonic() >= deadline:
                print(f"Soft runtime guard reached ({max_minutes:.1f} min); stopping submission at {idx}/{len(rows_in)}.")
                break
            fut = pool.submit(_score_one, rdict, fetcher, cache_threshold)
            futures[fut] = rdict["unique_identifier"]

        done_n = 0
        for fut in as_completed(futures):
            res = fut.result()
            results.append(res)
            done_n += 1
            if done_n % 25 == 0 or done_n == len(futures):
                dt = time.monotonic() - t0
                scored_ok = sum(1 for x in results if x.get("status") == "scored")
                print(f"  [{done_n}/{len(futures)}] ok={scored_ok} elapsed={dt:.1f}s ({done_n/max(dt,0.1):.2f} lens/s)")

    if results:
        shard_path = write_batch_shard(results, shard_name, results_dir=RESULTS_DIR)
        print(f"Wrote {len(results)} rows -> {shard_path}")
        rebuild_sqlite(db_path=SQLITE_DB_PATH)
    return results


def print_calibration_summary(db_path=SQLITE_DB_PATH) -> None:
    df = query_df("SELECT known_status, dspl_score, r1_arcsec, r2_arcsec, r_ratio, delta_color_vis_h, raytrace_gain, veto_reason FROM v_joined WHERE scan_status = 'scored'", db_path=db_path)
    if df.empty:
        return
    print("\n=== Benchmark Calibration Summary ===")
    for grp, sub in df.groupby("known_status"):
        sc = pd.to_numeric(sub["dspl_score"], errors="coerce").dropna()
        unv = sub[sub["veto_reason"].fillna("").astype(str).str.strip() == ""]
        print(
            f"  {grp:22s}: n={len(sc):4d}  unvetoed={len(unv):3d} ({100.0*len(unv)/max(len(sc),1):4.1f}%)  "
            f"median={sc.median():5.1f}  mean={sc.mean():5.1f}  max={sc.max():5.1f}"
        )
    gold = pd.to_numeric(df[df["known_status"] == "known_dr1_gold"]["dspl_score"], errors="coerce").dropna().to_numpy()
    silver = pd.to_numeric(df[df["known_status"] == "known_dr1_silver"]["dspl_score"], errors="coerce").dropna().to_numpy()
    novel = pd.to_numeric(df[df["known_status"] == "novel"]["dspl_score"], errors="coerce").dropna().to_numpy()
    if gold.size and novel.size:
        print(f"  ROC-AUC (Gold DR1 DSPL vs Novel):   {compute_roc_auc(gold, novel):.3f}")
    if silver.size and novel.size:
        print(f"  ROC-AUC (Silver DR1 DSPL vs Novel): {compute_roc_auc(silver, novel):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Pilot Batch 0 or resumable batch scan of Euclid DR1 ECLIPSE lenses.")
    parser.add_argument("--pilot", action="store_true", help="Run calibrated Pilot Batch 0 (benchmarks + controls + top novel).")
    parser.add_argument("--batch-size", type=int, default=500, help="Number of unscanned lenses per automated run.")
    parser.add_argument("--workers", type=int, default=4, help="Parallel HTTP Range / scoring workers.")
    parser.add_argument("--max-minutes", type=float, default=45.0, help="Soft runtime guard before committing partial batch.")
    parser.add_argument("--no-esa-fallback", action="store_true", help="Skip ESA TAP/cutout fallback for unmodeled tiles.")
    parser.add_argument("--skip-digest", action="store_true", help="Skip rebuilding HTML/MD digest and Candidates/ dossiers.")
    parser.add_argument("--skip-spectroscopy", action="store_true", help="Skip ESA DR1 TAP spectroscopy lookup in digest.")
    parser.add_argument("--candidate-min-score", type=float, default=45.0)
    args = parser.parse_args()

    if not CATALOG_COMPACT_CSV.exists():
        print("Catalog index missing; running Stage 1 ECLIPSE ingest first...")
        ingest_eclipse_catalog()
    else:
        rebuild_sqlite(db_path=SQLITE_DB_PATH)

    if args.pilot:
        queue = select_pilot_batch(db_path=SQLITE_DB_PATH, n_controls=30, n_novel=50)
        shard_name = "pilot_batch_0000.csv"
    else:
        queue = query_df(f"SELECT * FROM v_unscanned_queue LIMIT {int(args.batch_size)}", db_path=SQLITE_DB_PATH)
        shard_name = next_shard_name("batch", results_dir=RESULTS_DIR)

    if queue.empty:
        print("All 15,072 ECLIPSE lenses have been processed! Clean no-op exit.")
        return

    run_scan_batch(
        queue_df=queue,
        shard_name=shard_name,
        workers=args.workers,
        max_minutes=args.max_minutes,
        allow_esa_fallback=not args.no_esa_fallback,
    )
    print_calibration_summary(db_path=SQLITE_DB_PATH)

    if not args.skip_digest:
        summary = build_digest(
            top_n=30,
            candidate_min_score=args.candidate_min_score,
            max_candidates=15,
            skip_spectroscopy=args.skip_spectroscopy,
            allow_fetch_missing=True,
            db_path=SQLITE_DB_PATH,
        )
        print("Digest & Candidates/ update:", summary)


if __name__ == "__main__":
    main()
