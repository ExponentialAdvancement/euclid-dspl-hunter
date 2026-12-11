"""Positive / Negative Calibration Benchmark for DSPL Scorer (v1.2).

Pulls and scores 10 known true DSPLs from `data/known_dspls.csv` (arXiv:2611.20166 Gold/Silver,
bypassing the known-DSPL leaderboard exclusion strictly inside this calibration harness) alongside
the 8 visually audited false positives from the v1.1 pilot:
  EUCL-DR1-L000034, EUCL-DR1-L020291, EUCL-DR1-L015496, EUCL-DR1-L009866,
  EUCL-DR1-L000028, EUCL-DR1-L000030, EUCL-DR1-L011426, EUCL-DR1-L002309.

Success criterion:
  - All 8 rejected pilot false positives are cleanly vetoed (non-empty `veto_reason`, score < 25.0).
  - Majority (>= 6/10) of the 10 known true DSPLs survive unvetoed with clearly higher scores.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import CATALOG_COMPACT_CSV, KNOWN_DSPLS_CSV, NPZ_CACHE_DIR, SCORER_VERSION
from src.dspl_scorer import score_lens_bundle
from src.fetch_euclid import HybridEuclidFetcher, load_compact_npz, save_compact_npz
from src.known_dspls import load_known_dspls
from src.run_batch import compute_roc_auc
from src.sersic_subtract import subtract_deflector_bundle

REJECTED_PILOT_FPS: list[str] = [
    "EUCL-DR1-L000034",
    "EUCL-DR1-L020291",
    "EUCL-DR1-L015496",
    "EUCL-DR1-L009866",
    "EUCL-DR1-L000028",
    "EUCL-DR1-L000030",
    "EUCL-DR1-L011426",
    "EUCL-DR1-L002309",
]

# 10 representative true arXiv:2611.20166 DSPLs matched in ECLIPSE (Gold + high-grade Silver)
CALIBRATION_KNOWN_DSPLS: list[str] = [
    # Gold DR1 DSPLs from arXiv:2611.20166
    "EUCL-DR1-L017171",
    "EUCL-DR1-L013535",
    "EUCL-DR1-L002250",
    "EUCL-DR1-L017818",
    # Grade-A / B Silver DR1 DSPLs from arXiv:2611.20166
    "EUCL-DR1-L001805",
    "EUCL-DR1-L014784",
    "EUCL-DR1-L017292",
    "EUCL-DR1-L017894",
    "EUCL-DR1-L017900",
    "EUCL-DR1-L021783",
]


def _score_uid_list(
    uids: list[str],
    cat_df: pd.DataFrame,
    group_label: str,
    allow_fetch: bool = True,
) -> pd.DataFrame:
    fetcher = HybridEuclidFetcher(allow_esa_fallback=True) if allow_fetch else None
    cat_idx = cat_df.set_index("unique_identifier")
    rows = []
    for uid in uids:
        if uid not in cat_idx.index:
            raise KeyError(f"{uid} not found in {CATALOG_COMPACT_CSV}")
        meta = cat_idx.loc[uid].to_dict()
        meta["unique_identifier"] = uid
        bundle = load_compact_npz(uid, NPZ_CACHE_DIR)
        if bundle is None:
            if fetcher is None:
                raise RuntimeError(f"Missing cached cutout for {uid}; re-run without --offline.")
            bundle = fetcher.fetch(meta)
            save_compact_npz(bundle, NPZ_CACHE_DIR)
        subs = subtract_deflector_bundle(bundle, lens_meta=meta)
        sc_out = score_lens_bundle(bundle, subs, lens_meta=meta)
        feat = dict(sc_out.features)
        feat["calib_group"] = group_label
        feat["known_status"] = meta.get("known_status", "")
        feat["grade"] = meta.get("grade", "")
        feat["mass_q"] = meta.get("mass_q")
        feat["theta_e"] = meta.get("theta_e")
        rows.append(feat)
    return pd.DataFrame(rows)


def _fmt(v, fmt=".2f"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "  —  "
    return format(float(v), fmt)


def print_calibration_table(df: pd.DataFrame, title: str) -> None:
    print(f"\n=== {title} ===")
    hdr = (
        f"{'UID':16s} {'Tier':16s} {'Score':>6s} {'R1/R2':>9s} {'Ratio':>5s} "
        f"{'dCol':>5s} {'T1/T2':>11s} {'Az1/2':>9s} {'Sec1/2':>9s} "
        f"{'RTg':>5s} {'chi2':>6s} {'Cmp':>3s} {'Circ':>4s}  {'Veto Reason'}"
    )
    print(hdr)
    print("-" * len(hdr))
    for _, r in df.iterrows():
        r12 = f"{_fmt(r['r1_arcsec'],'.1f')}/{_fmt(r['r2_arcsec'],'.1f')}" if r.get("r2_arcsec") else "single   "
        t12 = f"{_fmt(r['tangential_r1'],'+.2f')}/{_fmt(r['tangential_r2'],'+.2f')}"
        az12 = f"{int(r.get('az_cov_r1_deg') or 0):3d}/{int(r.get('az_cov_r2_deg') or 0):3d}"
        s12 = f"{_fmt(r.get('sec_snr_r1'),'.1f')}/{_fmt(r.get('sec_snr_r2'),'.1f')}"
        veto = str(r.get("veto_reason") or "").strip() or "PASS (UNVETOED)"
        print(
            f"{r['unique_identifier']:16s} {str(r['known_status']):16s} "
            f"{float(r['dspl_score']):6.1f} {r12:>9s} {_fmt(r.get('r_ratio'),'.2f'):>5s} "
            f"{_fmt(r.get('delta_color_vis_h'),'.2f'):>5s} {t12:>11s} {az12:>9s} {s12:>9s} "
            f"{_fmt(r.get('raytrace_gain'),'.2f'):>5s} {_fmt(r.get('central_chi2_red'),'.1f'):>6s} "
            f"{int(r.get('n_companions_masked') or 0):3d} {int(r.get('circ_dual_peaks') or 0):4d}  {veto}"
        )


def run_calibration(offline: bool = False, include_all_gold: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
    known_recs = load_known_dspls(KNOWN_DSPLS_CSV)
    assert any(r.source_catalog == "arxiv_2611_20166" for r in known_recs), "known_dspls.csv missing arXiv:2611.20166!"
    cat_df = pd.read_csv(CATALOG_COMPACT_CSV, dtype={"unique_identifier": str, "tile_id": str, "part_zip": str})

    pos_uids = list(CALIBRATION_KNOWN_DSPLS)
    if include_all_gold:
        all_gold = list(cat_df[cat_df["known_status"] == "known_dr1_gold"]["unique_identifier"])
        for g in all_gold:
            if g not in pos_uids:
                pos_uids.insert(0, g)

    pos_df = _score_uid_list(pos_uids, cat_df, "known_dspl_positive", allow_fetch=not offline)
    neg_df = _score_uid_list(REJECTED_PILOT_FPS, cat_df, "rejected_pilot_fp", allow_fetch=not offline)

    print(f"Scorer Calibration Benchmark — version {SCORER_VERSION}")
    print_calibration_table(pos_df.sort_values("dspl_score", ascending=False), f"POSITIVE BENCHMARK: {len(pos_df)} Known arXiv:2611.20166 DSPLs")
    print_calibration_table(neg_df.sort_values("dspl_score", ascending=False), f"NEGATIVE BENCHMARK: {len(neg_df)} Rejected Pilot False Positives")

    pos_pass = pos_df[pos_df["veto_reason"].fillna("").str.strip() == ""]
    neg_vetoed = neg_df[(neg_df["veto_reason"].fillna("").str.strip() != "") & (neg_df["dspl_score"] < 25.0)]
    auc = compute_roc_auc(pos_df["dspl_score"].to_numpy(dtype=float), neg_df["dspl_score"].to_numpy(dtype=float))

    print("\n=== CALIBRATION VERDICT ===")
    print(f"  Known DSPLs surviving unvetoed:  {len(pos_pass)} / {len(pos_df)}  (mean score all={pos_df['dspl_score'].mean():.1f}, unvetoed={pos_pass['dspl_score'].mean() if len(pos_pass) else 0.0:.1f})")
    print(f"  Rejected FPs vetoed & < 25.0:    {len(neg_vetoed)} / {len(neg_df)}  (max FP score={neg_df['dspl_score'].max():.1f}, mean FP score={neg_df['dspl_score'].mean():.1f})")
    print(f"  Calibration ROC-AUC (Pos vs FP): {auc:.3f}")

    ok = (len(neg_vetoed) == len(neg_df)) and (len(pos_pass) >= (len(pos_df) // 2 + 1)) and (
        (pos_pass["dspl_score"].min() if len(pos_pass) else 0.0) > neg_df["dspl_score"].max() + 20.0
    )
    print(f"  SUCCESS CRITERION:               {'PASS' if ok else 'FAIL'}")
    return pos_df, neg_df, ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Run v1.2 positive/negative DSPL calibration benchmark.")
    parser.add_argument("--offline", action="store_true", help="Use only local .npz cache (no network fetch).")
    parser.add_argument("--all-gold", action="store_true", help="Also include all 7 ECLIPSE Gold DR1 DSPLs.")
    args = parser.parse_args()

    _, _, ok = run_calibration(offline=args.offline, include_all_gold=args.all_gold)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
