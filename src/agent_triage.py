"""Stage 4 (LOCAL / MANUAL ONLY): Hostile Skeptic Review Staging (`data/agent_bundles/`).

NEVER invoked by GitHub Actions (zero LLM tokens during automated scanning).
When triggered manually, stages the top 25-40 cumulative novel finalists interleaved with
blinded known Gold DR1 DSPLs and blinded negative impostor controls into isolated bundles,
complete with 6-panel diagnostics, structured `evidence.json`, and a 5-hypothesis hostile
falsification checklist. A sealed `answer_key.json` lets the researcher measure skeptic
calibration (precision/recall) after review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_digest import render_6panel_diagnostic
from src.config import AGENT_BUNDLES_DIR, NPZ_CACHE_DIR, REPORTS_ASSETS_DIR, SQLITE_DB_PATH
from src.db import query_df, rebuild_sqlite
from src.dspl_scorer import score_lens_bundle
from src.fetch_euclid import HybridEuclidFetcher, load_compact_npz, save_compact_npz
from src.sersic_subtract import subtract_deflector_bundle

SKEPTIC_INSTRUCTIONS = """# Hostile Skeptic Falsification Protocol — Euclid DR1 DSPL Review

You are acting as an **independent hostile skeptic** reviewing a blinded Euclid DR1 candidate
(`{blind_id}`). Your primary goal is to **DEBUNK** false positives before any candidate is
claimed as an undiscovered double-source-plane lens (DSPL).

Inspect `diagnostic_6panel.png` and `evidence.json`, and explicitly test ALL FIVE falsification
hypotheses below:

1. **H1 — Elliptical Single-Plane Ring / Quad ($\\lambda^* \\approx 1$):**
   Could both apparent radii belong to a single source plane around an elliptical / sheared mass
   distribution (check Panel 3 ellipses, Panel 5 single-plane residual, and `raytrace_lambda_best`)?
2. **H2 — Asymmetric Single-Plane Double ($r_\\pm = \\theta_E \\pm \\beta_s$):**
   Are the inner and outer detections merely two compact achromatic images separated by ~180°
   whose midpoint lies near $\\theta_E$ (`double_impostor_pen`, `delta_color_vis_h`)?
3. **H3 — Spiral Arms, Dust Lane, or Star-Forming Ring:**
   Does the central deflector look like a disk/spiral (check `lens_sersic_n`, Panel 1 RGB, and
   diagonal streaks in Panel 6 polar unwrap)?
4. **H4 — Unlensed Chance Interloper / Foreground Satellite / Neighbor Star:**
   Is one of the detections a compact round galaxy or star without tangential stretching, curvature,
   or a plausible counter-image?
5. **H5 — Deflector Subtraction or PSF-Mismatch Artifact:**
   Is the inner feature a symmetric core subtraction ring (`central_chi2_red`) or PSF-blurring
   color artifact rather than an independent lensed arc?

## Required JSON Verdict (`verdict.json`)
```json
{{
  "blind_id": "{blind_id}",
  "verdict": "SURVIVES_STRONG | SURVIVES_POSSIBLE | REJECT_IMPOSTOR | INCONCLUSIVE",
  "primary_failure_mode": "none | single_plane_quad | single_plane_double | spiral_or_dust | interloper | subtraction_artifact",
  "confidence_0_to_1": 0.0,
  "reasoning": "Concise 2-4 sentence physical justification referencing specific panels and metrics."
}}
```
"""


def _blind_code(uid: str, salt: str) -> str:
    h = hashlib.sha256(f"{salt}:{uid}".encode("utf-8")).hexdigest()[:8].upper()
    return f"BLIND-{h}"


def _clean_evidence(row: dict[str, Any], blind_id: str) -> dict[str, Any]:
    """Strip ground-truth identity/known_status tags so skeptic review is genuinely blinded."""
    strip_keys = {
        "unique_identifier",
        "tile_id",
        "part_zip",
        "known_status",
        "known_match_name",
        "known_sep_arcsec",
        "eclipse_dspl_votes",
        "inspection_consensus_75",
    }
    out: dict[str, Any] = {"blind_id": blind_id}
    for k, v in row.items():
        if k in strip_keys:
            continue
        if isinstance(v, (np.floating, float)) and not np.isfinite(v):
            out[k] = None
        elif isinstance(v, np.integer):
            out[k] = int(v)
        elif isinstance(v, np.floating):
            out[k] = float(v)
        elif isinstance(v, np.bool_):
            out[k] = bool(v)
        else:
            out[k] = v
    return out


def stage_skeptic_bundles(
    top_n: int = 30,
    n_gold_decoys: int = 4,
    n_impostor_decoys: int = 4,
    seed: int = 42,
    bundles_root: Path = AGENT_BUNDLES_DIR,
    allow_fetch: bool = False,
    db_path: Path = SQLITE_DB_PATH,
) -> Path:
    """Stage top novel finalists + blinded positive/negative calibration decoys for manual review."""
    if db_path == SQLITE_DB_PATH or not db_path.exists():
        rebuild_sqlite(db_path=db_path)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    session_dir = bundles_root / f"review_{ts}"
    items_dir = session_dir / "items"
    items_dir.mkdir(parents=True, exist_ok=True)

    novel_df = query_df(f"SELECT * FROM v_novel_leaderboard LIMIT {int(top_n)}", db_path=db_path)
    gold_df = query_df(
        f"SELECT * FROM v_joined WHERE known_status = 'known_dr1_gold' AND scan_status = 'scored' "
        f"ORDER BY dspl_score DESC LIMIT {int(n_gold_decoys)}",
        db_path=db_path,
    )
    impostor_df = query_df(
        f"SELECT * FROM v_joined WHERE known_status = 'novel' AND scan_status = 'scored' "
        f"AND dspl_score < 20.0 AND (inspection_consensus_75 IN ('Success', 'Unsure If Lens') OR lens_sersic_n < 1.8) "
        f"ORDER BY dspl_score DESC LIMIT {int(n_impostor_decoys)}",
        db_path=db_path,
    )

    combined = pd.concat([novel_df, gold_df, impostor_df], ignore_index=True).drop_duplicates("unique_identifier")
    records = [r.to_dict() for _, r in combined.iterrows()]
    rng = random.Random(seed)
    rng.shuffle(records)

    fetcher = HybridEuclidFetcher(allow_esa_fallback=True) if allow_fetch else None
    salt = f"euclid-dspl-{ts}-{seed}"
    answer_key: list[dict[str, Any]] = []

    for r in records:
        uid = str(r["unique_identifier"])
        bid = _blind_code(uid, salt)
        bdir = items_dir / bid
        bdir.mkdir(parents=True, exist_ok=True)

        # Provide 6-panel PNG (from reports/assets if already rendered, else regenerate from cache)
        target_png = bdir / "diagnostic_6panel.png"
        existing_png = REPORTS_ASSETS_DIR / f"{uid}_6panel.png"
        if existing_png.exists():
            shutil.copy2(existing_png, target_png)
        else:
            bundle = load_compact_npz(uid, NPZ_CACHE_DIR)
            if bundle is None and fetcher is not None:
                try:
                    bundle = fetcher.fetch(r)
                    save_compact_npz(bundle, NPZ_CACHE_DIR)
                except Exception:
                    bundle = None
            if bundle is not None:
                subs = subtract_deflector_bundle(bundle, lens_meta=r)
                sc_out = score_lens_bundle(bundle, subs, lens_meta=r)
                # Strip known badge from suptitle in blinded review!
                blind_meta = dict(r)
                blind_meta["known_status"] = "novel"
                bundle_copy = bundle
                bundle_copy.unique_identifier = bid
                render_6panel_diagnostic(bundle_copy, subs, sc_out, blind_meta, target_png)

        ev = _clean_evidence(r, bid)
        (bdir / "evidence.json").write_text(json.dumps(ev, indent=2), encoding="utf-8")
        (bdir / "PROMPT_SKEPTIC.md").write_text(SKEPTIC_INSTRUCTIONS.format(blind_id=bid), encoding="utf-8")

        role = (
            "calibration_gold_dspl"
            if r.get("known_status") == "known_dr1_gold"
            else ("calibration_low_score_control" if float(r.get("dspl_score") or 0.0) < 20.0 else "novel_finalist")
        )
        answer_key.append(
            {
                "blind_id": bid,
                "unique_identifier": uid,
                "role": role,
                "known_status": r.get("known_status"),
                "known_match_name": r.get("known_match_name"),
                "dspl_score": r.get("dspl_score"),
                "eclipse_dspl_votes": r.get("eclipse_dspl_votes"),
                "inspection_consensus_75": r.get("inspection_consensus_75"),
            }
        )

    # Write sealed answer key at session root (keep out of items/ so reviewer stays blinded)
    (session_dir / "SEALED_ANSWER_KEY.json").write_text(json.dumps(answer_key, indent=2), encoding="utf-8")
    manifest = {
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_staged": len(answer_key),
        "n_novel": sum(1 for a in answer_key if a["role"] == "novel_finalist"),
        "n_gold_decoys": sum(1 for a in answer_key if a["role"] == "calibration_gold_dspl"),
        "n_impostor_decoys": sum(1 for a in answer_key if a["role"] == "calibration_low_score_control"),
    }
    (session_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return session_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 (LOCAL ONLY): Stage blinded skeptic review bundles.")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--gold-decoys", type=int, default=4)
    parser.add_argument("--impostor-decoys", type=int, default=4)
    parser.add_argument("--allow-fetch", action="store_true")
    args = parser.parse_args()

    out = stage_skeptic_bundles(
        top_n=args.top_n,
        n_gold_decoys=args.gold_decoys,
        n_impostor_decoys=args.impostor_decoys,
        allow_fetch=args.allow_fetch,
    )
    print(f"Staged blinded skeptic review bundles at {out}")


if __name__ == "__main__":
    main()
