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
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import json
import random
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_digest import build_digest, render_6panel_diagnostic, render_individual_bands_diagnostic
from src.config import (
    AGENT_BUNDLES_DIR,
    CANDIDATES_DIR,
    CATALOG_COMPACT_CSV,
    IMPOSTORS_DIR,
    KNOWN_DSPLS_CSV,
    NPZ_CACHE_DIR,
    REPORTS_ASSETS_DIR,
    REPORTS_DIR,
    RESULTS_DIR,
    SQLITE_DB_PATH,
    STAGE4_VERDICTS_CSV,
)
from src.db import (
    SPECTRO_CACHE_CSV,
    load_stage4_verdicts,
    query_df,
    rebuild_sqlite,
    save_stage4_verdicts,
)
from src.dspl_scorer import score_lens_bundle
from src.fetch_euclid import HybridEuclidFetcher, load_compact_npz, save_compact_npz
from src.sersic_subtract import subtract_deflector_bundle

SKEPTIC_INSTRUCTIONS = """# Hostile Skeptic Falsification Protocol — Euclid DR1 DSPL Review

You are acting as an **independent hostile skeptic** reviewing a blinded Euclid DR1 candidate
(`{blind_id}`). Your primary goal is to **DEBUNK** false positives before any candidate is
claimed as an undiscovered double-source-plane lens (DSPL).

Inspect `diagnostic_6panel.png`, `individual_bands.png` (VIS, Y, J, H raw & deflector-subtracted SNR),
and `evidence.json`, and explicitly test ALL SIX falsification hypotheses below:

1. **H1 — Elliptical Single-Plane Ring / Quad ($\\lambda^* \\approx 1$):**
   Could both apparent radii belong to a single source plane around an elliptical / sheared mass
   distribution (check Panel 3 ellipses, Panel 5 single-plane residual, and `raytrace_lambda_best`)?
2. **H2 — Asymmetric Single-Plane Double ($r_\\pm = \\theta_E \\pm \\beta_s$):**
   Are the inner and outer detections merely two compact achromatic images separated by ~180°
   whose midpoint lies near $\\theta_E$ (`double_impostor_pen`, `delta_color_vis_h`)?
3. **H3 — Spiral Arms, Dust Lane, Star-Forming Ring, or Color-Gradient Deflector:**
   Does the central deflector look like a disk/spiral or show a smooth blue-arc / red-bulge gradient
   (check `lens_sersic_n`, Panel 1 RGB, and diagonal streaks in Panel 6 polar unwrap)?
4. **H4 — Unlensed Chance Interloper / Foreground Satellite / Neighbor Star:**
   Is one of the detections a compact round galaxy or star without tangential stretching, curvature,
   or a plausible counter-image?
5. **H5 — Deflector Subtraction or PSF-Mismatch Artifact (SIS $\\lambda^*$ Trap):**
   Is the inner feature a symmetric core subtraction ring, dipole/quadrupole, or deep blue negative
   oversubtraction moat (`individual_bands.png` Row 2, `central_chi2_red`)? Note: any symmetric
   artifact at $R_1 < \\theta_E$ mathematically produces high `raytrace_gain` at $\\lambda^* \\approx R_1/\\theta_E$!
6. **H6 — Single-Band Artifact / Oversubtraction Color-Clamp / Missing-Band Impostor:**
   Inspect VIS, Y, J, H separately in `individual_bands.png` and `per_band_metrics` in `evidence.json`.
   - Reject as `single_band_artifact` if either R1 or R2 appears in ONLY 1 band (cosmic ray, hot pixel,
     persistence, detector seam, or single-band noise spike) and is absent in the other 3 bands
     (note: a genuine Lyman-dropout ring may be absent in VIS but must appear coherently across multiple NISP bands).
   - Reject as `color_gradient_or_clamp` if extreme `delta_color_vis_h` is driven by negative/zero flux
     oversubtraction (`sum_flux_ujy <= 0` / deep blue moat in H or VIS) rather than real distinct arc colors.

## Required JSON Verdict (`verdict.json`)
```json
{{
  "blind_id": "{blind_id}",
  "verdict": "SURVIVES_STRONG | SURVIVES_POSSIBLE | REJECT_IMPOSTOR | INCONCLUSIVE",
  "primary_failure_mode": "none | single_plane_quad | single_plane_double | spiral_or_dust | interloper | subtraction_artifact | single_band_artifact | color_gradient_or_clamp",
  "secondary_flags": [],
  "band_consistency": "both_rings_multiband | r1_vis_r2_nisp | r1_nisp_r2_vis | single_band_only | subtraction_moat",
  "confidence_0_to_1": 0.0,
  "r1_visual_assessment": "Concise description of R1 across VIS/Y/J/H.",
  "r2_visual_assessment": "Concise description of R2 across VIS/Y/J/H.",
  "reasoning": "Concise 2-4 sentence physical justification referencing specific panels, individual bands, and metrics."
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

    novel_df = query_df(
        "SELECT * FROM v_novel_leaderboard "
        "WHERE stage4_verdict IS NULL OR TRIM(stage4_verdict) IN ('', 'INCONCLUSIVE') "
        f"LIMIT {int(top_n)}",
        db_path=db_path,
    )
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
    if fetcher is not None:
        unique_parts = sorted({str(r.get("part_zip") or "") for r in records if str(r.get("part_zip") or "").strip()})
        for pz in unique_parts:
            try:
                fetcher.zip_index.get_index(pz)
            except Exception:
                pass
        missing_records = [r for r in records if load_compact_npz(str(r["unique_identifier"]), NPZ_CACHE_DIR) is None]
        if missing_records:
            def _fetch_one(rec: dict[str, Any]) -> None:
                uid_m = str(rec["unique_identifier"])
                try:
                    b = fetcher.fetch(rec)
                    save_compact_npz(b, NPZ_CACHE_DIR)
                except Exception:
                    pass

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(_fetch_one, missing_records))

    salt = f"euclid-dspl-{ts}-{seed}"
    answer_key: list[dict[str, Any]] = []

    for r in records:
        uid = str(r["unique_identifier"])
        bid = _blind_code(uid, salt)
        bdir = items_dir / bid
        bdir.mkdir(parents=True, exist_ok=True)

        # Always render blinded 6-panel + individual-band PNGs from cached .npz so no real UID leaks
        target_png = bdir / "diagnostic_6panel.png"
        bands_png = bdir / "individual_bands.png"
        bundle = load_compact_npz(uid, NPZ_CACHE_DIR)
        per_band_metrics: dict[str, Any] = {}
        if bundle is not None:
            subs = subtract_deflector_bundle(bundle, lens_meta=r)
            sc_out = score_lens_bundle(bundle, subs, lens_meta=r)
            # Strip known badge and real UID from suptitle in blinded review!
            blind_meta = dict(r)
            blind_meta["known_status"] = "novel"
            blind_bundle = replace(bundle, unique_identifier=bid)
            render_6panel_diagnostic(blind_bundle, subs, sc_out, blind_meta, target_png)
            per_band_metrics = render_individual_bands_diagnostic(blind_bundle, subs, sc_out, blind_meta, bands_png)
        else:
            existing_png = REPORTS_ASSETS_DIR / f"{uid}_6panel.png"
            if existing_png.exists():
                shutil.copy2(existing_png, target_png)

        ev = _clean_evidence(r, bid)
        if per_band_metrics:
            ev["per_band_metrics"] = per_band_metrics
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


def commit_session_verdicts(
    session_dir: Path,
    verdicts_csv: Path = STAGE4_VERDICTS_CSV,
    db_path: Path = SQLITE_DB_PATH,
    rebuild_digest: bool = True,
    allow_fetch_missing: bool = True,
    skip_spectroscopy: bool = False,
    catalog_csv: Path = CATALOG_COMPACT_CSV,
    known_csv: Path = KNOWN_DSPLS_CSV,
    results_dir: Path = RESULTS_DIR,
    spectro_csv: Path = SPECTRO_CACHE_CSV,
    reports_dir: Path = REPORTS_DIR,
    candidates_dir: Path = CANDIDATES_DIR,
    impostors_dir: Path = IMPOSTORS_DIR,
) -> dict[str, Any]:
    """Commit locked Stage 4 novel verdicts into Git-tracked `data/stage4_verdicts.csv` and refresh digest/Candidates/Impostors."""
    key_path = session_dir / "SEALED_ANSWER_KEY.json"
    if not key_path.exists():
        raise FileNotFoundError(f"Missing {key_path}")
    answer_key = json.loads(key_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    valid_verdicts = {"SURVIVES_STRONG", "SURVIVES_POSSIBLE", "REJECT_IMPOSTOR", "INCONCLUSIVE"}

    new_rows: list[dict[str, Any]] = []
    for entry in answer_key:
        if entry.get("role") != "novel_finalist":
            continue
        bid = str(entry["blind_id"])
        uid = str(entry["unique_identifier"])
        vp = session_dir / "items" / bid / "verdict.json"
        if not vp.exists():
            raise FileNotFoundError(f"Missing verdict.json for novel finalist {bid} ({uid})")
        v = json.loads(vp.read_text(encoding="utf-8"))
        verdict = str(v.get("verdict") or "").strip()
        if verdict not in valid_verdicts:
            raise ValueError(f"Invalid verdict {verdict!r} in {vp}")
        new_rows.append(
            {
                "unique_identifier": uid,
                "verdict": verdict,
                "primary_failure_mode": str(v.get("primary_failure_mode") or "none").strip(),
                "band_consistency": str(v.get("band_consistency") or "").strip(),
                "confidence": float(v.get("confidence_0_to_1") or 0.0),
                "session_id": session_dir.name,
                "reviewed_at": now_iso,
                "reasoning": str(v.get("reasoning") or "").strip(),
            }
        )

    existing = load_stage4_verdicts(verdicts_csv)
    merged = pd.concat([existing, pd.DataFrame(new_rows)], ignore_index=True) if new_rows else existing
    save_stage4_verdicts(merged, verdicts_csv)

    rebuild_sqlite(
        catalog_csv=catalog_csv,
        known_csv=known_csv,
        results_dir=results_dir,
        spectro_csv=spectro_csv,
        stage4_csv=verdicts_csv,
        db_path=db_path,
    )

    digest_summary = None
    if rebuild_digest:
        digest_summary = build_digest(
            skip_spectroscopy=skip_spectroscopy,
            allow_fetch_missing=allow_fetch_missing,
            db_path=db_path,
            reports_dir=reports_dir,
            candidates_dir=candidates_dir,
            impostors_dir=impostors_dir,
        )

    return {
        "n_committed": len(new_rows),
        "n_strong": sum(1 for r in new_rows if r["verdict"] == "SURVIVES_STRONG"),
        "n_possible": sum(1 for r in new_rows if r["verdict"] == "SURVIVES_POSSIBLE"),
        "n_rejected": sum(1 for r in new_rows if r["verdict"] == "REJECT_IMPOSTOR"),
        "n_inconclusive": sum(1 for r in new_rows if r["verdict"] == "INCONCLUSIVE"),
        "digest_summary": digest_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4 (LOCAL ONLY): Stage or commit blinded skeptic review bundles.")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--gold-decoys", type=int, default=4)
    parser.add_argument("--impostor-decoys", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--allow-fetch", action="store_true")
    parser.add_argument("--commit-session", type=Path, default=None, help="Commit locked verdicts from a review_<ts> folder.")
    parser.add_argument("--no-digest", action="store_true", help="Skip rebuilding digest/Candidates/Impostors when committing.")
    parser.add_argument("--no-fetch", action="store_true", help="Skip fetching missing cutouts when rebuilding digest.")
    parser.add_argument("--skip-spectroscopy", action="store_true", help="Skip ESA spectroscopy lookup when rebuilding digest.")
    args = parser.parse_args()

    if args.commit_session is not None:
        summary = commit_session_verdicts(
            session_dir=args.commit_session,
            rebuild_digest=not args.no_digest,
            allow_fetch_missing=not args.no_fetch,
            skip_spectroscopy=args.skip_spectroscopy,
        )
        print("Committed Stage 4 verdicts:", summary)
        return

    out = stage_skeptic_bundles(
        top_n=args.top_n,
        n_gold_decoys=args.gold_decoys,
        n_impostor_decoys=args.impostor_decoys,
        seed=args.seed,
        allow_fetch=args.allow_fetch,
    )
    print(f"Staged blinded skeptic review bundles at {out}")


if __name__ == "__main__":
    main()
