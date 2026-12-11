"""Tests for 6-panel PNG rendering, Candidates/ dossiers, HTML/MD digest, and blinded skeptic staging."""

from __future__ import annotations

import json
import pandas as pd

from src.agent_triage import commit_session_verdicts, stage_skeptic_bundles
from src.build_digest import (
    render_6panel_diagnostic,
    render_individual_bands_diagnostic,
    write_candidate_dossier,
    write_candidates_index,
    write_impostors_index,
)
from src.db import rebuild_sqlite, write_batch_shard
from src.dspl_scorer import score_lens_bundle
from src.fetch_euclid import save_compact_npz
from src.sersic_subtract import subtract_deflector_bundle
from tests.test_dspl_scorer import _build_synthetic_bundle


def test_6panel_and_candidate_dossier_and_blinded_triage(tmp_path, monkeypatch):
    def dspl_vis(r, th):
        r1 = 2.0 * np.exp(-0.5 * ((r - 0.75) / 0.09) ** 2)
        r2 = 1.2 * np.exp(-0.5 * ((r - 1.50) / 0.10) ** 2)
        return r1 + r2, r1

    def dspl_h(r, th):
        r1 = 0.5 * np.exp(-0.5 * ((r - 0.75) / 0.10) ** 2)
        r2 = 3.5 * np.exp(-0.5 * ((r - 1.50) / 0.12) ** 2)
        return r1 + r2, r1

    import numpy as np

    bundle, meta = _build_synthetic_bundle("EUCL-DR1-TEST01", dspl_vis, dspl_h, theta_e=0.75)
    meta.update({"ra_deg": 55.1234, "dec_deg": -28.5678, "grade": "A", "known_status": "novel", "inspection_consensus_75": "Success", "inspection_votes": 4, "eclipse_dspl_votes": 1, "lens_re_arcsec": 0.9})
    subs = subtract_deflector_bundle(bundle, meta)
    sc_out = score_lens_bundle(bundle, subs, meta)

    png_out = tmp_path / "EUCL-DR1-TEST01_6panel.png"
    render_6panel_diagnostic(bundle, subs, sc_out, meta, png_out)
    assert png_out.exists() and png_out.stat().st_size > 20_000

    bands_out = tmp_path / "EUCL-DR1-TEST01_bands.png"
    band_metrics = render_individual_bands_diagnostic(bundle, subs, sc_out, meta, bands_out)
    assert bands_out.exists() and bands_out.stat().st_size > 20_000
    assert all(band_metrics[b]["present"] is True for b in ("VIS", "Y", "J", "H"))
    assert "r1_peak_snr" in band_metrics["VIS"] and "r2_sum_flux_ujy" in band_metrics["H"]

    row = {**meta, **sc_out.features, "has_euclid_spec": True, "n_euclid_spectra_5arcsec": 1, "euclid_spe_z": 0.542, "euclid_spe_z_prob": 0.95, "euclid_spe_class": "GALAXY"}
    cand_dir = tmp_path / "Candidates"
    folder = write_candidate_dossier(row, png_out, rank=1, candidates_dir=cand_dir)
    assert (folder / "REPORT.md").exists()
    assert (folder / "diagnostic_6panel.png").exists()
    assert (folder / "evidence.json").exists()
    md_text = (folder / "REPORT.md").read_text(encoding="utf-8")
    assert "EUCL-DR1-TEST01" in md_text and "diagnostic_6panel.png" in md_text

    idx_md = write_candidates_index(pd.DataFrame([row]), candidates_dir=cand_dir)
    assert "EUCL-DR1-TEST01" in idx_md.read_text(encoding="utf-8")

    # Test Stage 4 blinded skeptic triage staging + commit + auto-quarantine
    res_dir = tmp_path / "results"
    cat_csv = tmp_path / "eclipse_index.csv"
    known_csv = tmp_path / "known_dspls.csv"
    spec_csv = tmp_path / "spec.csv"
    s4_csv = tmp_path / "stage4_verdicts.csv"
    db_path = tmp_path / "watch.db"
    reports_dir = tmp_path / "reports"
    cands_dir = tmp_path / "Candidates_live"
    imps_dir = tmp_path / "Impostors_live"

    pd.DataFrame(
        [
            {"unique_identifier": "EUCL-DR1-TEST01", "tile_id": "T1", "part_zip": "", "ra_deg": 55.1, "dec_deg": -28.5, "grade": "A", "known_status": "novel", "known_match_name": "", "known_sep_arcsec": None, "priority_score": 150.0, "inspection_consensus_75": "Success", "eclipse_dspl_votes": 1, "lens_sersic_n": 4.0},
            {"unique_identifier": "EUCL-DR1-IMP01", "tile_id": "T3", "part_zip": "", "ra_deg": 56.1, "dec_deg": -29.5, "grade": "A", "known_status": "novel", "known_match_name": "", "known_sep_arcsec": None, "priority_score": 155.0, "inspection_consensus_75": "Success", "eclipse_dspl_votes": 0, "lens_sersic_n": 4.0},
            {"unique_identifier": "EUCL-DR1-GOLD01", "tile_id": "T2", "part_zip": "", "ra_deg": 59.5, "dec_deg": -50.9, "grade": "A", "known_status": "known_dr1_gold", "known_match_name": "Gold1", "known_sep_arcsec": 0.2, "priority_score": 160.0, "inspection_consensus_75": "Success", "eclipse_dspl_votes": 2, "lens_sersic_n": 4.0},
        ]
    ).to_csv(cat_csv, index=False)
    pd.DataFrame([{"source_catalog": "arxiv_2611_20166", "tier": "known_dr1_gold", "name": "Gold1", "ra_deg": 59.5, "dec_deg": -50.9}]).to_csv(known_csv, index=False)
    write_batch_shard(
        [
            {**sc_out.features, "unique_identifier": "EUCL-DR1-TEST01", "dspl_score": 72.0},
            {**sc_out.features, "unique_identifier": "EUCL-DR1-IMP01", "dspl_score": 88.0},
            {**sc_out.features, "unique_identifier": "EUCL-DR1-GOLD01", "dspl_score": 81.0},
        ],
        "batch_0001.csv",
        results_dir=res_dir,
    )
    rebuild_sqlite(catalog_csv=cat_csv, known_csv=known_csv, results_dir=res_dir, spectro_csv=spec_csv, stage4_csv=s4_csv, db_path=db_path)

    npz_dir = tmp_path / "npz_cache"
    save_compact_npz(bundle, npz_dir)
    bundle_imp, _ = _build_synthetic_bundle("EUCL-DR1-IMP01", dspl_vis, dspl_h, theta_e=0.75)
    save_compact_npz(bundle_imp, npz_dir)
    monkeypatch.setattr("src.agent_triage.NPZ_CACHE_DIR", npz_dir)
    monkeypatch.setattr("src.build_digest.NPZ_CACHE_DIR", npz_dir)

    sess_dir = stage_skeptic_bundles(top_n=5, n_gold_decoys=1, n_impostor_decoys=0, bundles_root=tmp_path / "bundles", allow_fetch=False, db_path=db_path)
    key = json.loads((sess_dir / "SEALED_ANSWER_KEY.json").read_text(encoding="utf-8"))
    assert len(key) == 3
    assert {k["role"] for k in key} == {"novel_finalist", "calibration_gold_dspl"}
    # Ensure reviewer evidence.json does NOT leak known_status or real UID, and write locked verdicts
    for entry in key:
        item_dir = sess_dir / "items" / entry["blind_id"]
        ev = json.loads((item_dir / "evidence.json").read_text(encoding="utf-8"))
        assert "known_status" not in ev
        assert "unique_identifier" not in ev
        assert (item_dir / "PROMPT_SKEPTIC.md").exists()
        if entry["unique_identifier"] in ("EUCL-DR1-TEST01", "EUCL-DR1-IMP01"):
            assert (item_dir / "diagnostic_6panel.png").stat().st_size > 20_000
            assert (item_dir / "individual_bands.png").stat().st_size > 20_000
            assert "per_band_metrics" in ev
            assert ev["per_band_metrics"]["VIS"]["present"] is True
        is_imp = entry["unique_identifier"] == "EUCL-DR1-IMP01"
        (item_dir / "verdict.json").write_text(
            json.dumps(
                {
                    "blind_id": entry["blind_id"],
                    "verdict": "REJECT_IMPOSTOR" if is_imp else "SURVIVES_POSSIBLE",
                    "primary_failure_mode": "single_band_artifact" if is_imp else "none",
                    "band_consistency": "single_band_only" if is_imp else "both_rings_multiband",
                    "confidence_0_to_1": 0.95 if is_imp else 0.70,
                    "reasoning": "Artifact in H" if is_imp else "Dual-ring survival",
                }
            ),
            encoding="utf-8",
        )

    # Pre-create stale impostor folder in Candidates to verify automatic pruning
    (cands_dir / "EUCL-DR1-IMP01").mkdir(parents=True, exist_ok=True)
    summary = commit_session_verdicts(
        session_dir=sess_dir,
        verdicts_csv=s4_csv,
        db_path=db_path,
        rebuild_digest=True,
        allow_fetch_missing=False,
        skip_spectroscopy=True,
        catalog_csv=cat_csv,
        known_csv=known_csv,
        results_dir=res_dir,
        spectro_csv=spec_csv,
        reports_dir=reports_dir,
        candidates_dir=cands_dir,
        impostors_dir=imps_dir,
    )
    assert summary["n_committed"] == 2
    assert summary["n_possible"] == 1
    assert summary["n_rejected"] == 1
    assert (cands_dir / "EUCL-DR1-TEST01" / "REPORT.md").exists()
    assert not (cands_dir / "EUCL-DR1-IMP01").exists()
    assert "EUCL-DR1-TEST01" in (cands_dir / "README.md").read_text(encoding="utf-8")
    assert "EUCL-DR1-IMP01" not in (cands_dir / "README.md").read_text(encoding="utf-8")
    imp_md = (imps_dir / "README.md").read_text(encoding="utf-8")
    assert "EUCL-DR1-IMP01" in imp_md and "single_band_artifact" in imp_md
    assert "EUCL-DR1-IMP01" not in (reports_dir / "dspl_digest.md").read_text(encoding="utf-8")

    # Next Stage 4 staging run must skip BOTH already-reviewed novel lenses
    sess2 = stage_skeptic_bundles(top_n=5, n_gold_decoys=1, n_impostor_decoys=0, bundles_root=tmp_path / "bundles2", allow_fetch=False, db_path=db_path)
    key2 = json.loads((sess2 / "SEALED_ANSWER_KEY.json").read_text(encoding="utf-8"))
    assert [k for k in key2 if k["role"] == "novel_finalist"] == []

    # Direct check of write_impostors_index empty case
    empty_imp = write_impostors_index(pd.DataFrame(), impostors_dir=tmp_path / "empty_imp")
    assert "No Stage 4 impostors quarantined yet" in empty_imp.read_text(encoding="utf-8")
