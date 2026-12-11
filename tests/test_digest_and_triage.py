"""Tests for 6-panel PNG rendering, Candidates/ dossiers, HTML/MD digest, and blinded skeptic staging."""

from __future__ import annotations

import json
import pandas as pd

from src.agent_triage import stage_skeptic_bundles
from src.build_digest import render_6panel_diagnostic, write_candidate_dossier, write_candidates_index
from src.db import rebuild_sqlite, write_batch_shard
from src.dspl_scorer import score_lens_bundle
from src.sersic_subtract import subtract_deflector_bundle
from tests.test_dspl_scorer import _build_synthetic_bundle


def test_6panel_and_candidate_dossier_and_blinded_triage(tmp_path):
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

    # Test Stage 4 blinded skeptic triage staging
    res_dir = tmp_path / "results"
    cat_csv = tmp_path / "eclipse_index.csv"
    known_csv = tmp_path / "known_dspls.csv"
    spec_csv = tmp_path / "spec.csv"
    db_path = tmp_path / "watch.db"

    pd.DataFrame(
        [
            {"unique_identifier": "EUCL-DR1-TEST01", "tile_id": "T1", "part_zip": "", "ra_deg": 55.1, "dec_deg": -28.5, "grade": "A", "known_status": "novel", "known_match_name": "", "known_sep_arcsec": None, "priority_score": 150.0, "inspection_consensus_75": "Success", "eclipse_dspl_votes": 1, "lens_sersic_n": 4.0},
            {"unique_identifier": "EUCL-DR1-GOLD01", "tile_id": "T2", "part_zip": "", "ra_deg": 59.5, "dec_deg": -50.9, "grade": "A", "known_status": "known_dr1_gold", "known_match_name": "Gold1", "known_sep_arcsec": 0.2, "priority_score": 160.0, "inspection_consensus_75": "Success", "eclipse_dspl_votes": 2, "lens_sersic_n": 4.0},
        ]
    ).to_csv(cat_csv, index=False)
    pd.DataFrame([{"source_catalog": "arxiv_2611_20166", "tier": "known_dr1_gold", "name": "Gold1", "ra_deg": 59.5, "dec_deg": -50.9}]).to_csv(known_csv, index=False)
    write_batch_shard(
        [
            {**sc_out.features, "unique_identifier": "EUCL-DR1-TEST01", "dspl_score": 72.0},
            {**sc_out.features, "unique_identifier": "EUCL-DR1-GOLD01", "dspl_score": 81.0},
        ],
        "batch_0001.csv",
        results_dir=res_dir,
    )
    rebuild_sqlite(catalog_csv=cat_csv, known_csv=known_csv, results_dir=res_dir, spectro_csv=spec_csv, db_path=db_path)

    sess_dir = stage_skeptic_bundles(top_n=5, n_gold_decoys=1, n_impostor_decoys=0, bundles_root=tmp_path / "bundles", allow_fetch=False, db_path=db_path)
    key = json.loads((sess_dir / "SEALED_ANSWER_KEY.json").read_text(encoding="utf-8"))
    assert len(key) == 2
    assert {k["role"] for k in key} == {"novel_finalist", "calibration_gold_dspl"}
    # Ensure reviewer evidence.json does NOT leak known_status or real UID
    for entry in key:
        ev = json.loads((sess_dir / "items" / entry["blind_id"] / "evidence.json").read_text(encoding="utf-8"))
        assert "known_status" not in ev
        assert "unique_identifier" not in ev
        assert (sess_dir / "items" / entry["blind_id"] / "PROMPT_SKEPTIC.md").exists()
