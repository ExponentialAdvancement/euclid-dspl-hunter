"""Physics-first unit tests for `dspl_scorer.py` using synthetic gravitational lens archetypes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from src.dspl_scorer import (
    _measure_annulus_ab_color,
    compute_composite_score,
    compute_elliptical_polar_coords,
    compute_ring_tangentiality_2d,
    rescore_dataframe,
    score_lens_bundle,
)
from src.fetch_euclid import LensCutoutBundle
from src.sersic_subtract import subtract_deflector_bundle


def _build_synthetic_bundle(
    uid: str,
    vis_source_fn,
    h_source_fn,
    q_mass: float = 0.80,
    pa_deg: float = 25.0,
    theta_e: float = 0.80,
    with_single_plane_model: bool = True,
    seed: int = 123,
) -> tuple[LensCutoutBundle, dict]:
    rng = np.random.default_rng(seed)
    n = 100
    pix = 0.1
    cy, cx = 49.5, 49.5
    yy, xx = np.mgrid[0:n, 0:n]
    dy = yy - cy
    dx = xx - cx
    pa = np.deg2rad(pa_deg)
    u = dy * np.cos(pa) - dx * np.sin(pa)
    v = dy * np.sin(pa) + dx * np.cos(pa)
    r_ell = np.sqrt(q_mass * u**2 + v**2 / q_mass) * pix
    th_ell = np.arctan2(v / np.sqrt(q_mass), u * np.sqrt(q_mass))

    # Red elliptical deflector (brighter in H than VIS in microJy)
    etg_vis = 25.0 * np.exp(-3.0 * ((np.maximum(r_ell, 0.05) / 0.8) ** 0.35))
    etg_h = 80.0 * np.exp(-3.0 * ((np.maximum(r_ell, 0.05) / 0.8) ** 0.35))

    src_vis, primary_vis = vis_source_fn(r_ell, th_ell)
    src_h, primary_h = h_source_fn(r_ell, th_ell)

    sig_vis = (0.17 / 2.35482) / pix
    sig_h = (0.42 / 2.35482) / pix

    # Store in raw units with MAGZERO=23.9 (1 raw unit == 1 uJy) for clean test transparency
    g0_vis = gaussian_filter(etg_vis, sig_vis).astype(np.float32)
    g0_h = gaussian_filter(etg_h, sig_h).astype(np.float32)
    g1_vis = gaussian_filter(primary_vis, sig_vis).astype(np.float32)
    g1_h = gaussian_filter(primary_h, sig_h).astype(np.float32)

    rms_vis = np.full((n, n), 0.08, dtype=np.float32)
    rms_h = np.full((n, n), 0.10, dtype=np.float32)

    vis_obs = (gaussian_filter(etg_vis + src_vis, sig_vis) + rng.normal(0.0, 0.08, (n, n))).astype(np.float32)
    h_obs = (gaussian_filter(etg_h + src_h, sig_h) + rng.normal(0.0, 0.10, (n, n))).astype(np.float32)

    # Approximate SIS deflection field pointing radially outward: alpha = theta_E * theta / |theta|
    th_y = dy * pix
    th_x = dx * pix
    r_c = np.maximum(np.hypot(th_y, th_x), 0.05)
    defl_y = (theta_e * th_y / r_c).astype(np.float32)
    defl_x = (theta_e * th_x / r_c).astype(np.float32)

    bundle = LensCutoutBundle(
        unique_identifier=uid,
        tile_id=f"SYNTH_{uid}",
        data_source="eclipse_part_zip",
        pixel_scale=pix,
        data={"VIS": vis_obs, "H": h_obs, "J": h_obs.copy(), "Y": (0.5 * (vis_obs + h_obs)).astype(np.float32)},
        rms={"VIS": rms_vis, "H": rms_h, "J": rms_h.copy(), "Y": rms_h.copy()},
        magzero={"VIS": 23.9, "H": 23.9, "J": 23.9, "Y": 23.9},
        eclipse_lens_model={"VIS": g0_vis, "H": g0_h, "J": g0_h, "Y": 0.5 * (g0_vis + g0_h)} if with_single_plane_model else {},
        eclipse_source_model={"VIS": g1_vis, "H": g1_h} if with_single_plane_model else {},
        deflections_y=defl_y,
        deflections_x=defl_x,
    )
    meta = {
        "unique_identifier": uid,
        "theta_e": theta_e,
        "mass_q": q_mass,
        "mass_pa_deg": pa_deg,
        "mass_east_arcsec": 0.0,
        "mass_north_arcsec": 0.0,
        "lens_q": q_mass,
        "lens_pa_deg": pa_deg,
        "lens_east_arcsec": 0.0,
        "lens_north_arcsec": 0.0,
        "lens_sersic_n": 4.0,
    }
    return bundle, meta


def test_true_dspl_outscores_elliptical_single_ring_and_impostors():
    # 1. TRUE DSPL: Blue inner ring (R1=0.80", VIS=2.0, H=0.5) + Red outer ring (R2=1.55", VIS=0.9, H=3.5)
    def dspl_vis(r, th):
        ring1 = 2.0 * np.exp(-0.5 * ((r - 0.80) / 0.09) ** 2) * (0.5 + 0.5 * np.cos(2 * th) ** 2)
        ring2 = 0.9 * np.exp(-0.5 * ((r - 1.55) / 0.10) ** 2) * (0.4 + 0.6 * np.sin(2 * th) ** 2)
        return ring1 + ring2, ring1

    def dspl_h(r, th):
        ring1 = 0.45 * np.exp(-0.5 * ((r - 0.80) / 0.10) ** 2) * (0.5 + 0.5 * np.cos(2 * th) ** 2)
        ring2 = 3.6 * np.exp(-0.5 * ((r - 1.55) / 0.12) ** 2) * (0.4 + 0.6 * np.sin(2 * th) ** 2)
        return ring1 + ring2, ring1

    b_dspl, m_dspl = _build_synthetic_bundle("TRUE_DSPL", dspl_vis, dspl_h, q_mass=0.72, theta_e=0.80)
    sc_dspl = score_lens_bundle(b_dspl, subtract_deflector_bundle(b_dspl, m_dspl), m_dspl)
    f_dspl = sc_dspl.features
    assert f_dspl["dspl_score"] >= 58.0, f"True DSPL should score high, got {f_dspl}"
    assert abs(f_dspl["r1_arcsec"] - 0.80) <= 0.15
    assert abs(f_dspl["r2_arcsec"] - 1.55) <= 0.15
    assert f_dspl["delta_color_vis_h"] >= 0.8
    assert f_dspl["raytrace_gain"] > 0.15
    assert f_dspl["raytrace_lambda_best"] is not None and f_dspl["raytrace_lambda_best"] > 1.4

    # 2. SINGLE-PLANE ELLIPTICAL RING IMPOSTOR (q=0.65 -> circular r_max/r_min = 1.54, but ONE r_ell!)
    def single_ell_ring(r, th):
        ring1 = 2.4 * np.exp(-0.5 * ((r - 1.00) / 0.09) ** 2)
        return ring1, ring1

    b_ell, m_ell = _build_synthetic_bundle("SINGLE_ELL_RING", single_ell_ring, single_ell_ring, q_mass=0.65, theta_e=1.00)
    sc_ell = score_lens_bundle(b_ell, subtract_deflector_bundle(b_ell, m_ell), m_ell)
    assert sc_ell.features["dspl_score"] < 15.0, f"Elliptical single ring must collapse in r_ell, got {sc_ell.features}"

    # 3. ASYMMETRIC SINGLE-PLANE DOUBLE IMPOSTOR (opposite blobs at r-=0.65", r+=1.35", identical color!)
    def asym_double(r, th):
        b1 = 0.7 * np.exp(-0.5 * ((r - 0.65) / 0.10) ** 2) * np.exp(-0.5 * (th / 0.22) ** 2)
        dth_pi = np.arctan2(np.sin(th - np.pi), np.cos(th - np.pi))
        b2 = 0.8 * np.exp(-0.5 * ((r - 1.35) / 0.10) ** 2) * np.exp(-0.5 * (dth_pi / 0.22) ** 2)
        return b1 + b2, b1 + b2

    b_dbl, m_dbl = _build_synthetic_bundle("SINGLE_DOUBLE", asym_double, asym_double, q_mass=0.88, theta_e=1.00)
    sc_dbl = score_lens_bundle(b_dbl, subtract_deflector_bundle(b_dbl, m_dbl), m_dbl)
    assert sc_dbl.features["veto_reason"] != ""
    assert sc_dbl.features["dspl_score"] < 25.0
    assert sc_dbl.features["dspl_score"] < f_dspl["dspl_score"] - 35.0

    # 4. DIFFRACTION SPIKE IMPOSTOR (vertical stripes at constant theta across all radii)
    def spikes(r, th):
        sp = 1.8 * (np.exp(-0.5 * (th / 0.08) ** 2) + np.exp(-0.5 * ((np.abs(th) - np.pi / 2) / 0.08) ** 2))
        return sp, np.zeros_like(sp)

    b_sp, m_sp = _build_synthetic_bundle("SPIKE", spikes, spikes, q_mass=0.95, theta_e=1.00)
    sc_sp = score_lens_bundle(b_sp, subtract_deflector_bundle(b_sp, m_sp), m_sp)
    assert sc_sp.features["dspl_score"] < f_dspl["dspl_score"] - 25.0

    # 5. ECLIPSE circular GALAXY_0 modeling-mask truncation MUST NOT trigger fake outer ring!
    b_mask, m_mask = _build_synthetic_bundle("MASK_EDGE", single_ell_ring, single_ell_ring, q_mass=0.88, theta_e=1.00)
    yy, xx = np.mgrid[0:100, 0:100]
    outside_circ = np.hypot(yy - 49.5, xx - 49.5) > 35.0  # r > 3.5"
    for b in list(b_mask.eclipse_lens_model.keys()):
        arr = b_mask.eclipse_lens_model[b].copy()
        arr[outside_circ] = 0.0
        b_mask.eclipse_lens_model[b] = arr
    sc_mask = score_lens_bundle(b_mask, subtract_deflector_bundle(b_mask, m_mask), m_mask)
    assert sc_mask.features["dspl_score"] < 15.0, f"Truncated GALAXY_0 mask edge triggered false ring: {sc_mask.features}"

    # 6. Offline rescore_dataframe matches inline score exactly
    df = pd.DataFrame([f_dspl, sc_ell.features, sc_dbl.features])
    rescored = rescore_dataframe(df)
    assert abs(float(rescored.loc[0, "dspl_score"]) - float(f_dspl["dspl_score"])) < 1e-3


def test_v12_tangentiality_sign_convention():
    """Verify tangential arcs are strongly positive, round blobs ~0, radial spikes strongly negative."""
    n = 100
    r_ell, th_ell = compute_elliptical_polar_coords((n, n), (49.5, 49.5), q=0.82, pa_east_of_north_deg=20.0)
    mask = np.zeros((n, n), dtype=bool)

    # Clean tangential arc along r_ell = 1.5"
    tang_arc = 8.0 * np.exp(-0.5 * ((r_ell - 1.5) / 0.12) ** 2) * (0.4 + 0.6 * np.cos(2 * th_ell) ** 2)
    t_arc = compute_ring_tangentiality_2d(tang_arc, r_ell, 1.5, mask)
    assert t_arc > 0.45, f"Tangential arc must have strong positive tangentiality, got {t_arc:.3f}"

    # Round isotropic companion blob at (r=1.5", theta=0)
    yy, xx = np.mgrid[0:n, 0:n]
    y0 = 49.5 + (1.5 / 0.1) * np.cos(np.deg2rad(20.0))
    x0 = 49.5 - (1.5 / 0.1) * np.sin(np.deg2rad(20.0))
    blob = 12.0 * np.exp(-0.5 * (((yy - y0) ** 2 + (xx - x0) ** 2) / (1.8**2)))
    t_blob = compute_ring_tangentiality_2d(blob, r_ell, 1.5, mask)
    assert abs(t_blob) < 0.25, f"Round blob should have near-zero tangentiality, got {t_blob:.3f}"

    # Pure radial spike at constant theta=0 across r in [0.5", 3.0"]
    dth = np.arctan2(np.sin(th_ell), np.cos(th_ell))
    spike = 8.0 * np.exp(-0.5 * (dth / 0.08) ** 2) * ((r_ell >= 0.5) & (r_ell <= 3.0))
    t_spike = compute_ring_tangentiality_2d(spike, r_ell, 1.5, mask)
    assert t_spike < -0.45, f"Radial spike must have strong negative tangentiality, got {t_spike:.3f}"


def test_v12_companion_masking_and_hard_veto_enforcement():
    # Single blue ring at R=0.80" + bright round NISP-red companion galaxy at R=2.0" (theta=0)
    def vis_with_comp(r, th):
        ring1 = 2.2 * np.exp(-0.5 * ((r - 0.80) / 0.09) ** 2)
        dth = np.arctan2(np.sin(th), np.cos(th))
        comp = 0.8 * np.exp(-0.5 * (((r - 2.0) / 0.20) ** 2 + (dth / 0.10) ** 2))
        return ring1 + comp, ring1

    def h_with_comp(r, th):
        ring1 = 0.7 * np.exp(-0.5 * ((r - 0.80) / 0.10) ** 2)
        dth = np.arctan2(np.sin(th), np.cos(th))
        comp = 3.5 * np.exp(-0.5 * (((r - 2.0) / 0.22) ** 2 + (dth / 0.11) ** 2))
        return ring1 + comp, ring1

    b_comp, m_comp = _build_synthetic_bundle("RED_COMPANION", vis_with_comp, h_with_comp, q_mass=0.88, theta_e=0.80)
    sc_comp = score_lens_bundle(b_comp, subtract_deflector_bundle(b_comp, m_comp), m_comp)
    assert sc_comp.features["neighbor_flag"] == 1
    assert sc_comp.features["n_companions_masked"] >= 1
    assert sc_comp.features["dspl_score"] < 25.0
    assert sc_comp.features["veto_reason"] != ""

    # Verify EVERY hard veto caps score strictly < 25.0 and sets its reason tag
    clean_base = {
        "r1_arcsec": 0.8, "r2_arcsec": 1.6, "r_ratio": 2.0, "r_sep_arcsec": 0.8,
        "theta_e_match_err": 0.05, "snr_r1_vis": 12.0, "snr_r2_vis": 10.0,
        "snr_r1_nisp": 8.0, "snr_r2_nisp": 10.0, "snr_r1_sp_res": 4.0, "snr_r2_sp_res": 8.0,
        "az_cov_r1_deg": 180.0, "az_cov_r2_deg": 120.0, "sec_snr_r1": 7.0, "sec_snr_r2": 6.0,
        "n_az_peaks_r1": 2, "n_az_peaks_r2": 2, "tangential_r1": 0.55, "tangential_r2": 0.50,
        "circ_dual_peaks": 2, "polar_horiz_ratio": 0.35, "spiral_diag_power": 0.10,
        "spike_vert_power": 0.05, "delta_color_vis_h": 1.0, "delta_color_y_h": 0.4,
        "color_diff_dual_snr": 5.0, "double_impostor_pen": 0.0, "raytrace_gain": 0.8,
        "central_chi2_red": 2.0, "neighbor_flag": 0, "lens_sersic_n": 4.0,
        "inspection_consensus_75": "Success", "eclipse_multi_gal_votes": 0, "mass_q": 0.80,
    }
    base_sc, base_veto = compute_composite_score(clean_base)
    assert base_veto == "" and base_sc > 65.0

    veto_cases = [
        ({"central_chi2_red": 14.1, "r1_arcsec": 1.6, "r2_arcsec": 2.4}, "high_core_residual"),
        ({"inspection_consensus_75": "Failure"}, "eclipse_failure"),
        ({"inspection_consensus_75": "Multi Galaxy Lens"}, "multi_galaxy_lens"),
        ({"eclipse_multi_gal_votes": 2}, "multi_galaxy_lens"),
        ({"theta_e_match_err": 0.48}, "theta_e_mismatch"),
        ({"r_ratio": 1.31}, "r_ratio_too_tight"),
        ({"delta_color_vis_h": 0.15}, "achromatic_rings"),
        ({"raytrace_gain": 0.0}, "no_raytrace_gain"),
        ({"az_cov_r2_deg": 30.0, "sec_snr_r2": 1.0, "n_az_peaks_r2": 1}, "single_blob_ring"),
        ({"tangential_r1": -0.20}, "non_tangential_arc"),
        ({"mass_q": 0.55, "circ_dual_peaks": 1}, "elliptical_ring_split"),
    ]
    for overrides, expected_tag in veto_cases:
        s, v = compute_composite_score({**clean_base, **overrides})
        assert expected_tag in v, f"Expected {expected_tag} in veto_reason, got {v!r}"
        assert s < 25.0, f"Vetoed candidate ({expected_tag}) must be capped < 25.0, got {s}"


def test_v13_negative_oversubtraction_moat_returns_nan_color():
    """Verify negative H-band oversubtraction moats return NaN rather than clamping to 4-5 mag."""
    n = 60
    r_ell, _ = compute_elliptical_polar_coords((n, n), (29.5, 29.5), q=1.0, pa_east_of_north_deg=0.0)
    rng = np.random.default_rng(7)
    vis_flux = 3.0 * np.exp(-0.5 * ((r_ell - 1.5) / 0.12) ** 2) + rng.normal(0.0, 0.05, (n, n))
    # Deep negative oversubtraction moat along r_ell=1.5 in H
    h_moat = -1.5 * np.exp(-0.5 * ((r_ell - 1.5) / 0.15) ** 2) + rng.normal(0.0, 0.05, (n, n))
    weight_snr = vis_flux / 0.05
    col = _measure_annulus_ab_color(vis_flux, h_moat, weight_snr, r_ell, 1.5)
    assert np.isnan(col), f"Oversubtraction moat must yield NaN AB color, got {col}"
