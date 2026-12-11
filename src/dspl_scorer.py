"""Stage 3B: Physics-Based Double-Source-Plane Lens (DSPL) Scorer (v1.3).

First-principles gravitational lensing & signal-processing diagnostics:
1. Calibrated AB microJansky flux conversion using per-HDU `MAGZERO`.
2. Pre-scoring compact-companion galaxy / foreground star masking (`detect_compact_companions`)
   using 2D second-moment roundness (`b/a`), azimuthal compactness, NISP-red signature, and
   opposite-hemisphere counter-image protection (so real symmetric rings survive while isolated
   companion galaxies are masked out before SNR, SP-residual, and color extraction).
3. Elliptical iso-potential coordinates `r_ell = sqrt(q * u^2 + v^2 / q)` aligned with ECLIPSE's
   sky-frame mass model `(q, PA)`, cross-checked against circular coordinates (`q = 1.0`) whenever
   `mass_q < 0.65` to prevent elliptical-coordinate ring splitting.
4. Isotropic 2D image-plane tangentiality (`compute_ring_tangentiality_2d`) projecting `grad(I)`
   onto `e_r = grad(r_ell)/|grad(r_ell)|` and `e_theta` across the full ring thickness (`+-0.25"`),
   guaranteed positive for tangential arcs, ~0 for round blobs, negative for radial spikes.
5. Anti-single-blob / multi-azimuth arc gate requiring `az_cov >= 45 deg` on BOTH `R1` and `R2`,
   plus either remaining `SNR >= 3.5` after masking the brightest `30 deg` sector OR >= 2 distinct
   azimuthal peaks.
6. Enforced hard vetoes (capped `< 25.0` in `dspl_score` and excluded from `v_novel_leaderboard`):
   - `high_core_residual` whenever `central_chi2_red > 6.0`,
   - `eclipse_failure` (`inspection_consensus_75 == 'Failure'`),
   - `multi_galaxy_lens` (`inspection_consensus_75 == 'Multi Galaxy Lens'` or `eclipse_multi_gal_votes >= 2`),
   - `theta_e_mismatch` (`theta_e_match_err > 0.35`),
   - `r_ratio_too_tight` (`r_ratio < 1.35`),
   - `achromatic_rings` (`delta_color_vis_h < 0.30` mag),
   - `no_raytrace_gain` (`raytrace_gain <= 0.05`),
   - `single_blob_ring`, `non_tangential_arc`, `elliptical_ring_split`, `diffraction_spike`,
     `single_plane_double_like`, `spiral_disk_deflector`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation, gaussian_filter, gaussian_filter1d, label

from src.config import (
    MIN_RING_SEP_ARCSEC,
    PIXEL_SCALE_ARCSEC,
    PSF_FWHM_ARCSEC,
    R_MAX_ARCSEC,
    R_MIN_ARCSEC,
    SCORER_VERSION,
)
from src.fetch_euclid import LensCutoutBundle
from src.sersic_subtract import SubtractionResult, _sky_center_to_pixel


@dataclass
class DSPLScoreOutput:
    """Full scoring output: ~38 scalar physical features + diagnostic 2D maps for visualization."""

    features: dict[str, Any]
    polar_r_arcsec: np.ndarray
    polar_theta_deg: np.ndarray
    polar_vis_snr: np.ndarray
    polar_nisp_snr: np.ndarray
    polar_color_diff_snr: np.ndarray
    radial_profile_vis: np.ndarray
    radial_profile_nisp: np.ndarray
    radial_color_vis_h: np.ndarray
    color_diff_map: np.ndarray | None = None
    vis_sp_residual: np.ndarray | None = None
    companion_mask: np.ndarray | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def to_microjy(flux: np.ndarray, magzero: float) -> np.ndarray:
    """Convert raw image flux with AB zeropoint `magzero` into microJanskys (AB ZP = 23.9)."""
    scale = 10.0 ** (-0.4 * (float(magzero) - 23.9))
    return flux.astype(np.float64) * scale


def psf_match_vis_to_h(vis_img: np.ndarray, pixscale: float = PIXEL_SCALE_ARCSEC) -> np.ndarray:
    """Convolve native VIS (0.17" FWHM) down to NISP H (0.42" FWHM) for unbiased color comparison."""
    fwhm_diff_sq = max(PSF_FWHM_ARCSEC["H"] ** 2 - PSF_FWHM_ARCSEC["VIS"] ** 2, 0.01)
    sigma_pix = (np.sqrt(fwhm_diff_sq) / 2.354820045) / pixscale
    return gaussian_filter(vis_img.astype(np.float64), sigma=sigma_pix)


def compute_elliptical_polar_coords(
    shape: tuple[int, int],
    center_yx: tuple[float, float],
    q: float,
    pa_east_of_north_deg: float,
    pixscale: float = PIXEL_SCALE_ARCSEC,
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(r_ell_arcsec, theta_ell_rad)` in sky-aligned elliptical iso-potential coordinates."""
    h, w = shape
    cy, cx = center_yx
    q_c = float(np.clip(q if np.isfinite(q) else 0.85, 0.35, 1.0))
    pa_rad = np.deg2rad(float(pa_east_of_north_deg if np.isfinite(pa_east_of_north_deg) else 0.0))

    yy, xx = np.mgrid[0:h, 0:w]
    dy = yy - cy
    dx = xx - cx
    # North-up (+y = N), East-left (-x = E): unit vector along PA east-of-north = (cos(pa), -sin(pa))
    u_maj = dy * np.cos(pa_rad) - dx * np.sin(pa_rad)
    v_min = dy * np.sin(pa_rad) + dx * np.cos(pa_rad)

    r_ell = np.sqrt(q_c * (u_maj**2) + (v_min**2) / q_c) * pixscale
    theta_ell = np.arctan2(v_min / np.sqrt(q_c), u_maj * np.sqrt(q_c))
    return r_ell, theta_ell


def detect_compact_companions(
    vis_snr: np.ndarray,
    nisp_snr: np.ndarray,
    vis_m_ujy: np.ndarray,
    h_ujy: np.ndarray | None,
    r_ell: np.ndarray,
    theta_ell: np.ndarray,
    base_mask: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Detect and mask compact, round companion galaxies / foreground stars in [0.65", 4.5"].

    Protects real gravitationally lensed rings by checking:
    1. Low elongation (2D second-moment axis ratio `b/a >= 0.52`),
    2. Compact azimuthal footprint (`az_span < 42 deg`),
    3. Bright NISP-red galaxy signature (`peak_nisp >= 6.5` & red `VIS-H > 0.8` or no counter-image)
       OR very bright isolated VIS/NISP blob (`>= 14 sigma`) with no opposite-hemisphere counter-image.
    """
    ring_zone = (r_ell >= 0.65) & (r_ell <= 4.45) & ~base_mask
    seed = ring_zone & ((nisp_snr > 5.5) | (vis_snr > 12.0))
    labeled, n_comp = label(seed)
    comp_mask = np.zeros_like(base_mask, dtype=bool)
    n_flagged = 0

    for cid in range(1, n_comp + 1):
        c = labeled == cid
        area = int(np.sum(c))
        if area < 5:
            continue
        ys, xs = np.nonzero(c)
        w = np.maximum(np.maximum(nisp_snr[c], vis_snr[c]), 0.1).astype(np.float64)
        wsum = float(np.sum(w))
        my = float(np.sum(w * ys) / wsum)
        mx = float(np.sum(w * xs) / wsum)

        # Flux-weighted 2D second-moment covariance -> axis ratio b/a
        cyy = float(np.sum(w * (ys - my) ** 2) / wsum) + 0.08
        cxx = float(np.sum(w * (xs - mx) ** 2) / wsum) + 0.08
        cyx = float(np.sum(w * (ys - my) * (xs - mx)) / wsum)
        tr = cyy + cxx
        det = max(cyy * cxx - cyx * cyx, 0.0)
        disc = np.sqrt(max(0.25 * tr * tr - det, 0.0))
        l1 = max(0.5 * tr + disc, 1e-6)
        l2 = max(0.5 * tr - disc, 1e-6)
        b_over_a = float(np.sqrt(l2 / l1))

        # Azimuthal extent
        th_c = theta_ell[c]
        r_bar = float(np.hypot(np.mean(np.cos(th_c)), np.mean(np.sin(th_c))))
        az_span_deg = float(np.rad2deg(np.sqrt(max(-2.0 * np.log(max(r_bar, 1e-4)), 0.0))) * 2.355)
        rc = float(np.median(r_ell[c]))
        th_med = float(np.arctan2(np.mean(np.sin(th_c)), np.mean(np.cos(th_c))))
        pk_nisp = float(np.max(nisp_snr[c]))
        pk_vis = float(np.max(vis_snr[c]))

        # Optical-to-IR color of this compact source
        if h_ujy is not None:
            fv = float(np.sum(vis_m_ujy[c]))
            fh = float(np.sum(h_ujy[c]))
            col_vh = -2.5 * np.log10(max(fv, 1e-4) / max(fh, 1e-4)) if fh > 0 else 0.0
        else:
            col_vh = 0.0

        # Opposite-hemisphere counter-image protection (real rings/quads have opposite-side flux)
        dth_opp = np.abs(np.arctan2(np.sin(theta_ell - (th_med + np.pi)), np.cos(theta_ell - (th_med + np.pi))))
        opp_zone = (np.abs(r_ell - rc) <= 0.45) & (dth_opp <= np.deg2rad(55.0)) & ~base_mask
        opp_nisp = float(np.max(nisp_snr[opp_zone])) if np.any(opp_zone) else 0.0
        opp_vis = float(np.max(vis_snr[opp_zone])) if np.any(opp_zone) else 0.0
        no_counter = (pk_nisp > 2.8 * max(opp_nisp, 1.5)) if pk_nisp >= pk_vis else (pk_vis > 3.2 * max(opp_vis, 1.5))

        is_red_companion = (
            (b_over_a >= 0.52)
            and (az_span_deg < 42.0)
            and (pk_nisp >= 6.5)
            and (col_vh > 0.8 or no_counter)
        )
        is_bright_blob = (
            (b_over_a >= 0.60)
            and (az_span_deg < 32.0)
            and (max(pk_vis, pk_nisp) >= 14.0)
            and no_counter
        )
        if is_red_companion or is_bright_blob:
            comp_mask |= binary_dilation(c, iterations=2)
            n_flagged += 1

    return comp_mask, n_flagged


def compute_ring_tangentiality_2d(
    snr_2d: np.ndarray,
    r_ell: np.ndarray,
    r_target: float,
    mask: np.ndarray | None = None,
    half_width: float = 0.25,
) -> float:
    """Isotropic 2D image-plane tangential alignment score in [-1, +1].

    Projects `grad(I)` across the full ring annulus (`|r_ell - R| <= half_width`) onto the exact
    local iso-potential normal `e_r = grad(r_ell)/|grad(r_ell)|` and tangent `e_theta`:
      T = (sum w g_r^2 - sum w g_theta^2) / (sum w g_r^2 + sum w g_theta^2).
    - Tangential Einstein ring / arc: T > 0 (typically +0.3 to +0.85)
    - Round isotropic blob / companion: T ~ 0
    - Radial streak / diffraction spike: T < 0
    """
    valid = np.isfinite(snr_2d)
    if mask is not None and mask.shape == snr_2d.shape:
        valid &= ~mask
    clean = np.where(valid, snr_2d.astype(np.float64), 0.0)
    sm = gaussian_filter(clean, sigma=0.8)
    gy, gx = np.gradient(sm)
    ry, rx = np.gradient(r_ell)
    rn = np.maximum(np.hypot(ry, rx), 1e-8)
    er_y, er_x = ry / rn, rx / rn
    et_y, et_x = -er_x, er_y

    gr = gy * er_y + gx * er_x
    gt = gy * et_y + gx * et_x

    ann = (np.abs(r_ell - r_target) <= half_width) & valid
    if not np.any(ann):
        return 0.0
    pos = ann & (sm > 1.0)
    sel = pos if int(np.sum(pos)) >= 6 else ann
    w = np.maximum(sm[sel], 0.1) ** 2
    er = float(np.sum(w * (gr[sel] ** 2)))
    et = float(np.sum(w * (gt[sel] ** 2)))
    return float((er - et) / max(er + et, 1e-8))


def unwrap_to_polar(
    img: np.ndarray,
    r_ell: np.ndarray,
    theta_ell: np.ndarray,
    mask: np.ndarray | None = None,
    r_min: float = R_MIN_ARCSEC,
    r_max: float = R_MAX_ARCSEC,
    dr: float = 0.10,
    n_theta: int = 72,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bin a 2D map into a regular `(n_r, n_theta)` elliptical polar grid."""
    r_edges = np.arange(r_min - dr / 2.0, r_max + dr, dr)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    t_edges = np.linspace(-np.pi, np.pi, n_theta + 1)
    t_centers_deg = np.rad2deg(0.5 * (t_edges[:-1] + t_edges[1:]))

    valid = np.isfinite(img)
    if mask is not None and mask.shape == img.shape:
        valid &= ~mask

    r_idx = np.digitize(r_ell, r_edges) - 1
    t_idx = np.digitize(theta_ell, t_edges) - 1
    t_idx = np.clip(t_idx, 0, n_theta - 1)

    n_r = len(r_centers)
    grid = np.full((n_r, n_theta), np.nan, dtype=np.float64)
    in_bounds = valid & (r_idx >= 0) & (r_idx < n_r)
    if not np.any(in_bounds):
        return r_centers, t_centers_deg, grid

    flat_cell = r_idx[in_bounds] * n_theta + t_idx[in_bounds]
    vals = img[in_bounds].astype(np.float64)
    sums = np.bincount(flat_cell, weights=vals, minlength=n_r * n_theta)
    cnts = np.bincount(flat_cell, minlength=n_r * n_theta)
    filled = cnts > 0
    grid_flat = np.full(n_r * n_theta, np.nan, dtype=np.float64)
    grid_flat[filled] = sums[filled] / cnts[filled]
    grid = grid_flat.reshape(n_r, n_theta)
    return r_centers, t_centers_deg, grid


def _radial_arc_strength(
    polar_snr: np.ndarray,
    r_centers: np.ndarray | None = None,
    snr_thresh: float = 2.0,
    suppress_core_dipole: bool = True,
) -> np.ndarray:
    """Compute robust tangential arc strength per radial bin from an `(n_r, n_theta)` SNR grid."""
    n_r, _n_t = polar_snr.shape
    prof = np.zeros(n_r, dtype=np.float64)
    for i in range(n_r):
        row = polar_snr[i]
        finite = np.isfinite(row)
        if not np.any(finite):
            continue
        clean = np.where(finite, row, 0.0)
        sm = gaussian_filter1d(clean, sigma=1.2, mode="wrap")
        if suppress_core_dipole and r_centers is not None and float(r_centers[i]) < 0.62:
            pos_pk = float(np.max(sm))
            neg_tr = float(np.min(sm))
            if pos_pk > 0 and neg_tr < -2.5 and abs(neg_tr) >= 0.50 * pos_pk:
                continue
        above = sm > snr_thresh
        n_above = int(np.sum(above))
        if n_above == 0:
            continue
        clipped = np.minimum(sm[above], 12.0)
        prof[i] = float(np.mean(clipped) * np.sqrt(min(n_above, 36) / 3.0))
    return prof


def _find_radial_peaks(
    profile: np.ndarray,
    r_centers: np.ndarray,
    min_prom: float = 1.6,
    min_sep_arcsec: float = MIN_RING_SEP_ARCSEC,
) -> list[int]:
    """Find local maxima in a 1D radial profile with smooth denoising."""
    sm = gaussian_filter1d(profile, sigma=0.85, mode="nearest")
    n = len(sm)
    peaks: list[int] = []
    for i in range(1, n - 1):
        if sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] >= min_prom:
            peaks.append(i)
    if n >= 2 and sm[0] > sm[1] and sm[0] >= min_prom * 1.2:
        peaks.append(0)
    peaks.sort(key=lambda idx: sm[idx], reverse=True)
    selected: list[int] = []
    for idx in peaks:
        if all(abs(r_centers[idx] - r_centers[s]) >= min_sep_arcsec * 0.85 for s in selected):
            selected.append(idx)
    return selected[:8]


def _ring_azimuthal_stats(
    polar_snr: np.ndarray,
    r_idx: int,
    snr_thresh: float = 2.0,
) -> tuple[float, float, float, float, float, int]:
    """Return `(peak_snr, az_cov_deg, peak_theta_deg, r_bar, sec_snr_after_30deg_mask, n_az_peaks)`.

    Anti-single-blob diagnostics:
    - `sec_snr_after_30deg_mask`: maximum smoothed SNR remaining outside a 30-deg sector centered
      on the brightest azimuth (`peak_theta +- 15 deg`).
    - `n_az_peaks`: count of distinct azimuthal local maxima `>= 2.5 sigma` separated by `>= 35 deg`.
    """
    n_r, n_t = polar_snr.shape
    lo = max(0, r_idx - 1)
    hi = min(n_r, r_idx + 2)
    slab = polar_snr[lo:hi, :]
    finite_any = np.any(np.isfinite(slab), axis=0)
    band_max = np.zeros(n_t, dtype=np.float64)
    if np.any(finite_any):
        band_max[finite_any] = np.nanmax(slab[:, finite_any], axis=0)
    sm = gaussian_filter1d(band_max, sigma=1.2, mode="wrap")
    above = sm > snr_thresh
    n_above = int(np.sum(above))
    bin_deg = 360.0 / n_t
    az_cov_deg = float(n_above * bin_deg)
    peak_snr = float(np.max(sm)) if sm.size else 0.0
    peak_idx = int(np.argmax(sm))
    peak_theta_deg = float(-180.0 + (peak_idx + 0.5) * bin_deg)

    # Mask out the single brightest 30-deg azimuthal sector (+-15 deg around peak_idx)
    half_bins = int(round(15.0 / bin_deg))
    idx_arr = np.arange(n_t)
    circ_dist = np.minimum((idx_arr - peak_idx) % n_t, (peak_idx - idx_arr) % n_t)
    outside_brightest = circ_dist > half_bins
    sec_snr = float(np.max(sm[outside_brightest])) if np.any(outside_brightest) else 0.0

    # Count distinct azimuthal local maxima >= 2.5 sigma separated by >= 35 deg
    cand_az: list[int] = []
    for k in range(n_t):
        if sm[k] >= 2.5 and sm[k] >= sm[(k - 1) % n_t] and sm[k] >= sm[(k + 1) % n_t]:
            cand_az.append(k)
    cand_az.sort(key=lambda k: sm[k], reverse=True)
    min_sep_bins = int(round(35.0 / bin_deg))
    kept_az: list[int] = []
    for k in cand_az:
        if all(min((k - s) % n_t, (s - k) % n_t) >= min_sep_bins for s in kept_az):
            kept_az.append(k)
    n_az_peaks = len(kept_az)

    # Brightness-invariant circular resultant length R_bar
    pos_w = np.where(sm > max(snr_thresh, 0.35 * peak_snr), sm, 0.0)
    w_sum = float(np.sum(pos_w))
    if w_sum > 0:
        thetas = np.linspace(-np.pi, np.pi, n_t, endpoint=False) + (np.pi / n_t)
        r_bar = float(np.hypot(np.sum(pos_w * np.cos(thetas)), np.sum(pos_w * np.sin(thetas))) / w_sum)
    else:
        r_bar = 0.0

    return peak_snr, az_cov_deg, peak_theta_deg, r_bar, sec_snr, n_az_peaks


def _polar_fft_impostor_metrics(polar_vis: np.ndarray) -> tuple[float, float, float]:
    """Decompose 2D FFT power of polar unwrap into horizontal (rings), vertical (spikes), diagonal (spirals)."""
    clean = np.where(np.isfinite(polar_vis), np.clip(polar_vis, -5.0, 15.0), 0.0)
    clean = clean - np.mean(clean)
    if np.std(clean) < 1e-6:
        return 0.0, 0.0, 0.0
    win_r = np.hanning(clean.shape[0])[:, None]
    spec = np.abs(np.fft.fft2(clean * win_r)) ** 2
    fr = np.fft.fftfreq(clean.shape[0])[:, None]
    ft = np.fft.fftfreq(clean.shape[1])[None, :]
    kr = np.abs(fr)
    kt = np.abs(ft)
    tot = float(np.sum(spec[(kr > 0.02) | (kt > 0.02)]))
    if tot <= 1e-12:
        return 0.0, 0.0, 0.0

    horiz_mask = (kr >= 0.04) & (kt <= 0.05)
    vert_mask = (kt >= 0.05) & (kr <= 0.03)
    ratio = np.divide(kr, np.maximum(kt, 1e-6))
    diag_mask = (kr >= 0.04) & (kt >= 0.03) & (ratio >= 0.35) & (ratio <= 3.0)

    horiz_ratio = float(np.sum(spec[horiz_mask]) / tot)
    vert_ratio = float(np.sum(spec[vert_mask]) / tot)
    diag_ratio = float(np.sum(spec[diag_mask]) / tot)
    return horiz_ratio, vert_ratio, diag_ratio


def _measure_annulus_ab_color(
    flux1_ujy: np.ndarray,
    flux2_ujy: np.ndarray,
    weight_snr: np.ndarray,
    r_ell: np.ndarray,
    r_target: float,
    mask: np.ndarray | None = None,
    half_width: float = 0.22,
) -> float:
    """Measure calibrated AB color (band1 - band2) over unmasked arc pixels, rejecting oversubtraction moats."""
    ann = (np.abs(r_ell - r_target) <= half_width) & np.isfinite(flux1_ujy) & np.isfinite(flux2_ujy)
    if mask is not None:
        ann &= ~mask
    if not np.any(ann):
        return float("nan")
    arc = ann & (weight_snr > 1.5)
    sel = arc if int(np.sum(arc)) >= 6 else ann
    n_sel = int(np.sum(sel))
    f1 = float(np.sum(flux1_ujy[sel]))
    f2 = float(np.sum(flux2_ujy[sel]))

    def _sum_sigma(vals_ann: np.ndarray) -> float:
        med = float(np.median(vals_ann))
        mad = float(np.median(np.abs(vals_ann - med)))
        pix_sig = 1.4826 * mad if mad > 0.0 else float(np.std(vals_ann))
        pix_sig = max(pix_sig, 1e-4)
        return float(np.sqrt(max(n_sel, 1)) * pix_sig)

    sum_sig1 = _sum_sigma(flux1_ujy[ann])
    sum_sig2 = _sum_sigma(flux2_ujy[ann])

    # Significant negative flux indicates an oversubtraction moat -> invalidate color instead of clamping!
    if f1 < -2.5 * sum_sig1 or f2 < -2.5 * sum_sig2:
        return float("nan")

    # Genuine faint non-detection uses honest 2-sigma integrated annulus upper limit
    f1 = max(f1, 2.0 * sum_sig1)
    f2 = max(f2, 2.0 * sum_sig2)
    return float(np.clip(-2.5 * np.log10(f1 / f2), -3.5, 4.5))


def _rescaled_raytrace_test(
    sec_snr_map: np.ndarray,
    r_ell: np.ndarray,
    theta_ell: np.ndarray,
    r_secondary: float,
    center_yx: tuple[float, float],
    defl_y: np.ndarray | None,
    defl_x: np.ndarray | None,
    mask: np.ndarray | None = None,
    pixscale: float = PIXEL_SCALE_ARCSEC,
) -> tuple[float, float]:
    """5-ms physics check: ray-trace secondary ring arc clusters under `beta = theta - lambda * alpha_1`."""
    if defl_y is None or defl_x is None or defl_y.shape != sec_snr_map.shape:
        return float("nan"), 0.0

    h, w = sec_snr_map.shape
    cy, cx = center_yx
    yy, xx = np.mgrid[0:h, 0:w]
    th_y = (yy - cy) * pixscale
    th_x = (xx - cx) * pixscale

    # Self-verify deflection sign: for positive gravitational mass, alpha . theta > 0 globally
    outer = (r_ell >= 0.4) & (r_ell <= 3.5)
    ay = defl_y.astype(np.float64)
    ax = defl_x.astype(np.float64)
    if np.any(outer):
        if float(np.nanmedian(ay[outer] * th_y[outer])) < 0:
            ay = -ay
        if float(np.nanmedian(ax[outer] * th_x[outer])) < 0:
            ax = -ax

    sel = (np.abs(r_ell - r_secondary) <= 0.30) & (sec_snr_map > 2.2) & np.isfinite(sec_snr_map)
    if mask is not None:
        sel &= ~mask
    if int(np.sum(sel)) < 8:
        return float("nan"), 0.0

    t_vals = theta_ell[sel]
    r_bar = float(np.hypot(np.mean(np.cos(t_vals)), np.mean(np.sin(t_vals))))
    if r_bar > 0.85:
        return float("nan"), 0.0

    ty_s = th_y[sel]
    tx_s = th_x[sel]
    ay_s = ay[sel]
    ax_s = ax[sel]
    weights = np.minimum(sec_snr_map[sel], 15.0) ** 2
    weights /= np.sum(weights)

    lambdas = np.linspace(0.40, 2.50, 43)
    disps = np.empty_like(lambdas)
    for k, lam in enumerate(lambdas):
        by = ty_s - lam * ay_s
        bx = tx_s - lam * ax_s
        my = float(np.sum(weights * by))
        mx = float(np.sum(weights * bx))
        disps[k] = float(np.sqrt(np.sum(weights * ((by - my) ** 2 + (bx - mx) ** 2)) + 1e-4))

    idx_one = int(np.argmin(np.abs(lambdas - 1.0)))
    disp_one = float(disps[idx_one])
    best_idx = int(np.argmin(disps))
    lam_best = float(lambdas[best_idx])
    disp_best = float(disps[best_idx])

    if abs(lam_best - 1.0) < 0.12:
        return round(lam_best, 3), 0.0
    gain = float(np.clip(np.log(max(disp_one, 1e-4) / max(disp_best, 1e-4)), 0.0, 2.5))
    return round(lam_best, 3), round(gain, 4)


def compute_composite_score(feat: dict[str, Any]) -> tuple[float, str]:
    """Deterministic v1.2 physics score with enforced hard vetoes (< 25.0 score cap).

    Any non-empty `veto_reason` caps `dspl_score <= 24.9` and excludes the row from
    `v_novel_leaderboard`, digest top-30, and `Candidates/`.
    """
    r1 = float(feat.get("r1_arcsec") or 0.0)
    r2 = float(feat.get("r2_arcsec") or 0.0)
    r_ratio = float(feat.get("r_ratio") or 1.0)
    r_sep = float(feat.get("r_sep_arcsec") or 0.0)
    if r1 <= 0 or r2 <= 0 or r_sep < MIN_RING_SEP_ARCSEC * 0.85:
        return 0.0, "no_dual_rings"

    snr_r1_vis = float(feat.get("snr_r1_vis") or 0.0)
    snr_r2_vis = float(feat.get("snr_r2_vis") or 0.0)
    snr_r1_nisp = float(feat.get("snr_r1_nisp") or 0.0)
    snr_r2_nisp = float(feat.get("snr_r2_nisp") or 0.0)
    snr_r1_sp = float(feat.get("snr_r1_sp_res") or 0.0)
    snr_r2_sp = float(feat.get("snr_r2_sp_res") or 0.0)

    s1 = max(snr_r1_vis, snr_r1_nisp)
    s2 = max(snr_r2_vis, snr_r2_nisp)
    min_ring_snr = min(s1, s2)
    if min_ring_snr < 2.2:
        return 0.0, "weak_secondary_ring"

    # 1. Dual-ring detection significance
    dual_snr_term = 16.0 * np.tanh(min_ring_snr / 5.5) + 6.0 * np.tanh(max(s1, s2) / 8.0)

    # 2. Single-plane incompatibility bonus
    sp_peak = max(snr_r1_sp, snr_r2_sp)
    sp_res_term = 14.0 * np.tanh(max(sp_peak - 2.0, 0.0) / 5.0)

    # 3. Smooth cosmological ratio prior (peaking on [1.35, 2.50], soft taper above 2.50)
    if 1.35 <= r_ratio <= 2.50:
        ratio_prior = 1.0
    elif 1.15 <= r_ratio < 1.35:
        ratio_prior = 0.70 + 0.30 * ((r_ratio - 1.15) / 0.20)
    elif 2.50 < r_ratio <= 3.30:
        ratio_prior = max(0.30, 1.0 - 0.70 * ((r_ratio - 2.50) / 0.80))
    else:
        ratio_prior = 0.20

    # 4. PSF-matched optical-to-IR color contrast (achromaticity violation)
    d_vh = abs(float(feat.get("delta_color_vis_h") or 0.0))
    d_yh = abs(float(feat.get("delta_color_y_h") or 0.0))
    cd_dual = float(feat.get("color_diff_dual_snr") or 0.0)
    color_term = 18.0 * np.tanh(d_vh / 0.75) + 6.0 * np.tanh(d_yh / 0.55) + 8.0 * np.tanh(max(cd_dual - 2.0, 0.0) / 5.0)

    # 5. Tangential arc morphology & multi-azimuth coverage
    az1 = float(feat.get("az_cov_r1_deg") or 0.0)
    az2 = float(feat.get("az_cov_r2_deg") or 0.0)
    tan1 = float(feat.get("tangential_r1") or 0.0)
    tan2 = float(feat.get("tangential_r2") or 0.0)
    morph_term = (
        10.0 * np.tanh(min(az1, az2) / 55.0)
        + 8.0 * np.clip(0.5 * (tan1 + tan2), -0.5, 1.0)
        + 6.0 * np.clip(float(feat.get("polar_horiz_ratio") or 0.0) * 3.0, 0.0, 1.0)
    )

    # 6. Primary ring match to ECLIPSE Einstein radius
    te_err = float(feat.get("theta_e_match_err") if feat.get("theta_e_match_err") is not None else 0.5)
    te_bonus = 6.0 * np.exp(-((te_err / 0.30) ** 2))

    # 7. Rescaled multi-plane ray-trace collapse bonus
    rt_gain = float(feat.get("raytrace_gain") or 0.0)
    raytrace_term = 12.0 * np.tanh(rt_gain / 0.70)

    # ---------------- ENFORCED HARD VETOES ----------------
    veto_reasons: list[str] = []
    soft_penalty = 0.0

    # A. Core subtraction blow-up (ALWAYS trigger for central_chi2_red > 6.0!)
    chi2_c = feat.get("central_chi2_red")
    if chi2_c is not None and np.isfinite(chi2_c) and float(chi2_c) > 6.0:
        veto_reasons.append("high_core_residual")

    # B. ECLIPSE visual inspection metadata vetoes
    cons = str(feat.get("inspection_consensus_75") or "").strip()
    mg_votes = int(feat.get("eclipse_multi_gal_votes") or 0)
    if cons == "Failure":
        veto_reasons.append("eclipse_failure")
    if cons == "Multi Galaxy Lens" or mg_votes >= 2:
        veto_reasons.append("multi_galaxy_lens")
    if cons == "Unsure If Lens":
        veto_reasons.append("unsure_if_lens")

    # C. Strict geometry, color, and ray-trace gates
    if te_err > 0.35:
        veto_reasons.append("theta_e_mismatch")
    if r_ratio < 1.35:
        veto_reasons.append("r_ratio_too_tight")
    if d_vh < 0.30:
        veto_reasons.append("achromatic_rings")
    if rt_gain <= 0.05:
        veto_reasons.append("no_raytrace_gain")

    # D. Anti-single-blob / multi-azimuth arc gate on BOTH R1 and R2
    sec1 = float(feat.get("sec_snr_r1") or 0.0)
    sec2 = float(feat.get("sec_snr_r2") or 0.0)
    npk1 = int(feat.get("n_az_peaks_r1") or 0)
    npk2 = int(feat.get("n_az_peaks_r2") or 0)
    r1_multi = (az1 >= 45.0) and (sec1 >= 3.5 or npk1 >= 2)
    r2_multi = (az2 >= 45.0) and (sec2 >= 3.5 or npk2 >= 2)
    if not (r1_multi and r2_multi):
        veto_reasons.append("single_blob_ring")

    # E. Positive 2D tangential alignment gate on BOTH R1 and R2
    if tan1 <= 0.02 or tan2 <= 0.02:
        veto_reasons.append("non_tangential_arc")

    # F. Elliptical-coordinate ring-splitting guard when mass_q < 0.65
    mass_q = feat.get("mass_q")
    circ_pks = feat.get("circ_dual_peaks")
    if mass_q is not None and np.isfinite(mass_q) and float(mass_q) < 0.65:
        if circ_pks is not None and int(circ_pks) < 2:
            veto_reasons.append("elliptical_ring_split")

    # G. Classic morphological impostor vetoes (doubles, spirals, spikes)
    dbl_pen = float(feat.get("double_impostor_pen") or 0.0)
    if dbl_pen > 0.35:
        veto_reasons.append("single_plane_double_like")

    spiral_pow = float(feat.get("spiral_diag_power") or 0.0)
    sersic_n = feat.get("lens_sersic_n")
    is_disk = sersic_n is not None and np.isfinite(sersic_n) and float(sersic_n) < 1.7
    if spiral_pow > 0.35 and is_disk:
        veto_reasons.append("spiral_disk_deflector")
    elif is_disk:
        soft_penalty += 6.0

    spike_pow = float(feat.get("spike_vert_power") or 0.0)
    if spike_pow > 0.25:
        veto_reasons.append("diffraction_spike")

    # Soft penalty if a companion had to be masked within the search annulus (does not hard-veto
    # a genuine DSPL whose two rings survived companion masking cleanly!)
    if int(feat.get("neighbor_flag") or 0) > 0:
        soft_penalty += 4.0

    raw_score = (dual_snr_term + sp_res_term + color_term + morph_term + te_bonus + raytrace_term) * ratio_prior - soft_penalty
    raw_score = float(np.clip(raw_score, 0.0, 100.0))

    if veto_reasons:
        # Strictly cap any vetoed candidate below 25.0/100 (and exclude via v_novel_leaderboard)
        capped = min(raw_score * 0.28, 24.9)
        return round(float(np.clip(capped, 0.0, 24.9)), 3), ";".join(veto_reasons)

    return round(raw_score, 3), ""


def rescore_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute `dspl_score` and `veto_reason` offline from stored feature columns (<0.1s for 15k rows)."""
    out = df.copy()
    scores = []
    reasons = []
    for _, row in out.iterrows():
        s, r = compute_composite_score(row.to_dict())
        scores.append(s)
        reasons.append(r)
    out["dspl_score"] = scores
    out["veto_reason"] = reasons
    return out


def score_lens_bundle(
    bundle: LensCutoutBundle,
    subtractions: dict[str, SubtractionResult],
    lens_meta: dict[str, Any] | None = None,
) -> DSPLScoreOutput:
    """Score a single lens from its multi-band cutouts and deflector subtractions (v1.2)."""
    meta = lens_meta or {}
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    vis_sub = subtractions.get("VIS")
    if vis_sub is None:
        first_band = next(iter(subtractions.keys()))
        vis_sub = subtractions[first_band]
        vis_rms = bundle.rms[first_band]
        vis_zp = bundle.magzero.get(first_band, 24.5)
    else:
        vis_rms = bundle.rms["VIS"]
        vis_zp = bundle.magzero.get("VIS", 24.5)

    shape = vis_sub.lens_residual.shape
    pixscale = bundle.pixel_scale
    q_mass = float(meta.get("mass_q") or meta.get("lens_q") or 0.85)
    pa_mass = float(meta.get("mass_pa_deg") if meta.get("mass_pa_deg") is not None else (meta.get("lens_pa_deg") or 0.0))
    east = meta.get("mass_east_arcsec") if meta.get("mass_east_arcsec") is not None else meta.get("lens_east_arcsec")
    north = meta.get("mass_north_arcsec") if meta.get("mass_north_arcsec") is not None else meta.get("lens_north_arcsec")
    theta_e = meta.get("theta_e")
    theta_e_f = float(theta_e) if theta_e is not None and np.isfinite(theta_e) else float("nan")

    center_yx = _sky_center_to_pixel(shape, east_arcsec=east, north_arcsec=north, pixscale=pixscale)
    r_ell, theta_ell = compute_elliptical_polar_coords(shape, center_yx, q=q_mass, pa_east_of_north_deg=pa_mass, pixscale=pixscale)
    r_circ, theta_circ = compute_elliptical_polar_coords(shape, center_yx, q=1.0, pa_east_of_north_deg=0.0, pixscale=pixscale)

    # Base mask: ECLIPSE pre-segmented artefacts/neighbors AND ECLIPSE circular GALAXY_0 support
    base_mask = np.zeros(shape, dtype=bool)
    if bundle.artefact_mask is not None and bundle.artefact_mask.shape == shape:
        base_mask |= bundle.artefact_mask & (r_ell > 0.35)
    if vis_sub.model_support_mask is not None and vis_sub.model_support_mask.shape == shape:
        base_mask |= ~vis_sub.model_support_mask

    vis_snr = vis_sub.lens_residual / np.maximum(vis_rms, 1e-6)

    # Inverse-variance co-added NISP residual SNR map (Y + J + H in microJy)
    nisp_num = np.zeros(shape, dtype=np.float64)
    nisp_wsum = np.zeros(shape, dtype=np.float64)
    for nb in ("H", "J", "Y"):
        if nb in subtractions:
            f_ujy = to_microjy(subtractions[nb].lens_residual, bundle.magzero.get(nb, 30.0))
            s_ujy = np.maximum(to_microjy(bundle.rms[nb], bundle.magzero.get(nb, 30.0)), 1e-6)
            w = 1.0 / (s_ujy**2)
            nisp_num += f_ujy * w
            nisp_wsum += w
    if np.any(nisp_wsum > 0):
        nisp_flux_ujy = nisp_num / np.maximum(nisp_wsum, 1e-12)
        nisp_rms_ujy = 1.0 / np.sqrt(np.maximum(nisp_wsum, 1e-12))
        nisp_snr = nisp_flux_ujy / np.maximum(nisp_rms_ujy, 1e-6)
    else:
        nisp_snr = np.zeros(shape, dtype=np.float64)

    # PSF-matched VIS and H (used both for companion color detection and ring color contrast)
    vis_res_ujy_matched = to_microjy(psf_match_vis_to_h(vis_sub.lens_residual, pixscale), vis_zp)
    vis_data_ujy_matched = to_microjy(psf_match_vis_to_h(bundle.data.get("VIS", vis_sub.lens_residual), pixscale), vis_zp)
    vis_rms_ujy = np.maximum(to_microjy(vis_rms, vis_zp), 1e-6)

    h_res_ujy: np.ndarray | None = None
    y_res_ujy: np.ndarray | None = None
    color_diff_snr = np.zeros(shape, dtype=np.float64)
    color_diff_map: np.ndarray | None = None

    if "H" in subtractions:
        h_zp = bundle.magzero.get("H", 30.0)
        h_res_ujy = to_microjy(subtractions["H"].lens_residual, h_zp)
        h_data_ujy = to_microjy(bundle.data["H"], h_zp)
        h_rms_ujy = np.maximum(to_microjy(bundle.rms["H"], h_zp), 1e-6)
        core = r_ell <= 0.55
        denom = float(np.sum(np.maximum(h_data_ujy[core], 0.0))) if np.any(core) else 0.0
        numer = float(np.sum(np.maximum(vis_data_ujy_matched[core], 0.0))) if np.any(core) else 0.0
        alpha = float(np.clip(numer / max(denom, 1e-6), 0.02, 5.0))
        color_diff_map = (vis_data_ujy_matched - alpha * h_data_ujy).astype(np.float32)
        cd_rms = np.sqrt((vis_rms_ujy * 0.65) ** 2 + (alpha * h_rms_ujy) ** 2)
        color_diff_snr = np.abs(color_diff_map) / np.maximum(cd_rms, 1e-6)
    if "Y" in subtractions:
        y_res_ujy = to_microjy(subtractions["Y"].lens_residual, bundle.magzero.get("Y", 29.8))

    # --- STEP 2 (v1.2): Compact-companion galaxy & foreground star detection BEFORE scoring ---
    comp_mask, n_companions = detect_compact_companions(
        vis_snr=vis_snr,
        nisp_snr=nisp_snr,
        vis_m_ujy=vis_res_ujy_matched,
        h_ujy=h_res_ujy,
        r_ell=r_ell,
        theta_ell=theta_ell,
        base_mask=base_mask,
    )
    mask = base_mask | comp_mask
    bright_star_outer = bool(np.any((vis_snr > 25.0) & (r_ell > 2.2) & ~base_mask))
    neighbor_flag = 1 if (n_companions > 0 or bright_star_outer) else 0

    # Single-plane residual SNR (ECLIPSE VIS data - GALAXY_0 - GALAXY_1)
    if vis_sub.single_plane_residual is not None:
        sp_snr = vis_sub.single_plane_residual / np.maximum(vis_rms, 1e-6)
    else:
        sp_snr = np.zeros(shape, dtype=np.float64)

    # Unwrap all channels into elliptical polar coordinates (using companion-masked `mask`!)
    r_centers, t_deg, p_vis = unwrap_to_polar(vis_snr, r_ell, theta_ell, mask=mask)
    _, _, p_nisp = unwrap_to_polar(nisp_snr, r_ell, theta_ell, mask=mask)
    _, _, p_sp = unwrap_to_polar(sp_snr, r_ell, theta_ell, mask=mask)
    _, _, p_cd = unwrap_to_polar(color_diff_snr, r_ell, theta_ell, mask=mask)

    prof_vis = _radial_arc_strength(p_vis, r_centers=r_centers, snr_thresh=2.0, suppress_core_dipole=True)
    prof_nisp = _radial_arc_strength(p_nisp, r_centers=r_centers, snr_thresh=2.0, suppress_core_dipole=True)
    prof_sp = _radial_arc_strength(p_sp, r_centers=r_centers, snr_thresh=2.2, suppress_core_dipole=True)
    prof_cd = _radial_arc_strength(p_cd, r_centers=r_centers, snr_thresh=2.5, suppress_core_dipole=False)
    prof_env = np.maximum(prof_vis, prof_nisp) + 0.35 * prof_cd + 0.35 * prof_sp

    # Circular-coordinate cross-check (prevents flattened-ellipse ring splitting when mass_q < 0.65)
    rc_ax, _, pc_vis = unwrap_to_polar(vis_snr, r_circ, theta_circ, mask=mask)
    _, _, pc_nisp = unwrap_to_polar(nisp_snr, r_circ, theta_circ, mask=mask)
    _, _, pc_sp = unwrap_to_polar(sp_snr, r_circ, theta_circ, mask=mask)
    prof_c_env = (
        np.maximum(
            _radial_arc_strength(pc_vis, r_centers=rc_ax, snr_thresh=2.0, suppress_core_dipole=True),
            _radial_arc_strength(pc_nisp, r_centers=rc_ax, snr_thresh=2.0, suppress_core_dipole=True),
        )
        + 0.35 * _radial_arc_strength(pc_sp, r_centers=rc_ax, snr_thresh=2.2, suppress_core_dipole=True)
    )
    circ_pks_idx = _find_radial_peaks(prof_c_env, rc_ax, min_prom=1.6, min_sep_arcsec=MIN_RING_SEP_ARCSEC)
    # Count distinct circular peaks whose pairwise ratio >= 1.25
    circ_dual_count = 1 if len(circ_pks_idx) == 1 else 0
    if len(circ_pks_idx) >= 2:
        circ_rs = sorted(float(rc_ax[i]) for i in circ_pks_idx)
        has_valid_circ_pair = any(
            (circ_rs[j] / max(circ_rs[i], 1e-4) >= 1.25 and (circ_rs[j] - circ_rs[i]) >= MIN_RING_SEP_ARCSEC)
            for i in range(len(circ_rs))
            for j in range(i + 1, len(circ_rs))
        )
        circ_dual_count = len(circ_pks_idx) if has_valid_circ_pair else 1

    # Radial AB color profile (VIS_matched - H) across r_centers for visualization
    rad_color_vh = np.full_like(r_centers, np.nan)
    if h_res_ujy is not None:
        comb_w = np.maximum(vis_snr, nisp_snr)
        for i, rc in enumerate(r_centers):
            rad_color_vh[i] = _measure_annulus_ab_color(
                vis_res_ujy_matched, h_res_ujy, comb_w, r_ell, float(rc), mask=mask, half_width=0.12
            )

    cand_indices = sorted(
        set(
            _find_radial_peaks(prof_env, r_centers, min_prom=1.6)
            + _find_radial_peaks(prof_vis, r_centers, min_prom=1.8)
            + _find_radial_peaks(prof_nisp, r_centers, min_prom=1.8)
            + _find_radial_peaks(prof_sp, r_centers, min_prom=2.0)
        )
    )
    merged_peaks: list[int] = []
    for idx in sorted(cand_indices, key=lambda j: prof_env[j], reverse=True):
        if all(abs(r_centers[idx] - r_centers[m]) >= 0.25 for m in merged_peaks):
            merged_peaks.append(idx)
    merged_peaks = sorted(merged_peaks[:7])

    horiz_ratio, spike_pow, spiral_pow = _polar_fft_impostor_metrics(p_vis)

    best_feat: dict[str, Any] | None = None
    best_score = -1.0
    comb_weight = np.maximum(vis_snr, nisp_snr)

    # Precompute metadata fields needed by compute_composite_score
    meta_gate_fields = {
        "lens_sersic_n": meta.get("lens_sersic_n"),
        "inspection_consensus_75": meta.get("inspection_consensus_75"),
        "eclipse_multi_gal_votes": meta.get("eclipse_multi_gal_votes"),
        "mass_q": q_mass,
    }

    for a_pos in range(len(merged_peaks)):
        for b_pos in range(a_pos + 1, len(merged_peaks)):
            i1, i2 = merged_peaks[a_pos], merged_peaks[b_pos]
            r1 = float(r_centers[i1])
            r2 = float(r_centers[i2])
            r_sep = r2 - r1
            r_ratio = r2 / max(r1, 1e-4)
            if r_sep < MIN_RING_SEP_ARCSEC or r_ratio < 1.12 or r_ratio > 4.0:
                continue

            snr1_v, az1_v, th1_v, rbar1_v, sec1_v, npk1_v = _ring_azimuthal_stats(p_vis, i1)
            snr2_v, az2_v, th2_v, rbar2_v, sec2_v, npk2_v = _ring_azimuthal_stats(p_vis, i2)
            snr1_n, az1_n, th1_n, rbar1_n, sec1_n, npk1_n = _ring_azimuthal_stats(p_nisp, i1)
            snr2_n, az2_n, th2_n, rbar2_n, sec2_n, npk2_n = _ring_azimuthal_stats(p_nisp, i2)
            snr1_sp, _, _, _, _, _ = _ring_azimuthal_stats(p_sp, i1)
            snr2_sp, _, _, _, _, _ = _ring_azimuthal_stats(p_sp, i2)
            snr1_cd, _, _, _, _, _ = _ring_azimuthal_stats(p_cd, i1)
            snr2_cd, _, _, _, _, _ = _ring_azimuthal_stats(p_cd, i2)

            az1 = max(az1_v, az1_n)
            az2 = max(az2_v, az2_n)
            sec1 = max(sec1_v, sec1_n)
            sec2 = max(sec2_v, sec2_n)
            npk1 = max(npk1_v, npk1_n)
            npk2 = max(npk2_v, npk2_n)
            th1 = th1_v if snr1_v >= snr1_n else th1_n
            th2 = th2_v if snr2_v >= snr2_n else th2_n
            rbar1 = rbar1_v if snr1_v >= snr1_n else rbar1_n
            rbar2 = rbar2_v if snr2_v >= snr2_n else rbar2_n

            # Isotropic 2D image-plane tangentiality on dominant channel for each ring
            img_r1 = vis_snr if snr1_v >= snr1_n else nisp_snr
            img_r2 = vis_snr if snr2_v >= snr2_n else nisp_snr
            tan1 = compute_ring_tangentiality_2d(img_r1, r_ell, r1, mask=mask)
            tan2 = compute_ring_tangentiality_2d(img_r2, r_ell, r2, mask=mask)

            # PSF-matched AB color measurements (strictly after companion masking!)
            if h_res_ujy is not None:
                c1_vh = _measure_annulus_ab_color(vis_res_ujy_matched, h_res_ujy, comb_weight, r_ell, r1, mask=mask)
                c2_vh = _measure_annulus_ab_color(vis_res_ujy_matched, h_res_ujy, comb_weight, r_ell, r2, mask=mask)
                d_vh = abs(c1_vh - c2_vh) if np.isfinite(c1_vh) and np.isfinite(c2_vh) else 0.0
            else:
                c1_vh, c2_vh, d_vh = float("nan"), float("nan"), 0.0

            if y_res_ujy is not None and h_res_ujy is not None:
                c1_yh = _measure_annulus_ab_color(y_res_ujy, h_res_ujy, comb_weight, r_ell, r1, mask=mask)
                c2_yh = _measure_annulus_ab_color(y_res_ujy, h_res_ujy, comb_weight, r_ell, r2, mask=mask)
                d_yh = abs(c1_yh - c2_yh) if np.isfinite(c1_yh) and np.isfinite(c2_yh) else 0.0
            else:
                d_yh = 0.0

            if np.isfinite(theta_e_f) and theta_e_f > 0.1:
                te_err = min(abs(r1 - theta_e_f), abs(r2 - theta_e_f)) / max(theta_e_f, 0.3)
                r_sec = r2 if abs(r1 - theta_e_f) <= abs(r2 - theta_e_f) else r1
            else:
                te_err = 0.35
                r_sec = r1 if max(snr1_v, snr1_n) < max(snr2_v, snr2_n) else r2

            # Asymmetric single-plane double impostor detector
            d_az = abs(((th2 - th1 + 180.0) % 360.0) - 180.0)
            opp_180 = max(0.0, 1.0 - abs(d_az - 180.0) / 35.0)
            compact_both = float(np.clip((min(rbar1, rbar2) - 0.65) / 0.25, 0.0, 1.0))
            achrom = max(0.0, 1.0 - d_vh / 0.35)
            mid_match = 1.0 if (np.isfinite(theta_e_f) and abs(0.5 * (r1 + r2) - theta_e_f) / max(theta_e_f, 0.3) < 0.25) else 0.5
            double_pen = round(float(opp_180 * compact_both * achrom * mid_match), 4)

            # 5-ms rescaled ray-trace test on secondary ring (masked cleanly!)
            sec_map = sp_snr if np.any(sp_snr != 0) else comb_weight
            lam_best, rt_gain = _rescaled_raytrace_test(
                sec_snr_map=sec_map,
                r_ell=r_ell,
                theta_ell=theta_ell,
                r_secondary=r_sec,
                center_yx=center_yx,
                defl_y=bundle.deflections_y,
                defl_x=bundle.deflections_x,
                mask=mask,
                pixscale=pixscale,
            )

            cand_feat = {
                "unique_identifier": bundle.unique_identifier,
                "tile_id": bundle.tile_id,
                "status": "scored",
                "retry_count": 0,
                "data_source": bundle.data_source,
                "scorer_version": SCORER_VERSION,
                "scored_at": now_iso,
                "r1_arcsec": round(r1, 3),
                "r2_arcsec": round(r2, 3),
                "r_ratio": round(r_ratio, 4),
                "r_sep_arcsec": round(r_sep, 3),
                "theta_e_match_err": round(float(te_err), 4),
                "snr_r1_vis": round(snr1_v, 3),
                "snr_r2_vis": round(snr2_v, 3),
                "snr_r1_nisp": round(snr1_n, 3),
                "snr_r2_nisp": round(snr2_n, 3),
                "snr_r1_sp_res": round(snr1_sp, 3),
                "snr_r2_sp_res": round(snr2_sp, 3),
                "az_cov_r1_deg": round(az1, 1),
                "az_cov_r2_deg": round(az2, 1),
                "sec_snr_r1": round(sec1, 3),
                "sec_snr_r2": round(sec2, 3),
                "n_az_peaks_r1": npk1,
                "n_az_peaks_r2": npk2,
                "tangential_r1": round(tan1, 4),
                "tangential_r2": round(tan2, 4),
                "circ_dual_peaks": circ_dual_count,
                "polar_horiz_ratio": round(horiz_ratio, 4),
                "spiral_diag_power": round(spiral_pow, 4),
                "spike_vert_power": round(spike_pow, 4),
                "color_vis_h_r1": round(c1_vh, 3) if np.isfinite(c1_vh) else None,
                "color_vis_h_r2": round(c2_vh, 3) if np.isfinite(c2_vh) else None,
                "delta_color_vis_h": round(d_vh, 3),
                "delta_color_y_h": round(d_yh, 3),
                "color_diff_dual_snr": round(min(snr1_cd, snr2_cd), 3),
                "double_impostor_pen": double_pen,
                "raytrace_lambda_best": lam_best if np.isfinite(lam_best) else None,
                "raytrace_gain": rt_gain,
                "central_chi2_red": round(float(vis_sub.central_chi2_red), 3) if np.isfinite(vis_sub.central_chi2_red) else None,
                "neighbor_flag": neighbor_flag,
                "n_companions_masked": n_companions,
                "error_msg": "",
                **meta_gate_fields,
            }
            sc, reason = compute_composite_score(cand_feat)
            cand_feat["dspl_score"] = sc
            cand_feat["veto_reason"] = reason
            # Prefer unvetoed pairs strictly over vetoed pairs, then highest score
            pair_rank_key = (1 if not reason else 0, sc)
            best_rank_key = (1 if (best_feat is not None and not best_feat["veto_reason"]) else 0, best_score)
            if best_feat is None or pair_rank_key > best_rank_key:
                best_score = sc
                best_feat = cand_feat

    if best_feat is None:
        best_feat = {
            "unique_identifier": bundle.unique_identifier,
            "tile_id": bundle.tile_id,
            "status": "scored",
            "retry_count": 0,
            "data_source": bundle.data_source,
            "scorer_version": SCORER_VERSION,
            "scored_at": now_iso,
            "dspl_score": 0.0,
            "r1_arcsec": round(float(r_centers[merged_peaks[0]]), 3) if merged_peaks else None,
            "r2_arcsec": None,
            "r_ratio": None,
            "r_sep_arcsec": None,
            "theta_e_match_err": None,
            "snr_r1_vis": round(float(np.max(prof_vis)), 3),
            "snr_r2_vis": 0.0,
            "snr_r1_nisp": round(float(np.max(prof_nisp)), 3),
            "snr_r2_nisp": 0.0,
            "snr_r1_sp_res": round(float(np.max(prof_sp)), 3),
            "snr_r2_sp_res": 0.0,
            "az_cov_r1_deg": 0.0,
            "az_cov_r2_deg": 0.0,
            "sec_snr_r1": 0.0,
            "sec_snr_r2": 0.0,
            "n_az_peaks_r1": 0,
            "n_az_peaks_r2": 0,
            "tangential_r1": 0.0,
            "tangential_r2": 0.0,
            "circ_dual_peaks": circ_dual_count,
            "polar_horiz_ratio": round(horiz_ratio, 4),
            "spiral_diag_power": round(spiral_pow, 4),
            "spike_vert_power": round(spike_pow, 4),
            "color_vis_h_r1": None,
            "color_vis_h_r2": None,
            "delta_color_vis_h": 0.0,
            "delta_color_y_h": 0.0,
            "color_diff_dual_snr": 0.0,
            "double_impostor_pen": 0.0,
            "raytrace_lambda_best": None,
            "raytrace_gain": 0.0,
            "central_chi2_red": round(float(vis_sub.central_chi2_red), 3) if np.isfinite(vis_sub.central_chi2_red) else None,
            "neighbor_flag": neighbor_flag,
            "n_companions_masked": n_companions,
            "veto_reason": "single_or_no_ring",
            "error_msg": "",
        }
    else:
        for tmp_k in ("lens_sersic_n", "inspection_consensus_75", "eclipse_multi_gal_votes", "mass_q"):
            best_feat.pop(tmp_k, None)

    return DSPLScoreOutput(
        features=best_feat,
        polar_r_arcsec=r_centers,
        polar_theta_deg=t_deg,
        polar_vis_snr=p_vis,
        polar_nisp_snr=p_nisp,
        polar_color_diff_snr=p_cd,
        radial_profile_vis=prof_vis,
        radial_profile_nisp=prof_nisp,
        radial_color_vis_h=rad_color_vh,
        color_diff_map=color_diff_map,
        vis_sp_residual=vis_sub.single_plane_residual,
        companion_mask=comp_mask,
    )
