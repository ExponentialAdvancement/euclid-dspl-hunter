"""Stage 3A: Deflector Light Subtraction (ECLIPSE PSF-Convolved MGE + Fast Convex NNLS MGE Fallback).

First-principles rationale:
- Unconvolved single-Sersic fits to cusp-like (n ~ 4) early-type deflectors mismatch Euclid's
  asymmetric PSFs (VIS ~0.17" vs NISP ~0.33"-0.42" on 0.1"/pix MER grids), manufacturing fake
  concentric "Mexican-hat" residual rings at 0.3"-0.8".
- Fitting without masking the primary Einstein ring pulls the deflector model outward, causing
  over-subtraction inside theta_E that erases hidden inner rings.
- Therefore we:
  1. Prefer ECLIPSE's pre-computed PSF-convolved PyAutoLens deflector model (`<BAND>_GALAXY_0`)
     when available and clean, while also providing ECLIPSE's single-plane source residual
     (`data - GALAXY_0 - GALAXY_1`).
  2. Provide a fast (<2 ms/band), convex, PSF-convolved Multi-Gaussian Expansion (MGE) fitter
     solved via weighted Non-Negative Least Squares (`scipy.optimize.nnls`) with analytical
     Gaussian-PSF convolution and 2-pass iterative arc/neighbor masking for fallback bands,
     the 65 unmodeled lenses, and independent verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import binary_erosion
from scipy.optimize import nnls

from src.config import PIXEL_SCALE_ARCSEC, PSF_FWHM_ARCSEC
from src.fetch_euclid import LensCutoutBundle


@dataclass
class SubtractionResult:
    """Per-band deflector-subtracted and (optionally) single-plane-subtracted residuals."""

    band: str
    lens_model: np.ndarray
    lens_residual: np.ndarray  # data - deflector light (exposes ALL rings/arcs)
    single_plane_residual: np.ndarray | None  # data - deflector - single-plane source model
    method: str  # "eclipse_mge" | "nnls_psf_mge"
    central_chi2_red: float
    model_support_mask: np.ndarray | None = None  # True inside ECLIPSE's valid circular modeling mask


def estimate_psf_two_gaussian(psf: np.ndarray | None, band: str, pixscale: float = PIXEL_SCALE_ARCSEC) -> list[tuple[float, float]]:
    """Approximate band PSF as a 2-component circular Gaussian [(weight, sigma_pix), ...]."""
    nom_sigma_pix = (PSF_FWHM_ARCSEC.get(band, 0.25) / 2.354820045) / pixscale
    if psf is None or psf.size == 0 or not np.isfinite(psf).any():
        return [(0.82, nom_sigma_pix), (0.18, 2.1 * nom_sigma_pix)]

    p = np.maximum(np.nan_to_num(psf.astype(np.float64), nan=0.0), 0.0)
    s = p.sum()
    if s <= 0:
        return [(0.82, nom_sigma_pix), (0.18, 2.1 * nom_sigma_pix)]
    p = p / s
    h, w = p.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy = float(np.sum(p * yy))
    cx = float(np.sum(p * xx))
    r2 = (yy - cy) ** 2 + (xx - cx) ** 2
    # Core second moment inside 3x nominal sigma to avoid wing noise blowup
    core = r2 <= max((3.0 * nom_sigma_pix) ** 2, 9.0)
    if np.sum(p[core]) > 0.3:
        var_core = float(np.sum(p[core] * r2[core]) / (2.0 * np.sum(p[core])))
        sig_core = float(np.clip(np.sqrt(max(var_core, 0.15)), 0.45, 3.5))
    else:
        sig_core = nom_sigma_pix
    # Fit 2-component weights (core + broader diffraction wing) via 2-column NNLS on PSF pixels
    sig_wing = max(2.0 * sig_core, sig_core + 1.0)
    g1 = np.exp(-0.5 * r2 / (sig_core**2))
    g1 /= max(g1.sum(), 1e-12)
    g2 = np.exp(-0.5 * r2 / (sig_wing**2))
    g2 /= max(g2.sum(), 1e-12)
    A = np.column_stack([g1.ravel(), g2.ravel()])
    w_fit, _ = nnls(A, p.ravel())
    w_sum = float(w_fit.sum())
    if w_sum <= 1e-8:
        return [(0.82, sig_core), (0.18, sig_wing)]
    w1, w2 = float(w_fit[0] / w_sum), float(w_fit[1] / w_sum)
    comps = []
    if w1 > 0.01:
        comps.append((w1, sig_core))
    if w2 > 0.01:
        comps.append((w2, sig_wing))
    return comps or [(1.0, sig_core)]


def _sky_center_to_pixel(
    shape: tuple[int, int],
    east_arcsec: float | None = None,
    north_arcsec: float | None = None,
    pixscale: float = PIXEL_SCALE_ARCSEC,
) -> tuple[float, float]:
    """Convert sky-frame (east_offset, north_offset) in arcsec to FITS (y, x) pixel coords.

    Standard north-up, east-left FITS cutout (CD1_1 < 0, CD2_2 > 0):
      +north -> +y, +east -> -x.
    """
    h, w = shape
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    if north_arcsec is not None and np.isfinite(north_arcsec):
        cy += float(north_arcsec) / pixscale
    if east_arcsec is not None and np.isfinite(east_arcsec):
        cx -= float(east_arcsec) / pixscale
    return float(np.clip(cy, 5.0, h - 6.0)), float(np.clip(cx, 5.0, w - 6.0))


def _refine_centroid(img: np.ndarray, cy: float, cx: float, half_box: int = 6) -> tuple[float, float]:
    """Iteratively compute a narrow Gaussian-weighted sub-pixel centroid (free of integer-box bias)."""
    h, w = img.shape
    cur_y, cur_x = cy, cx
    yy, xx = np.mgrid[0:h, 0:w]
    for _ in range(4):
        y0, y1 = max(0, int(np.floor(cur_y)) - half_box), min(h, int(np.ceil(cur_y)) + half_box + 1)
        x0, x1 = max(0, int(np.floor(cur_x)) - half_box), min(w, int(np.ceil(cur_x)) + half_box + 1)
        sub = np.maximum(img[y0:y1, x0:x1].astype(np.float64), 0.0)
        ys = yy[y0:y1, x0:x1]
        xs = xx[y0:y1, x0:x1]
        gw = np.exp(-0.5 * (((ys - cur_y) ** 2 + (xs - cur_x) ** 2) / (2.0**2)))
        wt = sub * gw
        tot = float(wt.sum())
        if tot <= 0:
            break
        ny = float(np.sum(wt * ys) / tot)
        nx = float(np.sum(wt * xs) / tot)
        if np.hypot(ny - cy, nx - cx) <= 3.0:
            cur_y, cur_x = ny, nx
        else:
            break
    return cur_y, cur_x


def fit_psf_convolved_mge(
    img: np.ndarray,
    rms: np.ndarray,
    psf: np.ndarray | None = None,
    band: str = "VIS",
    center_yx: tuple[float, float] | None = None,
    q: float = 0.85,
    pa_east_of_north_deg: float = 0.0,
    theta_e_arcsec: float | None = None,
    artefact_mask: np.ndarray | None = None,
    pixscale: float = PIXEL_SCALE_ARCSEC,
    n_gaussians: int = 14,
) -> tuple[np.ndarray, float]:
    """Fit a PSF-convolved elliptical Multi-Gaussian Expansion (MGE) via 2-pass weighted NNLS.

    In the galaxy's principal-axis frame (u along major axis, v along minor axis):
      Intrinsic elliptical Gaussian covariance: diag(sigma_k^2 / q, sigma_k^2 * q).
      Circular PSF Gaussian covariance:         diag(sigma_p^2,     sigma_p^2).
      Analytic PSF-convolved covariance:        diag(sigma_k^2 / q + sigma_p^2, sigma_k^2 * q + sigma_p^2).
    """
    h, w = img.shape
    if center_yx is None:
        cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    else:
        cy, cx = center_yx
    cy, cx = _refine_centroid(img, cy, cx)

    q_clamped = float(np.clip(q if np.isfinite(q) else 0.85, 0.30, 1.0))
    pa_deg = float(pa_east_of_north_deg if np.isfinite(pa_east_of_north_deg) else 0.0)
    # In north-up (+y = N), east-left (-x = E):
    # Unit vector along PA east-of-north: (dy, dx) = (cos(pa), -sin(pa))
    pa_rad = np.deg2rad(pa_deg)
    yy, xx = np.mgrid[0:h, 0:w]
    dy = yy - cy
    dx = xx - cx
    u_maj = dy * np.cos(pa_rad) - dx * np.sin(pa_rad)
    v_min = dy * np.sin(pa_rad) + dx * np.cos(pa_rad)
    r_ell_arcsec = np.sqrt(q_clamped * (u_maj**2) + (v_min**2) / q_clamped) * pixscale
    r_circ_pix = np.hypot(dy, dx)

    psf_comps = estimate_psf_two_gaussian(psf, band=band, pixscale=pixscale)
    # Start at 0.05 pix (~PSF-limited cusp) so steep n=4 early-type cores fit without Mexican-hat rings
    n_g = max(n_gaussians, 16)
    sigmas_pix = np.geomspace(0.05, min(h, w) * 0.45, n_g)

    # Precompute PSF-convolved basis images (shape: [H*W, n_g + 1] including flat sky baseline)
    u2 = u_maj**2
    v2 = v_min**2
    basis = np.empty((h * w, n_g + 1), dtype=np.float64)
    for k, sig in enumerate(sigmas_pix):
        var_maj_int = (sig**2) / q_clamped
        var_min_int = (sig**2) * q_clamped
        comp_img = np.zeros((h, w), dtype=np.float64)
        for wp, sp in psf_comps:
            var_u = var_maj_int + sp**2
            var_v = var_min_int + sp**2
            norm = 1.0 / (2.0 * np.pi * np.sqrt(var_u * var_v))
            comp_img += wp * norm * np.exp(-0.5 * (u2 / var_u + v2 / var_v))
        # Normalize peak to 1 for well-conditioned NNLS
        pk = float(comp_img.max())
        basis[:, k] = (comp_img / max(pk, 1e-12)).ravel()
    # Constant sky pedestal column (constrained non-negative; handles slight positive sky residual)
    basis[:, n_g] = 1.0

    safe_rms = np.where(np.isfinite(rms) & (rms > 0), rms, np.nanmedian(rms[rms > 0]) if np.any(rms > 0) else 1.0)
    inv_rms = (1.0 / np.maximum(safe_rms, 1e-6)).ravel()
    y_vec = np.nan_to_num(img, nan=0.0).ravel().astype(np.float64)

    # Pass 1 mask: exclude artefacts and (if theta_e known & >= 0.55") protect primary Einstein ring annulus
    valid = np.isfinite(img) & np.isfinite(safe_rms)
    if artefact_mask is not None and artefact_mask.shape == img.shape:
        valid &= ~artefact_mask
    if theta_e_arcsec is not None and np.isfinite(theta_e_arcsec) and theta_e_arcsec >= 0.55:
        ring_band = (r_ell_arcsec >= 0.72 * theta_e_arcsec) & (r_ell_arcsec <= 1.32 * theta_e_arcsec)
        # Keep core (<0.4") and outer halo (>1.35*theta_E) unmasked
        if np.sum(valid & ~ring_band) > 500:
            valid = valid & ~ring_band

    def _solve(mask_2d: np.ndarray) -> np.ndarray:
        m = mask_2d.ravel()
        Aw = basis[m] * inv_rms[m, None]
        bw = y_vec[m] * inv_rms[m]
        # Column L2-normalization makes Lawson-Hanson NNLS well-conditioned & converges in <15 iters
        col_norms = np.linalg.norm(Aw, axis=0)
        col_norms = np.where(col_norms > 1e-12, col_norms, 1.0)
        Aw_norm = Aw / col_norms[None, :]
        # Tiny Tikhonov ridge (1e-4) guarantees strict convexity even with overlapping Gaussian widths
        reg = 1e-4 * np.eye(Aw_norm.shape[1], dtype=np.float64)
        Aw_aug = np.vstack([Aw_norm, reg])
        bw_aug = np.concatenate([bw, np.zeros(Aw_norm.shape[1], dtype=np.float64)])
        weights_norm, _ = nnls(Aw_aug, bw_aug, maxiter=500)
        weights = weights_norm / col_norms
        return (basis @ weights).reshape(h, w)

    model_1 = _solve(valid)
    res_1 = (img - model_1) / np.maximum(safe_rms, 1e-6)

    # Pass 2 mask: iteratively reject >2.5 sigma positive arc/neighbor pixels outside central 0.25"
    arc_like = (res_1 > 2.5) & (r_circ_pix > 2.5)
    valid_2 = valid & ~arc_like
    if np.sum(valid_2) < 400:
        valid_2 = valid
    model_2 = _solve(valid_2).astype(np.float32)

    # Central reduced chi^2 inside r < 0.6" (diagnoses core subtraction quality)
    core_mask = (r_circ_pix <= 6.0) & valid_2
    if np.any(core_mask):
        z_core = (img[core_mask] - model_2[core_mask]) / np.maximum(safe_rms[core_mask], 1e-6)
        central_chi2 = float(np.mean(z_core**2))
    else:
        central_chi2 = float("nan")
    return model_2, central_chi2


def subtract_deflector_bundle(
    bundle: LensCutoutBundle,
    lens_meta: dict | None = None,
    prefer_eclipse_model: bool = True,
) -> dict[str, SubtractionResult]:
    """Subtract foreground deflector light across all available bands in `bundle`."""
    meta = lens_meta or {}
    q = float(meta.get("lens_q") or meta.get("mass_q") or 0.85)
    pa = float(meta.get("lens_pa_deg") if meta.get("lens_pa_deg") is not None else (meta.get("mass_pa_deg") or 0.0))
    theta_e = meta.get("theta_e")
    theta_e_f = float(theta_e) if theta_e is not None and np.isfinite(theta_e) else None
    east = meta.get("lens_east_arcsec")
    north = meta.get("lens_north_arcsec")

    results: dict[str, SubtractionResult] = {}
    for band, img in bundle.data.items():
        rms = bundle.rms[band]
        psf = bundle.psf.get(band)
        h, w = img.shape
        cy, cx = _sky_center_to_pixel((h, w), east_arcsec=east, north_arcsec=north, pixscale=bundle.pixel_scale)
        yy, xx = np.mgrid[0:h, 0:w]
        core = np.hypot(yy - cy, xx - cx) <= 6.0

        use_eclipse = False
        if prefer_eclipse_model and band in bundle.eclipse_lens_model:
            g0 = bundle.eclipse_lens_model[band]
            if g0.shape == img.shape and np.isfinite(g0).all() and float(np.max(g0)) > 0:
                use_eclipse = True

        if use_eclipse:
            g0 = bundle.eclipse_lens_model[band]
            # ECLIPSE PyAutoLens evaluates GALAXY_0 strictly inside a circular modeling mask (0 outside).
            # Detect truncation support and erode by 2 pixels so the mask boundary never mimics an outer ring!
            zero_frac = float(np.mean(g0 == 0.0))
            if zero_frac > 0.05:
                raw_support = g0 != 0.0
                support = binary_erosion(raw_support, iterations=2)
                if not np.any(support):
                    support = raw_support
            else:
                support = np.ones_like(g0, dtype=bool)
            lens_res = np.where(support, img - g0, 0.0).astype(np.float32)
            g1 = bundle.eclipse_source_model.get(band)
            sp_res = np.where(support, img - g0 - g1, 0.0).astype(np.float32) if (g1 is not None and g1.shape == img.shape) else None
            # Measure core chi2 against single-plane model if available, else lens model
            ref_res = sp_res if sp_res is not None else lens_res
            core_v = core & support
            z_core = ref_res[core_v] / np.maximum(rms[core_v], 1e-6)
            central_chi2 = float(np.mean(z_core**2)) if z_core.size else float("nan")
            results[band] = SubtractionResult(
                band=band,
                lens_model=g0.astype(np.float32),
                lens_residual=lens_res,
                single_plane_residual=sp_res,
                method="eclipse_mge",
                central_chi2_red=central_chi2,
                model_support_mask=support,
            )
        else:
            mge_model, central_chi2 = fit_psf_convolved_mge(
                img=img,
                rms=rms,
                psf=psf,
                band=band,
                center_yx=(cy, cx),
                q=q,
                pa_east_of_north_deg=pa,
                theta_e_arcsec=theta_e_f,
                artefact_mask=bundle.artefact_mask,
                pixscale=bundle.pixel_scale,
            )
            results[band] = SubtractionResult(
                band=band,
                lens_model=mge_model,
                lens_residual=(img - mge_model).astype(np.float32),
                single_plane_residual=None,
                method="nnls_psf_mge",
                central_chi2_red=central_chi2,
            )

    return results
