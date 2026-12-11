"""Tests for PSF-convolved NNLS Multi-Gaussian Expansion (MGE) deflector subtraction."""

from __future__ import annotations

import time
import numpy as np
from scipy.ndimage import gaussian_filter

from src.sersic_subtract import fit_psf_convolved_mge


def _make_synthetic_etg_with_inner_ring(band_fwhm_arcsec: float = 0.17, seed: int = 7):
    rng = np.random.default_rng(seed)
    n = 100
    pix = 0.1
    yy, xx = np.mgrid[0:n, 0:n]
    cy, cx = 49.5, 49.5
    q = 0.78
    pa = np.deg2rad(30.0)
    u = (yy - cy) * np.cos(pa) - (xx - cx) * np.sin(pa)
    v = (yy - cy) * np.sin(pa) + (xx - cx) * np.cos(pa)
    r_ell = np.sqrt(q * u**2 + v**2 / q) * pix

    # Steep n=4 de Vaucouleurs bulge + extended envelope
    b4 = 7.669
    re = 0.9
    etg = 40.0 * np.exp(-b4 * ((np.maximum(r_ell, 0.03) / re) ** 0.25 - 1.0))
    # Hidden inner Einstein ring at r_ell = 0.75"
    ring = 9.0 * np.exp(-0.5 * ((r_ell - 0.75) / 0.10) ** 2)

    sigma_psf_pix = (band_fwhm_arcsec / 2.35482) / pix
    obs_clean = gaussian_filter(etg + ring, sigma=sigma_psf_pix)
    obs_ring_only = gaussian_filter(ring, sigma=sigma_psf_pix)
    # Realistic sky + Poisson photon shot noise (as in Euclid VIS_RMS)
    rms = np.sqrt(0.12**2 + np.maximum(obs_clean, 0.0) * 0.02).astype(np.float32)
    obs = (obs_clean + rng.normal(0.0, rms)).astype(np.float32)

    # Build matching PSF kernel
    py, px = np.mgrid[0:21, 0:21]
    psf = np.exp(-0.5 * (((py - 10.0) ** 2 + (px - 10.0) ** 2) / (sigma_psf_pix**2)))
    psf = (psf / psf.sum()).astype(np.float32)
    return obs, rms, psf, obs_ring_only, r_ell


def test_nnls_psf_mge_exposes_hidden_inner_ring_fast():
    obs, rms, psf, true_ring, r_ell = _make_synthetic_etg_with_inner_ring(band_fwhm_arcsec=0.17)
    t0 = time.perf_counter()
    model, chi2 = fit_psf_convolved_mge(
        img=obs,
        rms=rms,
        psf=psf,
        band="VIS",
        center_yx=(49.5, 49.5),
        q=0.78,
        pa_east_of_north_deg=30.0,
        theta_e_arcsec=0.75,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    res = obs - model
    ring_zone = np.abs(r_ell - 0.75) <= 0.12
    sky_zone = (r_ell >= 2.2) & (r_ell <= 3.5)

    # Ring must preserve >75% of its injected SNR while core chi2 stays well-behaved
    ring_snr = float(np.mean(res[ring_zone] / rms[ring_zone]))
    true_ring_snr = float(np.mean(true_ring[ring_zone] / rms[ring_zone]))
    sky_abs = float(np.abs(np.mean(res[sky_zone] / rms[sky_zone])))
    assert ring_snr > 0.75 * true_ring_snr, f"Expected >75% inner ring survival, got {ring_snr:.2f} vs true {true_ring_snr:.2f}"
    assert sky_abs < 0.8
    assert np.isfinite(chi2) and chi2 < 8.0
    assert elapsed_ms < 250.0, f"MGE-NNLS should be fast, took {elapsed_ms:.1f} ms"
