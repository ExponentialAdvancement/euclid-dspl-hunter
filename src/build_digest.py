"""Stage 3C: Spectroscopy Check, 6-Panel Visual Diagnostics, HTML/MD Digest & Candidates/ Dossiers.

Outputs:
1. `reports/assets/<uid>_6panel.png`: Publication-grade 6-panel diagnostic figure for top-30 finalists.
2. `reports/index.html` & `reports/dspl_digest.html`: Interactive GitHub Pages dashboard with live
   `X / 15,072 scanned` progress header and empirical Benchmark Recall panel (known Gold/Silver DR1 DSPLs).
3. `reports/dspl_digest.md`: Compact Git-tracked Markdown leaderboard and summary.
4. `Candidates/<uid>/`: Dedicated short visual researcher dossier (`REPORT.md`, `diagnostic_6panel.png`,
   `evidence.json`) for every high-confidence undocumented novel DSPL candidate, indexed in
   `Candidates/README.md`.
"""

from __future__ import annotations

import argparse
import html
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, Ellipse
import numpy as np
import pandas as pd

from src.config import (
    CANDIDATES_DIR,
    ECLIPSE_BASE_URL,
    NPZ_CACHE_DIR,
    PIXEL_SCALE_ARCSEC,
    PSF_FWHM_ARCSEC,
    REPORTS_ASSETS_DIR,
    REPORTS_DIR,
    SQLITE_DB_PATH,
)
from src.db import (
    SPECTRO_CACHE_CSV,
    load_spectroscopy_cache,
    query_df,
    rebuild_sqlite,
    save_spectroscopy_cache,
)
from src.dspl_scorer import DSPLScoreOutput, score_lens_bundle, to_microjy
from src.fetch_euclid import HybridEuclidFetcher, LensCutoutBundle, load_compact_npz, save_compact_npz
from src.sersic_subtract import SubtractionResult, _sky_center_to_pixel, subtract_deflector_bundle


def query_euclid_spectroscopy_batch(
    rows_df: pd.DataFrame,
    radius_arcsec: float = 5.0,
) -> list[dict[str, Any]]:
    """Fast 2-step batched ESA Euclid DR1 TAP lookup for public NISP grism spectra (no FITS download).

    Step 1: Single bounding-box `OR` query against `dr1.spectra_source` (~5-8s for 30 targets).
    Step 2: Single indexed `WHERE object_id IN (...)` lookup on `spectro_z_spe_galaxy_candidates_wide`
            and `spectro_z_spe_classification_wide` (<1s).
    """
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_map: dict[str, dict[str, Any]] = {}
    targets: list[tuple[str, float, float]] = []
    for _, r in rows_df.iterrows():
        uid = str(r["unique_identifier"])
        ra, dec = float(r["ra_deg"]), float(r["dec_deg"])
        targets.append((uid, ra, dec))
        out_map[uid] = {
            "unique_identifier": uid,
            "has_euclid_spec": False,
            "n_euclid_spectra_5arcsec": 0,
            "euclid_spe_z": None,
            "euclid_spe_z_prob": None,
            "euclid_spe_class": "",
            "euclid_source_ids": "",
            "has_desi_spec": False,
            "desi_z": None,
            "queried_at": now_iso,
        }
    if not targets:
        return []

    try:
        from astroquery.esa.euclid import Euclid

        r_deg = radius_arcsec / 3600.0
        # Chunk at 15 targets per OR-query to stay fast & well within ADQL length limits
        matched_rows: list[tuple[str, int, float, float]] = []
        for start in range(0, len(targets), 15):
            chunk = targets[start : start + 15]
            conds = []
            for _uid, ra, dec in chunk:
                cos_d = max(0.15, abs(np.cos(np.deg2rad(dec))))
                dr = r_deg / cos_d
                conds.append(
                    f"(ra_obj BETWEEN {ra - dr:.6f} AND {ra + dr:.6f} "
                    f"AND dec_obj BETWEEN {dec - r_deg:.6f} AND {dec + r_deg:.6f})"
                )
            adql = "SELECT source_id, ra_obj, dec_obj FROM dr1.spectra_source WHERE " + " OR ".join(conds)
            job = Euclid.launch_job(adql, output_format="csv")
            tbl = job.get_results()
            if tbl is None or len(tbl) == 0:
                continue
            s_ra = np.asarray(tbl["ra_obj"], dtype=float)
            s_dec = np.asarray(tbl["dec_obj"], dtype=float)
            s_ids = [int(x) for x in tbl["source_id"]]
            for uid, ra, dec in chunk:
                cos_d = np.cos(np.deg2rad(dec))
                sep_arcsec = np.hypot((s_ra - ra) * cos_d, s_dec - dec) * 3600.0
                for sid, sep in zip(s_ids, sep_arcsec):
                    if sep <= radius_arcsec:
                        matched_rows.append((uid, sid, float(sep), ra))

        all_sids = sorted({sid for _, sid, _, _ in matched_rows})
        z_by_sid: dict[int, tuple[float, float]] = {}
        cls_by_sid: dict[int, str] = {}
        if all_sids:
            for start in range(0, len(all_sids), 200):
                sid_csv = ",".join(str(s) for s in all_sids[start : start + 200])
                jz = Euclid.launch_job(
                    f"SELECT object_id, spe_z, spe_z_prob FROM dr1.spectro_z_spe_galaxy_candidates_wide "
                    f"WHERE object_id IN ({sid_csv}) AND spe_rank = 1",
                    output_format="csv",
                )
                tz = jz.get_results()
                if tz is not None:
                    for row in tz:
                        try:
                            oid = int(row["object_id"])
                            zf = float(row["spe_z"])
                            pf = float(row["spe_z_prob"])
                            if np.isfinite(zf) and (oid not in z_by_sid or pf > z_by_sid[oid][1]):
                                z_by_sid[oid] = (zf, pf)
                        except Exception:
                            continue
                jc = Euclid.launch_job(
                    f"SELECT object_id, spe_class FROM dr1.spectro_z_spe_classification_wide WHERE object_id IN ({sid_csv})",
                    output_format="csv",
                )
                tc = jc.get_results()
                if tc is not None:
                    for row in tc:
                        try:
                            cls_by_sid[int(row["object_id"])] = str(row["spe_class"]).strip()
                        except Exception:
                            continue

        by_uid: dict[str, set[int]] = {}
        for uid, sid, _sep, _ra in matched_rows:
            by_uid.setdefault(uid, set()).add(sid)

        for uid, sids in by_uid.items():
            rec = out_map[uid]
            rec["has_euclid_spec"] = True
            rec["n_euclid_spectra_5arcsec"] = len(sids)
            rec["euclid_source_ids"] = ";".join(str(s) for s in sorted(sids)[:5])
            best_z, best_p, best_cls = None, -1.0, ""
            for sid in sids:
                if sid in z_by_sid:
                    zf, pf = z_by_sid[sid]
                    if pf > best_p:
                        best_z, best_p = zf, pf
                        best_cls = cls_by_sid.get(sid, "")
            if best_z is not None:
                rec["euclid_spe_z"] = round(best_z, 4)
                rec["euclid_spe_z_prob"] = round(best_p, 4)
                rec["euclid_spe_class"] = best_cls
    except Exception:
        pass
    return list(out_map.values())


def ensure_spectroscopy_for_rows(rows_df: pd.DataFrame, skip_network: bool = False) -> pd.DataFrame:
    """Query and cache DR1 NISP spectroscopy flags for finalists without repeating past lookups."""
    cache = load_spectroscopy_cache(SPECTRO_CACHE_CSV)
    cached_uids = set(cache["unique_identifier"].astype(str)) if not cache.empty else set()
    to_query = rows_df[~rows_df["unique_identifier"].astype(str).isin(cached_uids)]
    new_rows: list[dict[str, Any]] = []
    if not skip_network and not to_query.empty:
        new_rows = query_euclid_spectroscopy_batch(to_query, radius_arcsec=5.0)
    if new_rows:
        merged = pd.concat([cache, pd.DataFrame(new_rows)], ignore_index=True)
        save_spectroscopy_cache(merged, SPECTRO_CACHE_CSV)
        return merged
    return cache


def _asinh_norm(img: np.ndarray, p_lo: float = 10.0, p_hi: float = 99.5, soft: float = 0.15) -> np.ndarray:
    arr = np.nan_to_num(img.astype(np.float64), nan=0.0)
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    if hi <= lo + 1e-9:
        return np.zeros_like(arr)
    scaled = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return np.arcsinh(scaled / soft) / np.arcsinh(1.0 / soft)


def _make_rgb(vis: np.ndarray, mid: np.ndarray, red: np.ndarray, soft: float = 0.12) -> np.ndarray:
    b = _asinh_norm(vis, 15.0, 99.4, soft=soft)
    g = _asinh_norm(mid, 15.0, 99.4, soft=soft)
    r = _asinh_norm(red, 15.0, 99.4, soft=soft)
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


def _add_ellipse_arcsec(
    ax: plt.Axes,
    cx: float,
    cy: float,
    r_ell_arcsec: float,
    q: float,
    pa_east_of_north_deg: float,
    pixscale: float,
    **kwargs,
) -> None:
    """Draw iso-potential ellipse `r_ell = sqrt(q * u^2 + v^2 / q)` in pixel coordinates."""
    if not np.isfinite(r_ell_arcsec) or r_ell_arcsec <= 0:
        return
    q_c = float(np.clip(q if np.isfinite(q) else 0.85, 0.35, 1.0))
    # Along major axis u: r_ell = sqrt(q)*u -> semi_maj = r_ell / sqrt(q)
    # Along minor axis v: r_ell = v/sqrt(q) -> semi_min = r_ell * sqrt(q)
    semi_maj_pix = (r_ell_arcsec / np.sqrt(q_c)) / pixscale
    semi_min_pix = (r_ell_arcsec * np.sqrt(q_c)) / pixscale
    # In imshow(origin='lower'), +y is North, -x is East.
    # PA east-of-north means major axis points at angle (90 + PA) deg CCW from +x!
    angle_ccw_from_x = 90.0 + float(pa_east_of_north_deg if np.isfinite(pa_east_of_north_deg) else 0.0)
    ell = Ellipse(
        xy=(cx, cy),
        width=2.0 * semi_maj_pix,
        height=2.0 * semi_min_pix,
        angle=angle_ccw_from_x,
        fill=False,
        **kwargs,
    )
    ax.add_patch(ell)


def render_6panel_diagnostic(
    bundle: LensCutoutBundle,
    subtractions: dict[str, SubtractionResult],
    score_out: DSPLScoreOutput,
    meta: dict[str, Any],
    out_png: Path,
) -> Path:
    """Render a publication-grade 6-panel DSPL diagnostic figure."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    feat = score_out.features
    pixscale = bundle.pixel_scale

    vis_raw = bundle.data.get("VIS", next(iter(bundle.data.values())))
    h_raw = bundle.data.get("H", vis_raw)
    j_raw = bundle.data.get("J", 0.5 * (vis_raw + h_raw))
    y_raw = bundle.data.get("Y", j_raw)

    vis_res = subtractions["VIS"].lens_residual if "VIS" in subtractions else vis_raw
    vis_rms = bundle.rms.get("VIS", np.ones_like(vis_raw))
    vis_snr = vis_res / np.maximum(vis_rms, 1e-6)

    # Co-added NISP residual in microJy -> SNR
    nisp_res_list = []
    nisp_snr_num = np.zeros_like(vis_raw, dtype=np.float64)
    nisp_wsum = np.zeros_like(vis_raw, dtype=np.float64)
    for nb in ("H", "J", "Y"):
        if nb in subtractions:
            f_u = to_microjy(subtractions[nb].lens_residual, bundle.magzero.get(nb, 30.0))
            s_u = np.maximum(to_microjy(bundle.rms[nb], bundle.magzero.get(nb, 30.0)), 1e-6)
            w = 1.0 / (s_u**2)
            nisp_snr_num += f_u * w
            nisp_wsum += w
            nisp_res_list.append(f_u)
    if np.any(nisp_wsum > 0):
        nisp_snr = (nisp_snr_num / nisp_wsum) * np.sqrt(nisp_wsum)
    else:
        nisp_snr = np.zeros_like(vis_raw, dtype=np.float64)

    h_res = subtractions["H"].lens_residual if "H" in subtractions else h_raw
    j_res = subtractions["J"].lens_residual if "J" in subtractions else h_res

    # Calibrated uJy images for clean RGB balance
    vis_raw_u = to_microjy(vis_raw, bundle.magzero.get("VIS", 24.5))
    mid_raw_u = 0.5 * (
        to_microjy(y_raw, bundle.magzero.get("Y", 29.8)) + to_microjy(j_raw, bundle.magzero.get("J", 30.1))
    )
    h_raw_u = to_microjy(h_raw, bundle.magzero.get("H", 30.0))

    vis_res_u = to_microjy(vis_res, bundle.magzero.get("VIS", 24.5))
    mid_res_u = to_microjy(j_res, bundle.magzero.get("J", 30.1))
    h_res_u = to_microjy(h_res, bundle.magzero.get("H", 30.0))

    rgb_raw = _make_rgb(vis_raw_u, mid_raw_u, h_raw_u, soft=0.10)
    rgb_sub = _make_rgb(np.maximum(vis_res_u, 0), np.maximum(mid_res_u, 0), np.maximum(h_res_u, 0), soft=0.15)

    shape = vis_raw.shape
    q_mass = float(meta.get("mass_q") or meta.get("lens_q") or 0.85)
    pa_mass = float(meta.get("mass_pa_deg") if meta.get("mass_pa_deg") is not None else (meta.get("lens_pa_deg") or 0.0))
    east = meta.get("mass_east_arcsec") if meta.get("mass_east_arcsec") is not None else meta.get("lens_east_arcsec")
    north = meta.get("mass_north_arcsec") if meta.get("mass_north_arcsec") is not None else meta.get("lens_north_arcsec")
    cy, cx = _sky_center_to_pixel(shape, east_arcsec=east, north_arcsec=north, pixscale=pixscale)

    r1 = feat.get("r1_arcsec")
    r2 = feat.get("r2_arcsec")
    theta_e = meta.get("theta_e")

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(19.2, 10.2), dpi=160, facecolor="#0d1117")
    gs = GridSpec(2, 3, figure=fig, hspace=0.28, wspace=0.30, left=0.03, right=0.935, top=0.89, bottom=0.07)

    # Panel 1: Euclid RGB
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.imshow(rgb_raw, origin="lower", interpolation="nearest")
    ax1.set_title("1. Euclid RGB (H / Y+J / VIS)", fontsize=11, fontweight="bold", color="#f0f6fc")
    # 1 arcsec scale bar + N/E compass + PSF FWHM circles
    sb_len = 1.0 / pixscale
    ax1.plot([8, 8 + sb_len], [8, 8], color="white", lw=2.2)
    ax1.text(8 + sb_len / 2, 11.5, '1.0"', color="white", ha="center", fontsize=8.5, fontweight="bold")
    ax1.annotate("", xy=(shape[1] - 12, 22), xytext=(shape[1] - 12, 10), arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
    ax1.text(shape[1] - 12, 24, "N", color="white", ha="center", fontsize=8, fontweight="bold")
    ax1.annotate("", xy=(shape[1] - 24, 10), xytext=(shape[1] - 12, 10), arrowprops=dict(arrowstyle="->", color="white", lw=1.4))
    ax1.text(shape[1] - 27, 10, "E", color="white", va="center", fontsize=8, fontweight="bold")
    ax1.add_patch(Circle((12, shape[0] - 12), radius=(PSF_FWHM_ARCSEC["VIS"] / 2.0) / pixscale, fc="none", ec="#58a6ff", lw=1.2))
    ax1.add_patch(Circle((22, shape[0] - 12), radius=(PSF_FWHM_ARCSEC["H"] / 2.0) / pixscale, fc="none", ec="#f78166", lw=1.2))
    ax1.text(28, shape[0] - 12, "PSF (VIS / H)", color="#c9d1d9", va="center", fontsize=7.5)
    ax1.set_xticks([])
    ax1.set_yticks([])

    # Panel 2: Deflector-Subtracted RGB
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.imshow(rgb_sub, origin="lower", interpolation="nearest")
    sub_method = subtractions["VIS"].method if "VIS" in subtractions else "mge"
    ax2.set_title(f"2. Deflector-Subtracted RGB ({sub_method})", fontsize=11, fontweight="bold", color="#f0f6fc")
    ax2.set_xticks([])
    ax2.set_yticks([])

    # Panel 3: Native VIS Residual SNR + Ellipses
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.imshow(vis_snr, origin="lower", cmap="magma", vmin=-2.0, vmax=12.0, interpolation="nearest")
    ax3.set_title('3. Native VIS Residual SNR (0.17" FWHM)', fontsize=11, fontweight="bold", color="#f0f6fc")
    if theta_e is not None and np.isfinite(theta_e):
        _add_ellipse_arcsec(ax3, cx, cy, float(theta_e), q_mass, pa_mass, pixscale, ec="white", ls="--", lw=1.2, alpha=0.85, label=f"θ_E={float(theta_e):.2f}\"")
    if r1 is not None and np.isfinite(r1):
        _add_ellipse_arcsec(ax3, cx, cy, float(r1), q_mass, pa_mass, pixscale, ec="#00e5ff", ls="-", lw=1.6, label=f"R1={float(r1):.2f}\"")
    if r2 is not None and np.isfinite(r2):
        _add_ellipse_arcsec(ax3, cx, cy, float(r2), q_mass, pa_mass, pixscale, ec="#ff4dff", ls="-", lw=1.6, label=f"R2={float(r2):.2f}\"")
    if score_out.companion_mask is not None and np.any(score_out.companion_mask):
        ax3.contour(score_out.companion_mask.astype(float), levels=[0.5], colors=["#ffd166"], linewidths=1.1, linestyles="--")
    ax3.legend(loc="upper right", fontsize=8, framealpha=0.65, facecolor="#0d1117")
    ax3.set_xticks([])
    ax3.set_yticks([])
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.02, label="SNR")

    # Panel 4: Co-added NISP (Y+J+H) Residual SNR
    ax4 = fig.add_subplot(gs[1, 0])
    im4 = ax4.imshow(nisp_snr, origin="lower", cmap="inferno", vmin=-2.0, vmax=12.0, interpolation="nearest")
    ax4.set_title("4. NISP (Y+J+H) Residual SNR (Red/Dropout)", fontsize=11, fontweight="bold", color="#f0f6fc")
    if r1 is not None and np.isfinite(r1):
        _add_ellipse_arcsec(ax4, cx, cy, float(r1), q_mass, pa_mass, pixscale, ec="#00e5ff", ls="--", lw=1.2, alpha=0.9)
    if r2 is not None and np.isfinite(r2):
        _add_ellipse_arcsec(ax4, cx, cy, float(r2), q_mass, pa_mass, pixscale, ec="#ff4dff", ls="--", lw=1.2, alpha=0.9)
    if score_out.companion_mask is not None and np.any(score_out.companion_mask):
        ax4.contour(score_out.companion_mask.astype(float), levels=[0.5], colors=["#ffd166"], linewidths=1.1, linestyles="--")
    ax4.set_xticks([])
    ax4.set_yticks([])
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.02, label="SNR")

    # Panel 5: ECLIPSE Single-Plane Residual OR PSF-Matched Color-Diff Map
    ax5 = fig.add_subplot(gs[1, 1])
    if score_out.vis_sp_residual is not None:
        sp_snr = score_out.vis_sp_residual / np.maximum(vis_rms, 1e-6)
        im5 = ax5.imshow(sp_snr, origin="lower", cmap="RdBu_r", vmin=-6.0, vmax=6.0, interpolation="nearest")
        ax5.set_title("5. ECLIPSE Single-Plane Residual (VIS−G0−G1)", fontsize=11, fontweight="bold", color="#f0f6fc")
        cb_lbl = "SP Res (σ)"
    elif score_out.color_diff_map is not None:
        cd = score_out.color_diff_map
        lim = max(float(np.percentile(np.abs(cd), 99.0)), 1e-4)
        im5 = ax5.imshow(cd, origin="lower", cmap="RdBu", vmin=-lim, vmax=lim, interpolation="nearest")
        ax5.set_title("5. PSF-Matched Color-Diff (Blue=+ / Red=−)", fontsize=11, fontweight="bold", color="#f0f6fc")
        cb_lbl = "VIS_m − α·H (μJy)"
    else:
        im5 = ax5.imshow(vis_snr, origin="lower", cmap="RdBu_r", vmin=-5.0, vmax=5.0)
        ax5.set_title("5. VIS Residual (Signed)", fontsize=11, fontweight="bold", color="#f0f6fc")
        cb_lbl = "SNR"
    if r1 is not None and np.isfinite(r1):
        _add_ellipse_arcsec(ax5, cx, cy, float(r1), q_mass, pa_mass, pixscale, ec="#00e5ff", ls=":", lw=1.2)
    if r2 is not None and np.isfinite(r2):
        _add_ellipse_arcsec(ax5, cx, cy, float(r2), q_mass, pa_mass, pixscale, ec="#ff4dff", ls=":", lw=1.2)
    ax5.set_xticks([])
    ax5.set_yticks([])
    fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.02, label=cb_lbl)

    # Panel 6: Split Polar Unwrap (top) + Shared-r_ell Radial SNR & PSF-Matched VIS-H Color Profile (bottom)
    sub_gs = gs[1, 2].subgridspec(2, 1, height_ratios=[1.15, 1.0], hspace=0.10)
    ax6a = fig.add_subplot(sub_gs[0])
    ax6b = fig.add_subplot(sub_gs[1], sharex=ax6a)

    r_ax = score_out.polar_r_arcsec
    t_ax = score_out.polar_theta_deg
    # Plot Polar Unwrap with r_ell on x-axis and azimuth theta on y-axis (concentric rings = clean vertical bands!)
    p_vis_T = np.nan_to_num(score_out.polar_vis_snr.T, nan=0.0)
    ax6a.imshow(
        p_vis_T,
        origin="lower",
        aspect="auto",
        extent=[float(r_ax[0]), float(r_ax[-1]), float(t_ax[0]), float(t_ax[-1])],
        cmap="magma",
        vmin=-1.5,
        vmax=10.0,
    )
    ax6a.set_title("6. Polar Unwrap (θ vs r_ell) & Radial Color", fontsize=11, fontweight="bold", color="#f0f6fc")
    ax6a.set_ylabel("Azimuth θ (°)", fontsize=8.5)
    plt.setp(ax6a.get_xticklabels(), visible=False)

    ax6b.plot(r_ax, score_out.radial_profile_vis, color="#58a6ff", lw=1.6, label="VIS Arc SNR")
    ax6b.plot(r_ax, score_out.radial_profile_nisp, color="#f78166", lw=1.5, label="NISP Arc SNR")
    ax6b.set_xlabel('Elliptical Radius r_ell (")', fontsize=9)
    ax6b.set_ylabel("Arc SNR", fontsize=8.5, color="#c9d1d9")
    ax6b.grid(alpha=0.2)

    ax6c = ax6b.twinx()
    valid_c = np.isfinite(score_out.radial_color_vis_h)
    if np.any(valid_c):
        ax6c.plot(r_ax[valid_c], score_out.radial_color_vis_h[valid_c], color="#3fb950", lw=1.3, ls="--", label="VIS−H (AB)")
        ax6c.set_ylabel("VIS−H (AB)", fontsize=8.5, color="#3fb950")
        ax6c.tick_params(axis="y", colors="#3fb950", labelsize=8)

    for ax_r in (ax6a, ax6b):
        if theta_e is not None and np.isfinite(theta_e):
            ax_r.axvline(float(theta_e), color="white", ls="--", lw=1.0, alpha=0.7)
        if r1 is not None and np.isfinite(r1):
            ax_r.axvline(float(r1), color="#00e5ff", ls="-", lw=1.3)
        if r2 is not None and np.isfinite(r2):
            ax_r.axvline(float(r2), color="#ff4dff", ls="-", lw=1.3)

    ax6b.legend(loc="upper right", fontsize=7.2, framealpha=0.65, facecolor="#0d1117")

    # Suptitle with physical headline metrics
    uid = bundle.unique_identifier
    grade = meta.get("grade", "?")
    kstat = meta.get("known_status", "novel")
    sc = float(feat.get("dspl_score") or 0.0)
    r_str = f'R1={r1:.2f}", R2={r2:.2f}" (ratio={feat.get("r_ratio"):.2f})' if (r1 and r2) else "Single/No dual ring"
    dcol = feat.get("delta_color_vis_h")
    dcol_str = f"Δ(VIS−H)={dcol:.2f} mag" if dcol is not None and np.isfinite(dcol) else "Δ(VIS−H)=N/A"
    rt_lam = feat.get("raytrace_lambda_best")
    rt_gain = feat.get("raytrace_gain") or 0.0
    rt_str = f"λ*={rt_lam:.2f} (gain={rt_gain:.2f})" if rt_lam is not None and np.isfinite(rt_lam) else "λ*=N/A"
    badge = f"[{kstat.upper()}]" if kstat != "novel" else "[NOVEL CANDIDATE]"
    fig.suptitle(
        f"{uid} {badge} | Grade {grade} | DSPL Score: {sc:.1f}/100 | {r_str} | {dcol_str} | {rt_str}",
        fontsize=12.5,
        fontweight="bold",
        color="#ffffff",
        y=0.96,
    )

    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def _format_num(val: Any, fmt: str = ".2f", default: str = "—") -> str:
    if val is None or (isinstance(val, float) and not np.isfinite(val)):
        return default
    try:
        return format(float(val), fmt)
    except Exception:
        return default


def write_candidate_dossier(
    row: pd.Series | dict[str, Any],
    png_path: Path,
    rank: int,
    candidates_dir: Path = CANDIDATES_DIR,
) -> Path:
    """Create a concise, visually polished researcher dossier in `Candidates/<uid>/`."""
    r = dict(row)
    uid = str(r["unique_identifier"])
    tile_id = str(r.get("tile_id") or "")
    ra = float(r["ra_deg"])
    dec = float(r["dec_deg"])
    cand_folder = candidates_dir / uid
    cand_folder.mkdir(parents=True, exist_ok=True)

    # Copy 6-panel PNG into the candidate's own folder so REPORT.md is 100% self-contained
    local_png = cand_folder / "diagnostic_6panel.png"
    if png_path.exists() and png_path.resolve() != local_png.resolve():
        shutil.copy2(png_path, local_png)

    eclipse_url = f"{ECLIPSE_BASE_URL}/lens.html?id={tile_id}" if tile_id else ECLIPSE_BASE_URL
    esasky_url = f"https://sky.esa.int/esasky/?target={ra:.6f}%20{dec:.6f}&fov=0.008"

    r1 = r.get("r1_arcsec")
    r2 = r.get("r2_arcsec")
    r_ratio = r.get("r_ratio")
    theta_e = r.get("theta_e")
    d_vh = r.get("delta_color_vis_h")
    c1 = r.get("color_vis_h_r1")
    c2 = r.get("color_vis_h_r2")
    rt_lam = r.get("raytrace_lambda_best")
    rt_gain = r.get("raytrace_gain")
    sp_snr = max(float(r.get("snr_r1_sp_res") or 0.0), float(r.get("snr_r2_sp_res") or 0.0))
    raw_veto = r.get("veto_reason")
    veto = "" if (raw_veto is None or (isinstance(raw_veto, float) and not np.isfinite(raw_veto)) or str(raw_veto).strip().lower() == "nan") else str(raw_veto).strip()

    # Auto-generate concise physical evidence bullets & skeptic cautions for the researcher
    highlights: list[str] = []
    if r1 and r2 and r_ratio:
        ring_type = "hidden inner ring" if (theta_e and abs(float(r2) - float(theta_e)) < abs(float(r1) - float(theta_e))) else "secondary outer ring"
        highlights.append(
            f"**Dual-radius geometry ({ring_type}):** Resolved tangential arcs at elliptical radii "
            f'$R_1 = {float(r1):.2f}"$ and $R_2 = {float(r2):.2f}"$ ($R_2/R_1 = {float(r_ratio):.2f}$, '
            f'ECLIPSE primary $\\theta_E = {_format_num(theta_e)}"$).'
        )
    if d_vh is not None and np.isfinite(d_vh) and float(d_vh) >= 0.30:
        highlights.append(
            f"**Achromaticity violation (distinct colors):** PSF-matched optical-to-IR colors differ by "
            f"$\\Delta(I_E - H_E) = {float(d_vh):.2f}$ mag (Ring 1: `{_format_num(c1)}` AB, Ring 2: `{_format_num(c2)}` AB), "
            "disfavoring a single-source-plane configuration."
        )
    if sp_snr >= 3.5:
        highlights.append(
            f"**Single-plane model incompatibility:** ECLIPSE's single-source-plane `PyAutoLens` model leaves a "
            f"**{sp_snr:.1f}σ** structured residual."
        )
    if rt_gain is not None and np.isfinite(rt_gain) and float(rt_gain) >= 0.15 and rt_lam is not None and np.isfinite(rt_lam):
        highlights.append(
            f"**Multi-plane ray-trace collapse:** Rescaling ECLIPSE's deflection field by $\\lambda^* = {float(rt_lam):.2f}$ "
            f"tightens secondary-ring source-plane dispersion (log-gain `{float(rt_gain):.2f}` over $\\lambda = 1$)."
        )
    if not highlights:
        highlights.append("Elevated dual-radius multi-band residual score above candidate threshold; inspect 6-panel diagnostics below.")

    cautions: list[str] = []
    if veto:
        cautions.append(f"Automated caution flag(s): `{veto}`.")
    if float(r.get("lens_sersic_n") or 3.0) < 2.0:
        cautions.append(f"Low deflector Sérsic index ($n = {_format_num(r.get('lens_sersic_n'))}$): check carefully for spiral arms or a star-forming disk.")
    if min(float(r.get("az_cov_r1_deg") or 0.0), float(r.get("az_cov_r2_deg") or 0.0)) < 45.0:
        cautions.append("Compact azimuthal extent on one ring: rule out an unlensed foreground/background interloper or single-plane counter-image.")
    if not cautions:
        cautions.append("Verify counter-image parity and rule out chance line-of-sight projection via two-plane PyAutoLens modeling / spectroscopy.")

    spec_line = "No public DR1 NISP spectrum within 5\""
    if r.get("has_euclid_spec") in (True, 1, "True", "true"):
        spec_line = (
            f"**Public Euclid DR1 NISP spectrum available** ({int(r.get('n_euclid_spectra_5arcsec') or 1)} source(s) within 5\"): "
            f"$z_{{\\text{{spe}}}} = {_format_num(r.get('euclid_spe_z'), '.4f')}$ "
            f"(prob `{_format_num(r.get('euclid_spe_z_prob'), '.2f')}`, class `{r.get('euclid_spe_class') or 'N/A'}`)"
        )

    md = f"""# Candidate #{rank}: {uid}

> **Status:** Undocumented Novel DSPL Candidate (not in `arXiv:2611.20166`, pre-Euclid DSPL catalogs, or ECLIPSE consensus DSPL tags)  
> **DSPL Score:** `{_format_num(r.get('dspl_score'), '.1f')} / 100` &nbsp;|&nbsp; **ECLIPSE Grade:** `{r.get('grade', '?')}` &nbsp;|&nbsp; **Coordinates (ICRS):** `{ra:.6f}, {dec:.6f}`  
> **Quick Links:** [ECLIPSE Gallery Page]({eclipse_url}) &nbsp;·&nbsp; [ESASky Viewer]({esasky_url})

![6-panel diagnostic for {uid}](diagnostic_6panel.png)

## Why This Candidate Stands Out

{chr(10).join(f"- {h}" for h in highlights)}

## Physical Measurements

| Observable | Value | Interpretation / Reference |
| :--- | :---: | :--- |
| **Inner / Outer Elliptical Radii ($R_1, R_2$)** | `{_format_num(r1)}"` / `{_format_num(r2)}"` | Ratio $R_2/R_1 = {_format_num(r_ratio)}$, sep `{_format_num(r.get('r_sep_arcsec'))}"` |
| **ECLIPSE Primary $\\theta_E$ (mass $q$, PA)** | `{_format_num(theta_e)}"` (`q={_format_num(r.get('mass_q'))}`, PA `{_format_num(r.get('mass_pa_deg'), '.1f')}°`) | Primary-ring match err `{_format_num(r.get('theta_e_match_err'))}` |
| **Ring SNR (`VIS` / `NISP` / Single-Plane Res)** | R1: `{_format_num(r.get('snr_r1_vis'), '.1f')}` / `{_format_num(r.get('snr_r1_nisp'), '.1f')}` / `{_format_num(r.get('snr_r1_sp_res'), '.1f')}`<br>R2: `{_format_num(r.get('snr_r2_vis'), '.1f')}` / `{_format_num(r.get('snr_r2_nisp'), '.1f')}` / `{_format_num(r.get('snr_r2_sp_res'), '.1f')}` | Multi-band & single-plane incompatibility |
| **PSF-Matched Optical–IR Color (`VIS − H` AB)** | R1: `{_format_num(c1)}` &nbsp;·&nbsp; R2: `{_format_num(c2)}` | Contrast $\\Delta(I_E - H_E) = {_format_num(d_vh)}$ mag; $\\Delta(Y-H) = {_format_num(r.get('delta_color_y_h'))}$ |
| **Azimuthal Coverage & Tangentiality (2D)** | R1: `{_format_num(r.get('az_cov_r1_deg'), '.0f')}°` (`T={_format_num(r.get('tangential_r1'))}`, rem `{_format_num(r.get('sec_snr_r1'), '.1f')}σ`, `{int(r.get('n_az_peaks_r1') or 0)}` pks)<br>R2: `{_format_num(r.get('az_cov_r2_deg'), '.0f')}°` (`T={_format_num(r.get('tangential_r2'))}`, rem `{_format_num(r.get('sec_snr_r2'), '.1f')}σ`, `{int(r.get('n_az_peaks_r2') or 0)}` pks) | Multi-azimuth & positive 2D tangential alignment |
| **Circular Cross-Check & Companions** | Circular dual peaks: `{int(r.get('circ_dual_peaks') or 0)}` &nbsp;·&nbsp; Masked companions: `{int(r.get('n_companions_masked') or 0)}` | Guards against flattened-ellipse splitting & companions |
| **Rescaled Ray-Trace Test ($\\lambda^*$, gain)** | $\\lambda^* = {_format_num(rt_lam)}$, gain `{_format_num(rt_gain)}` | Secondary-ring collapse relative to $\\lambda = 1$ |
| **Deflector Morphology** | Sérsic $n = {_format_num(r.get('lens_sersic_n'))}$, $R_e = {_format_num(r.get('lens_re_arcsec'))}"$ | Core $\\chi^2_{{\\text{{red}}}} = {_format_num(r.get('central_chi2_red'))}$ |
| **ECLIPSE Visual Inspection Metadata** | Consensus: `{r.get('inspection_consensus_75') or 'N/A'}` | DSPL votes: `{int(r.get('eclipse_dspl_votes') or 0)}` / `{int(r.get('inspection_votes') or 0)}` |
| **Spectroscopy Status (5\" Cone)** | {spec_line} | ESA Euclid DR1 TAP `spectra_source` |

## Skeptic Checks & Follow-Up Cautions

{chr(10).join(f"- {c}" for c in cautions)}

---
*Generated by `euclid-dspl-hunter` (`{r.get('scorer_version', 'v1.0')}`, data source `{r.get('data_source', 'eclipse_part_zip')}`, tile `{tile_id}`).*
"""
    (cand_folder / "REPORT.md").write_text(md, encoding="utf-8")

    # Machine-readable evidence bundle
    clean_json = {}
    for k, v in r.items():
        if isinstance(v, (np.floating, float)) and not np.isfinite(v):
            clean_json[k] = None
        elif isinstance(v, (np.integer,)):
            clean_json[k] = int(v)
        elif isinstance(v, (np.floating,)):
            clean_json[k] = float(v)
        elif isinstance(v, (np.bool_,)):
            clean_json[k] = bool(v)
        else:
            clean_json[k] = v
    clean_json["eclipse_gallery_url"] = eclipse_url
    clean_json["esasky_url"] = esasky_url
    clean_json["candidate_rank"] = rank
    (cand_folder / "evidence.json").write_text(json.dumps(clean_json, indent=2), encoding="utf-8")
    return cand_folder


def write_candidates_index(promoted_rows: pd.DataFrame, candidates_dir: Path = CANDIDATES_DIR) -> Path:
    """Write `Candidates/README.md` indexing all undocumented novel DSPL candidate dossiers."""
    candidates_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Undocumented Novel DSPL Candidates — Researcher Dossiers",
        "",
        "Each folder below contains a self-contained visual report (`REPORT.md`), 6-panel diagnostic figure "
        "(`diagnostic_6panel.png`), and machine-readable physics metrics (`evidence.json`) for top-ranked "
        "**undocumented** Euclid DR1 ECLIPSE systems (excluded from `arXiv:2611.20166`, pre-Euclid DSPL catalogs, "
        "and ECLIPSE consensus DSPL tags).",
        "",
        "| Rank | Candidate ID | Grade | Score | $R_1$ / $R_2$ ($R_2/R_1$) | $\\Delta(\\text{VIS}-H)$ | SP Res (σ) | $\\lambda^*$ (Gain) | DR1 Spec | Visual Dossier |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for idx, (_, r) in enumerate(promoted_rows.iterrows(), start=1):
        uid = str(r["unique_identifier"])
        sp_s = max(float(r.get("snr_r1_sp_res") or 0.0), float(r.get("snr_r2_sp_res") or 0.0))
        spec_badge = f"z={_format_num(r.get('euclid_spe_z'), '.3f')}" if r.get("has_euclid_spec") in (True, 1) else "No"
        lines.append(
            f"| {idx} | **{uid}** | {r.get('grade', '?')} | `{_format_num(r.get('dspl_score'), '.1f')}` "
            f"| `{_format_num(r.get('r1_arcsec'))}\"` / `{_format_num(r.get('r2_arcsec'))}\"` (`{_format_num(r.get('r_ratio'))}`) "
            f"| `{_format_num(r.get('delta_color_vis_h'))}` mag | `{sp_s:.1f}` "
            f"| `{_format_num(r.get('raytrace_lambda_best'))}` (`{_format_num(r.get('raytrace_gain'))}`) "
            f"| {spec_badge} | [Open Report]({uid}/REPORT.md) |"
        )
    if promoted_rows.empty:
        lines.append("| — | *No novel candidates above threshold yet* | — | — | — | — | — | — | — | — |")

    lines.append("")
    out = candidates_dir / "README.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


def _render_html_dashboard(
    top_df: pd.DataFrame,
    stats: dict[str, Any],
    bench_df: pd.DataFrame,
    promoted_uids: set[str],
    out_html: Path,
) -> None:
    scanned = int(stats["n_scored"])
    total = int(stats["n_total"])
    pct = (100.0 * scanned / total) if total > 0 else 0.0
    updated = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    bench_cards = []
    for _, b in bench_df.iterrows():
        ks = str(b["known_status"])
        if ks == "novel":
            continue
        bench_cards.append(
            f"<div class='stat-card'><div class='stat-label'>{html.escape(ks)}</div>"
            f"<div class='stat-val'>{int(b['n_scored'])} / {int(b['n_total'])}</div>"
            f"<div class='stat-sub'>mean score {_format_num(b['mean_score'], '.1f')} · max {_format_num(b['max_score'], '.1f')}</div></div>"
        )

    cards_html = []
    for rank, (_, r) in enumerate(top_df.iterrows(), start=1):
        uid = str(r["unique_identifier"])
        tile_id = str(r.get("tile_id") or "")
        ra = float(r["ra_deg"])
        dec = float(r["dec_deg"])
        grade = str(r.get("grade") or "?")
        sc = float(r.get("dspl_score") or 0.0)
        d_vh = float(r.get("delta_color_vis_h") or 0.0)
        rt_gain = float(r.get("raytrace_gain") or 0.0)
        has_spec = bool(r.get("has_euclid_spec") in (True, 1, "True"))
        sp_snr = max(float(r.get("snr_r1_sp_res") or 0.0), float(r.get("snr_r2_sp_res") or 0.0))
        spec_txt = f"NISP z={_format_num(r.get('euclid_spe_z'), '.3f')}" if has_spec else "No DR1 NISP spec"
        eclipse_url = f"{ECLIPSE_BASE_URL}/lens.html?id={tile_id}" if tile_id else ECLIPSE_BASE_URL
        esasky_url = f"https://sky.esa.int/esasky/?target={ra:.6f}%20{dec:.6f}&fov=0.008"
        dossier_link = f"<a class='pill pill-accent' href='../Candidates/{uid}/REPORT.md'>Dossier</a>" if uid in promoted_uids else ""

        cards_html.append(
            f"""
            <article class="cand-card" data-grade="{html.escape(grade)}" data-spec="{int(has_spec)}" data-dcol="{d_vh:.3f}" data-rt="{rt_gain:.3f}">
              <div class="cand-head">
                <div>
                  <span class="rank">#{rank}</span>
                  <strong>{html.escape(uid)}</strong>
                  <span class="badge grade-{html.escape(grade)}">Grade {html.escape(grade)}</span>
                  <span class="badge {'spec-yes' if has_spec else 'spec-no'}">{html.escape(spec_txt)}</span>
                </div>
                <div class="score-box">Score <span>{sc:.1f}</span></div>
              </div>
              <div class="metrics-bar">
                <span>R1/R2: <b>{_format_num(r.get('r1_arcsec'))}" / {_format_num(r.get('r2_arcsec'))}"</b> (×{_format_num(r.get('r_ratio'))})</span>
                <span>θ_E: <b>{_format_num(r.get('theta_e'))}"</b></span>
                <span>Δ(VIS−H): <b>{_format_num(d_vh)} mag</b></span>
                <span>SP Res: <b>{sp_snr:.1f}σ</b></span>
                <span>RayTrace λ*: <b>{_format_num(r.get('raytrace_lambda_best'))}</b> (gain {_format_num(rt_gain)})</span>
                <span>Coords: <b>{ra:.5f}, {dec:.5f}</b></span>
                <span class="links"><a href="{eclipse_url}" target="_blank">ECLIPSE</a> · <a href="{esasky_url}" target="_blank">ESASky</a> {dossier_link}</span>
              </div>
              <a href="assets/{html.escape(uid)}_6panel.png" target="_blank">
                <img loading="lazy" src="assets/{html.escape(uid)}_6panel.png" alt="6-panel diagnostic for {html.escape(uid)}">
              </a>
            </article>
            """
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Euclid DR1 DSPL Hunter — Live Leaderboard</title>
<style>
  :root {{ --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --green:#3fb950; --pink:#ff7b72; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif; background:var(--bg); color:var(--text); }}
  header {{ background:#11161d; border-bottom:1px solid var(--border); padding:20px 28px; }}
  .wrap {{ max-width:1380px; margin:0 auto; }}
  h1 {{ margin:0 0 6px; font-size:1.55rem; }}
  .sub {{ color:var(--muted); font-size:0.92rem; }}
  .progress-wrap {{ margin-top:14px; background:#21262d; border-radius:8px; height:12px; overflow:hidden; border:1px solid var(--border); }}
  .progress-bar {{ height:100%; width:{pct:.2f}%; background:linear-gradient(90deg,#1f6feb,#3fb950); }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px; margin:18px 0 8px; }}
  .stat-card {{ background:var(--card); border:1px solid var(--border); border-radius:8px; padding:12px 14px; }}
  .stat-label {{ font-size:0.78rem; color:var(--muted); text-transform:uppercase; letter-spacing:0.04em; }}
  .stat-val {{ font-size:1.35rem; font-weight:700; margin-top:4px; }}
  .stat-sub {{ font-size:0.8rem; color:var(--muted); margin-top:2px; }}
  .controls {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; margin:18px 0; padding:12px 14px; background:var(--card); border:1px solid var(--border); border-radius:8px; }}
  .controls label {{ font-size:0.88rem; color:var(--text); cursor:pointer; display:flex; align-items:center; gap:6px; }}
  main {{ padding:12px 28px 40px; }}
  .cand-card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px 16px; margin-bottom:20px; }}
  .cand-head {{ display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:8px; }}
  .rank {{ color:var(--accent); font-weight:700; margin-right:6px; font-size:1.1rem; }}
  .badge {{ font-size:0.76rem; padding:2px 8px; border-radius:12px; margin-left:6px; border:1px solid var(--border); }}
  .grade-A {{ background:#122d1e; color:#56d364; border-color:#238636; }}
  .grade-B {{ background:#1f2937; color:#93c5fd; border-color:#3b82f6; }}
  .spec-yes {{ background:#1b2a4a; color:#79c0ff; border-color:#388bfd; }}
  .spec-no {{ background:#21262d; color:var(--muted); }}
  .score-box {{ font-size:0.9rem; color:var(--muted); }}
  .score-box span {{ font-size:1.35rem; font-weight:700; color:#f0f6fc; margin-left:4px; }}
  .metrics-bar {{ display:flex; flex-wrap:wrap; gap:14px; font-size:0.84rem; color:var(--muted); margin-bottom:10px; }}
  .metrics-bar b {{ color:var(--text); }}
  .links a {{ color:var(--accent); text-decoration:none; }}
  .links a:hover {{ text-decoration:underline; }}
  .pill-accent {{ background:#1f6feb; color:#fff !important; padding:2px 8px; border-radius:10px; font-size:0.76rem; margin-left:6px; }}
  .cand-card img {{ width:100%; border-radius:6px; border:1px solid var(--border); display:block; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Euclid DR1 Double-Source-Plane Lens (DSPL) Hunter</h1>
    <div class="sub"><strong>{scanned:,} / {total:,} scanned ({pct:.1f}%)</strong> &nbsp;·&nbsp; Top {len(top_df)} Novel Candidates (84 DR1 DSPLs from arXiv:2611.20166 + pre-Euclid + ECLIPSE consensus DSPLs tagged as calibration benchmarks) &nbsp;·&nbsp; Updated {updated}</div>
    <div class="progress-wrap"><div class="progress-bar"></div></div>
    <div class="stats-grid">
      <div class="stat-card"><div class="stat-label">Scan Progress</div><div class="stat-val">{scanned:,} / {total:,}</div><div class="stat-sub">{pct:.1f}% of ECLIPSE DR1</div></div>
      <div class="stat-card"><div class="stat-label">Novel Scored</div><div class="stat-val">{int(stats.get('n_novel_scored', 0)):,}</div><div class="stat-sub">mean novel score {_format_num(stats.get('novel_mean_score'), '.1f')}</div></div>
      {''.join(bench_cards)}
    </div>
  </div>
</header>
<main class="wrap">
  <div class="controls">
    <strong style="margin-right:6px;">Filters:</strong>
    <label><input type="checkbox" id="f-grade-a"> Grade A only</label>
    <label><input type="checkbox" id="f-spec"> Has DR1 NISP Spectrum</label>
    <label><input type="checkbox" id="f-color"> Strong Color Contrast (Δ(VIS−H) ≥ 0.35)</label>
    <label><input type="checkbox" id="f-rt"> Ray-Trace Confirmed (gain ≥ 0.15)</label>
  </div>
  <section id="cards">
    {''.join(cards_html) if cards_html else '<p class="sub">No novel candidates scored yet.</p>'}
  </section>
</main>
<script>
const ids = ['f-grade-a','f-spec','f-color','f-rt'];
function applyFilters() {{
  const ga = document.getElementById('f-grade-a').checked;
  const sp = document.getElementById('f-spec').checked;
  const col = document.getElementById('f-color').checked;
  const rt = document.getElementById('f-rt').checked;
  document.querySelectorAll('.cand-card').forEach(el => {{
    let show = true;
    if (ga && el.dataset.grade !== 'A') show = false;
    if (sp && el.dataset.spec !== '1') show = false;
    if (col && parseFloat(el.dataset.dcol) < 0.35) show = false;
    if (rt && parseFloat(el.dataset.rt) < 0.15) show = false;
    el.style.display = show ? '' : 'none';
  }});
}}
ids.forEach(id => document.getElementById(id).addEventListener('change', applyFilters));
</script>
</body>
</html>
"""
    out_html.write_text(page, encoding="utf-8")


def _render_markdown_digest(top_df: pd.DataFrame, stats: dict[str, Any], bench_df: pd.DataFrame, out_md: Path) -> None:
    scanned = int(stats["n_scored"])
    total = int(stats["n_total"])
    pct = (100.0 * scanned / total) if total > 0 else 0.0
    lines = [
        "# Euclid DR1 DSPL Hunter — Cumulative Digest",
        "",
        f"**Progress:** `{scanned:,} / {total:,}` scanned (`{pct:.1f}%`)  ",
        f"**Updated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
        "## Benchmark Calibration Monitor (Known DSPLs vs Novel Background)",
        "",
        "| Category | Scored / Total | Mean Score | Max Score |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for _, b in bench_df.iterrows():
        lines.append(
            f"| `{b['known_status']}` | {int(b['n_scored'])} / {int(b['n_total'])} | {_format_num(b['mean_score'], '.2f')} | {_format_num(b['max_score'], '.2f')} |"
        )
    lines += [
        "",
        f"## Top {len(top_df)} Novel Undocumented Candidates",
        "",
        "| Rank | ID | Grade | Score | $R_1$ / $R_2$ ($R_2/R_1$) | $\\theta_E$ | $\\Delta(\\text{VIS}-H)$ | SP Res (σ) | $\\lambda^*$ (Gain) | NISP Spec |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rank, (_, r) in enumerate(top_df.iterrows(), start=1):
        sp_s = max(float(r.get("snr_r1_sp_res") or 0.0), float(r.get("snr_r2_sp_res") or 0.0))
        spec_txt = f"z={_format_num(r.get('euclid_spe_z'), '.3f')}" if r.get("has_euclid_spec") in (True, 1, "True") else "No"
        lines.append(
            f"| {rank} | **{r['unique_identifier']}** | {r.get('grade', '?')} | `{_format_num(r.get('dspl_score'), '.1f')}` "
            f"| `{_format_num(r.get('r1_arcsec'))}\"` / `{_format_num(r.get('r2_arcsec'))}\"` (`{_format_num(r.get('r_ratio'))}`) "
            f"| `{_format_num(r.get('theta_e'))}\"` | `{_format_num(r.get('delta_color_vis_h'))}` "
            f"| `{sp_s:.1f}` | `{_format_num(r.get('raytrace_lambda_best'))}` (`{_format_num(r.get('raytrace_gain'))}`) | {spec_txt} |"
        )
    lines.append("")
    out_md.write_text("\n".join(lines), encoding="utf-8")


def build_digest(
    top_n: int = 30,
    candidate_min_score: float = 42.0,
    max_candidates: int = 15,
    skip_spectroscopy: bool = False,
    allow_fetch_missing: bool = True,
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any]:
    """Generate top-30 6-panel PNGs, HTML/MD digest, spectroscopy flags, and `Candidates/` dossiers."""
    if db_path == SQLITE_DB_PATH or not db_path.exists():
        rebuild_sqlite(db_path=db_path)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    CANDIDATES_DIR.mkdir(parents=True, exist_ok=True)

    top_df = query_df(f"SELECT * FROM v_novel_leaderboard LIMIT {int(top_n)}", db_path=db_path)
    bench_df = query_df("SELECT * FROM v_benchmark_recall ORDER BY known_status", db_path=db_path)
    counts = query_df(
        "SELECT COUNT(*) AS n_total, "
        "SUM(CASE WHEN scan_status = 'scored' THEN 1 ELSE 0 END) AS n_scored, "
        "SUM(CASE WHEN known_status = 'novel' AND scan_status = 'scored' THEN 1 ELSE 0 END) AS n_novel_scored, "
        "AVG(CASE WHEN known_status = 'novel' AND scan_status = 'scored' THEN dspl_score END) AS novel_mean_score "
        "FROM v_joined",
        db_path=db_path,
    ).iloc[0].to_dict()

    # Query DR1 spectroscopy TAP for top-30 novel finalists only
    if not top_df.empty:
        ensure_spectroscopy_for_rows(top_df, skip_network=skip_spectroscopy)
        if db_path == SQLITE_DB_PATH or not db_path.exists():
            rebuild_sqlite(db_path=db_path)
        top_df = query_df(f"SELECT * FROM v_novel_leaderboard LIMIT {int(top_n)}", db_path=db_path)

    # Render 6-panel PNGs for top-30 (from compact .npz cache, fetching only if missing)
    fetcher = HybridEuclidFetcher(allow_esa_fallback=True) if allow_fetch_missing else None
    keep_pngs: set[str] = set()
    for _, row in top_df.iterrows():
        uid = str(row["unique_identifier"])
        png_path = REPORTS_ASSETS_DIR / f"{uid}_6panel.png"
        keep_pngs.add(png_path.name)
        bundle = load_compact_npz(uid, NPZ_CACHE_DIR)
        if bundle is None and fetcher is not None:
            try:
                bundle = fetcher.fetch(row)
                save_compact_npz(bundle, NPZ_CACHE_DIR)
            except Exception:
                bundle = None
        if bundle is not None:
            subs = subtract_deflector_bundle(bundle, lens_meta=row.to_dict())
            score_out = score_lens_bundle(bundle, subs, lens_meta=row.to_dict())
            render_6panel_diagnostic(bundle, subs, score_out, row.to_dict(), png_path)

    # Prune stale PNGs that fell out of top-30
    for existing in REPORTS_ASSETS_DIR.glob("*_6panel.png"):
        if existing.name not in keep_pngs:
            existing.unlink(missing_ok=True)

    # Promote ONLY strictly unvetoed novel candidates above threshold into `Candidates/<uid>/`
    veto_col = top_df["veto_reason"].fillna("").astype(str).str.strip() if "veto_reason" in top_df.columns else pd.Series("", index=top_df.index)
    promoted = top_df[
        (pd.to_numeric(top_df["dspl_score"], errors="coerce").fillna(0.0) >= candidate_min_score)
        & ((veto_col == "") | (veto_col.str.lower() == "nan"))
    ].head(max_candidates)
    promoted_uids: set[str] = set()
    for rank, (_, r) in enumerate(promoted.iterrows(), start=1):
        uid = str(r["unique_identifier"])
        png_path = REPORTS_ASSETS_DIR / f"{uid}_6panel.png"
        if png_path.exists():
            write_candidate_dossier(r, png_path, rank=rank, candidates_dir=CANDIDATES_DIR)
            promoted_uids.add(uid)
    # Remove stale candidate folders that were vetoed or fell out of the promoted list
    for existing_dir in CANDIDATES_DIR.iterdir():
        if existing_dir.is_dir() and existing_dir.name not in promoted_uids:
            shutil.rmtree(existing_dir, ignore_errors=True)
    write_candidates_index(promoted[promoted["unique_identifier"].isin(promoted_uids)], candidates_dir=CANDIDATES_DIR)

    # Emit HTML (both dspl_digest.html and index.html for GitHub Pages) & Markdown digest
    _render_html_dashboard(top_df, counts, bench_df, promoted_uids, REPORTS_DIR / "dspl_digest.html")
    shutil.copy2(REPORTS_DIR / "dspl_digest.html", REPORTS_DIR / "index.html")
    _render_markdown_digest(top_df, counts, bench_df, REPORTS_DIR / "dspl_digest.md")

    return {
        "n_scored": int(counts.get("n_scored") or 0),
        "n_total": int(counts.get("n_total") or 0),
        "n_top_rendered": len(keep_pngs),
        "n_candidates_promoted": len(promoted_uids),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3C: Build visual digest, spectroscopy checks, and Candidates/ dossiers.")
    parser.add_argument("--top-n", type=int, default=30)
    parser.add_argument("--candidate-min-score", type=float, default=42.0)
    parser.add_argument("--max-candidates", type=int, default=15)
    parser.add_argument("--skip-spectroscopy", action="store_true")
    parser.add_argument("--no-fetch", action="store_true")
    args = parser.parse_args()

    summary = build_digest(
        top_n=args.top_n,
        candidate_min_score=args.candidate_min_score,
        max_candidates=args.max_candidates,
        skip_spectroscopy=args.skip_spectroscopy,
        allow_fetch_missing=not args.no_fetch,
    )
    print("Digest build complete:", summary)


if __name__ == "__main__":
    main()
