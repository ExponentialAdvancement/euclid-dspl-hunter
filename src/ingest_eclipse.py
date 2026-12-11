"""Stage 1: ECLIPSE DR1 Catalog Ingest, Known-DSPL Tagging & Physics Priority Queue.

Downloads `catalogue_csvs.zip` (dr1_v5_northup), cross-matches against the 84 known DR1 DSPLs
from arXiv:2611.20166 + pre-Euclid DSPLs + ECLIPSE inspection tags, computes a physics-weighted
DSPL cross-section priority score, writes compact Git-tracked `data/eclipse_index.csv`, and
deterministically rebuilds local `data/dspl_watch.db`.
"""

from __future__ import annotations

import argparse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    CATALOG_COMPACT_CSV,
    ECLIPSE_CSV_DIR,
    ECLIPSE_CSVS_ZIP_URL,
    ECLIPSE_RELEASE_ROOT,
    HTTP_TIMEOUT_SEC,
    KNOWN_DSPLS_CSV,
    SQLITE_DB_PATH,
    USER_AGENT,
)
from src.db import rebuild_sqlite
from src.known_dspls import ensure_known_dspls_csv, tag_catalog_against_known


def download_eclipse_csvs(dest_dir: Path = ECLIPSE_CSV_DIR, force: bool = False) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    zip_path = dest_dir / "catalogue_csvs.zip"
    master_csv = dest_dir / "dr1_catalogue_v5_full" / "csv" / "dr1_catalogue_15072_master.csv"
    if master_csv.exists() and not force:
        return dest_dir / "dr1_catalogue_v5_full"

    if not zip_path.exists() or zip_path.stat().st_size < 200_000_000 or force:
        req = urllib.request.Request(ECLIPSE_CSVS_ZIP_URL, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=max(HTTP_TIMEOUT_SEC, 180)) as resp, open(zip_path, "wb") as f:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                f.write(chunk)

    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    return dest_dir / "dr1_catalogue_v5_full"


def ell_comps_to_q(e0: np.ndarray, e1: np.ndarray) -> np.ndarray:
    """Convert PyAutoLens (ell_comps_0, ell_comps_1) to axis ratio q = (1 - e)/(1 + e)."""
    e = np.hypot(e0, e1)
    q = (1.0 - e) / np.maximum(1.0 + e, 1e-6)
    return np.clip(q, 0.2, 1.0)


def compute_priority_score(df: pd.DataFrame) -> np.ndarray:
    """Physics-weighted scan queue priority (higher = scanned earlier).

    Prioritizes:
    1. Grade A + ECLIPSE `Success` / `No Consensus` lenses (analogous to `final_sample`).
    2. Strong-lensing 2nd-source cross-section (~ theta_E^2, capped at 3.0").
    3. Early-type elliptical deflectors (Sersic n >= 2.0) less prone to spiral impostors.
    4. Availability of ECLIPSE part zip (`part_zip` non-empty) and completed VIS pix fit.
    Note: All 15,072 lenses remain in the queue; this only orders discovery speed.
    """
    n = len(df)
    prio = np.zeros(n, dtype=float)

    grade_a = (df["grade"] == "A").to_numpy(dtype=float)
    cons = df["inspection_consensus_75"].fillna("").astype(str)
    is_success = (cons == "Success").to_numpy(dtype=float)
    is_no_cons = (cons == "No Consensus").to_numpy(dtype=float)
    is_failure = (cons == "Failure").to_numpy(dtype=float)
    is_unsure = (cons == "Unsure If Lens").to_numpy(dtype=float)

    # Tier base: Grade A + Success highest, then Grade A other, then Grade B Success, etc.
    prio += 100.0 * grade_a
    prio += 40.0 * is_success + 25.0 * is_no_cons - 25.0 * is_failure - 35.0 * is_unsure

    # Lensing cross-section scales ~ theta_E^2 (favor resolved rings 0.7" - 3.0")
    theta_e = pd.to_numeric(df["theta_e"], errors="coerce").fillna(0.8).to_numpy(dtype=float)
    theta_eff = np.clip(theta_e, 0.3, 3.0)
    prio += 15.0 * (theta_eff**2) / (1.5**2)

    # Early-type deflector preference (Sersic n >= 2)
    sersic_n = pd.to_numeric(df["lens_sersic_n"], errors="coerce").fillna(3.0).to_numpy(dtype=float)
    prio += np.where(sersic_n >= 2.0, 10.0, -8.0)

    # Prefer lenses with high ECLIPSE score and full part zip availability
    ecl_score = pd.to_numeric(df["eclipse_score"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    prio += 5.0 * np.clip(ecl_score / 3.0, 0.0, 1.5)
    has_part = df["part_zip"].fillna("").astype(str).str.len().to_numpy() > 0
    prio += np.where(has_part, 5.0, 0.0)

    return np.round(prio, 4)


def ingest_eclipse_catalog(
    release_root: Path = ECLIPSE_RELEASE_ROOT,
    known_csv: Path = KNOWN_DSPLS_CSV,
    out_csv: Path = CATALOG_COMPACT_CSV,
    db_path: Path = SQLITE_DB_PATH,
    refresh_known: bool = False,
) -> pd.DataFrame:
    master_path = release_root / "csv" / "dr1_catalogue_15072_master.csv"
    parts_path = release_root / "parts_manifest.csv"
    if not master_path.exists():
        release_root = download_eclipse_csvs()
        master_path = release_root / "csv" / "dr1_catalogue_15072_master.csv"
        parts_path = release_root / "parts_manifest.csv"

    master = pd.read_csv(master_path, low_memory=False)
    parts = pd.read_csv(parts_path, dtype=str)
    parts_map = parts.drop_duplicates("unique_identifier").set_index("unique_identifier")["part_zip"]

    known_records = ensure_known_dspls_csv(force_refresh=refresh_known, path=known_csv)
    known_status, known_match_name, known_sep = tag_catalog_against_known(
        master["RA_obj"].to_numpy(dtype=float),
        master["DEC_obj"].to_numpy(dtype=float),
        master["inspection_consensus_75"].fillna("").astype(str),
        known_records,
    )

    # Derive sky-frame mass axis ratio q from PyAutoLens ell_comps
    e0 = pd.to_numeric(master["mass_ell_comps_0"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    e1 = pd.to_numeric(master["mass_ell_comps_1"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    mass_q = ell_comps_to_q(e0, e1)

    le0 = pd.to_numeric(master["lens_light_ell_comps_0"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    le1 = pd.to_numeric(master["lens_light_ell_comps_1"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    lens_q = ell_comps_to_q(le0, le1)

    theta_e = pd.to_numeric(master["mass_effective_einstein_radius"], errors="coerce").fillna(
        pd.to_numeric(master["mass_einstein_radius"], errors="coerce")
    )

    compact = pd.DataFrame(
        {
            "unique_identifier": master["unique_identifier"].astype(str),
            "tile_id": master["tile_id"].fillna("").astype(str),
            "part_zip": master["unique_identifier"].astype(str).map(parts_map).fillna(""),
            "ra_deg": pd.to_numeric(master["RA_obj"], errors="coerce").round(6),
            "dec_deg": pd.to_numeric(master["DEC_obj"], errors="coerce").round(6),
            "grade": master["grade"].fillna("").astype(str),
            "eclipse_score": pd.to_numeric(master["score"], errors="coerce").round(4),
            "inspection_status": master["inspection_status"].fillna("").astype(str),
            "inspection_consensus_75": master["inspection_consensus_75"].fillna("").astype(str),
            "inspection_votes": pd.to_numeric(master["inspection_votes"], errors="coerce").fillna(0).astype(int),
            "eclipse_dspl_votes": pd.to_numeric(master["double_source_plane_lens_votes"], errors="coerce").fillna(0).astype(int),
            "eclipse_multi_gal_votes": pd.to_numeric(master["multi_galaxy_lens_votes"], errors="coerce").fillna(0).astype(int),
            "vis_pix_completed": master["vis_pix_completed"].fillna(False).astype(bool),
            "theta_e": theta_e.round(4),
            "mass_q": np.round(mass_q, 4),
            "mass_pa_deg": pd.to_numeric(master["mass_pa_east_of_north"], errors="coerce").round(2),
            "mass_east_arcsec": pd.to_numeric(master["mass_east_offset"], errors="coerce").round(4),
            "mass_north_arcsec": pd.to_numeric(master["mass_north_offset"], errors="coerce").round(4),
            "lens_q": np.round(lens_q, 4),
            "lens_pa_deg": pd.to_numeric(master["lens_light_pa_east_of_north"], errors="coerce").round(2),
            "lens_east_arcsec": pd.to_numeric(master["lens_light_east_offset"], errors="coerce").round(4),
            "lens_north_arcsec": pd.to_numeric(master["lens_light_north_offset"], errors="coerce").round(4),
            "lens_re_arcsec": pd.to_numeric(master["lens_light_effective_radius"], errors="coerce").round(4),
            "lens_sersic_n": pd.to_numeric(master["lens_light_sersic_index"], errors="coerce").round(3),
            "vis_lens_flux": pd.to_numeric(master["vis_lens_flux"], errors="coerce").round(3),
            "nir_h_lens_flux": pd.to_numeric(master["nir_h_lens_flux"], errors="coerce").round(3),
            "known_status": known_status,
            "known_match_name": known_match_name,
            "known_sep_arcsec": known_sep,
        }
    )

    compact["priority_score"] = compute_priority_score(compact)
    compact = compact.sort_values(["priority_score", "unique_identifier"], ascending=[False, True]).reset_index(drop=True)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    compact.to_csv(out_csv, index=False)
    rebuild_sqlite(catalog_csv=out_csv, known_csv=known_csv, db_path=db_path)
    return compact


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Ingest ECLIPSE DR1 catalog and tag known DSPLs.")
    parser.add_argument("--refresh-known", action="store_true", help="Re-fetch arXiv:2611.20166 known DSPLs.")
    parser.add_argument("--force-download", action="store_true", help="Re-download catalogue_csvs.zip.")
    args = parser.parse_args()

    if args.force_download:
        download_eclipse_csvs(force=True)
    df = ingest_eclipse_catalog(refresh_known=args.refresh_known)
    counts = df["known_status"].value_counts().to_dict()
    print(f"Ingested {len(df)} ECLIPSE DR1 lenses -> {CATALOG_COMPACT_CSV} ({CATALOG_COMPACT_CSV.stat().st_size/1e6:.2f} MB)")
    print("Known DSPL tagging breakdown:", counts)
    print(f"Rebuilt SQLite database at {SQLITE_DB_PATH}")


if __name__ == "__main__":
    main()
