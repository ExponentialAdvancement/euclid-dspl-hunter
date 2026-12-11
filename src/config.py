"""Central configuration, physical constants, and repository paths."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
ECLIPSE_CSV_DIR = DATA_DIR / "eclipse_csvs"
ECLIPSE_RELEASE_ROOT = ECLIPSE_CSV_DIR / "dr1_catalogue_v5_full"
RESULTS_DIR = DATA_DIR / "results"
ZIP_INDEX_DIR = DATA_DIR / "zip_indices"
CUTOUTS_DIR = DATA_DIR / "cutouts"
NPZ_CACHE_DIR = CUTOUTS_DIR / "top_cache"
AGENT_BUNDLES_DIR = DATA_DIR / "agent_bundles"
KNOWN_DSPLS_CSV = DATA_DIR / "known_dspls.csv"
CATALOG_COMPACT_CSV = DATA_DIR / "eclipse_index.csv"
STAGE4_VERDICTS_CSV = DATA_DIR / "stage4_verdicts.csv"
SQLITE_DB_PATH = DATA_DIR / "dspl_watch.db"

REPORTS_DIR = REPO_ROOT / "reports"
REPORTS_ASSETS_DIR = REPORTS_DIR / "assets"
CANDIDATES_DIR = REPO_ROOT / "Candidates"
IMPOSTORS_DIR = REPO_ROOT / "Impostors"

# ECLIPSE dr1_v5_northup public release URLs
ECLIPSE_BASE_URL = "https://euclid-eclipse-lenses.org"
ECLIPSE_STORAGE_BASE = f"{ECLIPSE_BASE_URL}/files/_release/dr1_v5_northup/full"
ECLIPSE_CSVS_ZIP_URL = f"{ECLIPSE_STORAGE_BASE}/catalogue_csvs.zip"
ECLIPSE_DOWNLOADS_JSON_URL = f"{ECLIPSE_BASE_URL}/data/downloads.json"

# arXiv:2611.20166 (Li et al. 2026: Euclid DR1 Double-source-plane lens candidates)
ARXIV_DSPL_ID = "2611.20166"
ARXIV_DSPL_HTML_URL = "https://arxiv.org/html/2611.20166v1"
ARXIV_DSPL_SRC_URL = "https://arxiv.org/src/2611.20166"

# Euclid MER pixel scale and nominal PSF FWHMs (arcsec)
PIXEL_SCALE_ARCSEC = 0.1
PSF_FWHM_ARCSEC = {
    "VIS": 0.17,
    "Y": 0.33,
    "J": 0.38,
    "H": 0.42,
}

# Matching radius (arcsec) for known DSPL cross-match tagging
KNOWN_DSPL_MATCH_ARCSEC = 5.0

# Radial search window (arcsec) for dual-ring DSPL detection
R_MIN_ARCSEC = 0.30
R_MAX_ARCSEC = 4.50
MIN_RING_SEP_ARCSEC = 0.35  # ~2 x VIS PSF FWHM

# HTTP settings
USER_AGENT = "euclid-dspl-hunter/0.1 (public scientific research; +https://github.com)"
HTTP_TIMEOUT_SEC = 45

# Scoring schema version (bump whenever feature extraction changes)
SCORER_VERSION = "v1.3"
