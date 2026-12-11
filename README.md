# `euclid-dspl-hunter`

Automated, physics-driven pipeline hunting for **undiscovered double-source-plane gravitational lenses (DSPLs / compound lenses)** across all **15,072** strong-lens candidates in the **Euclid DR1 ECLIPSE (`dr1_v5_northup`)** catalogue.

## Scientific Design & First-Principles Architecture

1. **Stage 1 — Catalog Ingest & Benchmark Tagging (`src/ingest_eclipse.py`, `src/known_dspls.py`):**
   - Ingests `dr1_catalogue_15072_master.csv` and `parts_manifest.csv` from `euclid-eclipse-lenses.org`.
   - Parses all **84** known Euclid DR1 DSPLs (**11 Gold + 73 Silver**) from [`arXiv:2611.20166`](https://arxiv.org/abs/2611.20166) plus curated pre-Euclid compound lenses (e.g. Jackpot Lens, J1721+8842, Eye of Horus) into version-controlled `data/known_dspls.csv`.
   - **Tags (rather than deletes)** known DSPLs and ECLIPSE consensus `Double Source Plane Lens` rows so Pilot Batch 0 measures empirical **Recall & ROC-AUC** on real Euclid DR1 DSPLs; filters strictly to `known_status = 'novel'` on the leaderboard and in `Candidates/`.
   - Orders the scan queue by physical DSPL cross-section ($\propto \theta_E^2$), Grade A / ECLIPSE `Success`, and early-type deflector morphology ($n \ge 2$).

2. **Stage 2 — ECLIPSE Part-Zip HTTP Range Extraction + ESA Hybrid Fallback (`src/fetch_euclid.py`):**
   - Exploits `Accept-Ranges: bytes` on ECLIPSE's 20 full-release archives (`catalogue_part_01.zip`…`20.zip`) to extract **only ~1 MB compressed per lens**: multi-band `VIS`, `NIR_Y`, `NIR_J`, `NIR_H` cutouts, exact PSFs, RMS noise maps, `MAGZERO` calibrations, PyAutoLens deflector & single-plane models (`model.fits`), deflection maps (`deflections.fits`), and artefact masks (`artefact_binary.fits`).
   - Falls back automatically to a single bulk ESA Euclid DR1 TAP query (`dr1.mosaic_product`) + `Euclid.get_cutout()` for the 65 lenses lacking ECLIPSE full-release folders or any missing band.

3. **Stage 3 — Deflector Subtraction, Physics-Based DSPL Scoring & Visual Dossiers:**
   - `src/sersic_subtract.py`: Uses ECLIPSE's PSF-convolved PyAutoLens deflector model (`<BAND>_GALAXY_0`) when present, plus a fast convex **PSF-convolved Multi-Gaussian Expansion (MGE) via 2-pass weighted NNLS** (< 2 ms/band, iterative arc/neighbor masking) for fallback bands and independent checks.
   - `src/dspl_scorer.py`: Evaluates all residuals in **elliptical iso-potential coordinates** ($r_{\text{ell}} = \sqrt{q\,u^2 + v^2/q}$) aligned with ECLIPSE's mass model, combines native `VIS` (0.17" FWHM), inverse-variance co-added `NISP (Y+J+H)`, PSF-matched color-difference (`VIS_matched - α·H`), and ECLIPSE single-plane residuals (`VIS - G0 - G1`), tests gravitational-lensing achromaticity strictly on PSF-matched AB colors, rejects spirals/spikes via polar 2D-FFT and asymmetric single-plane doubles, and runs a 5-ms **rescaled ray-trace collapse test** ($\vec{\beta}_2 = \vec{\theta} - \lambda\,\vec{\alpha}_1(\vec{\theta})$).
   - Persists a **32-feature physical vector** per lens in Git-tracked text CSV shards (`data/results/*.csv`), allowing instant offline re-scoring across all 15,072 lenses and deterministic local rebuild of `data/dspl_watch.db`.
   - `src/build_digest.py`: Queries ESA Euclid DR1 TAP (`dr1.spectra_source` / `spectro_z_spe_galaxy_candidates_wide`) within a 5" cone for the top 30 novel finalists, renders publication-grade **6-panel diagnostic PNGs**, emits `reports/index.html` + `reports/dspl_digest.md`, and generates standalone researcher visual dossiers in `Candidates/<EUCL-DR1-LXXXXXX>/` (`REPORT.md`, `diagnostic_6panel.png`, `evidence.json`).

4. **Stage 4 — Hostile Skeptic Review Staging (`src/agent_triage.py`, Local/Manual Only):**
   - Never run in GitHub Actions (zero LLM tokens during automated scans).
   - Stages the top 25–40 novel finalists interleaved with **blinded known Gold DR1 DSPLs and negative controls** (`SEALED_ANSWER_KEY.json`) for calibrated 5-hypothesis falsification review.

## Quickstart

```bash
# 1. Install dependencies
python -m venv .venv
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Stage 1: Ingest ECLIPSE DR1 catalog & tag known DSPLs
python -m src.ingest_eclipse

# 3. Run calibrated Pilot Batch 0 (all ECLIPSE known DSPL benchmarks + controls + top novel)
python -m src.run_batch --pilot --workers 4

# 4. Run a normal resumable scan batch (500 unscanned lenses)
python -m src.run_batch --batch-size 500 --workers 4

# 5. Local/manual only: stage blinded skeptic review bundles
python -m src.agent_triage --top-n 30

# 6. Run unit tests
pytest -v
```
