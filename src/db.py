"""Git-friendly text CSV shard storage + deterministic local SQLite builder.

Architecture:
- Immutable/append-only text CSV shards in `data/results/batch_*.csv` are committed to Git
  (small, diff-friendly, merge-safe, zero binary bloat).
- Each scored lens stores a ~32-feature physical vector so scores can be recalibrated offline
  across all 15,072 lenses in <0.1s without re-downloading FITS files.
- `rebuild_sqlite()` deterministically materializes `data/dspl_watch.db` (gitignored) from
  `data/eclipse_index.csv`, `data/known_dspls.csv`, `data/results/*.csv`, and optional
  `data/spectroscopy_cache.csv`.
"""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from src.config import (
    CATALOG_COMPACT_CSV,
    DATA_DIR,
    KNOWN_DSPLS_CSV,
    RESULTS_DIR,
    SQLITE_DB_PATH,
    STAGE4_VERDICTS_CSV,
)

SPECTRO_CACHE_CSV = DATA_DIR / "spectroscopy_cache.csv"

# Canonical column schema for every batch result CSV shard
RESULT_COLUMNS: list[str] = [
    "unique_identifier",
    "tile_id",
    "status",  # scored | failed_transient | unavailable_edge
    "retry_count",
    "data_source",  # eclipse_part_zip | esa_hybrid | esa_only
    "scorer_version",
    "scored_at",
    "dspl_score",
    "r1_arcsec",
    "r2_arcsec",
    "r_ratio",
    "r_sep_arcsec",
    "theta_e_match_err",
    "snr_r1_vis",
    "snr_r2_vis",
    "snr_r1_nisp",
    "snr_r2_nisp",
    "snr_r1_sp_res",
    "snr_r2_sp_res",
    "az_cov_r1_deg",
    "az_cov_r2_deg",
    "sec_snr_r1",
    "sec_snr_r2",
    "n_az_peaks_r1",
    "n_az_peaks_r2",
    "tangential_r1",
    "tangential_r2",
    "circ_dual_peaks",
    "polar_horiz_ratio",
    "spiral_diag_power",
    "spike_vert_power",
    "color_vis_h_r1",
    "color_vis_h_r2",
    "delta_color_vis_h",
    "delta_color_y_h",
    "color_diff_dual_snr",
    "double_impostor_pen",
    "raytrace_lambda_best",
    "raytrace_gain",
    "central_chi2_red",
    "neighbor_flag",
    "n_companions_masked",
    "veto_reason",
    "error_msg",
]

SPECTRO_COLUMNS: list[str] = [
    "unique_identifier",
    "has_euclid_spec",
    "n_euclid_spectra_5arcsec",
    "euclid_spe_z",
    "euclid_spe_z_prob",
    "euclid_spe_class",
    "euclid_source_ids",
    "has_desi_spec",
    "desi_z",
    "queried_at",
]

STAGE4_COLUMNS: list[str] = [
    "unique_identifier",
    "verdict",
    "primary_failure_mode",
    "band_consistency",
    "confidence",
    "session_id",
    "reviewed_at",
    "reasoning",
]


def write_batch_shard(rows: Iterable[dict[str, Any]], shard_name: str, results_dir: Path = RESULTS_DIR) -> Path:
    """Write a deterministic, sorted text CSV shard for one scan batch."""
    results_dir.mkdir(parents=True, exist_ok=True)
    if not shard_name.endswith(".csv"):
        shard_name = f"{shard_name}.csv"
    out_path = results_dir / shard_name
    row_list = sorted(list(rows), key=lambda r: str(r.get("unique_identifier", "")))
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in row_list:
            clean = {k: ("" if row.get(k) is None else row.get(k)) for k in RESULT_COLUMNS}
            writer.writerow(clean)
    return out_path


def load_all_results(results_dir: Path = RESULTS_DIR) -> pd.DataFrame:
    """Load and deduplicate all batch CSV shards, keeping the latest record per lens."""
    if not results_dir.exists():
        return pd.DataFrame(columns=RESULT_COLUMNS)
    shards = sorted(results_dir.glob("*.csv"))
    if not shards:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    frames = []
    for p in shards:
        if p.stat().st_size == 0:
            continue
        df = pd.read_csv(p, dtype={"unique_identifier": str, "tile_id": str, "status": str})
        if not df.empty:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=RESULT_COLUMNS)
    merged = pd.concat(frames, ignore_index=True)
    for col in RESULT_COLUMNS:
        if col not in merged.columns:
            merged[col] = None
    merged = merged[RESULT_COLUMNS]
    # Keep latest scored_at per unique_identifier
    merged = merged.sort_values(["scored_at", "unique_identifier"], kind="mergesort")
    merged = merged.drop_duplicates(subset=["unique_identifier"], keep="last").reset_index(drop=True)
    return merged


def load_spectroscopy_cache(path: Path = SPECTRO_CACHE_CSV) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=SPECTRO_COLUMNS)
    df = pd.read_csv(path, dtype={"unique_identifier": str, "euclid_source_ids": str})
    for c in SPECTRO_COLUMNS:
        if c not in df.columns:
            df[c] = None
    return df[SPECTRO_COLUMNS].drop_duplicates(subset=["unique_identifier"], keep="last").reset_index(drop=True)


def save_spectroscopy_cache(df: pd.DataFrame, path: Path = SPECTRO_CACHE_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    for c in SPECTRO_COLUMNS:
        if c not in df.columns:
            df[c] = None
    out = df[SPECTRO_COLUMNS].drop_duplicates(subset=["unique_identifier"], keep="last")
    out = out.sort_values("unique_identifier").reset_index(drop=True)
    out.to_csv(path, index=False)
    return path


def load_stage4_verdicts(path: Path = STAGE4_VERDICTS_CSV) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=STAGE4_COLUMNS)
    df = pd.read_csv(path, dtype={"unique_identifier": str, "verdict": str, "primary_failure_mode": str})
    for c in STAGE4_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df = df[STAGE4_COLUMNS]
    df = df.sort_values(["reviewed_at", "unique_identifier"], kind="mergesort")
    return df.drop_duplicates(subset=["unique_identifier"], keep="last").reset_index(drop=True)


def save_stage4_verdicts(df: pd.DataFrame, path: Path = STAGE4_VERDICTS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    out = df.copy()
    for c in STAGE4_COLUMNS:
        if c not in out.columns:
            out[c] = None
    out = out[STAGE4_COLUMNS]
    out = out.sort_values(["reviewed_at", "unique_identifier"], kind="mergesort")
    out = out.drop_duplicates(subset=["unique_identifier"], keep="last")
    out = out.sort_values("unique_identifier").reset_index(drop=True)
    out.to_csv(path, index=False)
    return path


def next_shard_name(prefix: str = "batch", results_dir: Path = RESULTS_DIR) -> str:
    results_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(results_dir.glob(f"{prefix}_*.csv"))
    max_num = 0
    for p in existing:
        stem = p.stem
        tail = stem[len(prefix) + 1 :]
        if tail.isdigit():
            max_num = max(max_num, int(tail))
    return f"{prefix}_{max_num + 1:04d}.csv"


def rebuild_sqlite(
    catalog_csv: Path = CATALOG_COMPACT_CSV,
    known_csv: Path = KNOWN_DSPLS_CSV,
    results_dir: Path = RESULTS_DIR,
    spectro_csv: Path = SPECTRO_CACHE_CSV,
    stage4_csv: Path = STAGE4_VERDICTS_CSV,
    db_path: Path = SQLITE_DB_PATH,
) -> Path:
    """Deterministically rebuild `data/dspl_watch.db` from Git-tracked CSV sources."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = db_path.with_suffix(".db.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    conn = sqlite3.connect(str(tmp_path))
    try:
        if catalog_csv.exists():
            lenses_df = pd.read_csv(catalog_csv, dtype={"unique_identifier": str, "tile_id": str, "part_zip": str})
        else:
            lenses_df = pd.DataFrame(columns=["unique_identifier", "tile_id", "grade", "known_status", "priority_score"])
        lenses_df.to_sql("lenses", conn, if_exists="replace", index=False)

        if known_csv.exists():
            known_df = pd.read_csv(known_csv)
        else:
            known_df = pd.DataFrame(columns=["source_catalog", "tier", "name", "ra_deg", "dec_deg"])
        known_df.to_sql("known_dspls", conn, if_exists="replace", index=False)

        res_df = load_all_results(results_dir)
        res_df.to_sql("scan_results", conn, if_exists="replace", index=False)

        spec_df = load_spectroscopy_cache(spectro_csv)
        spec_df.to_sql("spectroscopy", conn, if_exists="replace", index=False)

        s4_df = load_stage4_verdicts(stage4_csv)
        s4_df.to_sql("stage4_verdicts", conn, if_exists="replace", index=False)

        cur = conn.cursor()
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_lenses_uid ON lenses(unique_identifier);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_lenses_known ON lenses(known_status);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_lenses_prio ON lenses(priority_score DESC);")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_res_uid ON scan_results(unique_identifier);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_res_score ON scan_results(dspl_score DESC);")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_spec_uid ON spectroscopy(unique_identifier);")
        cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_s4_uid ON stage4_verdicts(unique_identifier);")

        # Helpful analytical views
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS v_joined AS
            SELECT
                l.*,
                COALESCE(r.status, 'pending') AS scan_status,
                COALESCE(r.retry_count, 0) AS retry_count,
                r.data_source,
                r.scorer_version,
                r.scored_at,
                r.dspl_score,
                r.r1_arcsec,
                r.r2_arcsec,
                r.r_ratio,
                r.r_sep_arcsec,
                r.theta_e_match_err,
                r.snr_r1_vis,
                r.snr_r2_vis,
                r.snr_r1_nisp,
                r.snr_r2_nisp,
                r.snr_r1_sp_res,
                r.snr_r2_sp_res,
                r.az_cov_r1_deg,
                r.az_cov_r2_deg,
                r.sec_snr_r1,
                r.sec_snr_r2,
                r.n_az_peaks_r1,
                r.n_az_peaks_r2,
                r.tangential_r1,
                r.tangential_r2,
                r.circ_dual_peaks,
                r.polar_horiz_ratio,
                r.spiral_diag_power,
                r.spike_vert_power,
                r.color_vis_h_r1,
                r.color_vis_h_r2,
                r.delta_color_vis_h,
                r.delta_color_y_h,
                r.color_diff_dual_snr,
                r.double_impostor_pen,
                r.raytrace_lambda_best,
                r.raytrace_gain,
                r.central_chi2_red,
                r.neighbor_flag,
                r.n_companions_masked,
                r.veto_reason,
                r.error_msg,
                s.has_euclid_spec,
                s.n_euclid_spectra_5arcsec,
                s.euclid_spe_z,
                s.euclid_spe_z_prob,
                s.euclid_spe_class,
                s.has_desi_spec,
                s.desi_z,
                v4.verdict AS stage4_verdict,
                v4.primary_failure_mode AS stage4_failure_mode,
                v4.band_consistency AS stage4_band_consistency,
                v4.confidence AS stage4_confidence,
                v4.session_id AS stage4_session_id,
                v4.reviewed_at AS stage4_reviewed_at,
                v4.reasoning AS stage4_reasoning
            FROM lenses l
            LEFT JOIN scan_results r ON l.unique_identifier = r.unique_identifier
            LEFT JOIN spectroscopy s ON l.unique_identifier = s.unique_identifier
            LEFT JOIN stage4_verdicts v4 ON l.unique_identifier = v4.unique_identifier;
            """
        )
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS v_novel_leaderboard AS
            SELECT * FROM v_joined
            WHERE known_status = 'novel'
              AND scan_status = 'scored'
              AND (
                stage4_verdict IN ('SURVIVES_STRONG', 'SURVIVES_POSSIBLE')
                OR (
                  (veto_reason IS NULL OR TRIM(veto_reason) = '')
                  AND COALESCE(stage4_verdict, '') != 'REJECT_IMPOSTOR'
                )
              )
            ORDER BY
              CASE stage4_verdict
                WHEN 'SURVIVES_STRONG' THEN 0
                WHEN 'SURVIVES_POSSIBLE' THEN 1
                ELSE 2
              END,
              dspl_score DESC;
            """
        )
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS v_stage4_impostors AS
            SELECT * FROM v_joined
            WHERE known_status = 'novel'
              AND stage4_verdict = 'REJECT_IMPOSTOR'
            ORDER BY dspl_score DESC, unique_identifier ASC;
            """
        )
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS v_unscanned_queue AS
            SELECT * FROM v_joined
            WHERE scan_status = 'pending'
               OR (scan_status = 'failed_transient' AND retry_count < 3)
            ORDER BY priority_score DESC;
            """
        )
        cur.execute(
            """
            CREATE VIEW IF NOT EXISTS v_benchmark_recall AS
            SELECT known_status, COUNT(*) AS n_total,
                   SUM(CASE WHEN scan_status = 'scored' THEN 1 ELSE 0 END) AS n_scored,
                   AVG(CASE WHEN scan_status = 'scored' THEN dspl_score END) AS mean_score,
                   MAX(CASE WHEN scan_status = 'scored' THEN dspl_score END) AS max_score
            FROM v_joined
            GROUP BY known_status;
            """
        )
        conn.commit()
    finally:
        conn.close()

    if db_path.exists():
        db_path.unlink()
    tmp_path.replace(db_path)
    return db_path


def query_df(sql: str, params: tuple[Any, ...] = (), db_path: Path = SQLITE_DB_PATH) -> pd.DataFrame:
    if not db_path.exists():
        rebuild_sqlite(db_path=db_path)
    with sqlite3.connect(str(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=params)
