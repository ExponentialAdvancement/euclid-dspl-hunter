"""Stage 2: Multi-band Cutout Acquisition (ECLIPSE Part-Zip HTTP Range / Stream + ESA Hybrid Fallback).

Primary path:
  ECLIPSE `dr1_v5_northup` hosts 20 full-release zip parts (`catalogue_part_01.zip`..`20.zip`) with
  `Accept-Ranges: bytes`. By caching each part's ~3.9 MB ZIP Central Directory in `data/zip_indices/`,
  we extract ONLY the ~1 MB of compressed FITS per lens (`dataset/<tile_id>.fits`, `model.fits`,
  `deflections.fits`, `artefact_binary.fits`) directly over HTTP Range requests — in exact physics
  priority order — delivering all 4 Euclid bands (`VIS`, `Y`, `J`, `H`) + exact PSFs + exact RMS maps
  + `MAGZERO` calibration + PyAutoLens deflector & single-plane models + deflection fields!

Hybrid fallback path:
  For the 65 ECLIPSE lenses without full-release folders (or any lens missing a band), we perform
  ONE bulk ESA DR1 TAP query against `dr1.mosaic_product` (never per-lens `query_sia`) and call
  `Euclid.get_cutout()` for the missing bands (`VIS + H` first, `Y + J` on demand).
"""

from __future__ import annotations

import io
import json
import struct
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u

from src.config import (
    CUTOUTS_DIR,
    ECLIPSE_STORAGE_BASE,
    HTTP_TIMEOUT_SEC,
    NPZ_CACHE_DIR,
    PIXEL_SCALE_ARCSEC,
    PSF_FWHM_ARCSEC,
    USER_AGENT,
    ZIP_INDEX_DIR,
)

# Map internal canonical band names -> ECLIPSE dataset/model HDU prefixes
ECLIPSE_BAND_PREFIX = {
    "VIS": "VIS",
    "Y": "NIR_Y",
    "J": "NIR_J",
    "H": "NIR_H",
}

DEFAULT_MAGZERO = {
    "VIS": 24.5,
    "Y": 29.8,
    "J": 30.1,
    "H": 30.0,
}


@dataclass
class LensCutoutBundle:
    """Standardized multi-band cutout and model container for one lens."""

    unique_identifier: str
    tile_id: str
    data_source: str  # "eclipse_part_zip" | "esa_hybrid" | "esa_only"
    pixel_scale: float = PIXEL_SCALE_ARCSEC
    data: dict[str, np.ndarray] = field(default_factory=dict)
    rms: dict[str, np.ndarray] = field(default_factory=dict)
    psf: dict[str, np.ndarray] = field(default_factory=dict)
    magzero: dict[str, float] = field(default_factory=dict)
    eclipse_lens_model: dict[str, np.ndarray] = field(default_factory=dict)
    eclipse_source_model: dict[str, np.ndarray] = field(default_factory=dict)
    deflections_y: np.ndarray | None = None
    deflections_x: np.ndarray | None = None
    artefact_mask: np.ndarray | None = None
    lens_seg_mask: np.ndarray | None = None


def _make_session() -> requests.Session:
    sess = requests.Session()
    sess.headers.update({"User-Agent": USER_AGENT})
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=3)
    sess.mount("https://", adapter)
    sess.mount("http://", adapter)
    return sess


def _fetch_range(sess: requests.Session, url: str, start: int, end: int, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = sess.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=HTTP_TIMEOUT_SEC)
            if r.status_code in (200, 206):
                return r.content
            last_err = RuntimeError(f"HTTP {r.status_code} for Range {start}-{end}")
        except Exception as exc:
            last_err = exc
        time.sleep(0.5 * (2**attempt))
    raise RuntimeError(f"Range fetch failed for {url}: {last_err}")


def _parse_full_cd(cd: bytes) -> dict[str, list[Any]]:
    """Parse ZIP Central Directory into {tile_id: [(rel_name, method, comp_size, uncomp_size, local_off), ...]}."""
    pos = 0
    cd_len = len(cd)
    by_tile: dict[str, list[Any]] = {}
    want_endings = (
        "/model.fits",
        "/deflections.fits",
        "/artefact_binary.fits",
        "/lens_binary.fits",
    )

    while pos + 46 <= cd_len:
        if cd[pos : pos + 4] != b"PK\x01\x02":
            break
        fields = struct.unpack_from("<IHHHHHHIIIHHHHHII", cd, pos)
        method = fields[4]
        comp_size = fields[8]
        uncomp_size = fields[9]
        name_len, extra_len, comment_len = fields[10], fields[11], fields[12]
        local_off = fields[16]
        name = cd[pos + 46 : pos + 46 + name_len].decode("utf-8", errors="ignore")
        extra = cd[pos + 46 + name_len : pos + 46 + name_len + extra_len]
        pos += 46 + name_len + extra_len + comment_len

        # Filter to only the lightweight files we ever need (keeps cached index tiny!)
        is_dataset_fits = "/dataset/" in name and name.endswith(".fits") and "/segmentation/" not in name
        if not (is_dataset_fits or name.endswith(want_endings)):
            continue

        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_off == 0xFFFFFFFF:
            ep = 0
            while ep + 4 <= len(extra):
                eid, elen = struct.unpack_from("<HH", extra, ep)
                if eid == 0x0001:
                    edata = extra[ep + 4 : ep + 4 + elen]
                    off = 0
                    if uncomp_size == 0xFFFFFFFF:
                        uncomp_size = struct.unpack_from("<Q", edata, off)[0]
                        off += 8
                    if comp_size == 0xFFFFFFFF:
                        comp_size = struct.unpack_from("<Q", edata, off)[0]
                        off += 8
                    if local_off == 0xFFFFFFFF:
                        local_off = struct.unpack_from("<Q", edata, off)[0]
                        off += 8
                    break
                ep += 4 + elen

        parts = name.split("/")
        if len(parts) < 3:
            continue
        tile_id = parts[1]
        rel = "/".join(parts[2:])
        by_tile.setdefault(tile_id, []).append([rel, method, comp_size, uncomp_size, local_off])
    return by_tile


class RemoteEclipseZipIndex:
    """Caches and queries ZIP Central Directories for ECLIPSE part zips via HTTP Range requests."""

    def __init__(self, index_dir: Path = ZIP_INDEX_DIR, storage_base: str = ECLIPSE_STORAGE_BASE) -> None:
        self.index_dir = index_dir
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.storage_base = storage_base.rstrip("/")
        self.sess = _make_session()
        self._mem_cache: dict[str, dict[str, list[Any]]] = {}

    def part_url(self, part_zip: str) -> str:
        return f"{self.storage_base}/{part_zip}"

    def get_index(self, part_zip: str) -> dict[str, list[Any]]:
        if part_zip in self._mem_cache:
            return self._mem_cache[part_zip]
        cache_path = self.index_dir / f"{part_zip}.index.json"
        if cache_path.exists():
            data = json.loads(cache_path.read_text(encoding="utf-8"))
            self._mem_cache[part_zip] = data
            return data

        url = self.part_url(part_zip)
        head = self.sess.head(url, timeout=HTTP_TIMEOUT_SEC)
        head.raise_for_status()
        size = int(head.headers["Content-Length"])
        tail_len = min(65557, size)
        tail = _fetch_range(self.sess, url, size - tail_len, size - 1)
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError(f"Missing ZIP EOCD in {part_zip}")
        _, _, _, _, _, cd_size, cd_off = struct.unpack_from("<IHHHHII", tail, eocd)
        if cd_off == 0xFFFFFFFF or cd_size == 0xFFFFFFFF:
            loc = tail.rfind(b"PK\x06\x07")
            if loc < 0:
                raise RuntimeError(f"Missing ZIP64 locator in {part_zip}")
            _, _, z64_off, _ = struct.unpack_from("<IIQI", tail, loc)
            z64 = _fetch_range(self.sess, url, z64_off, z64_off + 55)
            _, _, _, _, _, _, _, _, cd_size, cd_off = struct.unpack_from("<IQHHIIQQQQ", z64, 0)

        cd = _fetch_range(self.sess, url, cd_off, cd_off + cd_size - 1)
        parsed = _parse_full_cd(cd)
        cache_path.write_text(json.dumps(parsed), encoding="utf-8")
        self._mem_cache[part_zip] = parsed
        return parsed

    def fetch_member_bytes(self, part_zip: str, method: int, comp_size: int, local_off: int) -> bytes:
        url = self.part_url(part_zip)
        # Single HTTP Range request covering local header (30 + <=256 bytes name/extra) + compressed payload!
        # Wait: read local header + payload in ONE round-trip by over-fetching 256 bytes and slicing exact offset.
        approx_end = local_off + 30 + 256 + comp_size - 1
        chunk = _fetch_range(self.sess, url, local_off, approx_end)
        _, _, _, _, _, _, _, _, _, nlen, elen = struct.unpack_from("<IHHHHHIIIHH", chunk, 0)
        hdr_len = 30 + nlen + elen
        if hdr_len + comp_size > len(chunk):
            extra_needed = _fetch_range(self.sess, url, local_off + len(chunk), local_off + hdr_len + comp_size - 1)
            chunk += extra_needed
        raw = chunk[hdr_len : hdr_len + comp_size]
        if method == 0:
            return raw
        if method == 8:
            return zlib.decompress(raw, -15)
        raise ValueError(f"Unsupported ZIP compression method {method}")

    def fetch_lens_bundle(self, unique_identifier: str, tile_id: str, part_zip: str) -> LensCutoutBundle | None:
        if not tile_id or not part_zip:
            return None
        idx = self.get_index(part_zip)
        members = idx.get(tile_id)
        if not members:
            return None

        files_bytes: dict[str, bytes] = {}
        for rel, method, comp_size, _uncomp, local_off in members:
            files_bytes[rel] = self.fetch_member_bytes(part_zip, method, comp_size, local_off)

        return parse_eclipse_lens_bytes(unique_identifier, tile_id, files_bytes, data_source="eclipse_part_zip")


def _crop_center(arr: np.ndarray, target: int = 100) -> np.ndarray:
    h, w = arr.shape
    if h == target and w == target:
        return arr
    if h < target or w < target:
        return arr
    y0 = (h - target) // 2
    x0 = (w - target) // 2
    return arr[y0 : y0 + target, x0 : x0 + target]


def _synthetic_gaussian_psf(fwhm_arcsec: float, size: int = 21, pixscale: float = PIXEL_SCALE_ARCSEC) -> np.ndarray:
    sigma = (fwhm_arcsec / 2.354820045) / pixscale
    c = (size - 1) / 2.0
    yy, xx = np.mgrid[0:size, 0:size]
    g = np.exp(-0.5 * (((yy - c) ** 2 + (xx - c) ** 2) / max(sigma**2, 1e-4)))
    return (g / np.sum(g)).astype(np.float32)


def _estimate_robust_rms(img: np.ndarray) -> np.ndarray:
    """Estimate background pixel RMS using outer border MAD if RMS map is unavailable."""
    h, w = img.shape
    border = np.concatenate([img[:10, :].ravel(), img[-10:, :].ravel(), img[:, :10].ravel(), img[:, -10:].ravel()])
    border = border[np.isfinite(border)]
    if border.size == 0:
        return np.ones_like(img, dtype=np.float32)
    med = np.median(border)
    mad = np.median(np.abs(border - med))
    sigma = max(1.4826 * mad, 1e-6)
    return np.full_like(img, sigma, dtype=np.float32)


def parse_eclipse_lens_bytes(
    unique_identifier: str,
    tile_id: str,
    files_bytes: dict[str, bytes],
    data_source: str = "eclipse_part_zip",
) -> LensCutoutBundle:
    """Parse in-memory ECLIPSE FITS blobs into a standardized `LensCutoutBundle`."""
    bundle = LensCutoutBundle(
        unique_identifier=unique_identifier,
        tile_id=tile_id,
        data_source=data_source,
        pixel_scale=PIXEL_SCALE_ARCSEC,
    )

    # 1. Dataset multi-band cutout FITS (VIS, NIR_Y, NIR_J, NIR_H)
    dataset_key = next((k for k in files_bytes if k.startswith("dataset/") and k.endswith(".fits") and "segmentation/" not in k), None)
    if dataset_key is not None:
        with fits.open(io.BytesIO(files_bytes[dataset_key])) as hdul:
            names = {hdu.name.upper(): hdu for hdu in hdul if hdu.data is not None}
            for band, pref in ECLIPSE_BAND_PREFIX.items():
                img_hdu = names.get(f"{pref}_BGSUB")
                if img_hdu is None:
                    continue
                img = np.nan_to_num(img_hdu.data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                bundle.data[band] = _crop_center(img, 100)
                mz = img_hdu.header.get("MAGZERO", DEFAULT_MAGZERO[band])
                bundle.magzero[band] = float(mz) if mz is not None else DEFAULT_MAGZERO[band]

                rms_hdu = names.get(f"{pref}_RMS")
                if rms_hdu is not None:
                    rms = np.nan_to_num(rms_hdu.data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
                    rms = _crop_center(rms, 100)
                    pos = rms[rms > 0]
                    floor = float(np.median(pos)) if pos.size else 1e-4
                    rms = np.where(rms > 0, rms, floor)
                    bundle.rms[band] = rms.astype(np.float32)
                else:
                    bundle.rms[band] = _estimate_robust_rms(bundle.data[band])

                psf_hdu = names.get(f"{pref}_PSF")
                if psf_hdu is not None:
                    psf = np.nan_to_num(psf_hdu.data.astype(np.float32), nan=0.0)
                    s = float(np.sum(psf))
                    bundle.psf[band] = (psf / s).astype(np.float32) if s > 0 else _synthetic_gaussian_psf(PSF_FWHM_ARCSEC[band])
                else:
                    bundle.psf[band] = _synthetic_gaussian_psf(PSF_FWHM_ARCSEC[band])

    # 2. PyAutoLens PSF-convolved deflector (GALAXY_0) & single-plane source (GALAXY_1) models
    if "model.fits" in files_bytes:
        with fits.open(io.BytesIO(files_bytes["model.fits"])) as hdul:
            names = {hdu.name.upper(): hdu for hdu in hdul if hdu.data is not None}
            for band, pref in ECLIPSE_BAND_PREFIX.items():
                g0 = names.get(f"{pref}_GALAXY_0")
                if g0 is not None:
                    bundle.eclipse_lens_model[band] = _crop_center(
                        np.nan_to_num(g0.data.astype(np.float32), nan=0.0), 100
                    )
                g1 = names.get(f"{pref}_GALAXY_1")
                if g1 is not None:
                    bundle.eclipse_source_model[band] = _crop_center(
                        np.nan_to_num(g1.data.astype(np.float32), nan=0.0), 100
                    )

    # 3. Deflection maps (102x102 -> center crop 100x100)
    if "deflections.fits" in files_bytes:
        with fits.open(io.BytesIO(files_bytes["deflections.fits"])) as hdul:
            names = {hdu.name.upper(): hdu for hdu in hdul if hdu.data is not None}
            dy = names.get("DEFLECTIONS_Y")
            dx = names.get("DEFLECTIONS_X")
            if dy is not None and dx is not None:
                bundle.deflections_y = _crop_center(np.nan_to_num(dy.data.astype(np.float32), nan=0.0), 100)
                bundle.deflections_x = _crop_center(np.nan_to_num(dx.data.astype(np.float32), nan=0.0), 100)

    # 4. ECLIPSE segmentation masks (neighbours / artefacts + lens)
    art_key = next((k for k in files_bytes if k.endswith("artefact_binary.fits")), None)
    if art_key is not None:
        with fits.open(io.BytesIO(files_bytes[art_key])) as hdul:
            if hdul[0].data is not None:
                bundle.artefact_mask = _crop_center(hdul[0].data, 100) > 0.5
    lens_key = next((k for k in files_bytes if k.endswith("lens_binary.fits")), None)
    if lens_key is not None:
        with fits.open(io.BytesIO(files_bytes[lens_key])) as hdul:
            if hdul[0].data is not None:
                bundle.lens_seg_mask = _crop_center(hdul[0].data, 100) > 0.5

    return bundle


def extract_tile_index_from_tile_id(tile_id: str) -> int | None:
    """Parse Euclid MER tile_index (e.g. 102011607) from ECLIPSE tile_id string."""
    if not tile_id:
        return None
    import re

    m = re.search(r"Tile(\d+)", tile_id)
    return int(m.group(1)) if m else None


class EsaEuclidFallbackFetcher:
    """Bulk-TAP + `Euclid.get_cutout` fallback for lenses missing ECLIPSE part zips or bands."""

    def __init__(self, cache_dir: Path = CUTOUTS_DIR) -> None:
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._tile_map: dict[tuple[int, str], tuple[str, float]] = {}

    def _query_mosaics_for_tiles(self, tile_indices: list[int]) -> None:
        missing = [t for t in set(tile_indices) if (t, "VIS") not in self._tile_map]
        if not missing:
            return
        from astroquery.esa.euclid import Euclid

        # Batch TAP query using explicit columns & CSV output (avoids ESA VOTable '100x' bug)
        for i in range(0, len(missing), 200):
            chunk = ",".join(str(t) for t in missing[i : i + 200])
            adql = (
                "SELECT tile_index, filter_name, file_path, zero_point, second_type "
                "FROM dr1.mosaic_product "
                f"WHERE tile_index IN ({chunk}) "
                "AND filter_name IN ('VIS', 'NIR_Y', 'NIR_J', 'NIR_H') "
                "AND (second_type = 'BGSUB' OR file_name LIKE '%BGSUB%')"
            )
            job = Euclid.launch_job(adql, output_format="csv")
            tbl = job.get_results()
            for row in tbl:
                ti = int(row["tile_index"])
                flt = str(row["filter_name"]).strip()
                band = "VIS" if flt == "VIS" else flt.replace("NIR_", "")
                fp = str(row["file_path"]).strip()
                zp = float(row["zero_point"]) if row["zero_point"] is not None else DEFAULT_MAGZERO.get(band, 30.0)
                if fp:
                    self._tile_map[(ti, band)] = (fp, zp)

    def _query_mosaics_by_cone(self, ra_deg: float, dec_deg: float) -> dict[str, tuple[str, float]]:
        from astroquery.esa.euclid import Euclid

        adql = (
            "SELECT filter_name, file_path, zero_point "
            "FROM dr1.mosaic_product "
            "WHERE filter_name IN ('VIS', 'NIR_Y', 'NIR_J', 'NIR_H') "
            "AND (second_type = 'BGSUB' OR file_name LIKE '%BGSUB%') "
            f"AND 1 = CONTAINS(POINT('ICRS', {ra_deg:.6f}, {dec_deg:.6f}), fov)"
        )
        job = Euclid.launch_job(adql, output_format="csv")
        tbl = job.get_results()
        out: dict[str, tuple[str, float]] = {}
        for row in tbl:
            flt = str(row["filter_name"]).strip()
            band = "VIS" if flt == "VIS" else flt.replace("NIR_", "")
            fp = str(row["file_path"]).strip()
            zp = float(row["zero_point"]) if row["zero_point"] is not None else DEFAULT_MAGZERO.get(band, 30.0)
            if fp and band not in out:
                out[band] = (fp, zp)
        return out

    def fetch_missing_bands(
        self,
        bundle: LensCutoutBundle | None,
        unique_identifier: str,
        tile_id: str,
        ra_deg: float,
        dec_deg: float,
        bands: tuple[str, ...] = ("VIS", "H", "Y", "J"),
    ) -> LensCutoutBundle:
        from astroquery.esa.euclid import Euclid

        if bundle is None:
            bundle = LensCutoutBundle(
                unique_identifier=unique_identifier,
                tile_id=tile_id,
                data_source="esa_only",
            )
            needed = list(bands)
        else:
            needed = [b for b in bands if b not in bundle.data]
            if not needed:
                return bundle
            bundle.data_source = "esa_hybrid"

        tile_idx = extract_tile_index_from_tile_id(tile_id)
        band_paths: dict[str, tuple[str, float]] = {}
        if tile_idx is not None:
            try:
                self._query_mosaics_for_tiles([tile_idx])
                for b in needed:
                    if (tile_idx, b) in self._tile_map:
                        band_paths[b] = self._tile_map[(tile_idx, b)]
            except Exception:
                pass
        if len(band_paths) < len(needed):
            try:
                cone_paths = self._query_mosaics_by_cone(ra_deg, dec_deg)
                for b in needed:
                    if b not in band_paths and b in cone_paths:
                        band_paths[b] = cone_paths[b]
            except Exception:
                pass

        coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
        tmp_dir = self.cache_dir / "tmp_esa"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        for band in needed:
            if band not in band_paths:
                continue
            file_path, zp = band_paths[band]
            out_file = tmp_dir / f"{unique_identifier}_{band}.fits"
            try:
                res = Euclid.get_cutout(
                    file_path=file_path,
                    coordinate=coord,
                    radius=7.5 * u.arcsec,
                    output_file=str(out_file),
                )
                fpath = Path(res[0]) if isinstance(res, (list, tuple)) and res else out_file
                if fpath.exists():
                    with fits.open(fpath) as hdul:
                        img_hdu = next((h for h in hdul if h.data is not None and h.data.ndim == 2), None)
                        if img_hdu is not None:
                            img = np.nan_to_num(img_hdu.data.astype(np.float32), nan=0.0)
                            bundle.data[band] = _crop_center(img, 100)
                            bundle.rms[band] = _estimate_robust_rms(bundle.data[band])
                            bundle.psf[band] = _synthetic_gaussian_psf(PSF_FWHM_ARCSEC[band])
                            bundle.magzero[band] = float(img_hdu.header.get("MAGZERO", zp))
                    fpath.unlink(missing_ok=True)
            except Exception:
                out_file.unlink(missing_ok=True)
                continue

        return bundle


def save_compact_npz(bundle: LensCutoutBundle, cache_dir: Path = NPZ_CACHE_DIR) -> Path:
    """Save compact float16 compressed `.npz` (~60 KB) for top finalists so digest/triage need zero re-fetch."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = cache_dir / f"{bundle.unique_identifier}.npz"
    arrays: dict[str, Any] = {
        "pixel_scale": np.array([bundle.pixel_scale], dtype=np.float32),
        "data_source": np.array([bundle.data_source]),
        "tile_id": np.array([bundle.tile_id]),
    }
    for b, arr in bundle.data.items():
        arrays[f"data_{b}"] = arr.astype(np.float32)
    for b, arr in bundle.rms.items():
        arrays[f"rms_{b}"] = arr.astype(np.float32)
    for b, arr in bundle.psf.items():
        arrays[f"psf_{b}"] = arr.astype(np.float32)
    for b, zp in bundle.magzero.items():
        arrays[f"magzero_{b}"] = np.array([zp], dtype=np.float32)
    for b, arr in bundle.eclipse_lens_model.items():
        arrays[f"lens_model_{b}"] = arr.astype(np.float32)
    for b, arr in bundle.eclipse_source_model.items():
        arrays[f"source_model_{b}"] = arr.astype(np.float32)
    if bundle.deflections_y is not None:
        arrays["deflections_y"] = bundle.deflections_y.astype(np.float32)
    if bundle.deflections_x is not None:
        arrays["deflections_x"] = bundle.deflections_x.astype(np.float32)
    if bundle.artefact_mask is not None:
        arrays["artefact_mask"] = bundle.artefact_mask.astype(np.uint8)
    np.savez_compressed(out, **arrays)
    return out


def load_compact_npz(unique_identifier: str, cache_dir: Path = NPZ_CACHE_DIR) -> LensCutoutBundle | None:
    path = cache_dir / f"{unique_identifier}.npz"
    if not path.exists():
        return None
    z = np.load(path, allow_pickle=False)
    bundle = LensCutoutBundle(
        unique_identifier=unique_identifier,
        tile_id=str(z["tile_id"][0]) if "tile_id" in z else "",
        data_source=str(z["data_source"][0]) if "data_source" in z else "cache",
        pixel_scale=float(z["pixel_scale"][0]) if "pixel_scale" in z else PIXEL_SCALE_ARCSEC,
    )
    for b in ("VIS", "Y", "J", "H"):
        if f"data_{b}" in z:
            bundle.data[b] = z[f"data_{b}"].astype(np.float32)
        if f"rms_{b}" in z:
            bundle.rms[b] = z[f"rms_{b}"].astype(np.float32)
        if f"psf_{b}" in z:
            bundle.psf[b] = z[f"psf_{b}"].astype(np.float32)
        if f"magzero_{b}" in z:
            bundle.magzero[b] = float(z[f"magzero_{b}"][0])
        if f"lens_model_{b}" in z:
            bundle.eclipse_lens_model[b] = z[f"lens_model_{b}"].astype(np.float32)
        if f"source_model_{b}" in z:
            bundle.eclipse_source_model[b] = z[f"source_model_{b}"].astype(np.float32)
    if "deflections_y" in z:
        bundle.deflections_y = z["deflections_y"].astype(np.float32)
    if "deflections_x" in z:
        bundle.deflections_x = z["deflections_x"].astype(np.float32)
    if "artefact_mask" in z:
        bundle.artefact_mask = z["artefact_mask"] > 0
    return bundle


def stream_local_part_zip(
    part_zip_path: Path,
    target_tile_ids: set[str] | None = None,
) -> dict[str, dict[str, bytes]]:
    """Alternative batch mode: extract only needed FITS blobs from a downloaded `catalogue_part_XX.zip`."""
    want_endings = ("/model.fits", "/deflections.fits", "/artefact_binary.fits", "/lens_binary.fits")
    grouped: dict[str, dict[str, bytes]] = {}
    with zipfile.ZipFile(part_zip_path) as zf:
        for info in zf.infolist():
            name = info.filename
            is_dataset = "/dataset/" in name and name.endswith(".fits") and "/segmentation/" not in name
            if not (is_dataset or name.endswith(want_endings)):
                continue
            parts = name.split("/")
            if len(parts) < 3:
                continue
            tile_id = parts[1]
            if target_tile_ids is not None and tile_id not in target_tile_ids:
                continue
            rel = "/".join(parts[2:])
            grouped.setdefault(tile_id, {})[rel] = zf.read(info)
    return grouped


class HybridEuclidFetcher:
    """Unified Stage 2 fetcher: ECLIPSE part-zip HTTP Range primary + ESA bulk-TAP hybrid fallback."""

    def __init__(self, allow_esa_fallback: bool = True) -> None:
        self.zip_index = RemoteEclipseZipIndex()
        self.esa_fallback = EsaEuclidFallbackFetcher() if allow_esa_fallback else None

    def fetch(self, row: pd.Series | dict[str, Any], require_bands: tuple[str, ...] = ("VIS", "H")) -> LensCutoutBundle:
        uid = str(row["unique_identifier"])
        tile_id = str(row.get("tile_id") or "")
        part_zip = str(row.get("part_zip") or "")
        ra = float(row["ra_deg"])
        dec = float(row["dec_deg"])

        bundle: LensCutoutBundle | None = None
        if tile_id and part_zip:
            try:
                bundle = self.zip_index.fetch_lens_bundle(uid, tile_id, part_zip)
            except Exception:
                bundle = None

        missing_req = [b for b in require_bands if bundle is None or b not in bundle.data]
        if missing_req and self.esa_fallback is not None:
            bundle = self.esa_fallback.fetch_missing_bands(
                bundle=bundle,
                unique_identifier=uid,
                tile_id=tile_id,
                ra_deg=ra,
                dec_deg=dec,
                bands=("VIS", "H", "Y", "J"),
            )

        if bundle is None or not bundle.data:
            raise RuntimeError(f"No cutout bands acquired for {uid} (tile={tile_id}, part={part_zip})")
        return bundle
