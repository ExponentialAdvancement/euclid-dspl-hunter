"""Fetch, parse, and curate known Double-Source-Plane Lenses (DSPLs).

Sources:
1. Euclid DR1 DSPL catalog (arXiv:2611.20166, Li et al. 2026): 11 Gold + 73 Silver = 84 systems.
2. Curated pre-Euclid and Euclid Q1 benchmark DSPLs (e.g. Jackpot Lens, J1721+8842, Eye of Horus).

Known DSPLs are *tagged* (not deleted) so Pilot Batch 0 can measure empirical recall and precision
before novel candidates are ranked.
"""

from __future__ import annotations

import csv
import re
import tarfile
import io
import urllib.request
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

from bs4 import BeautifulSoup
import numpy as np
from astropy.coordinates import SkyCoord
import astropy.units as u

from src.config import (
    ARXIV_DSPL_HTML_URL,
    ARXIV_DSPL_SRC_URL,
    KNOWN_DSPL_MATCH_ARCSEC,
    KNOWN_DSPLS_CSV,
    USER_AGENT,
    HTTP_TIMEOUT_SEC,
)


@dataclass(frozen=True)
class KnownDSPL:
    source_catalog: str  # "arxiv_2611_20166" or "pre_euclid"
    tier: str  # "known_dr1_gold", "known_dr1_silver", "known_pre_euclid"
    name: str
    ra_deg: float
    dec_deg: float
    theta_e1_arcsec: float | None = None
    eta_ratio: float | None = None
    z_lens: float | None = None
    reference: str = ""


# Curated well-known pre-Euclid / Euclid Q1 compound lenses (J2000 degrees).
PRE_EUCLID_DSPLS: list[KnownDSPL] = [
    KnownDSPL("pre_euclid", "known_pre_euclid", "SDSS J0946+1006 (Jackpot Lens)", 146.71667, 10.11450, 1.38, 1.50, 0.222, "Gavazzi+2008"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "J1721+8842 (Compound Quad)", 260.45333, 88.70611, 2.00, 1.40, 0.184, "Lemon+2022/Dux+2025"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "SL2S J0217-0513", 34.40500, -5.22083, 1.27, 1.35, 0.656, "Tu+2009"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "SDSS J1148+1930 (Cosmic Horseshoe)", 177.13813, 19.50089, 5.00, None, 0.444, "Schuldt+2019"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "HSC J142449-005322 (Eye of Horus)", 216.20417, -0.88944, 1.35, 1.60, 0.795, "Tanaka+2016"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "DES J0408-5354", 62.09042, -53.89989, 1.92, None, 0.597, "Lin+2017/Shajib+2020"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "SDSS J0924+0219", 141.23250, 2.32358, 0.90, None, 0.394, "Eigenbrod+2006"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "SDSS J1330+1750", 202.53250, 17.84444, 1.02, None, 0.207, "Bolton+2008"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "SDSS J1430+4105", 217.50167, 41.09944, 1.52, None, 0.285, "Eichner+2012"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "AGEL1507+0522", 226.93833, 5.38222, 1.80, None, 0.594, "Tran+2022"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "COSMOS 0050+4901", 150.10542, 2.20639, 1.30, None, 0.960, "Faure+2008"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "JWST-ER1 / COSMOS-Web DSPL", 150.08250, 2.04972, 0.77, None, 1.940, "vanDokkum+2024"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "DES J2146-0047", 326.59792, -0.79556, 1.30, None, 0.799, "Collett+2020"),
    KnownDSPL("pre_euclid", "known_pre_euclid", "HSC J0904-0102", 136.04083, -1.04111, 1.22, None, 0.957, "Jaelani+2020"),
]


def _clean_float(text: str) -> float | None:
    """Extract leading signed decimal float from an HTML/LaTeX cell (handling Unicode minus & math)."""
    if not text:
        return None
    s = text.replace("\u2212", "-").replace("\u2013", "-").replace("\u2014", "-")
    # Strip LaTeX annotations if BeautifulSoup concatenated MathML + TeX annotation
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group(0))
    except ValueError:
        return None


def _clean_cell_text(cell) -> str:
    """Extract clean visible text from a BeautifulSoup table cell, stripping <annotation> TeX dupes."""
    # Clone/copy not needed if we ignore annotation tags
    parts: list[str] = []
    for elem in cell.descendants:
        if getattr(elem, "name", None) == "annotation":
            continue
        if isinstance(elem, str):
            parent = elem.parent
            if parent is not None and parent.name == "annotation":
                continue
            parts.append(elem)
    txt = "".join(parts)
    txt = txt.replace("\u2212", "-").replace("\u2013", "-")
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def _normalize_euclid_name(raw: str) -> str:
    txt = raw.replace("−", "-").replace("–", "-")
    txt = re.sub(r"\s*([+-])\s*", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt


def parse_arxiv_2611_20166_html(html: str) -> list[KnownDSPL]:
    """Parse all 11 Gold and 73 Silver DR1 DSPLs from arXiv:2611.20166v1 HTML."""
    soup = BeautifulSoup(html, "html.parser")
    gold: list[KnownDSPL] = []
    silver: list[KnownDSPL] = []

    for table in soup.find_all("table"):
        rows = table.find_all("tr")
        if len(rows) < 5:
            continue
        header_text = " ".join(_clean_cell_text(tr) for tr in rows[:3])

        # Gold table: contains Official name, RA, Dec, theta_E,1, eta
        if "Official name" in header_text and "Silver candidates" not in header_text and ("η" in header_text or "EPL" in header_text):
            for tr in rows[2:]:
                cells = [_clean_cell_text(td) for td in tr.find_all(["td", "th"])]
                if len(cells) < 7:
                    continue
                idx = _clean_float(cells[0])
                if idx is None or idx < 1 or idx > 30:
                    continue
                name = _normalize_euclid_name(cells[1])
                ra = _clean_float(cells[2])
                dec = _clean_float(cells[3])
                theta_e1 = _clean_float(cells[4])
                eta = _clean_float(cells[6])
                z_lens = _clean_float(cells[12]) if len(cells) > 12 else None
                if ra is not None and dec is not None and -90.0 <= dec <= 90.0 and 0.0 <= ra <= 360.0:
                    gold.append(
                        KnownDSPL(
                            source_catalog="arxiv_2611_20166",
                            tier="known_dr1_gold",
                            name=name,
                            ra_deg=ra,
                            dec_deg=dec,
                            theta_e1_arcsec=theta_e1,
                            eta_ratio=eta,
                            z_lens=z_lens,
                            reference="Li+2026 (arXiv:2611.20166 Gold)",
                        )
                    )

        # Silver table: two side-by-side 4-column blocks (No., Official name, RA, Dec) x 2
        elif "Silver candidates" in header_text:
            for tr in rows[2:]:
                cells = [_clean_cell_text(td) for td in tr.find_all(["td", "th"])]
                # Left block: cells[0..3]
                if len(cells) >= 4:
                    idx_l = _clean_float(cells[0])
                    ra_l = _clean_float(cells[2])
                    dec_l = _clean_float(cells[3])
                    if idx_l is not None and ra_l is not None and dec_l is not None and "Euclid" in cells[1]:
                        silver.append(
                            KnownDSPL(
                                source_catalog="arxiv_2611_20166",
                                tier="known_dr1_silver",
                                name=_normalize_euclid_name(cells[1]),
                                ra_deg=ra_l,
                                dec_deg=dec_l,
                                reference="Li+2026 (arXiv:2611.20166 Silver)",
                            )
                        )
                # Right block: cells[4..7]
                if len(cells) >= 8:
                    idx_r = _clean_float(cells[4])
                    ra_r = _clean_float(cells[6])
                    dec_r = _clean_float(cells[7])
                    if idx_r is not None and ra_r is not None and dec_r is not None and "Euclid" in cells[5]:
                        silver.append(
                            KnownDSPL(
                                source_catalog="arxiv_2611_20166",
                                tier="known_dr1_silver",
                                name=_normalize_euclid_name(cells[5]),
                                ra_deg=ra_r,
                                dec_deg=dec_r,
                                reference="Li+2026 (arXiv:2611.20166 Silver)",
                            )
                        )

    # Deduplicate by name preserving order
    seen: set[str] = set()
    out: list[KnownDSPL] = []
    for item in gold + silver:
        if item.name not in seen:
            seen.add(item.name)
            out.append(item)
    return out


def parse_arxiv_2611_20166_latex(tex_text: str) -> list[KnownDSPL]:
    """Fallback parser for LaTeX tabular rows in arXiv:2611.20166 source tarball."""
    out: list[KnownDSPL] = []
    seen: set[str] = set()
    # Match rows containing Euclid DR1 J... & RA & Dec
    pat = re.compile(
        r"(\d+)\s*&\s*(Euclid\s+DR1\s+J[0-9.+-]+(?:\s*[+-]\s*[0-9.]+)?)\s*&\s*([0-9.+-]+)\s*&\s*([0-9.$\\+-]+)"
    )
    for m in pat.finditer(tex_text):
        name = _normalize_euclid_name(m.group(2))
        ra = _clean_float(m.group(3))
        dec = _clean_float(m.group(4))
        if ra is None or dec is None or name in seen:
            continue
        seen.add(name)
        tier = "known_dr1_gold" if len(out) < 11 else "known_dr1_silver"
        out.append(
            KnownDSPL(
                source_catalog="arxiv_2611_20166",
                tier=tier,
                name=name,
                ra_deg=ra,
                dec_deg=dec,
                reference="Li+2026 (arXiv:2611.20166 LaTeX)",
            )
        )
    return out


def fetch_known_dspls_from_arxiv() -> list[KnownDSPL]:
    """Fetch arXiv:2611.20166 HTML (with LaTeX source fallback) and verify all 84 DR1 DSPLs."""
    req = urllib.request.Request(ARXIV_DSPL_HTML_URL, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT_SEC) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        parsed = parse_arxiv_2611_20166_html(html)
        gold_n = sum(1 for x in parsed if x.tier == "known_dr1_gold")
        silver_n = sum(1 for x in parsed if x.tier == "known_dr1_silver")
        if gold_n == 11 and silver_n == 73:
            return parsed
    except Exception:
        parsed = []

    # Fallback to LaTeX source tarball
    req_src = urllib.request.Request(ARXIV_DSPL_SRC_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req_src, timeout=HTTP_TIMEOUT_SEC) as resp:
        blob = resp.read()
    tex_chunks: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        for member in tf.getmembers():
            if member.isfile() and member.name.endswith(".tex"):
                f = tf.extractfile(member)
                if f is not None:
                    tex_chunks.append(f.read().decode("utf-8", errors="ignore"))
    parsed_tex = parse_arxiv_2611_20166_latex("\n".join(tex_chunks))
    if len(parsed_tex) > len(parsed):
        return parsed_tex
    return parsed


def save_known_dspls(records: Iterable[KnownDSPL], path: Path = KNOWN_DSPLS_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "source_catalog",
        "tier",
        "name",
        "ra_deg",
        "dec_deg",
        "theta_e1_arcsec",
        "eta_ratio",
        "z_lens",
        "reference",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in records:
            w.writerow(asdict(r))
    return path


def load_known_dspls(path: Path = KNOWN_DSPLS_CSV) -> list[KnownDSPL]:
    if not path.exists():
        return []
    out: list[KnownDSPL] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out.append(
                KnownDSPL(
                    source_catalog=row["source_catalog"],
                    tier=row["tier"],
                    name=row["name"],
                    ra_deg=float(row["ra_deg"]),
                    dec_deg=float(row["dec_deg"]),
                    theta_e1_arcsec=float(row["theta_e1_arcsec"]) if row.get("theta_e1_arcsec") else None,
                    eta_ratio=float(row["eta_ratio"]) if row.get("eta_ratio") else None,
                    z_lens=float(row["z_lens"]) if row.get("z_lens") else None,
                    reference=row.get("reference", ""),
                )
            )
    return out


def ensure_known_dspls_csv(force_refresh: bool = False, path: Path = KNOWN_DSPLS_CSV) -> list[KnownDSPL]:
    """Load version-controlled known_dspls.csv or fetch from arXiv:2611.20166 + pre-Euclid table."""
    if path.exists() and not force_refresh:
        loaded = load_known_dspls(path)
        dr1_n = sum(1 for x in loaded if x.source_catalog == "arxiv_2611_20166")
        if dr1_n == 84:
            return loaded

    dr1 = fetch_known_dspls_from_arxiv()
    gold_n = sum(1 for x in dr1 if x.tier == "known_dr1_gold")
    silver_n = sum(1 for x in dr1 if x.tier == "known_dr1_silver")
    if gold_n != 11 or silver_n != 73:
        raise RuntimeError(
            f"Expected 11 Gold + 73 Silver = 84 DR1 DSPLs from arXiv:2611.20166, got {gold_n} Gold + {silver_n} Silver."
        )
    all_records = dr1 + PRE_EUCLID_DSPLS
    save_known_dspls(all_records, path)
    return all_records


def tag_catalog_against_known(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    inspection_consensus: Iterable[str],
    known_records: list[KnownDSPL],
    match_arcsec: float = KNOWN_DSPL_MATCH_ARCSEC,
) -> tuple[list[str], list[str], list[float]]:
    """Tag catalog rows with known_status without deleting benchmarks.

    Priority order of tags:
      known_dr1_gold > known_dr1_silver > known_pre_euclid > eclipse_tagged_dspl > novel
    """
    n = len(ra_deg)
    statuses = ["novel"] * n
    names = [""] * n
    seps = [np.nan] * n

    # 1. Tag ECLIPSE consensus 'Double Source Plane Lens'
    for i, cons in enumerate(inspection_consensus):
        if isinstance(cons, str) and cons.strip().lower() == "double source plane lens":
            statuses[i] = "eclipse_tagged_dspl"
            names[i] = "ECLIPSE_inspection_consensus"

    if not known_records or n == 0:
        return statuses, names, seps

    tier_rank = {
        "novel": 0,
        "eclipse_tagged_dspl": 1,
        "known_pre_euclid": 2,
        "known_dr1_silver": 3,
        "known_dr1_gold": 4,
    }

    cat_coords = SkyCoord(ra=np.asarray(ra_deg, dtype=float) * u.deg, dec=np.asarray(dec_deg, dtype=float) * u.deg)
    known_coords = SkyCoord(
        ra=np.array([k.ra_deg for k in known_records], dtype=float) * u.deg,
        dec=np.array([k.dec_deg for k in known_records], dtype=float) * u.deg,
    )

    # Search around sky so every known record within match_arcsec is checked (handles overlaps cleanly)
    idx_known, idx_cat, sep2d, _ = cat_coords.search_around_sky(known_coords, match_arcsec * u.arcsec)
    for k_i, c_i, sep in zip(idx_known, idx_cat, sep2d.arcsec):
        rec = known_records[int(k_i)]
        c_idx = int(c_i)
        if tier_rank[rec.tier] > tier_rank[statuses[c_idx]] or (
            tier_rank[rec.tier] == tier_rank[statuses[c_idx]] and (np.isnan(seps[c_idx]) or float(sep) < seps[c_idx])
        ):
            statuses[c_idx] = rec.tier
            names[c_idx] = rec.name
            seps[c_idx] = round(float(sep), 3)

    return statuses, names, seps


if __name__ == "__main__":
    recs = ensure_known_dspls_csv(force_refresh=True)
    gold = sum(1 for r in recs if r.tier == "known_dr1_gold")
    silver = sum(1 for r in recs if r.tier == "known_dr1_silver")
    pre = sum(1 for r in recs if r.tier == "known_pre_euclid")
    print(f"Saved {len(recs)} known DSPLs to {KNOWN_DSPLS_CSV}: {gold} Gold, {silver} Silver, {pre} pre-Euclid.")
