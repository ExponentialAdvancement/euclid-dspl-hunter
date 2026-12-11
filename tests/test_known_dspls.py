"""Tests for arXiv:2611.20166 parsing, pre-Euclid DSPL curation, and sky cross-matching."""

from __future__ import annotations

import numpy as np

from src.config import KNOWN_DSPLS_CSV
from src.known_dspls import (
    KnownDSPL,
    load_known_dspls,
    parse_arxiv_2611_20166_html,
    tag_catalog_against_known,
)


def test_committed_known_dspls_csv_has_exact_84_dr1():
    assert KNOWN_DSPLS_CSV.exists(), "data/known_dspls.csv must exist after Stage 1"
    recs = load_known_dspls(KNOWN_DSPLS_CSV)
    gold = [r for r in recs if r.tier == "known_dr1_gold"]
    silver = [r for r in recs if r.tier == "known_dr1_silver"]
    pre = [r for r in recs if r.tier == "known_pre_euclid"]
    assert len(gold) == 11
    assert len(silver) == 73
    assert len(pre) >= 10
    # Sanity check Gold #1 coordinates and eta ratio
    g0 = gold[0]
    assert abs(g0.ra_deg - 59.5647) < 1e-3
    assert abs(g0.dec_deg - (-50.9469)) < 1e-3
    assert g0.eta_ratio is not None and g0.eta_ratio > 2.0


def test_parse_minimal_arxiv_html():
    sample_html = """
    <html><body>
      <table>
        <tr><td>No.</td><td>Official name</td><td>RA</td><td>Dec</td><td>θE,1</td><td>γEPL</td><td>η</td></tr>
        <tr><td></td><td></td><td>(°)</td><td>(°)</td><td>(")</td><td></td><td></td></tr>
        <tr><td>1</td><td>Euclid DR1 J035815.518−505648.90</td><td>59.5647</td><td>−50.9469</td><td>0.48</td><td>2.15</td><td>2.78</td></tr>
        <tr><td>2</td><td>Euclid DR1 J115942.552+674249.68</td><td>179.9273</td><td>67.7138</td><td>1.43</td><td>2.01</td><td>1.13</td></tr>
        <tr><td>3</td><td>Euclid DR1 J040450.854-580447.18</td><td>61.2119</td><td>-58.0798</td><td>1.03</td><td>1.98</td><td>1.97</td></tr>
      </table>
      <table>
        <tr><td colspan="4">Silver candidates 1–2</td><td colspan="4">Silver candidates 3–4</td></tr>
        <tr><td>No.</td><td>Official name</td><td>RA</td><td>Dec</td><td>No.</td><td>Official name</td><td>RA</td><td>Dec</td></tr>
        <tr><td>1</td><td>Euclid DR1 J004938.260−533600.41</td><td>12.4094</td><td>−53.6001</td><td>3</td><td>Euclid DR1 J042829.614−352625.48</td><td>67.1234</td><td>−35.4404</td></tr>
        <tr><td>2</td><td>Euclid DR1 J005136.896−541119.61</td><td>12.9037</td><td>−54.1888</td><td>4</td><td>Euclid DR1 J043010.921−241017.92</td><td>67.5455</td><td>−24.1716</td></tr>
        <tr><td></td><td></td><td></td><td></td><td></td><td></td><td></td><td></td></tr>
      </table>
    </body></html>
    """
    parsed = parse_arxiv_2611_20166_html(sample_html)
    assert sum(1 for x in parsed if x.tier == "known_dr1_gold") == 3
    assert sum(1 for x in parsed if x.tier == "known_dr1_silver") == 4
    assert parsed[0].dec_deg == -50.9469


def test_tag_catalog_priority_and_radius():
    known = [
        KnownDSPL("arxiv_2611_20166", "known_dr1_gold", "Gold1", 60.0, -50.0),
        KnownDSPL("arxiv_2611_20166", "known_dr1_silver", "Silver1", 70.0, 20.0),
        KnownDSPL("pre_euclid", "known_pre_euclid", "Jackpot", 146.71667, 10.11450),
    ]
    ra = np.array([60.0005, 70.0, 146.7167, 10.0, 25.0])
    dec = np.array([-50.0002, 20.0001, 10.1145, -10.0, 5.0])
    cons = ["Double Source Plane Lens", "Success", "Success", "Double Source Plane Lens", "Success"]
    statuses, names, seps = tag_catalog_against_known(ra, dec, cons, known, match_arcsec=5.0)
    # Gold overrides ECLIPSE consensus tag
    assert statuses[0] == "known_dr1_gold"
    assert names[0] == "Gold1"
    assert seps[0] < 5.0
    assert statuses[1] == "known_dr1_silver"
    assert statuses[2] == "known_pre_euclid"
    assert statuses[3] == "eclipse_tagged_dspl"
    assert statuses[4] == "novel"
