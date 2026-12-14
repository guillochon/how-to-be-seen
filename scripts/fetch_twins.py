"""Download the HARPS spectra of the solar analogs in research/observations/harps_solar_analogs.csv.

The analogs are the Gaia DR3 FGK dwarfs within 200 K of the Sun's Teff and 0.2 dex of its metallicity that HARPS
observed (research/untapped_observations.md, item 1). For each analog whose combined archival S/N reaches MIN_COMB,
the reduced (Phase 3) HARPS spectra are taken in order of S/N until their combined S/N reaches TARGET_SNR, or MAX_N
spectra. Files land in research/spectra_twins/<target>/harps/, with the selection in harps.csv beside them; existing
files are skipped. research/spectra_twins/index.csv lists every analog, its Gaia parameters and what was fetched.

    uv run python scripts/fetch_twins.py               # every analog
    uv run python scripts/fetch_twins.py HD59468 ...   # named HARPS targets
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_spectra import ESO_FILE, TAP, _retry, fetch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OBS = ROOT / "research" / "observations"
OUT = ROOT / "research" / "spectra_twins"
MIN_COMB, TARGET_SNR, MAX_N, MIN_SNR = 300.0, 2000.0, 150, 30.0  # header S/N near 5500 A; at 4262 A it is about 0.6 of this
WORKERS = 6  # parallel downloads
RADIUS = 0.01  # deg, around the HARPS pointing


def harps_rows(ra: float, dec: float) -> list[dict]:
    q = ("SELECT dp_id, t_min, snr, t_exptime FROM ivoa.ObsCore WHERE instrument_name='HARPS' "
         "AND dataproduct_type='spectrum' AND CONTAINS(POINT('ICRS', s_ra, s_dec), "
         f"CIRCLE('ICRS', {ra}, {dec}, {RADIUS}))=1")
    url = TAP + "?" + urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q))
    return list(csv.DictReader(io.StringIO(_retry(lambda: urllib.request.urlopen(url, timeout=120).read()).decode())))


def select(rows: list[dict]) -> list[dict]:
    """Best spectra first, until their combined S/N reaches TARGET_SNR or MAX_N are taken."""
    ok = sorted((r for r in rows if float(r["snr"] or 0) >= MIN_SNR), key=lambda r: -float(r["snr"]))
    out, s2 = [], 0.0
    for r in ok:
        if len(out) >= MAX_N or s2 >= TARGET_SNR**2:
            break
        out.append(r)
        s2 += float(r["snr"]) ** 2
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("targets", nargs="*")
    a = ap.parse_args()
    pos = {r["target_name"]: (float(r["ra"]), float(r["dec"]))
           for r in csv.DictReader((OBS / "harps_targets.csv").open(encoding="utf-8")) if r["ra"]}
    analogs = [r for r in csv.DictReader((OBS / "harps_solar_analogs.csv").open(encoding="utf-8"))
               if float(r["snr_comb"]) >= MIN_COMB and (not a.targets or r["harps_target"] in a.targets)]
    index = []
    for an in analogs:
        tgt = an["harps_target"]
        key = "".join(c for c in tgt.lower() if c.isalnum() or c in "-_")
        rows = harps_rows(*pos[tgt])
        chosen = select(rows)
        out = OUT / key / "harps"
        out.mkdir(parents=True, exist_ok=True)
        if chosen:
            with (OUT / key / "harps.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(chosen[0]))
                w.writeheader()
                w.writerows(chosen)
        with ThreadPoolExecutor(WORKERS) as ex:
            got = sum(ex.map(lambda r, out=out: fetch(ESO_FILE + r["dp_id"], out / (r["dp_id"].replace(":", "_") + ".fits")), chosen))
        comb = float(np.sqrt(sum(float(r["snr"]) ** 2 for r in chosen)))
        index.append(dict(key=key, harps_target=tgt, source_id=an["source_id"], teff=an["teff_gspspec"],
                          logg=an["logg_gspspec"], mh=an["mh_gspspec"], n_archive=len(rows), n_fetched=got,
                          snr_fetched=round(comb)))
        print(f"{tgt:16s} {len(rows):5d} in archive, {got:3d} fetched, S/N {comb:6.0f}", flush=True)
    if not a.targets:
        with (OUT / "index.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(index[0]))
            w.writeheader()
            w.writerows(index)


if __name__ == "__main__":
    main()
