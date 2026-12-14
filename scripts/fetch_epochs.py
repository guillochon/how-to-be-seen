"""Download every HARPS epoch of the repeatedly observed FGK dwarfs, cut to the Tc I resonance lines.

An artificial comet would show narrow Tc I absorption at 4238, 4262 and 4297 A that comes and goes over about two
months (research/untapped_observations.md, item 5). The search compares each epoch with the star's median spectrum,
so it needs every epoch, not the best few. Whole HARPS spectra of the 661 dwarfs with at least MIN_N spectra would
fill about 365 GB, so this script asks the ESO SODA service for the range BAND only (about 0.5 MB a spectrum), which
holds the three Tc I lines and Pm II 4186 A. The cutout keeps the primary header (S/N, MJD, BERV); old products
carry no error array.

The stars are those of research/observations/eso_fgk_dwarfs.csv (Gaia DR3 FGK dwarfs cross-matched with the ESO
archive) with at least MIN_N HARPS spectra. Files land in research/spectra_epochs/<gaia source_id>/, with the list
of spectra in index.csv beside them; existing files are skipped, so the script can be stopped and run again.

    uv run python scripts/fetch_epochs.py [--min-n 20]
"""

from __future__ import annotations

import argparse
import csv
import http.client
import io
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_spectra import TAP, _retry  # noqa: E402
from specfiles import have  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "spectra_epochs"
SODA = "https://dataportal.eso.org/dataPortal/soda/sync"
BAND = (4.17e-7, 4.32e-7)  # m
MIN_N, MIN_SNR = 20, 20.0
RADIUS = 0.02  # deg: Gaia positions are for 2016, and the fastest stars move about 5 arcsec a year
WORKERS = 8


def harps_rows(ra: float, dec: float) -> list[dict]:
    q = ("SELECT dp_id, t_min, snr FROM ivoa.ObsCore WHERE instrument_name='HARPS' AND dataproduct_type='spectrum' "
         f"AND snr >= {MIN_SNR} AND CONTAINS(POINT('ICRS', s_ra, s_dec), CIRCLE('ICRS', {ra}, {dec}, {RADIUS}))=1")
    url = TAP + "?" + urllib.parse.urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=q))
    return list(csv.DictReader(io.StringIO(_retry(lambda: urllib.request.urlopen(url, timeout=120).read()).decode())))


def cutout(dp_id: str, path: Path) -> bool:
    if have(path):
        return True
    url = SODA + "?" + urllib.parse.urlencode(dict(ID=f"ivo://eso.org/ID?{dp_id}", BAND=f"{BAND[0]} {BAND[1]}"))
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(url, timeout=300).read()
            if data[:6] != b"SIMPLE":
                raise OSError("not a FITS file")
            path.write_bytes(data)
            return True
        except urllib.error.HTTPError as e:
            if 400 <= e.code < 500:
                return False
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(10 * (attempt + 1))
    print(f"failed {dp_id}", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--min-n", type=int, default=MIN_N)
    a = ap.parse_args()
    stars = [r for r in csv.DictReader((ROOT / "research" / "observations" / "eso_fgk_dwarfs.csv").open(encoding="utf-8"))
             if int(r["harps_n"]) >= a.min_n]
    print(f"{len(stars)} stars", flush=True)
    for j, s in enumerate(stars):
        d = OUT / s["source_id"]
        d.mkdir(parents=True, exist_ok=True)
        idx = d / "index.csv"
        if idx.exists():
            rows = list(csv.DictReader(idx.open(encoding="utf-8")))
        else:
            rows = harps_rows(float(s["ra"]), float(s["dec"]))
            if rows:
                with idx.open("w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
        with ThreadPoolExecutor(WORKERS) as ex:
            got = sum(ex.map(lambda r, d=d: cutout(r["dp_id"], d / (r["dp_id"].replace(":", "_") + ".fits")), rows))
        print(f"{j + 1:4d}/{len(stars)} {s['source_id']} teff {s['teff']} {got}/{len(rows)}", flush=True)


if __name__ == "__main__":
    main()
