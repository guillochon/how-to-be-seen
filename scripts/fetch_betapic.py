"""Download HARPS spectra of beta Pictoris for a search for Ra II at the velocities of its exocomets.

The ESO archive holds about 9,300 reduced HARPS spectra of beta Pic (research/untapped_observations.md, item 4).
Exocomet features change from night to night, so the search co-adds each night. This script takes the PER_NIGHT
spectra of highest S/N from every night (a night is the MJD shifted by -0.5 d, so that one Chilean night has one
number), which keeps most of each night's S/N at about a fifth of the volume. Files land in
research/spectra_twins/betapic/harps/, with the selection in harps.csv beside them; existing files are skipped.

    uv run python scripts/fetch_betapic.py
"""

from __future__ import annotations

import csv
import math
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_spectra import ESO_FILE, fetch  # noqa: E402
from fetch_twins import OUT, WORKERS, harps_rows  # noqa: E402

RA, DEC = 86.82119870, -51.06651143  # beta Pic, ICRS
PER_NIGHT = 10
MIN_SNR = 30.0


def main():
    rows = [r for r in harps_rows(RA, DEC) if float(r["snr"] or 0) >= MIN_SNR]
    nights = defaultdict(list)
    for r in rows:
        nights[math.floor(float(r["t_min"]) - 0.5)].append(r)
    chosen = []
    for night, rs in sorted(nights.items()):
        best = sorted(rs, key=lambda r: -float(r["snr"]))[:PER_NIGHT]
        chosen += [dict(r, night=night) for r in best]
    out = OUT / "betapic" / "harps"
    out.mkdir(parents=True, exist_ok=True)
    with (OUT / "betapic" / "harps.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(chosen[0]))
        w.writeheader()
        w.writerows(chosen)
    print(f"{len(rows)} spectra on {len(nights)} nights; fetching {len(chosen)}", flush=True)
    with ThreadPoolExecutor(WORKERS) as ex:
        got = sum(ex.map(lambda r: fetch(ESO_FILE + r["dp_id"], out / (r["dp_id"].replace(":", "_") + ".fits")), chosen))
    print(f"fetched {got}", flush=True)


if __name__ == "__main__":
    main()
