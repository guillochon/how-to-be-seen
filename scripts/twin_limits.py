"""Tc, Pm and Ra limits in the HARPS solar analogs, with the archival method of scripts/tc_limits.py.

The analogs are those of research/spectra_twins/index.csv (scripts/fetch_twins.py): Gaia DR3 FGK dwarfs within
200 K of the Sun's Teff and 0.2 dex of its metallicity, with up to 150 HARPS spectra each. Each becomes a
tc_limits.Star with the Gaia GSP-Spec Teff, log g (held within LOGG_RANGE, since GSP-Spec log g scatters widely in
dwarfs) and [M/H] (log eps(Fe) = FE_SUN + [M/H] +/- FE_HALF), a radius from log g at one solar mass, the iron-group
velocity mask, and the FGK host class (the convection zone is the mixed mass).

The opacity calibration of tc_limits tests the method on unsaturated Fe lines (5-60 mA). Its line list once kept
only lines with log gf - theta chi above -3 (Fe I) and -5 (Fe II), and at solar Fe all of those are saturated, so a
solar analog had no test lines and passed every instrument at factor 1. This script lowered those cuts first; they
are now tc_limits.FE_CUT, which gives the full N_FE lines.

For each analog this runs, unchanged:
  tc_limits.main         the stacked HARPS spectrum and the calibrated Tc limit (research/twin_limits/<key>.json);
  own_thresholds         the Tc I threshold of the star's own model at S/N 300 with the 8.2 m, R = 140,000 instrument;
  pmra_limits.run        the Pm II and Ra II limits and thresholds (research/twin_limits/pmra/<key>.json).
Delta K = (limit - threshold) / 10, which does not depend on the mixed mass. research/twin_limits/summary.csv has
one row per analog.

    uv run python scripts/twin_limits.py [key ...] [--workers 6] [--summary]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import own_thresholds as O  # noqa: E402
import pmra_limits as P  # noqa: E402
import tc_limits as T  # noqa: E402

ROOT = T.ROOT
TWINS = ROOT / "research" / "spectra_twins"
OUT = ROOT / "research" / "twin_limits"
FE_SUN, FE_HALF = 7.50, 0.15
LOGG_RANGE = (4.0, 4.6)
LOGG_SUN = 4.438
fe_lines = T.fe_lines  # cuts tc_limits.FE_CUT; once a separate copy, now the same list


def stars() -> dict[str, T.Star]:
    pos = {r["target_name"]: (float(r["ra"]), float(r["dec"]))
           for r in csv.DictReader((ROOT / "research" / "observations" / "harps_targets.csv").open(encoding="utf-8"))
           if r["ra"]}
    out = {}
    for r in csv.DictReader((TWINS / "index.csv").open(encoding="utf-8")):
        if not int(r["n_fetched"]):
            continue
        logg = min(max(float(r["logg"]), LOGG_RANGE[0]), LOGG_RANGE[1])
        fe = FE_SUN + float(r["mh"])
        ra, dec = pos.get(r["harps_target"], (float("nan"), float("nan")))
        out[r["key"]] = T.Star(
            r["harps_target"], ra, dec, float(r["teff"]), logg, 10 ** ((LOGG_SUN - logg) / 2), (fe - FE_HALF, fe + FE_HALF),
            f"Gaia DR3 {r['source_id']} GSP-Spec: Teff, log g {float(r['logg']):.2f} (held within {LOGG_RANGE}), "
            f"[M/H] {float(r['mh']):+.2f}; R from log g at 1 Msun", T.FE_GROUP_MASK, cp="solar analog")
    return out


def setup(key: str, star: T.Star):
    T.SPECTRA, T.OUT = TWINS, OUT
    T.fe_lines = fe_lines
    T.STARS[key] = star
    P.OUT = OUT / "pmra"


def run(key: str) -> dict:
    star = stars()[key]
    setup(key, star)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            sys.argv = ["tc_limits.py", key]
            T.main()
    except SystemExit as e:
        return dict(key=key, error=str(e))
    b = json.loads((OUT / f"{key}.json").read_text())
    cal = b["best"].get("calibrated")
    _, thr = O.threshold(key, star, 0.0)
    pm = P.run(key) or {"species": {}}
    (OUT / key / "log.txt").write_text(log.getvalue(), encoding="utf-8")
    row = dict(key=key, name=star.name, teff=star.teff, logg=star.logg, fe=round(sum(star.fe) / 2, 2),
               n_spectra=b["spectra"].get("harps", {}).get("n"), snr=round(b["spectra"].get("harps", {}).get("median_snr", 0)),
               opacity_factor=b["calibration"].get("harps"),
               n_fe=sum(r_["instrument"] == "harps" for r_ in b["fe_lines"]), tc_limit=cal and round(cal["log_eps"], 2),
               tc_line=cal and cal["line"], tc_threshold=round(thr, 2),
               tc_delta_K=cal and round((cal["log_eps"] - thr) / 10, 3))
    for sp, tag in (("Pm II", "pm"), ("Ra II", "ra")):
        r = pm["species"].get(sp, {})
        row.update({f"{tag}_limit": r.get("limit"), f"{tag}_threshold": r.get("threshold"),
                    f"{tag}_delta_K": r.get("delta_K"), f"{tag}_line": r.get("line")})
    row["pm_K"] = pm["species"].get("Pm II", {}).get("sagan_K")
    return row


def summary(rows: list[dict]):
    path = OUT / "summary.csv"
    old = {r["key"]: r for r in csv.DictReader(path.open(encoding="utf-8"))} if path.exists() else {}
    old.update({r["key"]: r for r in rows if "error" not in r})
    keys = sorted(old)
    fields = list(next(iter(old.values())))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(old[k] for k in keys)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    keys = a.keys or sorted(stars())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in zip(keys, ex.map(run, keys), strict=True):
            rows.append(r)
            if "error" in r:
                print(f"{k:14s} error: {r['error']}", flush=True)
                continue
            print(f"{k:14s} S/N {r['snr']:5d}  Tc {r['tc_limit']} (thr {r['tc_threshold']:+.2f}, dK {r['tc_delta_K']})  "
                  f"Pm {r['pm_limit']} (dK {r['pm_delta_K']})  Ra {r['ra_limit']} (dK {r['ra_delta_K']})", flush=True)
    print(summary(rows))


if __name__ == "__main__":
    main()
