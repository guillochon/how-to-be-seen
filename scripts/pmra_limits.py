"""Upper limits on promethium and radium in the archival stars, from the stacks already made for Tc.

scripts/tc_limits.py stacks each star's archival spectra and sets limits on Tc (research/tc_limits/<key>.json and
<key>/stacks.npz). This script reuses those stacks, their line widths and each instrument's opacity factor (the
calibration set by the star's Fe lines), and applies the same per-line test to the Pm II lines of Fivet et al.
(2007; atoms.pm2_lines) and the Ra II lines with NIST transition probabilities (atoms.ra2_lines). A blend at a line
counts against the element, so the limits are conservative. The abundance grid reaches lower than the Tc grid,
because Ra II and Pm II lines are strong in cool stars.

Each limit is compared with the threshold that the same star would show at Z = 5 and S/N = 300 per pixel with the
8.2 m, R = 140,000 instrument, computed in its own model with its own v sin i (as scripts/own_thresholds.py does for
Tc), so Delta K = (limit - threshold) / 10 does not depend on the mixed mass. The inventory fills the mixed mass of
the star's host class (tc_limits.host_mixed_mass). For Pm the inventory is of 147Pm and the upkeep that of the same
number of atoms of 145Pm bred from 144Sm, as in the paper; for Ra it is the 226Ra inventory and the natural uranium
that holds it in secular equilibrium.

    uv run python scripts/pmra_limits.py [key ...]      # research/pmra_limits/<key>.json
    uv run python scripts/pmra_limits.py --summary      # research/pmra_limits/summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_limits as T  # noqa: E402

from beacon import ROOT, atoms, detect, hosts, survey  # noqa: E402

OUT = ROOT / "research" / "pmra_limits"
GRID = np.arange(-5.0, 8.01, 0.1)
GROUND = next(i for i in detect.INSTRUMENTS if i.name == "8.2 m, R = 140,000")
SPECIES = {"Pm II": (atoms.pm2_lines, "147Pm"), "Ra II": (atoms.ra2_lines, "226Ra")}
SNR = 300.0


def _vsini() -> dict[str, float]:
    """v sin i (km/s) by star name from the paper's archival table; 0 where it is not given."""
    path = ROOT / "paper" / "data" / "archival_limits.csv"
    return {r["star"]: float(r["vsini_kms"] or 0.0) for r in csv.DictReader(path.open(encoding="utf-8"))}


VSINI = _vsini()


def threshold(s, star, sp: str, vsini: float) -> float:
    """Z = 5 abundance at S/N = 300 with the 8.2 m, R = 140,000 instrument, in the star's own model."""
    getter, nuc = SPECIES[sp]
    lines = [ln for ln in getter() if GROUND.wmin <= ln.wl <= GROUND.wmax]
    cool = star.teff <= 6400
    h = hosts.Host("x", star.name, star.teff, star.logg, 1.0, 1.0, 1.0, 1.0, 1.0, vsini, 3.5 if cool else 3.0)
    ew = np.array([[s.ew(ln, le) for le in survey.LOG_EPS_GRID] for ln in lines])
    fw = np.full(len(lines), survey.intrinsic_fwhm(h, hosts.NUCLIDES[nuc]["A"]))
    c = survey.Curves(h, sp, lines, ew, fw, np.ones(len(lines)))
    return float(survey.required_log_eps(c, GROUND, SNR))


def cost(sp: str, le: float, mmix: float) -> dict:
    nuc = SPECIES[sp][1]
    m = hosts.isotope_mass(le, hosts.NUCLIDES[nuc]["A"], mmix)  # g
    if sp == "Pm II":
        m145 = m * hosts.NUCLIDES["145Pm"]["A"] / hosts.NUCLIDES["147Pm"]["A"]
        p = hosts.upkeep_power(m145, "145Pm capture") / 1e7
        return dict(mass_kg=m / 1e3, upkeep_W=p, sagan_K=(np.log10(p) - 6) / 10)
    return dict(mass_kg=m / 1e3, uranium_kg=m * hosts.uranium_per_radium() / 1e3)


def run(key: str) -> dict | None:
    jpath, npz = T.OUT / f"{key}.json", T.OUT / key / "stacks.npz"
    if key in T.EXCLUDED or not jpath.exists() or not npz.exists():
        return None
    b = json.loads(jpath.read_text())
    star = T.STARS[key]
    calib = b.get("calibration", {})
    d = np.load(npz)
    data = {}
    for inst, meta in b["spectra"].items():
        if inst not in calib or f"{inst}_w" not in d.files:
            continue
        w, r, sig = d[f"{inst}_w"], d[f"{inst}_r"], d[f"{inst}_sig"]
        ok = np.isfinite(r) & np.isfinite(sig) & (sig > 0)
        data[inst] = (w[ok], r[ok], sig[ok], np.zeros(meta["n"]), np.array([meta["fwhm_kms"]]))
    s_by_blanket = T.synths(star)
    out = dict(key=key, name=star.name, teff=star.teff, logg=star.logg, host=T.host_class(key, star), species={})
    mmix = T.host_mixed_mass(key, star, b["mixed_msun"])
    for sp, (getter, _) in SPECIES.items():
        rows = T.limits(data, s_by_blanket, getter(), GRID, star.dilution)
        vals = [(r_[f"limit_b{calib[r_['instrument']]:g}"], r_) for r_ in rows]
        vals = [(v, r_) for v, r_ in vals if v is not None and np.isfinite(v)]
        thr = threshold(s_by_blanket[1.0], star, sp, VSINI.get(star.name, 0.0))
        rec = dict(threshold=round(thr, 2) if np.isfinite(thr) else None, n_lines=len(rows), lines=rows)
        if vals:
            le, row = min(vals, key=lambda t: t[0])
            rec.update(limit=le, line=f"{row['species']} {row['wl']:.2f}", instrument=row["instrument"],
                       at_floor=bool(le <= GRID[0] + 1e-6), **cost(sp, le, mmix))
            if np.isfinite(thr):
                rec["delta_K"] = round((le - thr) / 10, 3)
        out["species"][sp] = rec
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{key}.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def summary() -> Path:
    rows = []
    for p in sorted(OUT.glob("*.json")):
        o = json.loads(p.read_text())
        row = dict(key=o["key"], name=o["name"], host=o["host"], teff=o["teff"], logg=o["logg"])
        for sp, tag in (("Pm II", "pm"), ("Ra II", "ra")):
            r = o["species"].get(sp, {})
            row.update({f"{tag}_limit": r.get("limit"), f"{tag}_threshold": r.get("threshold"),
                        f"{tag}_delta_K": r.get("delta_K"), f"{tag}_line": r.get("line"),
                        f"{tag}_instrument": r.get("instrument"), f"{tag}_mass_kg": r.get("mass_kg"),
                        f"{tag}_at_floor": r.get("at_floor")})
        row["pm_K"] = o["species"].get("Pm II", {}).get("sagan_K")
        row["ra_uranium_kg"] = o["species"].get("Ra II", {}).get("uranium_kg")
        rows.append(row)
    path = OUT / "summary.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stars", nargs="*")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--shard", default="0/1", help="i/n: run only the stars whose index is i modulo n")
    a = ap.parse_args()
    if a.summary:
        print(summary())
        return
    if hasattr(os, "nice"):
        os.nice(5)
    i, n = (int(x) for x in a.shard.split("/"))
    keys = a.stars or sorted(T.STARS)
    for j, key in enumerate(keys):
        if j % n != i or (not a.redo and not a.stars and (OUT / f"{key}.json").exists()):
            continue
        o = run(key)
        if o is None:
            continue
        msg = "  ".join(f"{sp} <= {r.get('limit', float('nan')):+.1f} (thr {r['threshold']}, dK {r.get('delta_K')}, {r.get('line')}, {r.get('instrument')})"
                        for sp, r in o["species"].items())
        print(f"{key:22s} {o['host']:13s} {msg}", flush=True)


if __name__ == "__main__":
    main()
