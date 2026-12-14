"""Limits from the HARPS epoch search on artificial comets released far from the star, which last about two months.

scripts/tc_epochs_summary.py limits the paper's best design (research/comet_opt.json "best": a cloud of neutral
99Tc released at rest at 0.2 AU, which photoionization ends after 1.8 d). A cloud released at rest farther out
lives longer: at 3 AU and beyond it lasts until it spreads sideways off the disk, about two months, for the same
column threshold and almost the same cost (the "At rest" rows of research/comet_opt.json). Such an event covers many
nights of a star, so the nights that catch it are no longer independent. This script counts them correctly.

For each design:
1. The cloud starts at rest at r0 and radiation pressure (beta from research/comet_opt.json) drives it toward the
   observer. Its velocity relative to the star grows from 0 to sqrt(G M (beta - 1) / r0) when it leaves the disk.
   The epoch search looks from VMIN_SEARCH to +20 km/s, so the cloud is visible for t_vis, the smaller of its
   lifetime t_eff and the time it takes to reach VMIN_SEARCH.
2. For each star (research/tc_epochs/nights.csv), a release at time t0 shows if some night between t0 and t0 + t_vis
   has a 5-sigma limit n_lim at or below the cloud's column, and if fewer than half of the star's other nights fall
   in that interval. The search divides each night by the median of the star's other nights, so a cloud present in
   most of them would cancel. The set of such t0, on a grid of step DT, has length L.
3. Releases toward the Sun at rate R per year give E = R * sum(L) expected events over the stars. With none seen,
   fewer than 3 / E of the stars release such clouds toward the Sun (95 percent).
A cloud of x times the threshold column costs x times the dopant, so ten times log10(x) in K is added.

A cloud kept on the disk continuously (the "on" costs of research/comet_opt.json) is in every night of its star
and cancels in the division by the median, so this search does not test it.

Writes research/tc_epochs/far.json.

    uv run python scripts/tc_epochs_far.py
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "tc_epochs"
YR_D = 365.25
G, MSUN, AU = 6.674e-8, 1.989e33, 1.495978707e13
VMIN_SEARCH = 60.0  # km/s, the largest blueshift searched (scripts/tc_epochs.py VMIN)
DT = 0.1  # d, grid of release times
DESIGNS = ("best", "At rest, 1 AU", "At rest, 3 AU", "At rest, 10 AU")  # best: the design of tc_epochs_summary.py
FACTORS = (1, 2, 3, 5, 10, 30)


def motion(r0_au: float, beta: float, t_end_d: float):
    """Velocity (km/s) toward the observer against time (d) for a cloud released at rest at r0, until t_end or
    until its distance doubles (it leaves the disk). Integrated in r: t(r) = integral dr / v(r)."""
    gm = G * MSUN * (beta - 1)
    r0 = r0_au * AU
    y = np.linspace(1, 2, 20001)[1:]
    v = np.sqrt(2 * gm / r0 * (1 - 1 / y))  # cm/s
    # Analytic t(y) for outward motion from rest (beacon/comet.py residence_time).
    t = np.sqrt(r0**3 / (2 * gm)) * (np.sqrt(y * (y - 1)) + np.log(np.sqrt(y) + np.sqrt(y - 1))) / 86400
    keep = t <= t_end_d
    return t[keep], v[keep] / 1e5


def coverage(mjd: np.ndarray, sens: np.ndarray, t_vis: float) -> float:
    """Length (d) of the release times whose event, lasting t_vis, falls on a sensitive night with a clean template."""
    if not sens.any():
        return 0.0
    n = len(mjd)
    t0 = np.arange(mjd[sens].min() - t_vis, mjd[sens].max() + DT, DT)
    lo = np.searchsorted(mjd, t0, side="left")
    hi = np.searchsorted(mjd, t0 + t_vis, side="right")
    csum = np.concatenate([[0], np.cumsum(sens)])
    has_sens = (csum[hi] - csum[lo]) > 0
    clean = (hi - lo) < (n - 1) / 2  # the night's template is the median of the other n - 1 nights
    return float(np.sum(has_sens & clean) * DT)


def main():
    opt = json.loads((ROOT / "research" / "comet_opt.json").read_text())
    nights = defaultdict(list)
    for r in csv.DictReader((OUT / "nights.csv").open(encoding="utf-8")):
        nights[r["source_id"]].append((float(r["mjd"]), float(r["n_lim"])))
    stars = {k: np.array(sorted(v)) for k, v in nights.items()}
    out = dict(stars=len(stars), nights=int(sum(len(v) for v in stars.values())), vmin_search=VMIN_SEARCH, designs={})
    for name in DESIGNS:
        d = opt["best"] if name == "best" else opt["rows"][name]
        beta = opt["beta"][f"{d['t_exc']:.1f}"]
        t_eff = d["t_eff_s"] / 86400
        t, v = motion(d["r_au"], beta, t_eff)
        t_vel = float(t[np.searchsorted(v, VMIN_SEARCH)]) if v[-1] > VMIN_SEARCH else t_eff
        t_vis = min(t_eff, t_vel)
        rate, n_thr, k0 = d["events_per_yr"], d["n_thr"], d["sagan_K"]
        rec = dict(r_au=d["r_au"], beta=beta, t_eff_d=t_eff, v_exit_kms=float(v[-1]), t_vis_d=t_vis,
                   drift_kms_per_d_start=float(v[1] / t[1]), events_per_yr=rate, n_thr=n_thr, sagan_K=k0,
                   sagan_K_on=d["sagan_K_on"], limits=[])
        for x in FACTORS:
            ln = 0.0
            naive = 0
            for arr in stars.values():
                sens = arr[:, 1] <= x * n_thr
                ln += coverage(arr[:, 0], sens, t_vis)
                naive += int(sens.sum())
            e = rate * ln / YR_D
            rec["limits"].append(dict(column_over_thr=x, sagan_K=round(k0 + math.log10(x) / 10, 3),
                                      coverage_star_yr=round(ln / YR_D, 2), expected_events=round(e, 2),
                                      expected_if_independent=round(rate * t_vis / YR_D * naive, 2),
                                      fraction_limit_95=round(3 / e, 3) if e > 0 else None))
        out["designs"][name] = rec
        print(f"{name}: t_eff {t_eff:.1f} d, v_exit {v[-1]:.0f} km/s, visible {t_vis:.1f} d, "
              f"rate {rate:.4f}/yr, K {k0:.3f} (kept on {d['sagan_K_on']:.3f})")
        for lim in rec["limits"]:
            print(f"   x{lim['column_over_thr']:<3d} K {lim['sagan_K']:.2f}  coverage {lim['coverage_star_yr']:7.1f} star-yr  "
                  f"E {lim['expected_events']:6.2f} (independent nights {lim['expected_if_independent']:6.2f})  "
                  f"fraction < {lim['fraction_limit_95']}")
    (OUT / "far.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
