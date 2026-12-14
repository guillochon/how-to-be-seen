"""Summarize the search of scripts/tc_epochs.py: candidates, sensitivity and the limit on artificial comets.

Each night's highest calibrated z (z / kappa, over the search velocities) is compared with the null maxima, the
highest z in windows of the same width at velocities where no cloud is expected, pooled over all nights. p is the
fraction of null maxima at least as high, and N p the number of nights expected to reach it by chance. A night is a
candidate if N p < 1 and its three lines agree (chi2_lines < CHI2_MAX, two degrees of freedom).

The limit: a cloud of column N is seen in every night whose 5-sigma limit n_lim is at most N. A star that releases
clouds toward the Sun at a rate R per year, each lasting T_EFF, would have shown one in an observed night with
probability R T_EFF per night, so the archive expects E(N) = R T_EFF * (number of nights with n_lim <= N) events if
every star had such a beacon. With none seen, the fraction of these stars that have one is below 3 / E (95 per
cent), for the paper's best design (R, T_EFF and N_THR from research/comet_opt.json). A cloud of column x N_THR
costs x times the dopant, so ten times log10(x) in K is added.

Writes research/tc_epochs/summary.json.

    uv run python scripts/tc_epochs_summary.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "tc_epochs"
CHI2_MAX = 13.8  # chi2 with 2 degrees of freedom at p = 0.001
YR = 3.15576e7


def main():
    best = json.loads((ROOT / "research" / "comet_opt.json").read_text())["best"]
    n_thr, t_eff, rate, k0 = best["n_thr"], best["t_eff_s"] / YR, best["events_per_yr"], best["sagan_K"]
    stars, nights, null = [], [], []
    for p in sorted(OUT.glob("*.json")):
        if p.name == "summary.json":
            continue
        r = json.loads(p.read_text())
        if "nights" not in r:
            continue
        stars.append(r)
        for n in r["nights"]:
            n["source_id"] = r["source_id"]
            nights.append(n)
            null.extend(np.asarray(n["null_max"]) / n["kappa"])
    null = np.sort(np.asarray(null))
    zc = np.array([n["z_cal"] for n in nights])
    pval = 1 - np.searchsorted(null, zc) / null.size
    big = len(nights)
    order = np.argsort(-zc)
    top = []
    for i in order[:20]:
        n = nights[i]
        top.append(dict(source_id=n["source_id"], night=n["night"], n_spectra=n["n"], snr=round(n["snr"]),
                        z_cal=round(float(zc[i]), 2), n_p=round(float(pval[i] * big), 2), v_best=n["v_best"],
                        chi2_lines=round(n["chi2_lines"], 1), z_lines=[round(x, 1) for x in n["z_lines"]],
                        candidate=bool(pval[i] * big < 1 and n["chi2_lines"] < CHI2_MAX)))
    nlim = np.array([n["n_lim"] for n in nights])
    limits = []
    for x in (1, 2, 3, 5, 10, 30):
        k = int((nlim <= x * n_thr).sum())
        e = rate * t_eff * k
        limits.append(dict(column_over_thr=x, sagan_K=round(k0 + math.log10(x) / 10, 2), nights=k,
                           expected_events=round(e, 2), fraction_limit_95=round(3 / e, 2) if e > 0 else None))
    per_star = np.array([np.median([n["n_lim"] for n in r["nights"]]) for r in stars])
    out = dict(
        stars=len(stars), nights=big, spectra=int(sum(r["n_spectra"] for r in stars)),
        null_samples=int(null.size),
        null_percentiles={q: round(float(np.percentile(null, q)), 2) for q in (50, 99, 99.9)},
        search_percentiles={q: round(float(np.percentile(zc, q)), 2) for q in (50, 99, 99.9)},
        kappa_median=round(float(np.median([n["kappa"] for n in nights])), 2),
        candidates=[t for t in top if t["candidate"]], top=top,
        n_lim_median=float(np.median(nlim)), n_lim_best=float(nlim.min()),
        n_lim_star_median=float(np.median(per_star)),
        nights_below_thr=int((nlim <= n_thr).sum()),
        design=dict(n_thr=n_thr, t_eff_d=t_eff * 365.25, events_per_yr=rate, sagan_K=k0),
        limits=limits)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "top"}, indent=1))


if __name__ == "__main__":
    main()
