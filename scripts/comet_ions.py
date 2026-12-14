"""Ionization of the dopant in a doped exocomet, and the doped-comet costs once it is included.

Section `gas` of the paper assumes that the dopant of a doped comet is singly ionized, like Fe and Ca, so that every
atom absorbs in the lines of the first ion. Vrignaud et al. (2025) measure the ionization of beta Pic exocomets:
about half of Fe is Fe II (the rest Fe III) and only about 4 percent of Ca is Ca II. Neutrals are negligible
(photoionization). They fit the abundances of all their species with Saha's equation and find T = 12,200 +/- 300 K,
varying from 10,800 to 14,900 K between comets. Their equivalent electron density, log n_e = 21.33, puts nearly
all of every element in the first ion if it is in cm^-3, as their equation implies. Read as m^-3 it gives Fe II/Fe
0.84 and Ca II/Ca 0.10 with our partition functions, less ionized than their direct estimates. Here n_e is
therefore refitted to the direct estimates, and their published fit (as m^-3) is kept as the less-ionized bound.

At each temperature in T_GRID, the equivalent n_e is the least-squares fit of Saha's equation from the first ion
up, n(X^(i+1)+) / n(X^i+) = 2 / (n_e Lambda^3) U_(i+1) / U_i exp(-chi_i / kT), to log10(Fe III / Fe II) = 0 and
log10(Ca III / Ca II) = log10(0.96 / 0.04). The two measurements and one parameter also test the fit. With that n_e,
the same equation gives the fraction of Tc, Pm and Ra in their first ions, F_ION.

The doped-comet thresholds (Table `comet`) and costs (Table `comet_design`) of scripts/comet.py are columns and
masses of the first ion. Here each becomes a column and mass of the element, divided by F_ION at T_REF, and the cost
is recomputed with scripts/comet.py's own design loop. Writes research/comet_ions.json; the paper's tables are not
touched.

    uv run python scripts/comet_ions.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comet as C  # noqa: E402  (scripts/comet.py)

from beacon import ROOT, atoms, detect, hosts  # noqa: E402
from beacon import comet as BC  # noqa: E402
from beacon.const import YR  # noqa: E402

H, ME, KB, EV = 6.62607015e-27, 9.1093837015e-28, 1.380649e-16, 1.602176634e-12
FE_II_FRAC, CA_II_FRAC = 0.5, 0.04  # Vrignaud et al. (2025), Sect. 5.4.1
T_GRID = (10800.0, 12200.0, 14900.0)  # K: their fitted value and the range between comets
T_REF = 12200.0
PUBLISHED_LOG_NE_CGS = 21.33 - 6.0  # their log n_e, if in m^-3
# Statistical weights of the ground levels, for ions without a partition function in beacon/atoms: Ca III ([Ar], 1S0),
# Ca IV (2P3/2), Fe IV (6S5/2), Tc IV (5D0), Pm IV (4I9/2), Ra IV (2P3/2). Only Ca III matters; the fourth ions hold
# less than 1e-3 of any element here.
GROUND = {(20, 2): 1.0, (20, 3): 4.0, (26, 3): 6.0, (43, 3): 1.0, (61, 3): 10.0, (88, 3): 4.0}
ELEMENTS = (26, 20, 43, 61, 88)
DOPANT_Z = {"Tc II": 43, "Pm II": 61, "Ra II": 88}


def u(z: int, ion: int, t: float) -> float:
    try:
        return float(atoms.partition(z, ion, np.array([t]))[0])
    except (KeyError, IndexError):
        return GROUND[(z, ion)]


def stages(z: int, t: float, log_ne: float) -> np.ndarray:
    """Fractions of element z in its first, second and third ions."""
    lam3 = (H / math.sqrt(2 * math.pi * ME * KB * t)) ** 3
    n = [1.0]
    for i in (1, 2):
        n.append(n[-1] * 2 / (10**log_ne * lam3) * u(z, i + 1, t) / u(z, i, t)
                 * math.exp(-atoms.IONIZATION[z][i] * EV / (KB * t)))
    n = np.array(n)
    return n / n.sum()


def fit_ne(t: float) -> tuple[float, dict]:
    """log n_e that best fits Fe III/Fe II and Ca III/Ca II at t, and the residuals (dex) of the two."""
    target = {26: math.log10((1 - FE_II_FRAC) / FE_II_FRAC), 20: math.log10((1 - CA_II_FRAC) / CA_II_FRAC)}
    # log(III/II) = c_z - log n_e, so the least-squares log n_e is the mean of c_z - target_z.
    lam3 = (H / math.sqrt(2 * math.pi * ME * KB * t)) ** 3
    c = {z: math.log10(2 / lam3 * u(z, 2, t) / u(z, 1, t)) - atoms.IONIZATION[z][1] * EV / (KB * t) / math.log(10)
         for z in target}
    log_ne = float(np.mean([c[z] - target[z] for z in target]))
    return log_ne, {atoms.NAME[z]: c[z] - log_ne - target[z] for z in target}


def ion_fractions(t: float = T_REF) -> dict:
    log_ne, resid = fit_ne(t)
    return dict(T=t, log_ne=log_ne, residual_dex=resid,
                first_ion={atoms.NAME[z]: float(stages(z, t, log_ne)[0]) for z in ELEMENTS})


def designs(frac: dict) -> dict:
    """scripts/comet.py's design loop with each dopant's mass divided by its first-ion fraction."""
    sp, inst = BC.species(), {i.name: i for i in detect.INSTRUMENTS}
    am = dict(m=1.8, r=C.radius(BC.T_EXC), t=BC.T_EXC)
    scen = [("beta Pic-like", BC.DELTA_V, None), ("timed release", BC.DELTA_V, 1.0), ("timed, narrow", 3.0, 1.0)]
    out = {}
    for sname, dv, eta_set in scen:
        tim = BC.event_timing(am["m"], am["r"], C.Q_RSTAR, C.RSUB_RSTAR)
        eta = tim["eta_nat"] if eta_set is None else eta_set
        for name, iname, route in C.DOPANTS:
            s, f = sp[name], frac[DOPANT_Z[name]]
            cadence = BC.SPECTRA_PER_YR_SPACE if inst[iname].space else BC.SPECTRA_PER_YR
            f_events = BC.event_rate(tim["t_transit_s"], cadence)
            n = BC.threshold(s, inst[iname], C.SNR, dv_kms=dv, t_exc=am["t"])
            m_yr = BC.column_mass(n, s.mass, am["r"]) / eta * f_events / f
            rec = dict(first_ion_fraction=f, n_thr_ion=n, n_thr_element=n / f, mass_per_yr_g=m_yr)
            if route is None:
                rec["uranium_per_yr_kg"] = m_yr * hosts.uranium_per_radium() / 1e3
            else:
                nuc = hosts.ROUTES[route][0]
                p = hosts.production_energy(m_yr * hosts.NUCLIDES[nuc]["A"] / s.mass, route) / YR / 1e7
                rec.update(power_W=p, sagan_K=(math.log10(p) - 6) / 10)
            out[f"{sname}|{name}"] = rec
    return out


def main():
    grid = {f"{t:.0f}": ion_fractions(t) for t in T_GRID}
    for k, g in grid.items():
        print(f"T = {k} K: log n_e = {g['log_ne']:.2f}, residuals " +
              ", ".join(f"{e} {v:+.2f}" for e, v in g["residual_dex"].items()) + "; first ion " +
              ", ".join(f"{e} {v:.3f}" for e, v in g["first_ion"].items()))
    ref = grid[f"{T_REF:.0f}"]["first_ion"]
    frac = {z: ref[atoms.NAME[z]] for z in DOPANT_Z.values()}
    paper = json.loads((ROOT / "research" / "comet.json").read_text())["design"]["rows"]
    rows = designs(frac)
    for k, r in rows.items():
        old = paper[k]
        if "sagan_K" in r:
            r["paper_sagan_K"] = old["sagan_K"]
            print(f"{k:28s} f = {r['first_ion_fraction']:.3f}  K {old['sagan_K']:.2f} -> {r['sagan_K']:.2f}")
        else:
            r["paper_uranium_per_yr_kg"] = old["uranium_per_yr_g"] / 1e3
            print(f"{k:28s} f = {r['first_ion_fraction']:.3f}  U {old['uranium_per_yr_g'] / 1e3:.2e} -> "
                  f"{r['uranium_per_yr_kg']:.2e} kg/yr")
    # Their published fit, reading log n_e = 21.33 as m^-3 (15.33 in cm^-3). With our partition functions it gives
    # less ionization than their direct estimates, so it bounds the first-ion fractions from above.
    pub = {atoms.NAME[z]: float(stages(z, T_REF, PUBLISHED_LOG_NE_CGS)[0]) for z in ELEMENTS}
    print("published fit (n_e read as m^-3): " + ", ".join(f"{e} {v:.3f}" for e, v in pub.items()))
    out = dict(source="Vrignaud et al. (2025): Fe II/Fe 0.5, Ca II/Ca 0.04, Saha T 12,200 K (10,800-14,900)",
               grid=grid, t_ref=T_REF, published_fit=dict(T=T_REF, log_ne_cgs=PUBLISHED_LOG_NE_CGS, first_ion=pub),
               designs=rows)
    (ROOT / "research" / "comet_ions.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
