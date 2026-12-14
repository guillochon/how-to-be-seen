"""Which spectroscopic surveys cover Tc, Pm and Ra lines strong enough for a beacon search, and at what threshold.

Uses the paper's detection model (beacon/survey.py): LTE equivalent widths in the host's ATLAS9 model, the
equivalent-width error of beacon/detect.py and Z = 5 summed over every covered line. Each survey is described by
its resolving power, its wavelength windows and a typical S/N per pixel; the S/N values are round assumptions for
bright stars in each survey, not survey specifications. Tc I and Tc II use every Kurucz line with log gf >= -1
from levels below 2.5 eV that fall in a survey window (not only the resonance lines), Pm II the Fivet et al. (2007) lines, Ra II the NIST lines.

Writes research/survey_coverage.json and prints, for each host and survey, the threshold log eps of each species,
the inventory it implies and the strongest covered line.

    uv run python scripts/survey_coverage.py
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from beacon import ROOT, atoms, detect, hosts, survey  # noqa: E402

MIN_LOGGF = -1.0


@dataclass
class Survey:
    name: str
    R: float
    windows: list[tuple[float, float]]
    snr: float


SURVEYS = [
    Survey("HARPS, stacked twins (S/N 1000)", 115_000, [(3780, 6910)], 1000.0),
    Survey("HARPS, one star (S/N 300)", 115_000, [(3780, 6910)], 300.0),
    Survey("4MOST HRS", 20_000, [(3926, 4355), (5160, 5730), (6100, 6790)], 100.0),
    Survey("WEAVE HR", 20_000, [(4040, 4650), (5950, 6850)], 100.0),
    Survey("GALAH (HERMES)", 28_000, [(4713, 4903), (5648, 5873), (6478, 6737), (7585, 7887)], 50.0),
    Survey("Gaia-ESO UVES 580", 47_000, [(4760, 5770), (5830, 6840)], 80.0),
    Survey("LAMOST MRS", 7_500, [(4950, 5350), (6300, 6800)], 50.0),
    Survey("APOGEE", 22_500, [(15140, 15810), (15850, 16430), (16470, 16940)], 100.0),
    Survey("Gaia RVS, combined (S/N 100)", 11_500, [(8460, 8700)], 100.0),
    Survey("Gaia RVS, combined (S/N 300)", 11_500, [(8460, 8700)], 300.0),
]

TC1_MAX_ELOW = 20000.0  # cm^-1 (2.5 eV): Tc I lines from higher levels are negligible in these hosts


def in_any_window(wl: float) -> bool:
    return any(a <= wl <= b for sv in SURVEYS for a, b in sv.windows)


def tc1_lines() -> list[atoms.Line]:
    return [ln for ln in atoms.kurucz_lines("gf4300.pos", 43, 0, 3000, 25000)
            if ln.loggf >= MIN_LOGGF and ln.elow <= TC1_MAX_ELOW and in_any_window(ln.wl)]


SPECIES = {
    "Tc I": (tc1_lines, "99Tc", 98.906),
    "Tc II": (lambda: [ln for ln in atoms.kurucz_lines("gf4301.pos", 43, 1, 3000, 25000) if ln.loggf >= MIN_LOGGF],
              "99Tc", 98.906),
    "Pm II": (atoms.pm2_lines, "147Pm", 146.915),
    "Ra II": (atoms.ra2_lines, "226Ra", 226.025),
}


def instrument(sv: Survey, w: tuple[float, float]) -> detect.Instrument:
    return detect.Instrument(sv.name, 1.0, sv.R, 0.05, w[0], w[1])


def significance(c: survey.Curves, sv: Survey, log_eps: float) -> float:
    return float(np.sqrt(sum(survey.significance(c, instrument(sv, w), sv.snr, log_eps) ** 2 for w in sv.windows)))


def threshold(c: survey.Curves, sv: Survey) -> float:
    grid = np.concatenate([np.arange(-5.0, survey.LOG_EPS_GRID[0], 0.25), survey.LOG_EPS_GRID])
    zs = np.array([significance(c, sv, le) for le in grid])
    if not np.any(zs > 0):
        return float("nan")
    if not np.any(zs >= survey.Z_DETECT):
        return float("inf")
    i = int(np.argmax(zs >= survey.Z_DETECT))
    if i == 0:
        return float(grid[0])
    x0, x1, y0, y1 = grid[i - 1], grid[i], np.log10(zs[i - 1]), np.log10(zs[i])
    return float(x0 + (np.log10(survey.Z_DETECT) - y0) * (x1 - x0) / (y1 - y0))


def covered(c: survey.Curves, sv: Survey, log_eps: float) -> list[tuple[float, float]]:
    """(wavelength, single-line significance) of the covered lines, strongest first."""
    out = []
    for ln, ew_row, fw in zip(c.lines, c.ew, c.fwhm_int, strict=True):
        if not any(a <= ln.wl <= b for a, b in sv.windows):
            continue
        sig = detect.sigma_ew(ln.wl, sv.R, sv.snr, detect.observed_fwhm(ln.wl, sv.R, fw, c.host.vsini))
        out.append((round(ln.wl, 2), survey.ew_at(ew_row, log_eps) / sig))
    return sorted(out, key=lambda t: -t[1])


def main():
    survey.SPECIES = {k: v[0] for k, v in SPECIES.items()}
    keep = {"G", "Am", "B"}
    grid = [h for h in hosts.host_grid() if h.key in keep or h.solar]
    out = dict(min_loggf=MIN_LOGGF, surveys=[dict(name=s.name, R=s.R, windows=s.windows, snr=s.snr) for s in SURVEYS],
               hosts={})
    for h in grid:
        curves = survey.build_curves(h)
        rec = {}
        for sv in SURVEYS:
            row = {}
            for sp, (_, _nuc, A) in SPECIES.items():
                le = threshold(curves[sp], sv)
                if not np.isfinite(le):
                    row[sp] = dict(log_eps=le, n_lines=len(covered(curves[sp], sv, 0.0)))
                    continue
                m = hosts.isotope_mass(le, A, h.mmix) / 1e3
                cov = covered(curves[sp], sv, le)
                row[sp] = dict(log_eps=round(le, 2), mass_kg=m, n_lines=len(cov), strongest=cov[:3])
            rec[sv.name] = row
            print(f"{h.label:24s} {sv.name:32s} "
                  + "  ".join(f"{sp} {row[sp]['log_eps']:+.2f}" if np.isfinite(row[sp]["log_eps"])
                              else f"{sp} {'none' if np.isnan(row[sp]['log_eps']) else 'n/d'}" for sp in SPECIES),
                  flush=True)
        out["hosts"][h.label] = rec
    (ROOT / "research" / "survey_coverage.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
