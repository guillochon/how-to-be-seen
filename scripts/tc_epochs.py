"""Search every HARPS night of the repeatedly observed FGK dwarfs for the Tc I lines of an artificial comet.

An artificial comet (paper, Section "gas") is a cloud of neutral 99Tc released at rest on the line of sight. It
absorbs only in the three Tc I resonance lines (4238, 4262, 4297 A), its lines are unresolved at HARPS resolution,
and radiation pressure pushes it toward the observer, so they appear blueshifted from the star by up to tens of
km/s. The best design of research/comet_opt.json stays on the disk for about two days, so one night can show it and
the star's other nights do not.

For each star of research/spectra_epochs/ (the cutouts of scripts/fetch_epochs.py):

1. Every spectrum is put on a common log-wavelength grid and shifted to the star's rest frame. Its radial velocity
   comes from an FFT cross-correlation with the best spectrum, then three least-squares steps against the median of
   the best TEMPLATE_N spectra.
2. The spectra of one night (MJD - 0.5, floored) are averaged with weights S/N^2.
3. Each night is divided by the median of the star's other nights, with a low-order polynomial for the continuum.
   The noise of the ratio is the night's robust scatter times a per-pixel factor, the smoothed scatter of that pixel
   across nights, which includes the mismatch at strong stellar lines.
4. A matched filter for the three lines, each a Gaussian of the instrumental width with an equivalent width
   pi r_e lambda^2 f N (optically thin, ground level only), gives the covered column A = ALPHA N, its error and
   z = A / sigma_A at each trial velocity from VMIN to VMAX, and the same for each line alone.
5. The same filter at velocities where no cloud is expected (NULL) calibrates it: kappa is the spread of z there,
   which the resampled, correlated noise makes larger than 1, and null_max holds the highest z in each window as
   wide as the search, for the false-alarm rate (scripts/tc_epochs_summary.py).

The 5-sigma column limit of a night is N = 5 kappa sigma_A / ALPHA, to compare with the paper's threshold N_THR for
HARPS at S/N 300. With --inject, a cloud of the given column at -20 km/s is put into each night in turn before it is
divided by the others, to check that the pipeline recovers it. Results go to research/tc_epochs/<source_id>.json and
research/tc_epochs/nights.csv, one row per night.

    uv run python scripts/tc_epochs.py [--workers 12] [--stars ID ...] [--inject 4e10]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import median_filter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from specfiles import have, on_disk  # noqa: E402

from beacon import atoms  # noqa: E402

SPEC = ROOT / "research" / "spectra_epochs"
OUT = ROOT / "research" / "tc_epochs"
C = 2.99792458e5  # km/s
R_HARPS = 115000.0
DV = 0.5  # km/s, grid step (HARPS samples about 0.7 km/s)
WMIN, WMAX = 4178.0, 4312.0  # A, inside the cutouts with room for the velocity shifts
VMIN, VMAX, VSTEP = -60.0, 20.0, 0.5  # km/s, trial velocities of the cloud relative to the star
RV_SPAN = 200.0  # km/s, first cross-correlation range
TEMPLATE_N = 200  # spectra in the template used for the radial velocities
ALPHA = 0.4  # covered fraction of the disk (research/comet_opt.json)
N_THR = 3.98e10  # cm^-2, 5 sigma at S/N 300 with HARPS (research/comet_opt.json, n_thr)
MIN_NIGHTS = 4  # other nights needed for a template
PIX_SMOOTH, PIX_FLOOR = 7, 0.7
POLY = 5
G_LOW = 6  # a6S5/2, the ground level of Tc I
E2_MC2 = 2.8179403e-13  # cm, classical electron radius: W = pi r_e lambda^2 N f
LNW = np.arange(np.log(WMIN), np.log(WMAX), DV / C)
WAVE = np.exp(LNW)


def tc_lines():
    ls = [ln for ln in atoms.kurucz_lines("gf4300.pos", 43, 0, 4100, 4400) if ln.elow < 1.0]
    return [(ln.wl, 10**ln.loggf / G_LOW) for ln in ls]


LINES = tc_lines()


def _single(v: float, k: int) -> np.ndarray:
    """Depth per unit covered column of Tc I line k: an instrumental Gaussian of equivalent width pi r_e lambda^2 f."""
    wl, f = LINES[k]
    sig = C / R_HARPS / 2.3548
    w_eq = math.pi * E2_MC2 * (wl * 1e-8) ** 2 * f * 1e8
    x = np.log(WAVE / (wl * (1 + v / C))) * C
    return w_eq * np.exp(-0.5 * (x / sig) ** 2) / (math.sqrt(2 * math.pi) * sig / C * wl)




def line_template(v: float) -> np.ndarray:
    """Depth (1 - F) per unit covered column (cm^-2) for the cloud at velocity v."""
    return sum(_single(v, k) for k in range(len(LINES)))


VGRID = np.arange(VMIN, VMAX + VSTEP / 2, VSTEP)
SEARCH = np.rint(VGRID / DV).astype(int)  # pixel shifts of the search window (VSTEP = DV)
# Velocities where no cloud is expected: the same filter there gives the false-alarm rate with the real noise.
NULL = np.concatenate([np.arange(int(-3000 / DV), int(-150 / DV)), np.arange(int(150 / DV), int(800 / DV))])


def _kernels():
    """For each Tc I line, its pixel on LNW and its depth profile per unit covered column, sampled on +-8 pixels."""
    sig = C / R_HARPS / 2.3548
    out = []
    for wl, f in LINES:
        pos = (math.log(wl) - LNW[0]) / (DV / C)
        base = int(round(pos))
        x = (np.arange(-8, 9) - (pos - base)) * DV
        w_eq = math.pi * E2_MC2 * (wl * 1e-8) ** 2 * f * 1e8
        out.append((base, w_eq * np.exp(-0.5 * (x / sig) ** 2) / (math.sqrt(2 * math.pi) * sig / C * wl)))
    return out


KERNELS = _kernels()


def read(path: Path):
    with fits.open(path, memmap=False) as h:
        p = h[0].header
        w = np.asarray(h[1].data["WAVE"][0], float)
        f = np.asarray(h[1].data["FLUX"][0], float)
        return w, f, float(p.get("SNR") or 0), float(p["MJD-OBS"])


def shift(lnw: np.ndarray, f: np.ndarray, v: float) -> np.ndarray:
    """Flux on LNW in the frame moving at v (km/s): rest = observed / (1 + v/c)."""
    return np.interp(LNW, lnw - np.log1p(v / C), f, left=np.nan, right=np.nan)


def ccf_rv(f: np.ndarray, tmpl: np.ndarray, span: float) -> float:
    """Velocity of f relative to tmpl (both on LNW) from the peak of their FFT cross-correlation, to within DV."""
    a = np.nan_to_num(1 - f / np.nanmedian(f))
    b = np.nan_to_num(1 - tmpl / np.nanmedian(tmpl))
    n = 1 << (2 * a.size - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)), n)
    k = int(span / DV)
    cc = np.concatenate([cc[-k:], cc[:k + 1]])
    i = int(np.argmax(cc))
    off = 0.0
    if 0 < i < cc.size - 1:
        y0, y1, y2 = cc[i - 1:i + 2]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    return float((i - k + off) * DV)


def fine_rv(f: np.ndarray, tmpl: np.ndarray) -> float:
    """Small velocity of f relative to tmpl by least squares on f = s (t - dv t')."""
    t = tmpl / np.nanmedian(tmpl)
    g = f / np.nanmedian(f)
    tp = np.gradient(t) / DV
    m = np.isfinite(t) & np.isfinite(g) & np.isfinite(tp)
    x = np.vstack([t[m], -tp[m]]).T
    s, sdv = np.linalg.lstsq(x, g[m], rcond=None)[0]
    return float(sdv / s)


def robust_sigma(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if x.size else float("nan")


def continuum_ratio(night: np.ndarray, tmpl: np.ndarray) -> np.ndarray:
    """night / tmpl - 1, with a robust polynomial in wavelength removed."""
    r = night / tmpl
    x = (LNW - LNW.mean()) / np.ptp(LNW)
    m = np.isfinite(r)
    for _ in range(3):
        c = np.polyfit(x[m], r[m], POLY)
        fit = np.polyval(c, x)
        res = r / fit - 1
        s = robust_sigma(res[m])
        m = np.isfinite(res) & (np.abs(res) < 4 * s)
    return r / fit - 1


def line_filter(res: np.ndarray, sig: np.ndarray, shifts: np.ndarray):
    """Matched-filter sums for each Tc I line at the given pixel shifts: num (sum t d w) and den (sum t^2 w).

    res is F/F_tmpl - 1 (absorption < 0). The covered column from line l is num/den, with error den**-0.5.
    """
    w = np.where(np.isfinite(res) & np.isfinite(sig) & (sig > 0), 1 / sig**2, 0.0)
    y = np.where(w > 0, -res, 0.0) * w
    num = np.full((len(KERNELS), shifts.size), np.nan)
    den = np.full_like(num, np.nan)
    for i, (base, k) in enumerate(KERNELS):
        cn, cd = np.correlate(y, k, "same"), np.correlate(w, k**2, "same")
        j = base + shifts
        ok = (j >= 8) & (j < LNW.size - 8)
        num[i, ok], den[i, ok] = cn[j[ok]], cd[j[ok]]
    return num, den


def combine(num, den):
    """Covered column, its error and z of the three lines together."""
    n, d = num.sum(axis=0), den.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return n / d, 1 / np.sqrt(d), n / np.sqrt(d)


def run_star(sid: str, inject: float = 0.0, inject_v: float = -20.0) -> dict | None:
    d = SPEC / sid
    idx = d / "index.csv"
    if not idx.exists():
        return None
    rows = list(csv.DictReader(idx.open(encoding="utf-8")))
    spec = []
    for r in rows:
        p = on_disk(d / (r["dp_id"].replace(":", "_") + ".fits"))
        if have(p):
            try:
                w, f, snr, mjd = read(p)
            except (OSError, KeyError, TypeError, ValueError):
                continue
            ok = np.isfinite(f) & (f > 0)
            if ok.sum() < 0.8 * f.size or snr <= 0:
                continue
            spec.append(dict(lnw=np.log(w[ok]), f=f[ok], snr=snr, mjd=mjd, dp_id=r["dp_id"]))
    if len(spec) < MIN_NIGHTS + 1:
        return None
    # Radial velocities relative to the best spectrum: cross-correlation over a wide range, then three
    # least-squares steps against the median of the best TEMPLATE_N spectra.
    best = max(spec, key=lambda s: s["snr"])
    ref = shift(best["lnw"], best["f"], 0.0)
    for s in spec:
        s["rv"] = ccf_rv(shift(s["lnw"], s["f"], 0.0), ref, RV_SPAN)
    top = sorted(spec, key=lambda s: -s["snr"])[:TEMPLATE_N]
    for _ in range(3):
        tm = np.nanmedian([(lambda g: g / np.nanmedian(g))(shift(s["lnw"], s["f"], s["rv"])) for s in top], axis=0)
        for s in spec:
            s["rv"] += fine_rv(shift(s["lnw"], s["f"], s["rv"]), tm)
    rv0 = float(np.median([s["rv"] for s in spec]))
    # Nightly co-adds in the star's frame.
    nights: dict[int, list] = {}
    for s in spec:
        nights.setdefault(math.floor(s["mjd"] - 0.5), []).append(s)
    keys = sorted(nights)
    if len(keys) < MIN_NIGHTS + 1:
        return None
    co, info = [], []
    for k in keys:
        ss = nights[k]
        stack, wsum = np.zeros(LNW.size), np.zeros(LNW.size)
        for s in ss:
            g = shift(s["lnw"], s["f"], s["rv"])
            g = g / np.nanmedian(g)
            m = np.isfinite(g)
            stack[m] += s["snr"] ** 2 * g[m]
            wsum[m] += s["snr"] ** 2
        with np.errstate(invalid="ignore", divide="ignore"):
            co.append(np.where(wsum > 0, stack / wsum, np.nan))
        rvs = [s["rv"] for s in ss]
        info.append(dict(night=k, mjd=float(np.mean([s["mjd"] for s in ss])), n=len(ss),
                         snr=float(math.sqrt(sum(s["snr"] ** 2 for s in ss))), rv=float(np.mean(rvs))))
    co = np.array(co)
    # Each night against the median of the others.
    res = np.full_like(co, np.nan)
    for i in range(len(keys)):
        others = np.delete(co, i, axis=0)
        res[i] = continuum_ratio(co[i], np.nanmedian(others, axis=0))
    s_night = np.array([robust_sigma(r) for r in res])
    if inject > 0:  # a cloud in each night in turn, against the template of the uninjected others
        dip = 1 - ALPHA * inject * line_template(inject_v)
        res_inj = np.array([continuum_ratio(co[i] * dip, np.nanmedian(np.delete(co, i, axis=0), axis=0))
                            for i in range(len(keys))])
    scaled = res / s_night[:, None]
    pix = 1.4826 * np.nanmedian(np.abs(scaled - np.nanmedian(scaled, axis=0)), axis=0)
    # Smooth the per-pixel factor over PIX_SMOOTH pixels, since few nights estimate it poorly; floor it at PIX_FLOOR.
    pix = median_filter(np.where(np.isfinite(pix), pix, 10.0), size=PIX_SMOOTH)
    pix = np.maximum(pix, PIX_FLOOR)
    nblk = SEARCH.size
    out = []
    for i, nf in enumerate(info):
        sig = s_night[i] * pix
        num, den = line_filter(res_inj[i] if inject > 0 else res[i], sig, SEARCH)
        a, s, z = combine(num, den)
        j = int(np.nanargmax(z)) if np.any(np.isfinite(z)) else 0
        zl = num[:, j] / np.sqrt(den[:, j])
        al = num[:, j] / den[:, j]
        chi2 = float(np.nansum((al - a[j]) ** 2 * den[:, j]))
        _, _, zn = combine(*line_filter(res[i], sig, NULL))
        kappa = robust_sigma(zn)  # the noise model's error: z at the null velocities should have unit spread
        zn = zn[: zn.size // nblk * nblk].reshape(-1, nblk)
        zn = zn[np.all(np.isfinite(zn), axis=1)].max(axis=1)
        nf.update(sigma_noise=float(s_night[i]), z_max=float(z[j]), v_best=float(VGRID[j]),
                  a_best=float(a[j]), sigma_a=float(np.nanmedian(s)), kappa=kappa, z_cal=float(z[j] / kappa),
                  n_lim=float(5 * kappa * np.nanmedian(s) / ALPHA),
                  chi2_lines=chi2, z_lines=[float(x) for x in zl],
                  null_max=[round(float(x), 2) for x in zn])
        if inject > 0:
            jv = int(np.argmin(np.abs(VGRID - inject_v)))
            nf.update(z_inj=float(z[jv]), a_inj=float(a[jv]))
        out.append(nf)
    return dict(source_id=sid, n_spectra=len(spec), n_nights=len(keys), rv=rv0,
                rv_scatter=float(np.std([s["rv"] for s in spec])), nights=out)


def work(args):
    sid, inject = args
    try:
        return run_star(sid, inject)
    except Exception as e:  # noqa: BLE001 - one bad star must not stop the run
        return dict(source_id=sid, error=repr(e))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stars", nargs="*")
    ap.add_argument("--inject", type=float, default=0.0, help="inject a cloud of this column (cm^-2) at -20 km/s")
    a = ap.parse_args()
    teff = {r["source_id"]: r for r in csv.DictReader(
        (ROOT / "research" / "observations" / "eso_fgk_dwarfs.csv").open(encoding="utf-8"))}
    sids = a.stars or sorted(p.name for p in SPEC.iterdir() if p.is_dir())
    out = OUT / ("inject" if a.inject else "")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(work, [(s, a.inject) for s in sids])):
            if r is None:
                continue
            (out / f"{r['source_id']}.json").write_text(json.dumps(r, indent=1))
            if "error" in r:
                print(f"{k + 1:4d} {r['source_id']} error {r['error']}", flush=True)
                continue
            t = teff.get(r["source_id"], {})
            for nf in r["nights"]:
                rows.append(dict(source_id=r["source_id"], teff=t.get("teff", ""), **{
                    k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in nf.items() if k2 not in ("z_lines", "null_max")},
                    z_4238=round(nf["z_lines"][0], 2), z_4262=round(nf["z_lines"][1], 2),
                    z_4297=round(nf["z_lines"][2], 2)))
            zm = max(nf["z_max"] for nf in r["nights"])
            print(f"{k + 1:4d}/{len(sids)} {r['source_id']} {r['n_nights']:4d} nights, z_max {zm:5.2f}", flush=True)
    if rows:
        with (out / "nights.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
