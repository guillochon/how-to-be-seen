"""Ra II at the velocities of the Ca II exocomets of beta Pic, in its HARPS spectra.

Section `search` of the paper proposes that doped natural comets be sought in the HARPS spectra of beta Pic as Ra II
absorption at the velocities of the known Ca II exocomet features. Ra II has the structure of Ca II, with resonance
lines at 3814 and 4682 A. This script does that search with the spectra of scripts/fetch_betapic.py.

Stage 1 (--extract) reads every spectrum, cuts velocity windows of +/- VWIN km/s around Ca II K and H and the two
Ra II lines (in the star's frame, systemic velocity V_SYS), normalizes each window by its median, and co-adds the
spectra of each night with inverse-variance weights. It writes research/betapic_ra/nights.npz.

Stage 2 (default) analyses the nightly windows:
1. The reference spectrum of each window is, at each velocity, a high percentile (REF_PCT) of the nightly fluxes:
   exocomet absorption only lowers the flux, as in Kiefer et al. (2014) and Hoeijmakers et al. (2025). Each night is
   divided by it and by a straight line fitted outside the exocomet range (VCOM).
2. The depth d(v) = 1 - ratio of Ca II K in each night, smoothed over SMOOTH km/s, marks the exocomet features:
   velocities in VCOM, more than V_DISK from the disk line, where K is absorbed at more than Z_FEAT sigma and H at more
   than Z_FEAT_H sigma. A night has an exocomet if these cover at least MIN_WIDTH km/s.
3. If Ra II is optically thin and mixed with Ca II, its depth follows the K depth: d_Ra(v) = s d_K(v). A weighted
   least-squares fit gives s and its error in each Ra II line and both together. The same fit with the Ra II windows
   shifted by VNULL km/s calibrates the noise (kappa). Ca II H, fitted the same way, is a check: it should give
   s = 0.5 (thin) to 1 (saturated).
4. N(Ra II)/N(Ca II) = s (f lambda)_K / (f lambda)_Ra. Where K is saturated this overestimates the ratio, so the
   limits are conservative. The Ra II column is N = integral(d_Ra dv) / (ALPHA * LINE_CROSS * f * lambda), with the
   covering factor ALPHA of the paper's comet model (beacon/comet.py), which sets the paper's threshold.
5. Each night also gets the limit on a Ra II comet like the paper's (a box of width comet.DELTA_V centred at V_BOX)
   whether or not Ca II shows one, for comparison with the paper's threshold for HARPS at S/N 300.
Limits are 3 sigma, calibrated with kappa. Writes research/betapic_ra/nights.csv and summary.json.

    uv run python scripts/betapic_ra.py --extract [--workers 8]
    uv run python scripts/betapic_ra.py
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comet_ions  # noqa: E402
from specfiles import plain, spectra_in  # noqa: E402
from tc_limits import read_eso  # noqa: E402

from beacon import atoms, comet, detect  # noqa: E402
from beacon.const import LINE_CROSS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "research" / "spectra_twins" / "betapic"
OUT = ROOT / "research" / "betapic_ra"
C = 2.99792458e5
V_SYS = 20.18  # km/s, Kiefer et al. (2019) via Hoeijmakers et al. (2025)
VWIN = 1000.0
DV = 1.0
V = np.arange(-VWIN, VWIN + DV / 2, DV)
CA = [ln for ln in atoms.ion_lines("gf2001.all", 20, -1.0) if 3930 < ln.wl < 3970]  # K, H
RA = [ln for ln in atoms.ra2_lines() if 3800 < ln.wl < 4700]  # 3814, 4682
LINES = {"CaK": CA[0], "CaH": CA[1], "Ra3814": RA[0], "Ra4682": RA[1]}
REF_PCT = 80.0
RA_PCT = 50.0  # Ra II: no common absorption is expected, so the median sets the zero point
VCOM = (-100.0, 300.0)  # km/s: exocomet velocities searched, left out of the continuum fit
V_DISK = 12.0
SMOOTH = 5.0
Z_FEAT, Z_FEAT_H = 4.0, 2.0
MIN_WIDTH = 5.0
VNULL = np.concatenate([np.arange(-700.0, -300.0, 25.0), np.arange(450.0, 700.0, 25.0)])
V_FE1 = (3815.840 / 3814.4219 - 1) * C  # Fe I 3815.84, which exocomets also absorb, in the Ra II 3814 window
V_BOX = 26.0  # km/s: centre of the 1997 December 6 comet, +12 to +40 km/s
NSIG = 3.0
CA_OVER_FE = 5.8e-3  # mean Ca II/Fe II in beta Pic exocomets (Vrignaud et al. 2025)


def fl(ln) -> float:
    return 10**ln.loggf * ln.wl  # f lambda up to the statistical weight of the lower level (2 for both ions)


def extract_one(path: str):
    try:
        w, f, e = read_eso(Path(path))
    except Exception:
        return None
    out = np.full((len(LINES), 2, len(V)), np.nan)
    for i, ln in enumerate(LINES.values()):
        x = ln.wl * (1 + (V + V_SYS) / C)
        if x[0] < w[0] or x[-1] > w[-1]:
            continue
        fi, ei = np.interp(x, w, f), np.interp(x, w, e)
        norm = np.nanmedian(fi)
        if not norm > 0:
            continue
        out[i] = fi / norm, ei / norm
    return out


def extract(workers: int):
    rows = list(csv.DictReader((DATA / "harps.csv").open(encoding="utf-8")))
    files = {r["dp_id"]: r for r in rows}
    paths = spectra_in(DATA / "harps", "*.fits")
    key = lambda p: plain(p).stem.replace("_", ":")  # noqa: E731
    by_night = defaultdict(list)
    for p in paths:
        r = files.get(key(p))
        if r:
            by_night[int(r["night"])].append(str(p))
    nights = sorted(by_night)
    flux = np.full((len(nights), len(LINES), len(V)), np.nan)
    err = np.full_like(flux, np.nan)
    nspec = np.zeros(len(nights), int)
    with ProcessPoolExecutor(workers) as ex:
        for j, n in enumerate(nights):
            res = [r for r in ex.map(extract_one, by_night[n]) if r is not None]
            if not res:
                continue
            a = np.array(res)  # spectrum, line, (f, e), v
            wgt = 1 / a[:, :, 1] ** 2
            wgt[~np.isfinite(wgt)] = 0
            sw = wgt.sum(0)
            with np.errstate(invalid="ignore", divide="ignore"):
                flux[j] = np.nansum(np.nan_to_num(a[:, :, 0]) * wgt, 0) / sw
                err[j] = 1 / np.sqrt(sw)
            nspec[j] = len(res)
            print(f"night {n}: {len(res)} spectra", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "nights.npz", nights=np.array(nights), nspec=nspec, v=V, flux=flux, err=err,
                        lines=np.array(list(LINES)))


def smooth(y, width_kms):
    n = max(int(round(width_kms / DV)), 1)
    k = np.ones(n) / n
    return np.convolve(np.nan_to_num(y), k, mode="same")


def normalize(flux, err, pct=REF_PCT, skip=None):
    """Ratio of each night to the reference (percentile pct of the nights at each velocity, leaving out the nights
    and velocities where skip is True), flattened by a straight line outside VCOM."""
    ref = np.nanpercentile(flux if skip is None else np.where(skip, np.nan, flux), pct, axis=0)
    q, s = flux / ref, err / ref
    cont = (V < VCOM[0]) | (V > VCOM[1])
    for j in range(len(q)):
        m = cont & np.isfinite(q[j])
        if m.sum() < 100:
            q[j] = np.nan
            continue
        c = np.polyfit(V[m], q[j][m], 1)
        line = np.polyval(c, V)
        q[j], s[j] = q[j] / line, s[j] / line
    # Scale the errors to the scatter outside VCOM (the reference adds noise, and the header S/N is approximate).
    for j in range(len(q)):
        m = cont & np.isfinite(q[j])
        if m.sum() > 100:
            s[j] *= 1.4826 * np.median(np.abs(q[j][m] - np.median(q[j][m]))) / np.median(s[j][m])
    return 1 - q, s


def fit(d, s, t, mask, extra=()):
    """Least-squares scale of template t in depth d (errors s) over mask, fitted jointly with the templates in
    extra (lines of other species): (scale of t, its error)."""
    m = mask & np.isfinite(d) & np.isfinite(s) & (s > 0)
    if m.sum() < 3:
        return math.nan, math.nan
    a = np.array([t[m]] + [np.nan_to_num(x[m]) for x in extra]).T / s[m, None]
    cov = np.linalg.pinv(a.T @ a)
    p = cov @ (a.T @ (d[m] / s[m]))
    return float(p[0]), float(math.sqrt(cov[0, 0]))


def templates(nm, t, mask):
    """Jointly fitted lines of other species in the window of Ra II line nm, and the mask that covers them."""
    if nm != "Ra3814":
        return (), mask
    fe = shift(t, -V_FE1)
    return (fe,), mask | (shift(mask.astype(float), -V_FE1) > 0.5)


def shift(y, dv):
    return np.interp(V, V - dv, y, left=np.nan, right=np.nan)


def column(depth_integral_kms, ln, alpha=comet.ALPHA):
    return depth_integral_kms * 1e5 / (alpha * LINE_CROSS * 10**ln.loggf * ln.wl * 1e-8)


def features(dk, sk, dh, sh):
    ksm, hsm = smooth(dk, SMOOTH), smooth(dh, SMOOTH)
    nsm = math.sqrt(max(int(round(SMOOTH / DV)), 1))
    return ((V > VCOM[0]) & (V < VCOM[1]) & (np.abs(V) > V_DISK)
            & (ksm > Z_FEAT * sk / nsm) & (hsm > Z_FEAT_H * sh / nsm))


def analyse(inject: float = 0.0):
    """inject: put Ra II into the nightly fluxes at this N(Ra II)/N(Ca II), following each night's K features,
    before the reference is built, and report what the analysis recovers."""
    z = np.load(OUT / "nights.npz")
    nights, nspec, flux, err = z["nights"], z["nspec"], z["flux"].copy(), z["err"]
    names = list(z["lines"])
    D, S = {}, {}
    for nm in ("CaK", "CaH"):
        i = names.index(nm)
        D[nm], S[nm] = normalize(flux[:, i], err[:, i])
    feats = np.array([features(D["CaK"][j], S["CaK"][j], D["CaH"][j], S["CaH"][j]) for j in range(len(nights))])
    if inject:
        for j in range(len(nights)):
            tk = np.where(feats[j], np.clip(D["CaK"][j], 0, None), 0.0)
            for nm in ("Ra4682", "Ra3814"):
                flux[j, names.index(nm)] *= 1 - inject * fl(LINES[nm]) / fl(LINES["CaK"]) * tk
    # The Ra II reference at each velocity uses only the nights without a Ca II comet there (and, at 3814, without
    # one at the velocity of Fe I 3815.84), so that Ra II following the comets would not enter it.
    skip = {"Ra4682": feats, "Ra3814": feats | (np.array([shift(f.astype(float), -V_FE1) for f in feats]) > 0.5)}
    for nm in ("Ra4682", "Ra3814"):
        i = names.index(nm)
        D[nm], S[nm] = normalize(flux[:, i], err[:, i], RA_PCT, skip[nm])
    rows, null = [], defaultdict(list)
    box = (np.abs(V - V_BOX) <= comet.DELTA_V / 2).astype(float)
    for j, n in enumerate(nights):
        dk, sk = D["CaK"][j], S["CaK"][j]
        dh, sh = D["CaH"][j], S["CaH"][j]
        if not np.isfinite(dk).any():
            continue
        feat = features(dk, sk, dh, sh)
        width = feat.sum() * DV
        rec = dict(night=int(n), nspec=int(nspec[j]), comet_width_kms=width,
                   snr_4682=round(float(np.nanmedian(1 / S["Ra4682"][j])), 1),
                   snr_3814=round(float(np.nanmedian(1 / S["Ra3814"][j])), 1))
        # A Ra II comet like the paper's, in every night: column of a box of width DELTA_V at V_BOX.
        for nm in ("Ra4682", "Ra3814"):
            ex, mk = templates(nm, box, box > 0)
            sc, er = fit(D[nm][j], S[nm][j], box, mk, ex)
            rec[f"box_{nm}_N"], rec[f"box_{nm}_sig"] = column(sc * comet.DELTA_V, LINES[nm]), column(er * comet.DELTA_V, LINES[nm])
            for dv in VNULL:
                a, b = fit(shift(D[nm][j], dv), shift(S[nm][j], dv), box, mk, ex)
                null[f"box_{nm}"].append(a / b)
        if width >= MIN_WIDTH:
            t = np.where(feat, dk, 0.0)
            ew_k = float(np.sum(t) * DV)
            rec.update(comet_v_kms=round(float(np.sum(V * t) / np.sum(t)), 1), ew_K_kms=round(ew_k, 3),
                       N_CaII=column(ew_k, LINES["CaK"]))
            rec["H_scale"], rec["H_scale_err"] = fit(dh, sh, t, feat)
            for nm in ("Ra4682", "Ra3814"):
                ex, mk = templates(nm, t, feat)
                sc, er = fit(D[nm][j], S[nm][j], t, mk, ex)
                rec[f"{nm}_scale"], rec[f"{nm}_scale_err"] = sc, er
                for dv in VNULL:
                    a, b = fit(shift(D[nm][j], dv), shift(S[nm][j], dv), t, mk, ex)
                    null[nm].append(a / b)
        rows.append(rec)
    kappa = {k: float(1.4826 * np.nanmedian(np.abs(np.array(v) - np.nanmedian(v)))) for k, v in null.items()}
    print("kappa", {k: round(v, 2) for k, v in kappa.items()})
    ratio_unit = {nm: fl(LINES["CaK"]) / fl(LINES[nm]) for nm in ("Ra4682", "Ra3814")}
    for r in rows:
        # Combined box limit, weighting the two lines by their calibrated errors.
        cols = [(r[f"box_{nm}_N"], r[f"box_{nm}_sig"] * kappa[f"box_{nm}"]) for nm in ("Ra4682", "Ra3814")
                if np.isfinite(r[f"box_{nm}_sig"])]
        if cols:
            w = np.array([1 / e**2 for _, e in cols])
            nbar = float(np.sum(w * np.array([c for c, _ in cols])) / w.sum())
            e = float(1 / math.sqrt(w.sum()))
            r["box_N"], r["box_N_err"], r["box_z"] = nbar, e, nbar / e
            r["box_N_lim"] = max(nbar, 0) + NSIG * e
        if "N_CaII" in r:
            vals = []
            for nm in ("Ra4682", "Ra3814"):
                sc, er = r[f"{nm}_scale"], r[f"{nm}_scale_err"]
                if np.isfinite(er):
                    vals.append((sc * ratio_unit[nm], er * kappa[nm] * ratio_unit[nm]))
            if vals:
                w = np.array([1 / e**2 for _, e in vals])
                x = float(np.sum(w * np.array([v for v, _ in vals])) / w.sum())
                e = float(1 / math.sqrt(w.sum()))
                r["ratio"], r["ratio_err"], r["ratio_z"] = x, e, x / e
                r["ratio_lim"] = max(x, 0) + NSIG * e
                r["N_RaII_lim"] = r["ratio_lim"] * r["N_CaII"]
    if inject:
        summarize(rows, kappa, inject)
        return
    fields = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("night", "nspec"), k))
    with (OUT / "nights.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4g}" if isinstance(v, float) else v) for k, v in r.items()})
    summarize(rows, kappa)


def pooled(x, e):
    """Inverse-variance mean, with its error scaled up by the scatter between nights when that exceeds the errors."""
    w = 1 / e**2
    m = float(np.sum(w * x) / w.sum())
    chi2 = float(np.sum(w * (x - m) ** 2) / max(len(x) - 1, 1))
    return m, float(math.sqrt(max(chi2, 1.0) / w.sum())), chi2


def summarize(rows, kappa, inject=0.0):
    sp = comet.species()
    inst = {i.name: i for i in detect.INSTRUMENTS}
    ground = inst["3.6 m, R = 115,000"]
    thr = {snr: comet.threshold(sp["Ra II"], ground, snr) for snr in (100.0, 300.0)}
    com = [r for r in rows if "ratio" in r]
    box = [r for r in rows if "box_N_lim" in r]
    x, e = np.array([r["ratio"] for r in com]), np.array([r["ratio_err"] for r in com])
    pm, pe, chi2 = pooled(x, e)
    if inject:
        print(f"injected ratio {inject:.4g}: pooled {pm:.4g} +/- {pe:.4g}, median night {np.median(x):.4g}")
        return
    bx, be = np.array([r["box_N"] for r in box]), np.array([r["box_N_err"] for r in box])
    bm, bpe, bchi2 = pooled(bx, be)
    big = sorted(com, key=lambda r: -r["N_CaII"])[:20]
    out = dict(
        nights=len(rows), nights_with_comet=len(com), kappa=kappa,
        threshold_RaII_5sigma={f"snr{snr:g}": t for snr, t in thr.items()},
        box=dict(median_N_lim=float(np.median([r["box_N_lim"] for r in box])),
                 best_N_lim=float(min(r["box_N_lim"] for r in box)),
                 n_below_threshold300=int(sum(r["box_N_lim"] < thr[300.0] for r in box)),
                 max_z=float(max(r["box_z"] for r in box)), min_z=float(min(r["box_z"] for r in box)),
                 n_abs_z_gt3=int(sum(abs(r["box_z"]) > 3 for r in box)),
                 pooled_N=bm, pooled_N_err=bpe, pooled_chi2=bchi2),
        comets=dict(median_N_CaII=float(np.median([r["N_CaII"] for r in com])),
                    max_N_CaII=float(max(r["N_CaII"] for r in com)),
                    median_width_kms=float(np.median([r["comet_width_kms"] for r in com])),
                    H_scale_median=float(np.median([r["H_scale"] for r in com])),
                    median_ratio_lim=float(np.median([r["ratio_lim"] for r in com])),
                    best_ratio_lim=float(min(r["ratio_lim"] for r in com)),
                    max_ratio_z=float(max(r["ratio_z"] for r in com)), min_ratio_z=float(min(r["ratio_z"] for r in com)),
                    n_abs_z_gt3=int(sum(abs(r["ratio_z"]) > 3 for r in com)),
                    pooled_ratio=pm, pooled_ratio_err=pe, pooled_chi2=chi2, pooled_ratio_lim=max(pm, 0) + NSIG * pe,
                    median_N_RaII_lim=float(np.median([r["N_RaII_lim"] for r in com])),
                    largest20_median_ratio_lim=float(np.median([r["ratio_lim"] for r in big]))),
        ratio_beacon=thr[300.0] / (comet.N_FEII * CA_OVER_FE),
        first_ion_fraction=comet_ions.ion_fractions()["first_ion"],  # scripts/comet_ions.py
    )
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--inject", type=float, default=0.0, help="N(Ra II)/N(Ca II) to inject and recover")
    a = ap.parse_args()
    if a.extract:
        extract(a.workers)
    else:
        analyse(a.inject)


if __name__ == "__main__":
    main()
