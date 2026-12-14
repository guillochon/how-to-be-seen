"""Differential Tc and Pm limits in the HARPS solar analogs: each analog against its nearest neighbors.

Section `search` of the paper proposes that a search of solar twins compare their spectra line by line, so that the
blends that set the archival limits (scripts/twin_limits.py) cancel. This script does that with the stacked HARPS
spectra of research/twin_limits/<key>/stacks.npz, which are in each star's rest frame and normalized.

For each analog:
1. The reference is the median of the N_REF analogs nearest in Teff, log g, [M/H] and the width of the
   cross-correlation peak (scales in SCALE), interpolated onto the analog's wavelengths.
2. Around each line of the species (within WIN of it), q = r / r_ref - 1 with a straight line removed. The noise is
   the robust scatter of q in that window, which includes how well the neighbors match.
3. A matched filter with each line's profile, a Gaussian of the star's line width whose equivalent width is the
   synthesis of tc_limits at LE_REF (weak, so the depth scales with the abundance), gives the scale s of the lines
   and its error. z = s / sigma_s.
4. The same filter with the lines shifted by velocities between VNULL km/s gives kappa, the spread of z where the
   species cannot be, and calibrates both z and the error.

The 3-sigma limit is log eps = LE_REF + log10((max(z, 0) + 3) kappa sigma_s), as in the clean-line limits of the
paper (Section `archival_search`). It is compared with the star's own threshold (research/twin_limits/summary.csv):
Delta K = (limit - threshold) / 10. Writes research/twin_limits/diff.csv.

    uv run python scripts/twin_diff.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pmra_limits as P  # noqa: E402
import tc_limits as T  # noqa: E402
import twin_limits as W  # noqa: E402

OUT = W.OUT
C = 2.99792458e5
N_REF = 5
SCALE = dict(teff=50.0, logg=0.1, fe=0.05, fwhm=0.5)  # K, dex, dex, km/s
WIN = 8.0  # A either side of a line
CORE = 0.25  # A either side of a line left out of the noise estimate
LE_REF = 0.0
VNULL = np.concatenate([np.arange(-400, -60, 7.0), np.arange(60, 400, 7.0)])  # km/s
MIN_SNR = 300.0


def load(rows):
    st = {}
    for r in rows:
        npz = OUT / r["key"] / "stacks.npz"
        if not npz.exists() or not r["tc_limit"]:
            continue
        d = np.load(npz)
        b = json.loads((OUT / f"{r['key']}.json").read_text())
        st[r["key"]] = dict(row=r, w=d["harps_w"], r=d["harps_r"], sig=d["harps_sig"],
                            fwhm=b["spectra"]["harps"]["fwhm_kms"], snr=b["spectra"]["harps"]["median_snr"],
                            blanket=b["calibration"].get("harps", 1.0))
    return st


def neighbors(key, st):
    a = st[key]["row"]
    def dist(k):
        b = st[k]["row"]
        return math.sqrt(sum(((float(a[c]) - float(b[c])) / SCALE[c]) ** 2 for c in ("teff", "logg", "fe"))
                         + ((st[key]["fwhm"] - st[k]["fwhm"]) / SCALE["fwhm"]) ** 2)
    others = [k for k in st if k != key and st[k]["snr"] >= MIN_SNR]
    return sorted(others, key=dist)[:N_REF]


def profile(w, center, ew_mA, fwhm_kms):
    sig = fwhm_kms / 2.3548 / C * center
    return 1e-3 * ew_mA * np.exp(-0.5 * ((w - center) / sig) ** 2) / (math.sqrt(2 * math.pi) * sig)


def filt(w, q, lines, fwhm, v=0.0):
    """Scale of the lines (in units of their LE_REF strength) and its error, from q in each line's window."""
    num = den = 0.0
    for wl, ew in lines:
        c = wl * (1 + v / C)
        m = (w > c - WIN) & (w < c + WIN) & np.isfinite(q)
        if m.sum() < 20:
            continue
        x, y = w[m], q[m]
        off = np.abs(x - c) > CORE
        cf = np.polyfit(x[off] - c, y[off], 1)
        y = y - np.polyval(cf, x - c)
        s = 1.4826 * np.median(np.abs(y[off] - np.median(y[off])))
        t = profile(x, c, ew, fwhm)
        num += np.sum(t * -y) / s**2
        den += np.sum(t * t) / s**2
    return (num / den, 1 / math.sqrt(den)) if den > 0 else (math.nan, math.nan)


def species_lines(name, s, wmin, wmax, teff):
    if name == "Tc":
        lines = T.tc_lines(s, teff, [(wmin, wmax)])
    else:
        lines = [ln for ln in P.SPECIES["Pm II"][0]() if wmin + WIN < ln.wl < wmax - WIN]
    return [(ln.wl, s.ew(ln, LE_REF)) for ln in lines if wmin + WIN < ln.wl < wmax - WIN]


def main():
    rows = list(csv.DictReader((OUT / "summary.csv").open(encoding="utf-8")))
    st = load(rows)
    stars = W.stars()
    out = []
    for key in sorted(st):
        a = st[key]
        refs = neighbors(key, st)
        ref = np.nanmedian([np.interp(a["w"], st[k]["w"], st[k]["r"], left=np.nan, right=np.nan) for k in refs], axis=0)
        q = a["r"] / ref - 1
        s = T.synths(stars[key])[a["blanket"]]
        rec = dict(key=key, name=a["row"]["name"], snr=round(a["snr"]), refs=" ".join(refs))
        for sp, thr_col in (("Tc", "tc_threshold"), ("Pm", "pm_threshold")):
            lines = species_lines(sp, s, a["w"][0], a["w"][-1], float(a["row"]["teff"]))
            sc, err = filt(a["w"], q, lines, a["fwhm"])
            zn = np.array([(lambda r_: r_[0] / r_[1])(filt(a["w"], q, lines, a["fwhm"], v)) for v in VNULL])
            kappa = float(1.4826 * np.nanmedian(np.abs(zn - np.nanmedian(zn))))
            z = sc / err / kappa
            lim = LE_REF + math.log10((max(z, 0.0) + 3.0) * kappa * err)
            thr = float(a["row"][thr_col]) if a["row"][thr_col] else math.nan
            rec.update({f"{sp.lower()}_n_lines": len(lines), f"{sp.lower()}_z": round(z, 2),
                        f"{sp.lower()}_kappa": round(kappa, 2), f"{sp.lower()}_limit": round(lim, 2),
                        f"{sp.lower()}_delta_K": round((lim - thr) / 10, 3) if thr == thr else ""})
        out.append(rec)
        print(f"{key:14s} S/N {rec['snr']:5d}  Tc z {rec['tc_z']:+5.2f} limit {rec['tc_limit']:+.2f} dK {rec['tc_delta_K']}  "
              f"Pm z {rec['pm_z']:+5.2f} limit {rec['pm_limit']:+.2f} dK {rec['pm_delta_K']}", flush=True)
    with (OUT / "diff.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
