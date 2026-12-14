"""Search the archival HST ultraviolet spectra of white dwarfs for Tc II.

Section `wd` of the paper notes that no search for Tc in a white dwarf has been published. Tc IV-VI, which dominate
in the hottest white dwarfs, have no laboratory wavelengths (NIST ASD; Werner et al. 2015). Tc II does: its levels are
measured, and Kurucz's gf4301.pos lists the lines between them. In white dwarfs cooler than about 30,000 K a
fraction of Tc is Tc II, as with Fe II. Its strongest lines with laboratory wavelengths are
- the resonance lines a7S - z7P at 2543, 2610 and 2647 A (air), and lines from 24,000 cm^-1 near 2635-2830 A;
- lines from the a5D term (3461-4961 cm^-1) at 1727-1794 A, in the range of COS G160M and G185M.

Steps (each stage caches its output in research/wd_tc/):
1. --query: every HST spectrum taken with the medium- and high-resolution ultraviolet gratings (STIS E230M, E230H,
   E140H; COS G160M, G185M, G225M, G285M), from the MAST CAOM service, and a cross-match of their positions with
   Gaia DR3 at ESA. A white dwarf has parallax > 2 mas at > 5 sigma, BP-RP < 1.2 and M_G > 7 + 3 (BP-RP).
   The match radius allows for proper motion since the Gaia epoch.
2. --fetch: for each white dwarf with BP-RP > BPRP_MIN (Teff below about 30,000 K), the 1D spectra: Hubble Advanced
   Spectral Products coadds (cspec) where they exist, otherwise x1d or x1dsum files.
3. analysis: every pixel in REGIONS, each spectral segment divided by a running median CONT_WIDTH wide with low
   points clipped. Strong interstellar and photospheric lines (MASK) are cut out. The depth is modeled as
       1 - r(lambda) = c_b + a_Fe Phi_Fe(lambda) + a_Tc Phi_Tc(lambda),
   Phi_s = sum_i gf_i lambda_i^2 exp(-E_i / kT) / U_s(T) G(lambda - lambda_i (1 + v/c); sigma),
   with G a unit-area Gaussian and c_b a free offset in each BLOCK of each segment, which absorbs the error of the
   continuum. In the weak-line limit the equivalent width of a line is proportional to the column of its ion times
   gf lambda^2 exp(-E/kT) / U, with the same constant for both ions, so a_Tc / a_Fe = N(Tc II) / N(Fe II).
   - Fe II lines: Kurucz gf2601.all, both levels observed (positive energies), lower level above 1000 cm^-1 so that
     no interstellar Fe II enters, and log gf > FE_LOGGF_MIN.
   - v and sigma are those that best fit the Fe II lines (grid). Fe II lines predicted deeper than FE_DEPTH_MAX are
     then dropped and the fit repeated; saturation would otherwise lower a_Fe and raise the Tc/Fe limit.
   - The noise is calibrated as in the paper: the same fit with both templates shifted by VNULL velocities gives
     kappa_Fe and kappa, the spreads of z = a / sigma_a where the lines cannot be. Fe II counts as detected at a
     calibrated z above FE_Z_MIN. Without it, Tc II is measured at V_NOFE and the narrowest width, and only its
     equivalent width is limited.
   - T is LINE_T_FRAC times the Teff from BP-RP (DA_COLOR); log n_e = LOG_NE for the ionization correction.
   - Tc/Fe = N(Tc II)/N(Fe II) * f(Fe II)/f(Tc II), with f from Saha's equation (scripts/comet_ions.py stages).
   The 3-sigma limit is (max(z, 0) + 3) kappa sigma_a.
   - Injection: Tc II at the 3-sigma amplitude is added to the raw flux, which is then normalized and fitted again.
     The limits are divided by the fraction recovered, and dropped when it is below REC_MIN.

Writes research/wd_tc/obs.csv (the spectra used), research/wd_tc/summary.csv and research/wd_tc/summary.json.

    uv run python scripts/wd_tc.py --query
    uv run python scripts/wd_tc.py --fetch
    uv run python scripts/wd_tc.py
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import comet_ions as CI  # noqa: E402
from specfiles import have, on_disk, plain  # noqa: E402

from beacon import atoms  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research" / "wd_tc"
SPEC = OUT / "hst"
MAST = "https://mast.stsci.edu/api/v0/invoke"
MAST_FILE = "https://mast.stsci.edu/api/v0.1/Download/file?uri="
GAIA_ASYNC = "https://gea.esac.esa.int/tap-server/tap/async"
GRATINGS = ("E230M", "E230H", "E140H", "G160M", "G185M", "G225M", "G285M")
BPRP_MIN = -0.36  # DA Teff about 30,000 K
EXCLUDE = ("ALP-CMA", "HD48915", "SIRIUSB", "HD218261", "VW-HYI", "AM-CVN", "WZ-SGE", "WZSGE", "OY-CAR", "T-LEO",
           "V-V455-AND", "V-GW-LIB", "V-QU-TEL", "N66A", "NGC", "M33")  # Sirius A, a main-sequence star, CVs, clusters
DQ_BAD = 4 | 8 | 128 | 256 | 512 | 1024 | 2048 | 4096 | 8192  # STIS and COS flags of unusable pixels
MAX_PER_GRATING = 6  # longest exposures kept per star and grating when there is no coadd
C_KMS = 299792.458
CONT_WIDTH = 8.0  # A, running median that defines the continuum
BLOCK = 3.0  # A, each segment has a free offset in each block of this length
MASK = (1608.45, 1709.60, 1741.55, 1751.91, 1808.01, 2576.88, 2586.65, 2594.50, 2600.17, 2606.46, 2796.35,
        2803.53, 2852.96)  # A vacuum: interstellar and strong photospheric lines (Fe II, Ni II, Si II, Mn II, Mg II, Mg I)
MASK_HW = 1.0  # A
FE_LOGGF_MIN = -1.5
FE_ELOW_MIN = 1000.0  # cm^-1
FE_DEPTH_MAX = 0.3
TC_LOGGF_MIN = -1.0
V_GRID = np.arange(-20.0, 140.1, 4.0)
V_NOFE = 50.0  # km/s, the velocity assumed when no Fe II is detected (typical gravitational redshift plus motion)
REC_MIN = 0.5  # injected Tc II recovered below this fraction: no limit
FE_Z_MIN = 5.0  # calibrated z above which Fe II counts as detected  # km/s, photospheric velocities (gravitational redshift included)
SIG_GRID = (8.0, 15.0, 25.0)  # km/s, Gaussian sigma of the lines
VNULL = np.concatenate([np.arange(-1500.0, -399.0, 50.0), np.arange(500.0, 1601.0, 50.0)])  # km/s from the fitted v
LINE_T_FRAC = 0.85
LOG_NE = 16.0
# Teff of DA white dwarfs (log g = 8) against Gaia BP-RP, from pure-hydrogen model colors (approximate).
DA_COLOR = ((-0.48, 60000.0), (-0.43, 40000.0), (-0.37, 30000.0), (-0.33, 25000.0), (-0.27, 20000.0),
            (-0.18, 15000.0), (-0.10, 12000.0), (-0.02, 10000.0), (0.15, 8000.0), (0.50, 6000.0), (1.20, 4000.0))
REGIONS = ((1700.0, 1800.0), (2480.0, 2860.0))  # A, where the Tc II lines are


# ------------------------------------------------------------------------------------------------- 1. archive query
def _post(url, data, headers=None, timeout=600):
    return urllib.request.urlopen(urllib.request.Request(url, data, headers or {}), timeout=timeout).read()


def mast_query() -> list[dict]:
    cols = ("obsid,obs_id,target_name,target_classification,s_ra,s_dec,instrument_name,filters,em_min,em_max,"
            "t_exptime,proposal_id,dataRights,calib_level,t_min")
    out = []
    for g in GRATINGS:
        req = {"service": "Mast.Caom.Filtered", "format": "json", "pagesize": 100000, "page": 1,
               "params": {"columns": cols, "filters": [
                   {"paramName": "obs_collection", "values": ["HST"]},
                   {"paramName": "dataproduct_type", "values": ["spectrum"]},
                   {"paramName": "intentType", "values": ["science"]},
                   {"paramName": "filters", "values": [g]}]}}
        data = urllib.parse.urlencode({"request": json.dumps(req)}).encode()
        for _ in range(60):
            res = json.loads(_post(MAST, data))
            if res.get("status") == "COMPLETE":
                break
            time.sleep(3)
        print(g, len(res["data"]))
        out += res["data"]
    return out


def gaia_xmatch(pos: list[tuple[float, float]]) -> list[dict]:
    q = ("SELECT t.id, g.source_id, g.ra, g.dec, g.parallax, g.parallax_over_error, g.phot_g_mean_mag, g.bp_rp, "
         "g.pmra, g.pmdec, DISTANCE(POINT(t.ra, t.dec), POINT(g.ra, g.dec))*3600 AS sep "
         "FROM tap_upload.t AS t JOIN gaiadr3.gaia_source AS g "
         "ON 1=CONTAINS(POINT(g.ra, g.dec), CIRCLE(t.ra, t.dec, 30./3600)) "
         "WHERE g.parallax > 2 AND g.parallax_over_error > 5 AND g.bp_rp < 1.2 "
         "AND g.phot_g_mean_mag + 5*LOG10(g.parallax/100.) > 7 + 3*g.bp_rp")
    vt = ('<?xml version="1.0"?><VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3"><RESOURCE><TABLE>'
          '<FIELD name="id" datatype="int"/><FIELD name="ra" datatype="double"/><FIELD name="dec" datatype="double"/>'
          "<DATA><TABLEDATA>" + "".join(f"<TR><TD>{i}</TD><TD>{ra}</TD><TD>{de}</TD></TR>"
                                        for i, (ra, de) in enumerate(pos))
          + "</TABLEDATA></DATA></TABLE></RESOURCE></VOTABLE>")
    b = uuid.uuid4().hex
    body = ""
    for k, v in {"REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "csv", "QUERY": q, "UPLOAD": "t,param:t",
                 "PHASE": "RUN"}.items():
        body += f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'
    body += (f'--{b}\r\nContent-Disposition: form-data; name="t"; filename="t.xml"\r\n'
             f"Content-Type: application/x-votable+xml\r\n\r\n{vt}\r\n--{b}--\r\n")

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None

    req = urllib.request.Request(GAIA_ASYNC, body.encode(), {"Content-Type": f"multipart/form-data; boundary={b}"})
    try:
        job = urllib.request.build_opener(NoRedirect).open(req, timeout=300).headers["Location"]
    except urllib.error.HTTPError as e:
        job = e.headers["Location"]
    for _ in range(360):
        phase = urllib.request.urlopen(job + "/phase", timeout=60).read().decode()
        if phase in ("COMPLETED", "ERROR", "ABORTED"):
            break
        time.sleep(10)
    if phase != "COMPLETED":
        raise OSError(f"Gaia job {phase}")
    return list(csv.DictReader(io.StringIO(urllib.request.urlopen(job + "/results/result", timeout=600)
                                           .read().decode())))


def query():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = mast_query()
    (OUT / "hst_uv.json").write_text(json.dumps(rows))
    pos = sorted({(round(r["s_ra"], 4), round(r["s_dec"], 4)) for r in rows if r["s_ra"] is not None})
    g = gaia_xmatch(pos)
    for x in g:
        x["ra0"], x["dec0"] = pos[int(x["id"])]
    with (OUT / "gaia_wd.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, list(g[0]))
        w.writeheader()
        w.writerows(g)
    print(f"{len(rows)} spectra, {len(pos)} positions, {len(g)} Gaia white-dwarf matches")


# ------------------------------------------------------------------------------------------------- 2. selection, fetch
def teff_from_bprp(c: float) -> float:
    x, y = zip(*DA_COLOR, strict=True)
    return float(10 ** np.interp(c, x, np.log10(y)))


def select() -> dict[str, dict]:
    rows = json.loads((OUT / "hst_uv.json").read_text())
    by_pos = collections.defaultdict(list)
    for x in csv.DictReader((OUT / "gaia_wd.csv").open()):
        by_pos[(float(x["ra0"]), float(x["dec0"]))].append(x)
    stars = {}
    for r in rows:
        if r["s_ra"] is None or r["dataRights"] != "PUBLIC":
            continue
        if any(e.replace("-", "") in r["target_name"].upper().replace(" ", "").replace("-", "") for e in EXCLUDE):
            continue
        inst = (r["instrument_name"] or "").split("/")[0]
        grat = [f for f in (r["filters"] or "").split(";") if f in GRATINGS]
        if inst not in ("STIS", "COS") or not grat:
            continue
        if not any(r["em_min"] * 10 < hi and r["em_max"] * 10 > lo for lo, hi in REGIONS):
            continue
        best = None
        for x in by_pos.get((round(r["s_ra"], 4), round(r["s_dec"], 4)), []):
            pm = math.hypot(float(x["pmra"] or 0), float(x["pmdec"] or 0)) / 1000
            yrs = abs((r["t_min"] - 57388.0) / 365.25) if r["t_min"] else 26.0
            if float(x["sep"]) < 3 + pm * yrs and (best is None or float(x["sep"]) < float(best["sep"])):
                best = x
        if best is None or float(best["bp_rp"]) <= BPRP_MIN:
            continue
        s = stars.setdefault(best["source_id"], dict(
            source_id=best["source_id"], G=float(best["phot_g_mean_mag"]), bp_rp=float(best["bp_rp"]),
            plx=float(best["parallax"]), teff=teff_from_bprp(float(best["bp_rp"])), names=set(), obs=[]))
        s["names"].add(r["target_name"])
        s["obs"].append(dict(obs_id=r["obs_id"], inst=inst, grating=grat[0], exptime=r["t_exptime"] or 0,
                             hasp=r["obs_id"].startswith("hst_hasp"), proposal=r["proposal_id"]))
    for s in stars.values():  # prefer coadds; else the longest exposures per grating
        keep = []
        for g in GRATINGS:
            obs = [o for o in s["obs"] if o["grating"] == g]
            if not obs:
                continue
            hasp = [o for o in obs if o["hasp"]]
            keep += hasp or sorted(obs, key=lambda o: -o["exptime"])[:MAX_PER_GRATING]
        s["obs"] = keep
        s["names"] = sorted(s["names"])
    return stars


def products(obsids: list[str]) -> dict[str, list[str]]:
    """1D spectrum files of each observation (obs_id -> data URIs)."""
    rows = json.loads((OUT / "hst_uv.json").read_text())
    oid = {r["obs_id"]: r["obsid"] for r in rows}
    out = collections.defaultdict(list)
    ids = [str(oid[o]) for o in obsids if o in oid]
    for i in range(0, len(ids), 50):
        req = {"service": "Mast.Caom.Products", "format": "json", "pagesize": 10000, "params": {"obsid": ",".join(ids[i:i + 50])}}
        res = json.loads(_post(MAST, urllib.parse.urlencode({"request": json.dumps(req)}).encode()))
        for p in res["data"]:
            fn = p["productFilename"].lower()
            if fn.endswith(("_cspec.fits", "_x1d.fits", "_x1dsum.fits")) and p["obs_id"] in obsids:
                out[p["obs_id"]].append(p["dataURI"])
    for k, v in out.items():  # one file per observation: the coadd, the x1dsum, else the x1d
        for suffix in ("_cspec.fits", "_x1dsum.fits", "_x1d.fits"):
            m = [u for u in v if u.lower().endswith(suffix)]
            if m:
                out[k] = m[:1] if suffix != "_cspec.fits" else [min(m, key=len)]
                break
    return out


def fetch():
    stars = select()
    obs = [o["obs_id"] for s in stars.values() for o in s["obs"]]
    prod = products(obs)
    SPEC.mkdir(parents=True, exist_ok=True)
    with (OUT / "obs.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["source_id", "names", "G", "bp_rp", "teff_bprp", "obs_id", "instrument", "grating", "exptime_s",
                    "proposal", "file"])
        for s in stars.values():
            for o in s["obs"]:
                for uri in prod.get(o["obs_id"], []):
                    fn = SPEC / uri.split("/")[-1]
                    if not have(fn):
                        try:
                            fn.write_bytes(urllib.request.urlopen(MAST_FILE + uri, timeout=600).read())
                        except OSError as e:
                            print("failed", uri, e)
                            continue
                    w.writerow([s["source_id"], ";".join(s["names"]), f"{s['G']:.2f}", f"{s['bp_rp']:.3f}",
                                f"{s['teff']:.0f}", o["obs_id"], o["inst"], o["grating"], f"{o['exptime']:.0f}",
                                o["proposal"], fn.name])
    print(f"{len(stars)} stars, {len(obs)} observations")


# ------------------------------------------------------------------------------------------------- 3. analysis
def read_spectrum(path: Path) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """(wavelength [A, vacuum], flux, error) for each order or segment, bad pixels removed."""
    from astropy.io import fits

    out = []
    with fits.open(path) as h:
        d = h[1].data
        for row in d:
            wl, fl, er = (np.asarray(row[k], float) for k in ("WAVELENGTH", "FLUX", "ERROR"))
            good = np.isfinite(fl) & np.isfinite(er) & (er > 0)
            if "DQ" in d.names and not plain(path).name.endswith("_cspec.fits"):
                good &= (np.asarray(row["DQ"]) & DQ_BAD) == 0
            if good.sum() > 20:
                out.append((wl[good], fl[good], er[good]))
    return out


def vac(e1: float, e2: float) -> float:
    return 1e8 / abs(e2 - e1)


def template_lines(z: int) -> list[tuple[float, float, float]]:
    """(vacuum wavelength, log gf, E_low) of the lines used, both levels observed."""
    fname, loggf_min, elow_min = ("gf2601.all", FE_LOGGF_MIN, FE_ELOW_MIN) if z == 26 else ("gf4301.pos", TC_LOGGF_MIN, 0)
    out = []
    for _wl, loggf, _c, e1, _j1, e2, _j2, *_ in atoms._kurucz_rows(atoms.KURUCZ / fname):
        if e1 < 0 or e2 < 0 or loggf < loggf_min:
            continue
        w = vac(e1, e2)
        if any(lo <= w <= hi for lo, hi in REGIONS) and min(e1, e2) >= elow_min:
            out.append((w, loggf, min(e1, e2)))
    return out


def strengths(lines, z: int, t: float) -> np.ndarray:
    u = float(atoms.partition(z, 1, np.array([t]))[0])
    w, lg, el = (np.array(c) for c in zip(*lines, strict=True))
    return 10**lg * (w * 1e-8) ** 2 * np.exp(-atoms.HC_K * el / t) / u * 1e10  # arbitrary common scale


def profile(wl, lines, s, v, sig):
    """Sum of Gaussians, each evaluated only within 5 sigma of its center (wl sorted)."""
    w0 = np.array([ln[0] for ln in lines]) * (1 + v / C_KMS)
    sl = w0 * sig / C_KMS
    lo = np.searchsorted(wl, w0 - 5 * sl)
    n = np.searchsorted(wl, w0 + 5 * sl) - lo
    if n.sum() == 0:
        return np.zeros(len(wl))
    line = np.repeat(np.arange(len(w0)), n)
    pix = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n) + lo[line]
    x = (wl[pix] - w0[line]) / sl[line]
    return np.bincount(pix, s[line] * np.exp(-0.5 * x**2) / (np.sqrt(2 * np.pi) * sl[line]), minlength=len(wl))


def normalize(segs):
    """Pixels in REGIONS, each segment divided by a running median with low points clipped, outside MASK.
    Returns wl (sorted), r, err and the block of each pixel (segment and BLOCK-A interval)."""
    from scipy.ndimage import median_filter

    W, R, E, B = [], [], [], []
    for k, (wl, fl, er) in enumerate(segs):
        m = np.zeros(len(wl), bool)
        for lo, hi in REGIONS:
            m |= (wl > lo) & (wl < hi)
        if m.sum() < 50:
            continue
        wl, fl, er = wl[m], fl[m], er[m]
        n = max(5, int(CONT_WIDTH / np.median(np.diff(wl))) | 1)
        y = fl.copy()
        for _ in range(3):
            cont = median_filter(y, size=n, mode="nearest")
            y = np.where(fl < cont - 2 * er, cont, fl)
        ok = cont > 0
        for c in MASK:
            ok &= np.abs(wl - c) > MASK_HW
        W.append(wl[ok]), R.append(fl[ok] / cont[ok]), E.append(er[ok] / cont[ok])
        B.append(k * 100000 + np.floor(wl[ok] / BLOCK).astype(int))
    if not W:
        return None
    wl, r, e, blk = (np.concatenate(x) for x in (W, R, E, B))
    o = np.argsort(wl, kind="stable")
    blk = np.unique(blk[o], return_inverse=True)[1]
    return wl[o], r[o], e[o], blk


def demean(x, w, blk):
    """x minus its w-weighted mean in each block: a free offset per block."""
    return x - (np.bincount(blk, w * x) / np.bincount(blk, w))[blk]


def fit(px, cols):
    """Weighted least squares of 1 - r on the columns, with a free offset per block. Returns a, sigma_a, chi2."""
    wl, r, e, blk = px
    w = 1 / e**2
    A = np.vstack([demean(c, w, blk) for c in cols]).T / e[:, None]
    b = demean(1 - r, w, blk) / e
    cov = np.linalg.pinv(A.T @ A)
    a = cov @ A.T @ b
    return a, np.sqrt(np.diag(cov)), float(np.sum((b - A @ a) ** 2))


def shifted(lines, dv):
    return [(ln[0] * (1 + dv / C_KMS), ln[1], ln[2]) for ln in lines]


def analyse_star(rows: list[dict], inject: float | None = None) -> dict | None:
    """inject: if given, Tc II added at this N(Tc II)/N(Fe II) times the 3-sigma limit, to test recovery."""
    segs = []
    for r in rows:
        segs += read_spectrum(on_disk(SPEC / r["file"]))
    t = LINE_T_FRAC * float(rows[0]["teff_bprp"])
    px = normalize(segs)
    if px is None:
        return None
    span = [(wl.min(), wl.max()) for wl, _, _ in segs]

    def covered(lines):
        return [ln for ln in lines if any(lo + 1 < ln[0] < hi - 1 for lo, hi in span)
                and min(abs(ln[0] - c) for c in MASK) > MASK_HW]

    fe, tc = covered(template_lines(26)), covered(template_lines(43))
    if len(fe) < 5 or not tc:
        return None
    s_fe, s_tc = strengths(fe, 26, t), strengths(tc, 43, t)
    wl = px[0]
    # 1. velocity and width from Fe II alone, dropping lines predicted saturated
    for _ in range(3):
        best = None
        for sig in SIG_GRID:
            for v in V_GRID:
                a, sa, chi2 = fit(px, [profile(wl, fe, s_fe, v, sig)])
                if best is None or chi2 < best[0]:
                    best = (chi2, v, sig, a[0])
        _, v, sig, a_fe = best
        depth = a_fe * s_fe / (np.sqrt(2 * np.pi) * np.array([ln[0] for ln in fe]) * sig / C_KMS)
        keep = depth < FE_DEPTH_MAX
        if keep.all() or keep.sum() < 5:
            break
        fe, s_fe = [ln for ln, k in zip(fe, keep, strict=True) if k], s_fe[keep]

    def spread(z):
        z = np.array(z)
        return max(1.0, 1.4826 * float(np.median(np.abs(z - np.median(z)))))

    def measure(px, v, sig):
        """Fe II and Tc II at (v, sig), each calibrated by the same fit at null velocities."""
        phi_fe, phi_tc = profile(px[0], fe, s_fe, v, sig), profile(px[0], tc, s_tc, v, sig)
        zf, zt = [], []
        for dv in VNULL:
            an, san, _ = fit(px, [profile(px[0], fe, s_fe, v + dv, sig), profile(px[0], tc, s_tc, v + dv, sig)])
            zf.append(an[0] / san[0])
            an, san, _ = fit(px, [phi_fe, profile(px[0], tc, s_tc, v + dv, sig)])
            zt.append(an[1] / san[1])
        k_fe, k_tc = spread(zf), spread(zt)
        a, sa, _ = fit(px, [phi_fe, phi_tc])
        return a, sa, k_fe, k_tc

    # 2. Fe II and Tc II at that velocity. Without Fe II, at V_NOFE and the narrowest width.
    a, sa, k_fe, k_tc = measure(px, v, sig)
    fe_det = bool(a[0] / sa[0] / k_fe > FE_Z_MIN)
    if not fe_det:
        v, sig = V_NOFE, SIG_GRID[0]
        a, sa, k_fe, k_tc = measure(px, v, sig)
    z_fe, z = a[0] / sa[0] / k_fe, a[1] / sa[1] / k_tc
    amp_lim = (max(z, 0) + 3) * k_tc * sa[1]  # 3-sigma limit on a_Tc
    lim_ii = amp_lim / a[0] if fe_det else float("nan")
    f = {zz: CI.stages(zz, t, LOG_NE)[0] for zz in (26, 43)}
    i = int(np.argmax(s_tc))
    out = dict(T_line=t, v_kms=v, sigma_kms=sig, n_fe=len(fe), n_tc=len(tc), n_pix=len(wl),
               tc_lines=";".join(f"{ln[0]:.2f}" for ln in tc), a_fe=a[0], z_fe=z_fe, kappa_fe=k_fe,
               fe_detected=fe_det, tcii_feii=a[1] / a[0], z_tc=z, kappa=k_tc, tcii_feii_lim3=lim_ii,
               ion_corr=f[26] / f[43], tc_fe_lim3=lim_ii * f[26] / f[43],
               tc_strongest=tc[i][0], ew_lim3_mA=amp_lim * s_tc[i] * 1e3)
    if inject:
        # Tc II added to the raw flux at inject times the 3-sigma amplitude at z = 0, then normalized and fitted again
        a_inj = inject * 3 * k_tc * sa[1]
        segi = [(w_, f_ * np.exp(-a_inj * profile(w_, tc, s_tc, v, sig)), e_) for w_, f_, e_ in segs]
        pxi = normalize(segi)
        ai, sai, _ = fit(pxi, [profile(pxi[0], fe, s_fe, v, sig), profile(pxi[0], tc, s_tc, v, sig)])
        rec = (ai[1] - a[1]) / a_inj
        out.update(inject=inject, z_inj=ai[1] / sai[1] / k_tc, rec_inj=rec)
        for k in ("tcii_feii_lim3", "tc_fe_lim3", "ew_lim3_mA"):  # the continuum absorbs part of a line
            out[k] = out[k] / min(rec, 1.0) if rec >= REC_MIN else float("nan")
    return out


def main():
    rows = list(csv.DictReader((OUT / "obs.csv").open()))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["source_id"]].append(r)
    res = []
    for sid, rr in sorted(by.items(), key=lambda kv: float(kv[1][0]["G"])):
        try:
            out = analyse_star(rr, inject=1.0)
        except Exception as e:  # a malformed file should not stop the survey
            print(sid, "failed", e)
            continue
        if out is None:
            print(f"{rr[0]['names'][:30]:30s} no usable Tc II or Fe II coverage")
            continue
        out.update(source_id=sid, names=rr[0]["names"], G=rr[0]["G"], bp_rp=rr[0]["bp_rp"],
                   teff_bprp=rr[0]["teff_bprp"], gratings=";".join(sorted({r["grating"] for r in rr})),
                   n_files=len(rr))
        res.append(out)
        print(f"{out['names'][:30]:30s} T {out['T_line']:6.0f} v {out['v_kms']:+5.0f} sig {out['sigma_kms']:4.0f} "
              f"Fe z {out['z_fe']:6.1f} k {out['kappa_fe']:.1f} ({out['n_fe']}) Tc z {out['z_tc']:+5.2f} k {out['kappa']:.2f} "
              f"inj z {out.get('z_inj', float('nan')):4.1f} "
              f"Tc/Fe < {out['tc_fe_lim3']:.2e} EW < {out['ew_lim3_mA']:.1f} mA", flush=True)
    keys = ["source_id", "names", "G", "bp_rp", "teff_bprp", "gratings", "n_files", "T_line", "v_kms", "sigma_kms",
            "n_pix", "n_fe", "z_fe", "kappa_fe", "fe_detected", "n_tc", "tc_lines", "z_tc", "kappa", "tcii_feii",
            "tcii_feii_lim3", "ion_corr", "tc_fe_lim3", "tc_strongest", "ew_lim3_mA", "a_fe", "z_inj", "rec_inj"]
    with (OUT / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in res:
            w.writerow({k: (f"{r[k]:.4g}" if isinstance(r.get(k), float) else r.get(k, "")) for k in keys})
    (OUT / "summary.json").write_text(json.dumps(dict(
        stars=len(res), fe_detected=sum(r["fe_detected"] for r in res),
        max_z_tc=max((r["z_tc"] for r in res), default=None), line_t_frac=LINE_T_FRAC, log_ne=LOG_NE), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", action="store_true")
    ap.add_argument("--fetch", action="store_true")
    a = ap.parse_args()
    if a.query:
        query()
    elif a.fetch:
        fetch()
    else:
        main()
