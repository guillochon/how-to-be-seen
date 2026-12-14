"""Rerun the archival Tc limits of the paper's stars whose opacity calibration had too few Fe test lines.

The calibration of scripts/tc_limits.py tests the method on N_FE unsaturated Fe lines, but its line list kept only
lines with log gf - theta chi above -3 (Fe I) and -5 (Fe II). Near solar Fe, and in A stars, few of those are
unsaturated, so the instrument that sets the limit could have few or no test lines and pass at factor 1 untested.
This reran tc_limits.main with the deeper Fe line list (cuts FE_CUT, no limit on the lines examined) for every star
of paper/data/archival_limits.csv whose limiting instrument had fewer than N_FE test lines, writing to
research/fe_recal/. research/fe_recal/summary.csv compares each star's old and new limit, opacity factor and Delta K.
The deeper list is now the default of tc_limits.fe_lines, and these results were copied into research/tc_limits/,
so rerunning this script compares the new limits with themselves.

    uv run python scripts/fe_recal.py [key ...] [--workers 8]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tc_limits as T  # noqa: E402
import twin_limits as W  # noqa: E402

OLD = T.OUT
OUT = T.ROOT / "research" / "fe_recal"
TABLE = T.ROOT / "paper" / "data" / "archival_limits.csv"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def n_fe(b: dict, inst: str) -> int:
    return sum(r["instrument"] == inst for r in b["fe_lines"])


def candidates() -> dict[str, dict]:
    """Paper stars (key -> table row) whose limiting instrument had fewer than N_FE Fe test lines."""
    rows = {norm(r["star"]): r for r in csv.DictReader(TABLE.open(encoding="utf-8"))}
    out = {}
    for key, star in T.STARS.items():
        path = OLD / f"{key}.json"
        row = rows.get(norm(star.name)) or rows.get(norm(key))
        if not row or not path.exists():
            continue
        b = json.loads(path.read_text())
        cal = b["best"].get("calibrated")
        if cal and n_fe(b, cal["instrument"]) < T.N_FE:
            out[key] = row
    return out


def run(key: str) -> dict:
    T.OUT, T.fe_lines = OUT, W.fe_lines
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            sys.argv = ["tc_limits.py", key]
            T.main()
    except SystemExit as e:
        return dict(key=key, error=str(e))
    (OUT / key / "log.txt").write_text(log.getvalue(), encoding="utf-8")
    old, new = (json.loads((d / f"{key}.json").read_text()) for d in (OLD, OUT))
    oc, nc = old["best"]["calibrated"], new["best"].get("calibrated")
    return dict(key=key, old_instrument=oc["instrument"], old_n_fe=n_fe(old, oc["instrument"]),
                old_factor=oc["blanket"], old_limit=round(oc["log_eps"], 2),
                new_instrument=nc and nc["instrument"], new_n_fe=nc and n_fe(new, nc["instrument"]),
                new_factor=nc and nc["blanket"], new_limit=nc and round(nc["log_eps"], 2),
                calibration=" ".join(f"{k}:x{v:g}/{n_fe(new, k)}" for k, v in sorted(new["calibration"].items())),
                untrusted=" ".join(sorted(set(new["spectra"]) - set(new["calibration"]))))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    cand = candidates()
    keys = a.keys or sorted(cand)
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"{len(keys)} stars", flush=True)
    rows = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in zip(keys, ex.map(run, keys), strict=True):
            if "error" in r:
                print(f"{k:14s} error: {r['error']}", flush=True)
                continue
            t = cand[k]
            thr = float(t["log_eps_tc_threshold_own"])
            r.update(star=t["star"], host_class=t["host_class"], paper_limit=float(t["log_eps_tc_max"]),
                     paper_factor=t["opacity_factor"], threshold=thr, paper_delta_K=float(t["delta_K"]),
                     new_delta_K=None if r["new_limit"] is None else round((r["new_limit"] - thr) / 10, 3),
                     shift=None if r["new_limit"] is None else round(r["new_limit"] - r["old_limit"], 2))
            rows.append(r)
            print(f"{k:14s} {t['host_class']:12s} {r['old_instrument']} {r['old_n_fe']:2d} lines x{r['old_factor']:g} "
                  f"{r['old_limit']:+.2f} -> {r['new_instrument']} {r['new_n_fe']} lines x{r['new_factor']} "
                  f"{r['new_limit']}  dK {r['paper_delta_K']} -> {r['new_delta_K']}", flush=True)
    fields = ["key", "star", "host_class", "paper_limit", "paper_factor", "old_instrument", "old_n_fe", "old_factor",
              "old_limit", "new_instrument", "new_n_fe", "new_factor", "new_limit", "shift", "threshold",
              "paper_delta_K", "new_delta_K", "calibration", "untrusted"]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["key"]))


if __name__ == "__main__":
    main()
