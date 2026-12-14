"""Gzip the downloaded spectra in place to save disk space: x.fits becomes x.fits.gz and x.s becomes x.s.gz.

Lossless: each copy is decompressed and compared byte for byte with its original before the original is deleted.
The scripts read either form (scripts/specfiles.py), and the fetch scripts skip files that are there gzipped.
Files the archives serve gzipped (IUE .mxhi.gz) are left alone. Rerunning resumes where an interrupted run stopped.

    python scripts/gzip_spectra.py               # every spectrum folder
    python scripts/gzip_spectra.py --dry-run     # count the files and their size, change nothing
    python scripts/gzip_spectra.py research/spectra/hd27295 --workers 4
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = [ROOT / "research" / d for d in ("spectra", "spectra_twins", "spectra_epochs", "wd_tc/hst")]
SUFFIXES = (".fits", ".s")
CHUNK = 1 << 22


def sha(stream) -> str:
    h = hashlib.sha256()
    while block := stream.read(CHUNK):
        h.update(block)
    return h.hexdigest()


def compress(path: str) -> tuple[int, int]:
    """Gzip one file, check the copy and delete the original; (bytes before, bytes after)."""
    src = Path(path)
    dst = src.with_name(src.name + ".gz")
    tmp = src.with_name(src.name + ".gz.part")
    size = src.stat().st_size
    if not dst.exists():
        with src.open("rb") as fi, gzip.open(tmp, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, CHUNK)
        os.replace(tmp, dst)
    with src.open("rb") as a, gzip.open(dst, "rb") as b:
        if sha(a) != sha(b):
            dst.unlink()
            raise RuntimeError(f"{src}: the gzipped copy differs from the original; original kept")
    src.unlink()
    return size, dst.stat().st_size


def targets(folders: list[Path]) -> list[Path]:
    out = []
    for folder in folders:
        for dirpath, _, names in os.walk(folder):
            out += [Path(dirpath) / n for n in names if n.endswith(SUFFIXES)]
    return sorted(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("folders", nargs="*", type=Path, help="folders to compress (default: every spectrum folder)")
    ap.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if sys.platform == "win32":  # below-normal priority; the workers inherit it
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x4000)  # BELOW_NORMAL_PRIORITY_CLASS
    else:
        os.nice(10)
    for part in Path(ROOT / "research").rglob("*.gz.part"):
        part.unlink()  # left by an interrupted run
    files = targets(a.folders or FOLDERS)
    total = sum(f.stat().st_size for f in files)
    print(f"{len(files)} files, {total / 1e9:.1f} GB", flush=True)
    if a.dry_run or not files:
        return
    before = after = 0
    with ProcessPoolExecutor(a.workers) as ex:
        for i, (b, c) in enumerate(ex.map(compress, map(str, files), chunksize=16), 1):
            before, after = before + b, after + c
            if i % 2000 == 0 or i == len(files):
                print(f"{i}/{len(files)}  {before / 1e9:.1f} GB -> {after / 1e9:.1f} GB", flush=True)
    print(f"saved {(before - after) / 1e9:.1f} GB ({before / max(after, 1):.2f}x)")


if __name__ == "__main__":
    main()
