"""Spectra on disk may be gzipped (scripts/gzip_spectra.py): x.fits is then stored as x.fits.gz and x.s as x.s.gz.
astropy and numpy read either; these helpers find whichever is there.

    on_disk(path)               path, or path + ".gz" if only that exists
    have(path)                  whether a non-empty copy of path exists, plain or gzipped
    plain(path)                 the name without the added ".gz"
    spectra_in(folder, pattern) files matching pattern, plain or gzipped, sorted by their plain names
"""

from __future__ import annotations

from pathlib import Path

# Files that the archives themselves serve gzipped; their .gz is part of the name, not added by gzip_spectra.py.
NATIVE_GZ = (".mxhi.gz",)


def on_disk(path: str | Path) -> Path:
    p = Path(path)
    if p.exists():
        return p
    g = p.with_name(p.name + ".gz")
    return g if g.exists() else p


def have(path: str | Path) -> bool:
    p = on_disk(path)
    return p.exists() and p.stat().st_size > 0


def plain(path: str | Path) -> Path:
    p = Path(path)
    if p.name.endswith(".gz") and not p.name.endswith(NATIVE_GZ):
        return p.with_name(p.name[:-3])
    return p


def spectra_in(folder: str | Path, pattern: str) -> list[Path]:
    folder = Path(folder)
    found: dict[Path, Path] = {}
    for f in [*folder.glob(pattern + ".gz"), *folder.glob(pattern)]:  # a plain copy wins over a gzipped one
        found[plain(f)] = f
    return [found[k] for k in sorted(found)]
