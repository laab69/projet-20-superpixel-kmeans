"""CSV output helpers.

pandas is not on the sheet's software list (NumPy, Pillow, SciPy,
scikit-image, scikit-learn), so results are written with the standard
library's ``csv`` module.  Every number is written at full double precision
in the CSV; rounding happens only in printed summaries.
"""

from __future__ import annotations

import csv
import platform
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from . import config


def write_csv(path: Path, rows: Sequence[dict], columns: Iterable[str] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    cols = list(columns) if columns is not None else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow({c: _fmt(r.get(c, "")) for c in cols})
    return path


def read_csv(path: Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _fmt(v):
    # numpy scalars must be unwrapped first: repr(np.float64(0.5)) is the
    # string "np.float64(0.5)" under NumPy 2.x, which would silently poison
    # the CSV for every downstream reader.
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float):
        return repr(v)  # round-trips exactly
    return v


def environment_rows() -> list[dict]:
    """Record the exact software versions -- the sheet says 'Notez les versions'."""
    import numpy
    import PIL
    import scipy
    import skimage
    import sklearn

    return [
        {"component": "python", "version": sys.version.split()[0]},
        {"component": "platform", "version": platform.platform()},
        {"component": "numpy", "version": numpy.__version__},
        {"component": "scipy", "version": scipy.__version__},
        {"component": "scikit-image", "version": skimage.__version__},
        {"component": "scikit-learn", "version": sklearn.__version__},
        {"component": "pillow", "version": PIL.__version__},
    ]


def write_environment() -> Path:
    return write_csv(config.RESULTS_DIR / "environment.csv", environment_rows())
