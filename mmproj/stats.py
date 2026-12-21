"""Paired comparison and the bootstrap confidence interval.

The sheet fixes the statistics completely:
  * the image is the unit of measurement; seeds are averaged per image first;
  * two methods are compared by the per-image difference, then its mean;
  * the 95 % CI is a bootstrap over images with 10 000 resamples.

The bootstrap resamples *image indices*, so the two methods are always
resampled together.  That is what makes the interval a paired one: it
describes the uncertainty of the mean difference, not the much wider
uncertainty of each method's own mean.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config


@dataclass(frozen=True)
class CIResult:
    n_images: int
    mean: float
    ci_low: float
    ci_high: float
    std: float

    def as_row(self) -> dict:
        return {
            "n_images": self.n_images,
            "mean": self.mean,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "std": self.std,
        }


def bootstrap_mean(
    values: np.ndarray,
    n_resamples: int = config.N_BOOTSTRAP,
    seed: int = config.BOOTSTRAP_SEED,
    alpha: float = config.CI_ALPHA,
) -> CIResult:
    """Percentile bootstrap CI of the mean of a per-image quantity."""
    values = np.asarray(values, dtype=np.float64)
    n = values.size
    if n == 0:
        raise ValueError("no images to bootstrap")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return CIResult(
        n_images=n,
        mean=float(values.mean()),
        ci_low=float(lo),
        ci_high=float(hi),
        std=float(values.std(ddof=1)) if n > 1 else 0.0,
    )


def paired_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image difference a - b, with the pairing checked by length."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"unpaired inputs: {a.shape} vs {b.shape}")
    return a - b


def paired_bootstrap(a: np.ndarray, b: np.ndarray, **kw) -> CIResult:
    """Bootstrap CI of the mean paired difference a - b over images."""
    return bootstrap_mean(paired_difference(a, b), **kw)


def verdict(ci: CIResult, threshold: float = config.HYPOTHESIS_THRESHOLD) -> str:
    """Apply the sheet's three-way rule to a CI on ARI(24) - ARI(5).

    Hypothesis: "adding the 19 texture and shape descriptors does not improve
    ARI by more than 0.02".  Success criterion: the CI's upper bound < 0.02.

      * confirmed -- the criterion is met: the whole interval lies below 0.02;
      * refuted   -- the interval excludes the criterion from below, i.e. the
                     improvement is at least 0.02 across the whole interval;
      * undecided -- the interval straddles 0.02, so the data do not separate
                     the two cases.
    """
    if ci.ci_high < threshold:
        return "confirmed"
    if ci.ci_low >= threshold:
        return "refuted"
    return "undecided"
