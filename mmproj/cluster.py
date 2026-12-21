"""K-means over superpixels, and ARI against each human annotator.

ARI is defined on *pixels*: a superpixel clustering is turned into a pixel
partition by giving every pixel of a superpixel its cluster label, and that
partition is compared with each annotator's segmentation.  The sheet's
reference value (two annotators agree at ARI 0.68) is a pixel-level number.

Expanding to pixels for every (image, k, seed, annotator) would dominate the
run time, so the contingency table is accumulated over superpixels instead:

    H[s, g] = number of pixels of superpixel s carrying ground-truth label g
    N[c, g] = sum of H[s, g] over the superpixels s assigned to cluster c

H depends only on SLIC and the annotator, so it is computed once per image and
reused for every k, seed and feature set.  N is exactly the pixel-level
contingency table, and ARI is a function of that table alone, so this is an
identity, not an approximation -- ``selftest.py`` asserts equality with
``sklearn.metrics.adjusted_rand_score`` on real images.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from . import config


# --------------------------------------------------------------------------
# Ground-truth contingency
# --------------------------------------------------------------------------

def build_gt_histogram(labels: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """H[s, g]: pixels of superpixel s carrying ground-truth label g.

    Superpixels straddle ground-truth boundaries, so rows are not one-hot;
    keeping the full histogram is what makes the ARI exact rather than a
    majority-vote approximation.
    """
    if labels.shape != gt.shape:
        raise ValueError(f"shape mismatch: labels {labels.shape} vs gt {gt.shape}")
    n_sp = int(labels.max()) + 1
    n_gt = int(gt.max()) + 1
    flat = labels.ravel().astype(np.int64) * n_gt + gt.ravel().astype(np.int64)
    return np.bincount(flat, minlength=n_sp * n_gt).reshape(n_sp, n_gt).astype(np.float64)


def contingency_from_assignment(assign: np.ndarray, hist: np.ndarray, k: int) -> np.ndarray:
    """Pixel-level contingency table between the clustering and one annotator."""
    out = np.zeros((k, hist.shape[1]), dtype=np.float64)
    for c in range(k):
        sel = assign == c
        if sel.any():
            out[c] = hist[sel].sum(axis=0)
    return out


def ari_from_contingency(table: np.ndarray) -> float:
    """Adjusted Rand Index computed from a contingency table of pixel counts.

    ARI = (I - E) / (M - E) with
        I = sum_ij C(n_ij, 2), E = (sum_i C(a_i,2) * sum_j C(b_j,2)) / C(n,2),
        M = (sum_i C(a_i,2) + sum_j C(b_j,2)) / 2.
    Counts stay well inside the exact-integer range of float64 for BSDS-sized
    images (n ~ 1.5e5 gives C(n,2) ~ 1.2e10 against an exact limit of 9e15).
    """
    n = table.sum()
    if n < 2:
        return 1.0
    a = table.sum(axis=1)
    b = table.sum(axis=0)

    def comb2(x: np.ndarray | float) -> float:
        return float(np.sum(x * (x - 1.0) / 2.0))

    index = comb2(table)
    sum_a = comb2(a)
    sum_b = comb2(b)
    total_pairs = n * (n - 1.0) / 2.0
    expected = sum_a * sum_b / total_pairs
    maximum = 0.5 * (sum_a + sum_b)
    denom = maximum - expected
    if denom == 0.0:
        # Both partitions are degenerate in the same way (one block, or all
        # singletons): sklearn defines this case as perfect agreement.
        return 1.0
    return float((index - expected) / denom)


def mean_ari_over_annotators(assign: np.ndarray, hists: list[np.ndarray], k: int) -> tuple[float, list[float]]:
    """ARI against each annotator, then averaged -- as the sheet prescribes."""
    per = [ari_from_contingency(contingency_from_assignment(assign, h, k)) for h in hists]
    return float(np.mean(per)), per


# --------------------------------------------------------------------------
# Clustering
# --------------------------------------------------------------------------

def run_kmeans(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """K-means on the standardized descriptor matrix; returns superpixel labels.

    n_init and max_iter are pinned in config rather than left to the library
    default so that a future scikit-learn release cannot silently change the
    protocol.  If an image yields fewer superpixels than k (never observed at
    400 segments, but possible in principle), k is clipped so the run cannot
    crash mid-experiment.
    """
    k_eff = min(k, x.shape[0])
    km = KMeans(
        n_clusters=k_eff,
        n_init=config.KMEANS_N_INIT,
        max_iter=config.KMEANS_MAX_ITER,
        random_state=seed,
    )
    return km.fit_predict(x).astype(np.int32, copy=False)
