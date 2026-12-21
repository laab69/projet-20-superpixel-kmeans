"""SLIC superpixels and the 24 frozen descriptors.

Column layout (see config.FEATURE_NAMES / config.GROUPS):

    0-2    mean Lab                        (color,   3)
    3-4    normalised centroid (y, x)      (pos,     2)
    5-7    Lab standard deviation          (lab_std, 3)
    8-17   LBP uniform histogram, 10 bins  (lbp,    10)
    18-20  Gaussian gradient magnitude     (grad,    3)
    21-23  area, eccentricity, solidity    (shape,   3)

All per-superpixel statistics are accumulated with label-indexed reductions
rather than Python loops, so cost is linear in pixels and independent of the
number of superpixels.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from skimage import img_as_ubyte
from skimage.color import rgb2gray, rgb2lab
from skimage.feature import local_binary_pattern
from skimage.measure import regionprops
from skimage.segmentation import slic

from . import config


@dataclass
class ImageFeatures:
    """Everything derived from one image that does not depend on k or seed."""

    image_id: str
    labels: np.ndarray            # (H, W) int32, superpixel id 0..n-1
    features: np.ndarray          # (n, 24) float64, raw (not standardized)
    n_superpixels: int
    timings: dict[str, float] = field(default_factory=dict)


def compute_slic(image_rgb: np.ndarray) -> np.ndarray:
    """SLIC with the frozen settings: 400 segments, compactness 10, sigma 1.

    ``start_label=0`` makes superpixel ids line up with feature-matrix rows.
    scikit-image converts RGB to Lab internally for 3-channel input, which is
    the colour space SLIC is defined in (Achanta et al. 2012).
    """
    return slic(
        image_rgb,
        n_segments=config.SLIC_N_SEGMENTS,
        compactness=config.SLIC_COMPACTNESS,
        sigma=config.SLIC_SIGMA,
        start_label=0,
        channel_axis=-1,
    ).astype(np.int32, copy=False)


def _labelled_mean(values: np.ndarray, labels_flat: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Per-label mean of a flat value array, via bincount (linear in pixels)."""
    return np.bincount(labels_flat, weights=values.ravel(), minlength=counts.size) / counts


def compute_descriptors(image_rgb: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, dict[str, float]]:
    """Return the (n_superpixels, 24) raw descriptor matrix and sub-timings."""
    t_all = time.perf_counter()
    h, w = labels.shape
    n = int(labels.max()) + 1
    labels_flat = labels.ravel()
    counts = np.bincount(labels_flat, minlength=n).astype(np.float64)
    # SLIC with start_label=0 yields contiguous non-empty labels; guard anyway
    # so a degenerate superpixel can never divide by zero.
    safe_counts = np.where(counts > 0, counts, 1.0)

    feats = np.zeros((n, 24), dtype=np.float64)

    # ---- colour: mean Lab, and Lab standard deviation --------------------
    lab = rgb2lab(image_rgb)                       # (H, W, 3) float64
    for c in range(3):
        chan = lab[..., c]
        mean = _labelled_mean(chan, labels_flat, safe_counts)
        mean_sq = _labelled_mean(chan ** 2, labels_flat, safe_counts)
        # Population variance; clipped because catastrophic cancellation can
        # push E[x^2]-E[x]^2 a few ulps below zero on constant regions.
        var = np.maximum(mean_sq - mean ** 2, 0.0)
        feats[:, 0 + c] = mean
        feats[:, 5 + c] = np.sqrt(var)

    # ---- position: centroid, normalised to [0, 1] by image size ----------
    yy, xx = np.indices((h, w), dtype=np.float64)
    feats[:, 3] = _labelled_mean(yy, labels_flat, safe_counts) / max(h - 1, 1)
    feats[:, 4] = _labelled_mean(xx, labels_flat, safe_counts) / max(w - 1, 1)

    # ---- texture: LBP uniform histogram, 10 bins -------------------------
    # LBP thresholds each neighbour against the centre pixel.  On float input
    # that comparison is decided by differences of a few ulps in flat regions,
    # which scikit-image warns about; Ojala et al. (2002) define LBP on
    # quantised grey levels.  An 8-bit grey image is therefore used here, and
    # only here -- it is the standard, reproducible input for this descriptor.
    gray_u8 = img_as_ubyte(rgb2gray(image_rgb))
    lbp = local_binary_pattern(gray_u8, config.LBP_P, config.LBP_R, config.LBP_METHOD)
    lbp_codes = lbp.astype(np.int64).ravel()
    nb = config.LBP_N_BINS
    np.clip(lbp_codes, 0, nb - 1, out=lbp_codes)
    joint = np.bincount(labels_flat * nb + lbp_codes, minlength=n * nb).reshape(n, nb)
    feats[:, 8:8 + nb] = joint / safe_counts[:, None]   # normalised histogram

    # ---- texture: gradient magnitude at 3 scales -------------------------
    # The gradient is taken on the Lab L channel rather than on the 8-bit
    # grey image: L is perceptually uniform, so a given gradient magnitude
    # means the same thing in dark and bright regions, and it keeps the
    # gradient in the same colour space as the colour descriptors.
    gray = lab[..., 0]
    for i, s in enumerate(config.GRADIENT_SIGMAS):
        gm = ndi.gaussian_gradient_magnitude(gray, sigma=s)
        feats[:, 18 + i] = _labelled_mean(gm, labels_flat, safe_counts)

    # ---- shape: area, eccentricity, solidity -----------------------------
    # regionprops needs 1-based labels; a region absent from the map would be
    # skipped, hence the explicit index from prop.label.
    props = regionprops(labels + 1)
    for prop in props:
        i = prop.label - 1
        feats[i, 21] = prop.area
        feats[i, 22] = prop.eccentricity
        feats[i, 23] = prop.solidity

    return feats, {"descriptors": time.perf_counter() - t_all}


def extract(image_id: str, image_rgb: np.ndarray) -> ImageFeatures:
    """Run SLIC then the 24 descriptors, recording the time of each stage."""
    t0 = time.perf_counter()
    labels = compute_slic(image_rgb)
    t_slic = time.perf_counter() - t0

    feats, sub = compute_descriptors(image_rgb, labels)

    timings = {"slic": t_slic, "descriptors": sub["descriptors"]}
    return ImageFeatures(
        image_id=image_id,
        labels=labels,
        features=feats,
        n_superpixels=feats.shape[0],
        timings=timings,
    )
