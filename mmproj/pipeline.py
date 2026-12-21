"""Per-image preparation and evaluation.

One pass over an image produces everything that does not depend on k, the
seed or the feature set: SLIC labels, the raw 24-D descriptor matrix, its
standardized form, the per-annotator ground-truth histograms, and the PCA
projection.  That product is cached on disk, so tuning (9 feature sets x 6
values of k x 5 seeds) never recomputes SLIC.

One subtlety worth defending: the 24 descriptors are standardized **once**,
and every column-subset feature set is then a slice of that matrix.  This is
exactly equivalent to standardizing each subset on its own, because
StandardScaler acts column by column -- removing columns cannot change the
mean or variance of the columns that remain.  It is therefore an optimisation,
not a deviation from "chaque descripteur est centre-reduit sur les
superpixels de l'image".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from . import cluster, config, descriptors
from .data import Sample


@dataclass
class PreparedImage:
    image_id: str
    split: str
    labels: np.ndarray                 # (H, W) int32 superpixel map
    raw: np.ndarray                    # (n, 24) raw descriptors
    std: np.ndarray                    # (n, 24) standardized descriptors
    hists: list[np.ndarray]            # per annotator: (n, G) pixel counts
    pca: np.ndarray | None = None      # (n, m) PCA projection at 95 % variance
    n_pca_components: int = 0
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def n_superpixels(self) -> int:
        return self.raw.shape[0]

    @property
    def n_annotators(self) -> int:
        return len(self.hists)


# --------------------------------------------------------------------------
# Preparation
# --------------------------------------------------------------------------

def _cache_path(split: str, image_id: str) -> Path:
    return config.CACHE_DIR / split / f"{image_id}.npz"


def prepare(sample: Sample, use_cache: bool = True) -> PreparedImage:
    """SLIC + descriptors + standardization + PCA + ground-truth histograms."""
    path = _cache_path(sample.split, sample.image_id)
    if use_cache and path.is_file():
        try:
            return _load_cache(path, sample)
        except Exception:
            pass  # a corrupt or stale cache entry is simply recomputed

    feats = descriptors.extract(sample.image_id, sample.image)
    timings = dict(feats.timings)

    t = time.perf_counter()
    std = StandardScaler().fit_transform(feats.features)
    timings["standardize"] = time.perf_counter() - t

    t = time.perf_counter()
    proj, n_comp = _fit_pca(std)
    timings["pca"] = time.perf_counter() - t

    t = time.perf_counter()
    hists = [cluster.build_gt_histogram(feats.labels, gt) for gt in sample.ground_truths]
    timings["gt_histograms"] = time.perf_counter() - t

    prep = PreparedImage(
        image_id=sample.image_id,
        split=sample.split,
        labels=feats.labels,
        raw=feats.features,
        std=std,
        hists=hists,
        pca=proj,
        n_pca_components=n_comp,
        timings=timings,
    )
    if use_cache:
        _save_cache(path, prep)
    return prep


def _fit_pca(std: np.ndarray) -> tuple[np.ndarray, int]:
    """PCA keeping 95 % of variance, fitted per image on the standardized 24-D.

    The projection is deliberately *not* re-standardized afterwards: rescaling
    the components to unit variance would undo the variance weighting that is
    the whole point of the reduction.
    """
    n_max = min(std.shape)
    pca = PCA(n_components=config.PCA_VARIANCE, svd_solver="full")
    proj = pca.fit_transform(std)
    n_comp = int(pca.n_components_)
    if n_comp < 1:  # pathological constant image
        proj = std[:, :1]
        n_comp = 1
    del n_max
    return proj, n_comp


def _save_cache(path: Path, prep: PreparedImage) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "labels": prep.labels,
        "raw": prep.raw,
        "std": prep.std,
        "pca": prep.pca,
        "n_pca_components": np.int32(prep.n_pca_components),
        "n_hists": np.int32(len(prep.hists)),
        "timing_keys": np.array(list(prep.timings.keys())),
        "timing_values": np.array(list(prep.timings.values())),
    }
    for i, h in enumerate(prep.hists):
        payload[f"hist_{i}"] = h
    # Written to a temporary file and moved into place, so an interrupted run
    # can never leave a half-written cache entry that a later run would trust.
    # numpy appends ".npz" to a *path* without that suffix, so a file handle
    # is passed instead to keep the temporary name exactly as chosen.
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(fh, **payload)
    tmp.replace(path)


def _load_cache(path: Path, sample: Sample) -> PreparedImage:
    with np.load(path, allow_pickle=False) as z:
        n_hists = int(z["n_hists"])
        if n_hists != len(sample.ground_truths):
            raise ValueError("cache annotator count differs from on-disk ground truth")
        timings = dict(zip([str(k) for k in z["timing_keys"]], [float(v) for v in z["timing_values"]]))
        return PreparedImage(
            image_id=sample.image_id,
            split=sample.split,
            labels=z["labels"],
            raw=z["raw"],
            std=z["std"],
            hists=[z[f"hist_{i}"] for i in range(n_hists)],
            pca=z["pca"],
            n_pca_components=int(z["n_pca_components"]),
            timings=timings,
        )


# --------------------------------------------------------------------------
# Feature sets
# --------------------------------------------------------------------------

def design_matrix(prep: PreparedImage, featset: str) -> np.ndarray:
    """The matrix k-means sees for a given feature set."""
    spec = config.FEATURE_SETS[featset]
    if spec["kind"] == "pca":
        assert prep.pca is not None
        return prep.pca
    return prep.std[:, list(spec["cols"])]


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------

def evaluate_image(
    prep: PreparedImage,
    featsets: dict[str, int] | dict[str, tuple[int, ...]],
    seeds: tuple[int, ...] = config.SEEDS,
) -> list[dict]:
    """Run every (feature set, k, seed) on one image and score it.

    ``featsets`` maps a feature-set name to the k, or ks, to run for it.
    Returns one row per (feature set, k, seed), with the ARI already averaged
    over that image's annotators -- the sheet's "calcule contre chaque
    annotateur, puis moyenne".
    """
    rows: list[dict] = []
    for name, ks in featsets.items():
        k_list = (ks,) if isinstance(ks, int) else tuple(ks)
        x = design_matrix(prep, name)
        for k in k_list:
            for seed in seeds:
                t = time.perf_counter()
                assign = cluster.run_kmeans(x, k, seed)
                t_km = time.perf_counter() - t

                t = time.perf_counter()
                k_eff = int(assign.max()) + 1
                ari, per_annotator = cluster.mean_ari_over_annotators(assign, prep.hists, max(k, k_eff))
                t_ari = time.perf_counter() - t

                rows.append({
                    "image_id": prep.image_id,
                    "split": prep.split,
                    "featset": name,
                    "k": k,
                    "seed": seed,
                    "n_dims": x.shape[1],
                    "n_superpixels": prep.n_superpixels,
                    "n_annotators": prep.n_annotators,
                    "ari": ari,
                    "ari_per_annotator": ";".join(f"{v:.6f}" for v in per_annotator),
                    "time_kmeans_s": t_km,
                    "time_ari_s": t_ari,
                })
    return rows


def mean_over_seeds(rows: list[dict]) -> dict[tuple[str, str, int], float]:
    """Average ARI over seeds, per (image, feature set, k).

    The sheet is explicit that the image is the unit of measurement and that
    seeds are averaged *first*; every later statistic consumes this output.
    """
    acc: dict[tuple[str, str, int], list[float]] = {}
    for r in rows:
        acc.setdefault((r["image_id"], r["featset"], r["k"]), []).append(r["ari"])
    return {key: float(np.mean(v)) for key, v in acc.items()}
