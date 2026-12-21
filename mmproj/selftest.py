"""Correctness checks on 5 images, run before the full experiment.

These are the claims the experiment rests on.  Each is checked against an
independent reference rather than against itself:

  1. SLIC returns close to the 400 superpixels the protocol asks for.
  2. The descriptor matrix has exactly 24 finite columns in the declared order.
  3. The fast contingency-based ARI equals sklearn's adjusted_rand_score
     computed on the fully expanded pixel partition.  This is the one real
     optimisation in the code, so it is checked to 1e-12 on real images.
  4. Standardizing the 24 columns then slicing equals standardizing the slice
     -- the assumption that lets every feature set share one scaler.
  5. Inter-annotator ARI lands near the sheet's 0.68 reference on val, which
     validates the whole ground-truth loading path end to end.
  6. PCA at 95 % variance keeps a sensible number of components.

Run:  python -m mmproj.selftest
"""

from __future__ import annotations

import sys
import time

import numpy as np
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from . import cluster, config, pipeline
from .data import BSDS500

N_CHECK_IMAGES = 5
TOL = 1e-12


class CheckFailure(AssertionError):
    pass


def _check(ok: bool, label: str, detail: str = "") -> bool:
    mark = "PASS" if ok else "FAIL"
    print(f"  [{mark}] {label}" + (f"  -- {detail}" if detail else ""))
    if not ok:
        raise CheckFailure(f"{label}: {detail}")
    return ok


def main() -> int:
    print("=" * 78)
    print("SELF-TEST on", N_CHECK_IMAGES, "val images")
    print("=" * 78)

    ds = BSDS500()
    ids = ds.tuning_ids()[:N_CHECK_IMAGES]
    print(f"val images available: {len(ds.tuning_ids())}  (protocol expects 100)")
    print(f"test images available: {len(ds.image_ids('test'))}  (protocol uses first 100)")
    print(f"checking: {', '.join(ids)}\n")

    inter_annotator = []

    for image_id in ids:
        print(f"- image {image_id}")
        t0 = time.perf_counter()
        sample = ds.load("val", image_id)
        t_load = time.perf_counter() - t0

        prep = pipeline.prepare(sample, use_cache=False)
        h, w = sample.shape

        # 1 -- SLIC ------------------------------------------------------
        n_sp = prep.n_superpixels
        _check(
            250 <= n_sp <= 500,
            f"SLIC produced {n_sp} superpixels",
            f"target {config.SLIC_N_SEGMENTS}; SLIC does not guarantee the exact count",
        )
        _check(
            set(np.unique(prep.labels)) == set(range(n_sp)),
            "superpixel labels are contiguous 0..n-1",
        )

        # 2 -- descriptors ----------------------------------------------
        _check(prep.raw.shape == (n_sp, 24), f"descriptor matrix is {prep.raw.shape}")
        _check(np.isfinite(prep.raw).all(), "all 24 descriptors are finite")
        lbp_block = prep.raw[:, 8:18]
        _check(
            np.allclose(lbp_block.sum(axis=1), 1.0, atol=1e-9),
            "LBP histograms (10 bins) are normalised to 1",
        )
        _check(
            np.all(prep.raw[:, 22] >= 0) and np.all(prep.raw[:, 22] <= 1 + 1e-9),
            "eccentricity in [0, 1]",
        )
        _check(
            np.all(prep.raw[:, 23] > 0) and np.all(prep.raw[:, 23] <= 1 + 1e-9),
            "solidity in (0, 1]",
        )
        _check(
            abs(prep.raw[:, 21].sum() - h * w) < 1e-6,
            "superpixel areas sum to the pixel count",
            f"{prep.raw[:, 21].sum():.0f} vs {h * w}",
        )

        # 3 -- standardization -------------------------------------------
        mu = prep.std.mean(axis=0)
        sd = prep.std.std(axis=0)
        _check(np.allclose(mu, 0, atol=1e-9), "standardized columns have zero mean")
        _check(
            np.all((np.abs(sd - 1) < 1e-9) | (sd < 1e-9)),
            "standardized columns have unit variance (or are constant)",
        )
        subset = list(config.BASE_COLS)
        direct = StandardScaler().fit_transform(prep.raw[:, subset])
        _check(
            np.allclose(direct, prep.std[:, subset], atol=1e-9),
            "slicing the standardized 24 == standardizing the slice",
        )

        # 4 -- ARI identity ----------------------------------------------
        assign = cluster.run_kmeans(pipeline.design_matrix(prep, "full24"), 5, 0)
        pixel_pred = assign[prep.labels].ravel()
        worst = 0.0
        for gt, hist in zip(sample.ground_truths, prep.hists):
            ref = adjusted_rand_score(gt.ravel(), pixel_pred)
            fast = cluster.ari_from_contingency(
                cluster.contingency_from_assignment(assign, hist, 5)
            )
            worst = max(worst, abs(ref - fast))
        _check(
            worst < TOL,
            f"fast ARI == sklearn pixel ARI over {sample.n_annotators} annotators",
            f"max |diff| = {worst:.3e}",
        )

        # 5 -- inter-annotator agreement ----------------------------------
        gts = sample.ground_truths
        pairs = [
            adjusted_rand_score(gts[i].ravel(), gts[j].ravel())
            for i in range(len(gts))
            for j in range(i + 1, len(gts))
        ]
        if pairs:
            inter_annotator.extend(pairs)

        # 6 -- PCA ---------------------------------------------------------
        _check(
            1 <= prep.n_pca_components <= 24,
            f"PCA at 95 % variance kept {prep.n_pca_components}/24 components",
        )

        tl = prep.timings
        print(
            f"       {h}x{w}px, {sample.n_annotators} annotators | "
            f"load {t_load*1000:.0f}ms  slic {tl['slic']*1000:.0f}ms  "
            f"desc {tl['descriptors']*1000:.0f}ms  std {tl['standardize']*1000:.1f}ms  "
            f"pca {tl['pca']*1000:.1f}ms  gt-hist {tl['gt_histograms']*1000:.0f}ms"
        )

    # 7 -- the sheet's reference value -----------------------------------
    print()
    mean_ia = float(np.mean(inter_annotator))
    _check(
        0.55 <= mean_ia <= 0.80,
        f"mean inter-annotator ARI = {mean_ia:.3f}",
        "sheet's reference for val images is 0.68",
    )

    # 8 -- a real comparison on these 5 images ---------------------------
    print("\nQuick ARI on these 5 images (k=5, seeds 0-4):")
    sets = {"base5": 5, "full24": 5, "pca95": 5}
    per_set: dict[str, list[float]] = {s: [] for s in sets}
    for image_id in ids:
        prep = pipeline.prepare(ds.load("val", image_id), use_cache=False)
        rows = pipeline.evaluate_image(prep, sets)
        agg = pipeline.mean_over_seeds(rows)
        for s in sets:
            per_set[s].append(agg[(image_id, s, 5)])
    for s, vals in per_set.items():
        print(f"  {config.FEATURE_SETS[s]['label']:<16} ARI = {np.mean(vals):.4f}")
    d = np.array(per_set["full24"]) - np.array(per_set["base5"])
    print(f"  paired diff (24 - 5) on 5 images = {d.mean():+.4f}  "
          f"(indicative only; the real CI needs the 100 test images)")

    print("\n" + "=" * 78)
    print("ALL CHECKS PASSED")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CheckFailure as exc:
        print(f"\nSELF-TEST FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
