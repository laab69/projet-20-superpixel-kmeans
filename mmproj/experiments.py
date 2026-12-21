"""The experiment itself: tuning on val, one measurement pass on test, and
the two studies (group ablation, PCA at 95 % variance).

Order matters and is enforced by main.py:

    1. tune()     -- only val images are ever touched here;
    2. measure()  -- the first 100 test images, once, with k frozen;
    3. analyse()  -- statistics only, no new clustering.

Every feature set receives the identical tuning effort: the same k grid, the
same val images, the same five seeds.  That is required by the sheet
("Donnez a chaque methode comparee le meme effort de reglage") and it is what
makes the ablation differences attributable to the descriptors rather than to
an unequal search.
"""

from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from . import config, pipeline, stats, tables
from .data import BSDS500


# --------------------------------------------------------------------------
# Step 4 -- tune k on the 100 val images
# --------------------------------------------------------------------------

def tune(ds: BSDS500, image_ids: list[str] | None = None, verbose: bool = True) -> dict[str, int]:
    ids = image_ids if image_ids is not None else ds.tuning_ids()
    if verbose:
        print(f"\n[tune] {len(ids)} val images x {len(config.FEATURE_SETS)} feature sets "
              f"x {len(config.K_GRID)} values of k x {len(config.SEEDS)} seeds")

    featsets = {name: config.K_GRID for name in config.FEATURE_SETS}
    all_rows: list[dict] = []
    t_start = time.perf_counter()

    for i, image_id in enumerate(ids, 1):
        prep = pipeline.prepare(ds.load("val", image_id))
        all_rows.extend(pipeline.evaluate_image(prep, featsets))
        if verbose and (i % 10 == 0 or i == len(ids)):
            print(f"       {i}/{len(ids)} images  ({time.perf_counter() - t_start:.0f}s)")

    per_image = pipeline.mean_over_seeds(all_rows)

    # Mean over images, per (feature set, k).  The image is the unit, so this
    # is a plain mean of per-image scores, never a mean over seeds x images.
    grid: dict[tuple[str, int], list[float]] = defaultdict(list)
    for (image_id, featset, k), v in per_image.items():
        grid[(featset, k)].append(v)

    rows = []
    for name in config.FEATURE_SETS:
        for k in config.K_GRID:
            vals = np.array(grid[(name, k)])
            rows.append({
                "featset": name,
                "label": config.FEATURE_SETS[name]["label"],
                "k": k,
                "n_images": vals.size,
                "mean_ari": float(vals.mean()),
                "std_ari": float(vals.std(ddof=1)),
                "sem_ari": float(vals.std(ddof=1) / np.sqrt(vals.size)),
            })
    tables.write_csv(config.RESULTS_DIR / "val_tuning.csv", rows)

    # Pick k per feature set: highest mean val ARI, smallest k on a tie
    # (a tie-break fixed in advance, so no judgement enters the choice).
    chosen: dict[str, int] = {}
    chosen_rows = []
    for name in config.FEATURE_SETS:
        cand = [(r["mean_ari"], -r["k"], r["k"]) for r in rows if r["featset"] == name]
        best = max(cand)
        chosen[name] = best[2]
        chosen_rows.append({
            "featset": name,
            "label": config.FEATURE_SETS[name]["label"],
            "chosen_k": best[2],
            "val_mean_ari": best[0],
        })
    tables.write_csv(config.RESULTS_DIR / "chosen_k.csv", chosen_rows)
    tables.write_csv(config.RESULTS_DIR / "val_runs_raw.csv", all_rows)

    if verbose:
        print("[tune] k chosen on val:")
        for r in chosen_rows:
            print(f"       {r['label']:<16} k={r['chosen_k']}  (val ARI {r['val_mean_ari']:.4f})")
    return chosen


# --------------------------------------------------------------------------
# Step 5 -- one measurement pass on the first 100 test images
# --------------------------------------------------------------------------

def measure(
    ds: BSDS500,
    chosen_k: dict[str, int],
    image_ids: list[str] | None = None,
    verbose: bool = True,
) -> tuple[list[str], dict[str, np.ndarray], list[dict]]:
    """Run every feature set once on test, at its val-chosen k, 5 seeds.

    Returns the image order, a per-feature-set vector of per-image ARI
    (seeds already averaged), and the raw rows.
    """
    ids = image_ids if image_ids is not None else ds.measurement_ids()
    if verbose:
        print(f"\n[measure] {len(ids)} test images, settings frozen, "
              f"{len(config.SEEDS)} seeds -- this pass happens exactly once")

    all_rows: list[dict] = []
    prep_rows: list[dict] = []
    t_start = time.perf_counter()

    for i, image_id in enumerate(ids, 1):
        t = time.perf_counter()
        sample = ds.load("test", image_id)
        t_load = time.perf_counter() - t

        prep = pipeline.prepare(sample)
        all_rows.extend(pipeline.evaluate_image(prep, dict(chosen_k)))

        prep_rows.append({
            "image_id": image_id,
            "height": sample.shape[0],
            "width": sample.shape[1],
            "n_superpixels": prep.n_superpixels,
            "n_annotators": prep.n_annotators,
            "n_pca_components": prep.n_pca_components,
            "time_load_s": t_load,
            **{f"time_{k}_s": v for k, v in prep.timings.items()},
        })
        if verbose and (i % 10 == 0 or i == len(ids)):
            print(f"          {i}/{len(ids)} images  ({time.perf_counter() - t_start:.0f}s)")

    tables.write_csv(config.RESULTS_DIR / "test_runs_raw.csv", all_rows)
    tables.write_csv(config.RESULTS_DIR / "test_image_info.csv", prep_rows)

    per_image = pipeline.mean_over_seeds(all_rows)
    matrix = {
        name: np.array([per_image[(img, name, chosen_k[name])] for img in ids])
        for name in config.FEATURE_SETS
    }

    long_rows = [
        {"image_id": img, "featset": name, "k": chosen_k[name],
         "ari_mean_over_seeds": float(matrix[name][j])}
        for j, img in enumerate(ids)
        for name in config.FEATURE_SETS
    ]
    tables.write_csv(config.RESULTS_DIR / "test_per_image.csv", long_rows)

    _write_timing(prep_rows, all_rows)
    return ids, matrix, all_rows


def _write_timing(prep_rows: list[dict], run_rows: list[dict]) -> None:
    """Time per step, as the sheet's 'Mesures' column requires."""
    rows = []
    for stage in ("load", "slic", "descriptors", "standardize", "pca", "gt_histograms"):
        key = f"time_{stage}_s"
        vals = np.array([r[key] for r in prep_rows if key in r], dtype=np.float64)
        if vals.size:
            rows.append({
                "stage": stage,
                "unit": "per image",
                "n": vals.size,
                "mean_s": float(vals.mean()),
                "median_s": float(np.median(vals)),
                "total_s": float(vals.sum()),
            })
    for stage, key in (("kmeans", "time_kmeans_s"), ("ari", "time_ari_s")):
        vals = np.array([r[key] for r in run_rows], dtype=np.float64)
        rows.append({
            "stage": stage,
            "unit": "per (image, feature set, seed)",
            "n": vals.size,
            "mean_s": float(vals.mean()),
            "median_s": float(np.median(vals)),
            "total_s": float(vals.sum()),
        })
    tables.write_csv(config.RESULTS_DIR / "timing.csv", rows)


# --------------------------------------------------------------------------
# Step 6 -- the hypothesis, the ablation study and the PCA study
# --------------------------------------------------------------------------

def analyse(ids: list[str], matrix: dict[str, np.ndarray], chosen_k: dict[str, int],
            verbose: bool = True) -> dict:
    out: dict = {}

    # -- the hypothesis -------------------------------------------------
    ci = stats.paired_bootstrap(matrix["full24"], matrix["base5"])
    v = stats.verdict(ci)
    hyp_row = {
        "comparison": "ARI(24 descriptors) - ARI(5 descriptors)",
        "k_full24": chosen_k["full24"],
        "k_base5": chosen_k["base5"],
        "mean_ari_full24": float(matrix["full24"].mean()),
        "mean_ari_base5": float(matrix["base5"].mean()),
        **ci.as_row(),
        "threshold": config.HYPOTHESIS_THRESHOLD,
        "criterion": "ci_high < 0.02",
        "verdict": v,
    }
    tables.write_csv(config.RESULTS_DIR / "hypothesis.csv", [hyp_row])
    out["hypothesis"] = hyp_row

    # -- study 1: remove one descriptor group at a time -----------------
    # Each row is (24 without the group) - (24), so a negative mean means the
    # group was carrying something and removing it hurt.
    abl_rows = []
    for name in config.ABLATION_SETS:
        group = name.removeprefix("abl_")
        c = stats.paired_bootstrap(matrix[name], matrix["full24"])
        abl_rows.append({
            "removed_group": group,
            "n_descriptors_removed": len(config.GROUPS[group]),
            "n_dims_left": 24 - len(config.GROUPS[group]),
            "chosen_k": chosen_k[name],
            "mean_ari": float(matrix[name].mean()),
            "mean_ari_full24": float(matrix["full24"].mean()),
            **c.as_row(),
            "excludes_zero": bool(c.ci_high < 0 or c.ci_low > 0),
        })
    abl_rows.sort(key=lambda r: r["mean"])
    tables.write_csv(config.RESULTS_DIR / "ablation.csv", abl_rows)
    out["ablation"] = abl_rows

    # -- study 2: PCA to 95 % of variance -------------------------------
    pca_ci = stats.paired_bootstrap(matrix["pca95"], matrix["full24"])
    info = tables.read_csv(config.RESULTS_DIR / "test_image_info.csv")
    comps = np.array([int(r["n_pca_components"]) for r in info])
    pca_row = {
        "comparison": "ARI(PCA 95%) - ARI(24 descriptors)",
        "chosen_k_pca95": chosen_k["pca95"],
        "chosen_k_full24": chosen_k["full24"],
        "mean_ari_before": float(matrix["full24"].mean()),
        "mean_ari_after": float(matrix["pca95"].mean()),
        **pca_ci.as_row(),
        "components_mean": float(comps.mean()),
        "components_median": float(np.median(comps)),
        "components_min": int(comps.min()),
        "components_max": int(comps.max()),
        "excludes_zero": bool(pca_ci.ci_high < 0 or pca_ci.ci_low > 0),
    }
    tables.write_csv(config.RESULTS_DIR / "pca_study.csv", [pca_row])
    hist = np.bincount(comps, minlength=25)
    tables.write_csv(
        config.RESULTS_DIR / "pca_components_hist.csv",
        [{"n_components": i, "n_images": int(c)} for i, c in enumerate(hist) if c],
    )
    out["pca"] = pca_row
    out["pca_components"] = comps

    # -- per-feature-set summary with its own CI ------------------------
    summary = []
    for name in config.FEATURE_SETS:
        c = stats.bootstrap_mean(matrix[name])
        summary.append({
            "featset": name,
            "label": config.FEATURE_SETS[name]["label"],
            "chosen_k": chosen_k[name],
            **c.as_row(),
        })
    tables.write_csv(config.RESULTS_DIR / "test_summary.csv", summary)
    out["summary"] = summary

    # -- where texture helps and where it hurts -------------------------
    delta = matrix["full24"] - matrix["base5"]
    order = np.argsort(delta)
    # Deduplicate: on a short run the two ends of the ranking overlap, which
    # would otherwise list one image as both the best and the worst case.
    n_pick = min(5, max(1, len(ids) // 2))
    picked = list(dict.fromkeys([int(j) for j in order[:n_pick]]
                                + [int(j) for j in order[-n_pick:]]))
    rows = [{
        "image_id": ids[j],
        "ari_base5": float(matrix["base5"][j]),
        "ari_full24": float(matrix["full24"][j]),
        "delta": float(delta[j]),
        "role": "texture hurts" if delta[j] < 0 else "texture helps",
    } for j in picked]
    tables.write_csv(config.RESULTS_DIR / "qualitative_candidates.csv", rows)
    out["helps"] = [ids[j] for j in order[-2:][::-1]]
    out["hurts"] = [ids[j] for j in order[:2]]

    if verbose:
        _print_report(out, chosen_k)
    return out


def _print_report(out: dict, chosen_k: dict[str, int]) -> None:
    h = out["hypothesis"]
    print("\n" + "=" * 78)
    print("HYPOTHESIS")
    print("=" * 78)
    print(f"  ARI base5  (k={chosen_k['base5']})  = {h['mean_ari_base5']:.4f}")
    print(f"  ARI full24 (k={chosen_k['full24']}) = {h['mean_ari_full24']:.4f}")
    print(f"  mean paired difference  = {h['mean']:+.4f}")
    print(f"  95 % bootstrap CI       = [{h['ci_low']:+.4f}, {h['ci_high']:+.4f}]")
    print(f"  criterion: upper bound < {config.HYPOTHESIS_THRESHOLD}  ->  {h['verdict'].upper()}")

    print("\n" + "=" * 78)
    print("STUDY 1 -- remove one descriptor group (difference vs the full 24)")
    print("=" * 78)
    print(f"  {'group removed':<14}{'dims':>6}{'k':>4}{'ARI':>9}{'diff':>9}   95 % CI")
    for r in out["ablation"]:
        star = " *" if r["excludes_zero"] else ""
        print(f"  {r['removed_group']:<14}{r['n_dims_left']:>6}{r['chosen_k']:>4}"
              f"{r['mean_ari']:>9.4f}{r['mean']:>+9.4f}   "
              f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}]{star}")
    print("  * CI excludes 0")

    p = out["pca"]
    print("\n" + "=" * 78)
    print("STUDY 2 -- PCA at 95 % of variance")
    print("=" * 78)
    print(f"  components kept: mean {p['components_mean']:.2f}, "
          f"median {p['components_median']:.0f}, range {p['components_min']}-{p['components_max']} of 24")
    print(f"  ARI before = {p['mean_ari_before']:.4f}   after = {p['mean_ari_after']:.4f}")
    print(f"  paired difference = {p['mean']:+.4f}  "
          f"95 % CI [{p['ci_low']:+.4f}, {p['ci_high']:+.4f}]")
