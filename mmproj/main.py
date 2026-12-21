"""Entry point.

    python -m mmproj.main --smoke     5 images end to end, nothing written to results/
    python -m mmproj.main             the full experiment

The order below is the protocol's order and it is not negotiable: k is chosen
on val, then frozen, and only then does the code touch the test images.  The
test pass happens exactly once per invocation and never reads val again.
"""

from __future__ import annotations

import argparse
import sys
import time

from . import config, experiments, figures, tables
from .data import BSDS500


def run(smoke: bool = False) -> int:
    t0 = time.perf_counter()
    ds = BSDS500()

    for d in (config.RESULTS_DIR, config.FIGURES_DIR, config.CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    env = tables.write_environment()
    print("environment recorded in", env)
    for r in tables.environment_rows():
        print(f"   {r['component']:<14} {r['version']}")

    val_ids = ds.tuning_ids()[:5] if smoke else None
    test_ids = ds.measurement_ids()[:5] if smoke else None
    if smoke:
        print("\n*** SMOKE RUN: 5 val images, 5 test images, results are not final ***")

    chosen_k = experiments.tune(ds, val_ids)
    ids, matrix, _ = experiments.measure(ds, chosen_k, test_ids)
    out = experiments.analyse(ids, matrix, chosen_k)

    print("\n[figures]")
    for p in figures.all_figures(ds, chosen_k):
        print("   ", p)

    print(f"\ntotal wall time: {time.perf_counter() - t0:.1f}s")
    print("results in", config.RESULTS_DIR)
    print("figures in", config.FIGURES_DIR)
    del out
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Projet 20 -- superpixel k-means on BSDS500")
    ap.add_argument("--smoke", action="store_true", help="5-image end-to-end run")
    args = ap.parse_args()
    return run(smoke=args.smoke)


if __name__ == "__main__":
    sys.exit(main())
