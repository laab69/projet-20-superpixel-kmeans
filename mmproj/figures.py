"""Figures required by the sheet, drawn with Pillow and scikit-image only.

"A produire : tableau des groupes retires avec IC ; ARI avant et apres
reduction ; deux images ou la texture aide et deux ou elle nuit."

  figures/fig1_val_tuning.png        k chosen on val, per feature set
  figures/fig2_ablation_ci.png       group ablation with 95 % CI
  figures/fig3_pca.png               ARI before/after + components kept
  figures/qualitative_*.png          the four required image panels
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.segmentation import mark_boundaries

from . import config, pipeline, plotting, tables
from .data import BSDS500

PANEL_LABELS = ("image", "SLIC superpixels", "base 5 descriptors",
                "all 24 descriptors", "human annotator 1")


# --------------------------------------------------------------------------
# Figure 1 -- tuning curves on val
# --------------------------------------------------------------------------

def fig_val_tuning(path: Path | None = None) -> Path:
    rows = tables.read_csv(config.RESULTS_DIR / "val_tuning.csv")
    by_set: dict[str, list[tuple[int, float]]] = {}
    for r in rows:
        by_set.setdefault(r["featset"], []).append((int(r["k"]), float(r["mean_ari"])))

    ys = [v for pts in by_set.values() for _, v in pts]
    n_val = int(rows[0]["n_images"])
    ax = plotting.Axes(900, 560,
                       f"Tuning k on the {n_val} val images ({len(config.SEEDS)} seeds averaged per image)",
                       "k", "mean ARI over val images", margin=(84, 28, 24, 118))
    pad = 0.08 * (max(ys) - min(ys) or 0.01)
    ax.set_lim((min(config.K_GRID) - 0.3, max(config.K_GRID) + 0.3), (min(ys) - pad, max(ys) + pad))
    ax.frame(xticks=list(config.K_GRID), xtick_labels=[str(k) for k in config.K_GRID])

    entries = []
    for i, name in enumerate(config.FEATURE_SETS):
        pts = sorted(by_set[name])
        col = plotting.PALETTE[i % len(plotting.PALETTE)]
        ax.line([p[0] for p in pts], [p[1] for p in pts], col)
        entries.append((config.FEATURE_SETS[name]["label"], col))
    ax.legend(entries, cols=3)
    return ax.save(path or config.FIGURES_DIR / "fig1_val_tuning.png")


# --------------------------------------------------------------------------
# Figure 2 -- ablation with CI
# --------------------------------------------------------------------------

def fig_ablation(path: Path | None = None) -> Path:
    rows = tables.read_csv(config.RESULTS_DIR / "ablation.csv")
    rows.sort(key=lambda r: float(r["mean"]))
    n = int(rows[0]["n_images"])
    return plotting.bar_chart_with_ci(
        path or config.FIGURES_DIR / "fig2_ablation_ci.png",
        labels=[r["removed_group"] for r in rows],
        means=[float(r["mean"]) for r in rows],
        ci_low=[float(r["ci_low"]) for r in rows],
        ci_high=[float(r["ci_high"]) for r in rows],
        title=f"Removing one descriptor group: ARI(24 without group) - ARI(24), {n} test images",
        ylabel="mean paired difference in ARI (95 % CI)",
    )


# --------------------------------------------------------------------------
# Figure 3 -- PCA
# --------------------------------------------------------------------------

def fig_pca(path: Path | None = None) -> Path:
    info = tables.read_csv(config.RESULTS_DIR / "test_image_info.csv")
    comps = [int(r["n_pca_components"]) for r in info]
    counts = {c: comps.count(c) for c in sorted(set(comps))}
    hist_path = plotting.histogram(
        config.FIGURES_DIR / "fig3b_pca_components.png", counts,
        "PCA components kept at 95 % of variance (per test image, out of 24)",
        "number of components kept", "number of images",
    )

    pca = tables.read_csv(config.RESULTS_DIR / "pca_study.csv")[0]
    summary = tables.read_csv(config.RESULTS_DIR / "test_summary.csv")
    want = {"base5", "full24", "pca95"}
    sel = [r for r in summary if r["featset"] in want]
    out = plotting.bar_chart_with_ci(
        path or config.FIGURES_DIR / "fig3a_pca_before_after.png",
        labels=[r["label"] for r in sel],
        means=[float(r["mean"]) for r in sel],
        ci_low=[float(r["ci_low"]) for r in sel],
        ci_high=[float(r["ci_high"]) for r in sel],
        title=(f"ARI before and after reduction  (PCA keeps "
               f"{float(pca['components_mean']):.1f} of 24 components on average)"),
        ylabel=f"mean ARI over the {int(sel[0]['n_images'])} test images (95 % CI)",
    )
    del hist_path
    return out


# --------------------------------------------------------------------------
# Qualitative panels
# --------------------------------------------------------------------------

def _colorize(labels: np.ndarray) -> np.ndarray:
    pal = np.array(plotting.PALETTE, dtype=np.uint8)
    idx = labels % len(pal)
    return pal[idx]


def _panel(img: np.ndarray) -> Image.Image:
    return Image.fromarray(np.asarray(img, dtype=np.uint8))


def qualitative_panel(ds: BSDS500, image_id: str, chosen_k: dict[str, int],
                      caption: str, path: Path) -> Path:
    """Five side-by-side views of one image, with a caption strip."""
    sample = ds.load("test", image_id)
    prep = pipeline.prepare(sample)

    from . import cluster as cl
    views = [sample.image]
    views.append((mark_boundaries(sample.image / 255.0, prep.labels, color=(1, 1, 0)) * 255).astype(np.uint8))
    for name in ("base5", "full24"):
        assign = cl.run_kmeans(pipeline.design_matrix(prep, name), chosen_k[name], 0)
        views.append(_colorize(assign[prep.labels]))
    gt = sample.ground_truths[0]
    views.append(_colorize(gt))

    h, w = sample.shape
    pad, top, bottom = 8, 24, 34
    sheet = Image.new("RGB", (len(views) * w + (len(views) + 1) * pad, h + top + bottom + 2 * pad),
                      plotting.WHITE)
    d = ImageDraw.Draw(sheet)
    f, fb = plotting.font(12), plotting.font(14, bold=True)
    for i, v in enumerate(views):
        x = pad + i * (w + pad)
        sheet.paste(_panel(v), (x, top + pad))
        d.text((x + w // 2, top + pad - 5), PANEL_LABELS[i], fill=plotting.BLACK, font=f, anchor="md")
    d.text((pad, 6), f"test image {image_id}", fill=plotting.BLACK, font=fb, anchor="la")
    d.text((pad, top + pad + h + 8), caption, fill=plotting.BLACK, font=f, anchor="la")
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return path


def qualitative_figures(ds: BSDS500, chosen_k: dict[str, int]) -> list[Path]:
    rows = tables.read_csv(config.RESULTS_DIR / "qualitative_candidates.csv")
    rows.sort(key=lambda r: float(r["delta"]))
    hurts, helps = rows[:2], rows[-2:][::-1]
    out = []
    for tag, group in (("helps", helps), ("hurts", hurts)):
        for rank, r in enumerate(group, 1):
            cap = (f"ARI base 5 = {float(r['ari_base5']):.3f}   "
                   f"ARI all 24 = {float(r['ari_full24']):.3f}   "
                   f"difference = {float(r['delta']):+.3f}   "
                   f"-- texture and shape {'help' if tag == 'helps' else 'hurt'} here")
            out.append(qualitative_panel(
                ds, r["image_id"], chosen_k, cap,
                config.FIGURES_DIR / f"qualitative_{tag}_{rank}_{r['image_id']}.png"))
    return out


def all_figures(ds: BSDS500, chosen_k: dict[str, int]) -> list[Path]:
    paths = [fig_val_tuning(), fig_ablation(), fig_pca()]
    paths.append(config.FIGURES_DIR / "fig3b_pca_components.png")
    paths.extend(qualitative_figures(ds, chosen_k))
    return paths
