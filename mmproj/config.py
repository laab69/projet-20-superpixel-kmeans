"""Frozen protocol constants.

Every number the project sheet fixes lives here and nowhere else, so that the
protocol can be audited in one screen and cannot drift between modules.
Nothing in this file is tuned, chosen or changed by any experiment.

Source: Projet_Abdennacer_Elhamzaoui_Mohammed_Laabioua.pdf, "Protocole fige".
"""

from __future__ import annotations

from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BSDS_ROOT = DATA_DIR / "BSR" / "BSDS500" / "data"
CACHE_DIR = DATA_DIR / "cache"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"

# --------------------------------------------------------------------------
# Superpixels -- "400 superpixels SLIC (compacite 10, sigma = 1)"
# --------------------------------------------------------------------------
SLIC_N_SEGMENTS = 400
SLIC_COMPACTNESS = 10.0
SLIC_SIGMA = 1.0

# --------------------------------------------------------------------------
# Descriptors -- total 24
# --------------------------------------------------------------------------
# "motifs binaires locaux (histogramme de 10 classes)".
# P=8, R=1, method="uniform" yields exactly P+2 = 10 bins, which is the only
# standard LBP configuration that produces 10 classes.  Choosing P=8/R=1 is
# therefore forced by the sheet, not a free parameter.
LBP_P = 8
LBP_R = 1.0
LBP_METHOD = "uniform"
LBP_N_BINS = LBP_P + 2  # == 10

# "gradient a 3 echelles (3)": Gaussian gradient magnitude of the L channel at
# a dyadic scale ladder.  The sheet fixes the count (3), not the scales; a
# dyadic ladder is the standard multiscale choice (cf. Malik et al. 2001).
GRADIENT_SIGMAS = (1.0, 2.0, 4.0)

# "forme (aire, excentricite, solidite : 3)"
SHAPE_PROPS = ("area", "eccentricity", "solidity")

# --------------------------------------------------------------------------
# Descriptor groups -- column layout of the 24-D feature matrix
# --------------------------------------------------------------------------
FEATURE_NAMES: tuple[str, ...] = (
    "lab_mean_L", "lab_mean_a", "lab_mean_b",          # 0-2   color
    "pos_y", "pos_x",                                  # 3-4   position
    "lab_std_L", "lab_std_a", "lab_std_b",             # 5-7   lab_std
    *[f"lbp_{i}" for i in range(LBP_N_BINS)],          # 8-17  lbp
    "grad_s1", "grad_s2", "grad_s4",                   # 18-20 gradient
    "shape_area", "shape_eccentricity", "shape_solidity",  # 21-23 shape
)
assert len(FEATURE_NAMES) == 24, len(FEATURE_NAMES)

GROUPS: dict[str, tuple[int, ...]] = {
    "color":   (0, 1, 2),
    "pos":     (3, 4),
    "lab_std": (5, 6, 7),
    "lbp":     tuple(range(8, 18)),
    "grad":    (18, 19, 20),
    "shape":   (21, 22, 23),
}
# The 5 base descriptors: "Base : couleur moyenne Lab (3) et position (2)."
BASE_COLS: tuple[int, ...] = GROUPS["color"] + GROUPS["pos"]
ALL_COLS: tuple[int, ...] = tuple(range(24))

# --------------------------------------------------------------------------
# Clustering and tuning
# --------------------------------------------------------------------------
K_GRID = (3, 4, 5, 6, 7, 8)        # "k regle sur val entre 3 et 8"
KMEANS_N_INIT = 10                 # frozen for reproducibility (sklearn default)
KMEANS_MAX_ITER = 300              # sklearn default, pinned explicitly

# --------------------------------------------------------------------------
# Dimensionality reduction
# --------------------------------------------------------------------------
PCA_VARIANCE = 0.95                # "ACP a 95 % de variance"

# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------
SEEDS = (0, 1, 2, 3, 4)            # "Faites 5 graines (0 a 4)"
N_BOOTSTRAP = 10_000               # "bootstrap sur les images, 10 000 tirages"
BOOTSTRAP_SEED = 20                # fixed so the CI is reproducible
CI_ALPHA = 0.05                    # 95 % CI
N_TEST_IMAGES = 100                # "les 100 premieres images test, par ordre de nom"

# --------------------------------------------------------------------------
# Hypothesis
# --------------------------------------------------------------------------
# "La borne haute de l'IC 95 % de ARI(24) - ARI(5) est inferieure a 0,02."
HYPOTHESIS_THRESHOLD = 0.02

# --------------------------------------------------------------------------
# Feature sets evaluated.  Every set gets the identical tuning effort
# (the same k grid on the same val images): "Donnez a chaque methode comparee
# le meme effort de reglage."
# --------------------------------------------------------------------------
FEATURE_SETS: dict[str, dict] = {
    "base5":       {"kind": "cols", "cols": BASE_COLS, "label": "Base (5)"},
    "full24":      {"kind": "cols", "cols": ALL_COLS,  "label": "Full (24)"},
    "abl_color":   {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["color"]),   "label": "24 - color"},
    "abl_pos":     {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["pos"]),     "label": "24 - position"},
    "abl_lab_std": {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["lab_std"]), "label": "24 - Lab std"},
    "abl_lbp":     {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["lbp"]),     "label": "24 - LBP"},
    "abl_grad":    {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["grad"]),    "label": "24 - gradient"},
    "abl_shape":   {"kind": "cols", "cols": tuple(c for c in ALL_COLS if c not in GROUPS["shape"]),   "label": "24 - shape"},
    "pca95":       {"kind": "pca",  "cols": ALL_COLS,  "label": "PCA 95% of 24"},
}

ABLATION_SETS = ("abl_color", "abl_pos", "abl_lab_std", "abl_lbp", "abl_grad", "abl_shape")

# Timed stages, reported in results/timing.csv
TIMED_STAGES = ("load", "slic", "descriptors", "standardize", "pca", "kmeans", "ari")
