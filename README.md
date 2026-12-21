# Projet 20 — K-means segmentation of superpixels: contribution of texture and shape descriptors

Abdennacer Elhamzaoui, Mohammed Laabioua — Multimedia Mining, 2IA, ENSIAS, 2026/2027
Dataset: BSDS500.

> **New to this project?** Read **[GUIDE.md](GUIDE.md)** first. It explains everything from
> zero — what segmentation is, what superpixels are, how the scoring works and what we
> found — assuming no background. This README is the technical reference and assumes you
> already know those things.

---

## 1. The question, the hypothesis, the criterion

| | |
|---|---|
| **Question** | Colour, texture and shape are routinely combined. Does the clustering actually gain anything? |
| **Hypothesis** | Adding 19 texture and shape descriptors to colour and position does **not** improve ARI by more than 0.02. |
| **Success criterion** | The **upper** bound of the 95 % CI of `ARI(24 descriptors) − ARI(5 descriptors)` is below 0.02. |

The criterion was fixed before the experiment and has not changed. The three admissible
conclusions are *confirmed* (criterion met), *refuted* (the CI excludes it), *undecided*
(the CI straddles it). `mmproj/stats.py::verdict` encodes exactly this rule.

---

## 2. How to run

### 2.1 The data and the environment

`data/` is **not** in this repository: BSDS500 is ~175 MB and is distributed by Berkeley
under its own terms. Recreate it exactly as the code expects — `data/BSR/BSDS500/data/` —
with:

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/grouping/BSR/BSR_bsds500.tgz" -OutFile "data\BSR_bsds500.tgz"
tar -xzf "data\BSR_bsds500.tgz" -C data
```

Then the environment (see section 6 for the scikit-image release-candidate caveat):

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2.2 The run

```powershell
.\.venv\Scripts\python.exe -m mmproj.selftest      # 13 correctness checks on 5 images
.\.venv\Scripts\python.exe -m mmproj.main --smoke  # 5 val + 5 test, end to end
.\.venv\Scripts\python.exe -m mmproj.main          # the full experiment
```

The full run takes roughly 45 minutes. `data/cache/` memoises SLIC, the descriptors and
the ground-truth histograms, so a second run is far faster. **Delete `data/cache/` after
changing anything in `descriptors.py`** — the cache is keyed on image id only.

---

## 3. File structure

```
mmproj/
  config.py        every frozen constant; nothing is tuned here
  data.py          BSDS500 loader: JPEG images, .mat ground truth, split rules
  descriptors.py   SLIC + the 24 descriptors
  cluster.py       k-means, and the exact ARI via superpixel contingency tables
  pipeline.py      per-image preparation, caching, feature sets, evaluation
  stats.py         paired differences and the bootstrap CI
  tables.py        CSV writing (no pandas — not on the imposed software list)
  plotting.py      charts drawn with Pillow (no matplotlib — same reason)
  figures.py       the figures the sheet asks for
  experiments.py   tune on val -> measure on test -> analyse
  selftest.py      correctness checks, run before the experiment
  main.py          entry point
data/BSR/...       the extracted BSR_bsds500.tgz   (not in git -- see 2.1)
data/cache/        memoised per-image features (safe to delete; not in git)
results/           all CSV output
figures/           all PNG output
```

---

## 4. The protocol, and how each clause is implemented

### 4.1 Superpixels

`slic(image, n_segments=400, compactness=10, sigma=1, start_label=0)`.

SLIC's `n_segments` is a **target, not a guarantee**: with `enforce_connectivity=True`
(the default) small fragments are merged, so BSDS images actually yield about 330–360
superpixels. This is standard SLIC behaviour, not a bug; the honest implementation of
"400 superpixels SLIC" is to pass 400. The realised count per image is recorded in
`results/test_image_info.csv`.

### 4.2 The 24 descriptors

| cols | group | descriptor | how |
|---|---|---|---|
| 0–2 | `color` | mean Lab | `rgb2lab`, mean per superpixel |
| 3–4 | `pos` | centroid (y, x) | normalised to [0, 1] by image size |
| 5–7 | `lab_std` | Lab standard deviation | √(E[x²] − E[x]²), clipped at 0 |
| 8–17 | `lbp` | LBP histogram, 10 bins | `local_binary_pattern(P=8, R=1, "uniform")`, normalised |
| 18–20 | `grad` | gradient at 3 scales | `gaussian_gradient_magnitude` on L, σ = 1, 2, 4 |
| 21–23 | `shape` | area, eccentricity, solidity | `regionprops` |

Three choices the sheet leaves open, and why they were made this way:

- **LBP with P = 8, R = 1, `uniform`.** The sheet demands *exactly 10 bins*. Uniform LBP
  produces P + 2 bins, so P = 8 is the only standard configuration that gives 10. The
  parameter is therefore forced by the sheet, not chosen.
- **LBP is computed on an 8-bit grey image**, not on the float L channel. LBP thresholds
  each neighbour against the centre pixel; on float input that comparison is decided by
  differences of a few ulps in flat regions, and scikit-image warns about it. Ojala et al.
  (2002) define LBP on quantised grey levels. This is the only descriptor that uses the
  8-bit image.
- **Gradient scales σ = 1, 2, 4.** The sheet fixes the *count* (3), not the values. A dyadic
  ladder is the standard multiscale choice (cf. Malik et al. 2001). The gradient is taken on
  the Lab L channel, which is perceptually uniform, so a given magnitude means the same
  thing in dark and bright regions.

### 4.3 Standardization

"Chaque descripteur est centré-réduit sur les superpixels de l'image" — a `StandardScaler`
fitted per image on that image's superpixels.

The 24 columns are standardized **once**, and every column-subset feature set is then a
slice of that matrix. This is *exactly* equivalent to standardizing each subset
separately, because `StandardScaler` acts column by column: removing columns cannot change
the mean or variance of the columns that remain. It is an optimisation, not a deviation —
and `selftest.py` asserts the equality numerically on every test image.

### 4.4 ARI

The sheet's ARI is a **pixel-level** quantity (its 0.68 inter-annotator reference is a
pixel-level number), computed against each annotator and then averaged.

Expanding superpixel labels to pixels for every (image, k, seed, annotator, feature set)
would dominate the run time, so the contingency table is accumulated over superpixels:

```
H[s, g] = pixels of superpixel s carrying ground-truth label g      (computed once)
N[c, g] = sum of H[s, g] over superpixels s assigned to cluster c   (per clustering)
```

`N` **is** the pixel-level contingency table, and ARI is a function of that table alone, so
this is an identity rather than an approximation. Note that `H` keeps the full histogram
per superpixel: superpixels straddle ground-truth boundaries, and a majority-vote
simplification would *not* be exact. `selftest.py` asserts agreement with
`sklearn.metrics.adjusted_rand_score` on the fully expanded pixel partition — observed
agreement is ~1e-17.

### 4.5 Tuning

`k` is tuned on the **100 val images only**, over the grid 3…8, and then frozen.

Every feature set is tuned with the identical effort — same grid, same images, same five
seeds — as the sheet requires ("donnez à chaque méthode comparée le même effort de
réglage"). Tuning only the 24-descriptor set and reusing its `k` for the 5-descriptor set
would have handicapped the baseline and biased the comparison in favour of the hypothesis
being refuted.

Tie-break, fixed in advance: highest mean val ARI, smallest `k` on a tie.

### 4.6 Measurement

The first 100 test images in name order, **once**, with every setting frozen. Five seeds
(0–4), averaged per image first, because the image — not the seed — is the unit of
measurement.

### 4.7 Statistics

Paired differences per image, then a percentile bootstrap over **images** with 10 000
resamples. The bootstrap resamples image *indices*, so both methods are always resampled
together; this is what makes the interval a paired one and much tighter than two
independent intervals. The bootstrap seed is fixed (`config.BOOTSTRAP_SEED`) so the CI is
reproducible to the digit.

### 4.8 The two studies

- **Ablation.** One descriptor group removed at a time. All six groups defined in the sheet
  are ablated, colour and position included — "retirer un groupe à la fois" ranges over the
  group structure the sheet itself defines, and ablating colour is what calibrates how large
  the texture effects are. Each row reports `ARI(24 without group) − ARI(24)` with its CI,
  so a **negative** mean means the group was carrying something and removing it hurt.
- **PCA.** `PCA(n_components=0.95)` fitted per image on the standardized 24-D matrix. The
  projection is deliberately **not** re-standardized afterwards: rescaling the components to
  unit variance would undo the variance weighting that is the entire point of the reduction.
  Components kept are logged per image.

---

## 5. Outputs

### CSV (`results/`)

| file | contents |
|---|---|
| `environment.csv` | exact software versions |
| `val_tuning.csv` | mean ARI per (feature set, k) on val |
| `chosen_k.csv` | the k frozen for each feature set |
| `val_runs_raw.csv` | every (image, feature set, k, seed) on val |
| `test_runs_raw.csv` | every (image, feature set, seed) on test |
| `test_per_image.csv` | per-image ARI, seeds averaged — the unit of measurement |
| `test_image_info.csv` | size, superpixel count, annotators, PCA components, per-stage times |
| `test_summary.csv` | mean ARI + CI per feature set |
| `hypothesis.csv` | the paired comparison, the CI and the verdict |
| `ablation.csv` | **the table of removed groups with CIs** |
| `pca_study.csv` | **ARI before and after reduction**, components kept |
| `pca_components_hist.csv` | distribution of components kept |
| `timing.csv` | **time per step** |
| `qualitative_candidates.csv` | the extreme images of the 24-vs-5 difference |

### Figures (`figures/`)

`fig1_val_tuning.png`, `fig2_ablation_ci.png`, `fig3a_pca_before_after.png`,
`fig3b_pca_components.png`, and four `qualitative_*.png` panels — two images where texture
helps and two where it hurts, each showing image / SLIC / base-5 / all-24 / annotator.

---

## 6. Software

Recorded automatically in `results/environment.csv`.

**Deviation from the sheet, stated openly.** The sheet imposes Python 3.12. This machine
runs Python 3.15, and on 3.15 pip reports `scikit-image` as available only in version
`0.27.0rc1` — no stable release supports 3.15 yet. The experiment therefore runs on a
**release candidate** of the library that provides SLIC and LBP. NumPy, SciPy,
scikit-learn and Pillow are all stable releases. Nothing else departs from the protocol.
Re-running on Python 3.12 with scikit-image 0.26.0 is the way to remove this caveat.

No pandas and no matplotlib: neither is on the imposed list (NumPy, Pillow, SciPy,
scikit-image, scikit-learn), so CSVs are written with the standard library's `csv` module
and every chart is drawn with `PIL.ImageDraw`.

---

## 7. Results

Measured once on the first 100 test images, `k` frozen from val, 5 seeds averaged per
image. Full console output in `results/run_log.txt`.

### 7.1 The hypothesis — **undecided**

| | |
|---|---|
| ARI, base 5 descriptors (k = 5) | **0.3302** |
| ARI, all 24 descriptors (k = 5) | **0.3264** |
| mean paired difference, 24 − 5 | **−0.0038** |
| 95 % bootstrap CI | **[−0.0285, +0.0210]** |
| criterion | upper bound < 0.02 |
| **verdict** | **UNDECIDED** |

The criterion fails by **0.001**: the upper bound is 0.0210 against a threshold of 0.0200.
This must be reported as it stands. The criterion was fixed before the experiment and the
rule is mechanical — an interval whose upper bound is 0.0210 contains 0.02, so the data do
not separate "no improvement beyond 0.02" from "an improvement of exactly 0.02".

Two things are worth saying in the defence, and both are honest:

- The **point estimate is negative** (−0.0038). The best single guess is that the 19 extra
  descriptors make the clustering slightly *worse*, not better. Nothing in the data
  suggests the +0.02 improvement the hypothesis rules out — that value sits at the very
  edge of the interval.
- The interval is wide because **image-to-image variability is large**: the per-image
  standard deviation of the difference is 0.128, about 34× the mean difference. With 100
  images the standard error is ~0.0128, so the interval is ±0.025 whatever the mean. The
  experiment is limited by the number of images the protocol allows, not by the number of
  seeds; running 30 seeds instead of 5 would not have narrowed it, which is exactly the
  point the sheet makes about the image being the unit of measurement.

### 7.2 Study 1 — removing one descriptor group

`ARI(24 without the group) − ARI(24)`, so **negative means the group was useful**.

| group removed | dims left | k | ARI | difference | 95 % CI | CI excludes 0 |
|---|---|---|---|---|---|---|
| colour | 21 | 6 | 0.2709 | **−0.0554** | [−0.0691, −0.0424] | yes |
| position | 22 | 5 | 0.3135 | **−0.0129** | [−0.0208, −0.0053] | yes |
| Lab std | 21 | 6 | 0.3238 | −0.0026 | [−0.0145, +0.0087] | no |
| gradient | 21 | 5 | 0.3242 | −0.0022 | [−0.0095, +0.0053] | no |
| LBP | 14 | 5 | 0.3301 | +0.0037 | [−0.0137, +0.0213] | no |
| shape | 21 | 5 | 0.3340 | **+0.0077** | [+0.0030, +0.0129] | yes |

This is the clearest result in the project, and it explains the headline comparison:

- **Only the two base groups carry demonstrable information.** Removing colour costs
  0.055 ARI, removing position 0.013; both CIs exclude zero comfortably.
- **No texture group has a detectable effect.** Lab std, gradient and LBP all have CIs
  straddling zero. Removing all ten LBP dimensions — 42 % of the feature space — changes
  ARI by +0.004, indistinguishable from nothing.
- **Shape is actively harmful.** Removing area, eccentricity and solidity *improves* ARI
  by 0.0077 with a CI that excludes zero. This makes sense: area, eccentricity and
  solidity are properties of the SLIC tessellation, not of the image content. SLIC is
  built to produce compact, similarly-sized regions, so these three descriptors largely
  encode the algorithm's own regularity and inject noise into the clustering.

The ranking also answers *why* the headline difference is near zero rather than strongly
negative: the 19 added dimensions are not so much wrong as **uninformative**. After
per-image standardization they contribute variance without contributing structure,
diluting the colour and position signal roughly in proportion to how many of them there
are.

### 7.3 Study 2 — PCA at 95 % of variance

| | |
|---|---|
| components kept | mean **14.66** of 24, median 15, range 13–16 |
| ARI before (24 descriptors) | 0.3264 |
| ARI after (PCA 95 %) | 0.3258 |
| paired difference | **−0.0006**, 95 % CI [−0.0029, +0.0015] |

PCA removes about 39 % of the dimensions at **no measurable cost**, and here the CI is
tight enough to say so: ±0.003, an order of magnitude narrower than the headline
comparison, because the two methods differ only by the projection and agree image by
image. This is consistent with §7.2 — the discarded variance was not carrying partition
structure.

### 7.4 Where texture helps and where it hurts

Four panels in `figures/`, each showing image / SLIC / base-5 / all-24 / annotator.
Inspecting them gives a single mechanism that explains both directions.

**Texture helps — regions with a colour gradient but uniform texture.**

- **`157032`** (0.440 → 0.848, **+0.408**): bottle and lobsters on a wooden jetty over
  water. The sky and water form a smooth brightness gradient, and base-5 cuts it into two
  clusters because mean Lab plus position has no way to tell a gradient from a boundary.
  The 24-descriptor run holds it together: the gradient and LBP responses are uniformly
  *flat* across the whole gradient, so texture supplies the evidence that it is one
  surface.
- **`140006`** (0.342 → 0.607, **+0.264**): a Dutch street. Identical story — base-5 splits
  the graded sky into two regions, all-24 keeps it whole.

**Texture hurts — regions with uniform colour but strong fine-scale texture.**

- **`17067`** (0.501 → 0.178, **−0.324**): a stone castle. The annotator draws the castle
  as a few large blocks; the masonry's heavy texture makes the 24-descriptor run shatter
  the walls into clusters that follow individual stones.
- **`207038`** (0.362 → 0.061, **−0.301**): a stone-and-stucco house. The same failure —
  roof tiles, masonry and shutters fragment a building that humans label as one or two
  regions.

So the two directions are the *same* property seen from opposite sides. Texture
descriptors measure surface homogeneity, and they are right about the physics in both
cases — a graded sky really is one material, a stone wall really does have structure. They
help when human annotators group by material and colour misleads, and they hurt when
annotators group by **object** and texture sees inside it. BSDS500 ground truth is
object-level, which is why, over 100 images, the losses cancel the gains and the mean
difference lands at −0.004.

### 7.5 Time per step

| stage | unit | mean | total |
|---|---|---|---|
| load | per image | 0.123 s | 12.3 s |
| SLIC | per image | 0.441 s | 44.1 s |
| descriptors | per image | 1.398 s | 139.8 s |
| standardize | per image | 0.0023 s | 0.23 s |
| PCA | per image | 0.0022 s | 0.22 s |
| ground-truth histograms | per image | 0.023 s | 2.30 s |
| k-means | per (image, feature set, seed) | 0.059 s | 265.5 s |
| ARI | per (image, feature set, seed) | 0.0023 s | 10.4 s |

Descriptor extraction dominates the per-image cost (1.4 s, of which the convex hulls
needed for *solidity* are the largest part). k-means dominates the total because it runs
4500 times. ARI costs 2.3 ms per evaluation thanks to the contingency-table formulation of
§4.4; computed naively on expanded pixel arrays it would have been the bottleneck of the
whole experiment. Full run: 3175 s (53 min) including the val tuning sweep.

---

## 8. Candidates for the recent comparison

The sheet requires **at least one comparison published less than five years ago, found and
read by you**. These were located by search and screened; *you still have to read the one
you pick* — that part is not delegable, and the summaries below are a screening aid, not a
substitute.

### First choice — Giraud & Clément, *Superpixel Segmentation: A Long-Lasting Ill-Posed Problem*

Computer Vision and Image Understanding, Elsevier, 2026; arXiv:2411.06478, first posted
10 Nov 2024. Full PDF and an extracted text version are in `papers/`.

This is the one to read. Its central claim is that superpixel segmentation is
**fundamentally ill-posed because of the implicit regularity constraint on the shape and
size of superpixels**. In the authors' words, it is ill-posed because "superpixels
inherently try to balance capturing colors or textures while maintaining shape regularity,
leading to a contradictory objective" (Contributions, p. 2), and superpixels
"approximately have the same size, almost following a pseudo-grid tiling" (§2, p. 3).

**Why this matters for §7.2 — the strongest link in the project.** Our result is that
shape descriptors (area, eccentricity, solidity) measured on SLIC superpixels *actively
hurt* clustering: removing them improves ARI by +0.0077, CI [+0.0030, +0.0129].

Now read how this paper measures superpixel **regularity**. Its recommended metric is
Global Regularity (GR), whose per-superpixel term SRC "robustly evaluates convexity,
contour smoothness, and 2D balanced repartition of each superpixel shape" (§3.1.3, p. 6).
Concretely SRC is built from a **discrete convex hull** of the superpixel, and from
`Vxy(Si) = min(σx, σy) / max(σx, σy)`, the balance of the pixel-position standard
deviations.

In other words, the superpixel literature measures *how well the algorithm enforced its own
regularity constraint* using **convex-hull occupancy** and **shape elongation** — which are,
up to normalisation, exactly our `solidity` and `eccentricity`. Add `area`, which the paper
says is approximately constant by construction, and all three of our shape descriptors turn
out to be the field's own regularity diagnostics.

That is a well-supported reading of why shape hurt: those three columns largely encode
**SLIC's compactness setting**, not image content, so k-means spends distance on them for
nothing.

**Do not overclaim.** The paper does not test shape descriptors, does not cluster
superpixels into regions, and never makes this argument itself. It establishes the premise
— that superpixel shape is algorithm-imposed and that these are the quantities used to
measure it — while the inference to our ARI result is ours. Saying exactly that is stronger
than implying the paper confirms us, and it is what an examiner will probe.

The paper is also a sharp critique of evaluation practice: compactness "has been proven
non-robust to noise and scale", regularity "is generally only evaluated qualitatively or
with a non robust metric", and "comparisons between methods can be biased". That supports
reporting full CIs rather than point estimates, as we do throughout.

### Second choice — Walther, Giraud & Clément, *SUPERVISE*

arXiv:2611.27753, submitted 20 Nov 2026. 31 methods, 20 metrics, 7 datasets including BSD.

Useful for a methodological point rather than a numerical one: it documents that the *same*
SLIC configuration is reported with different ASA values across papers, and argues for
scale-normalised, reproducible protocols. Cite it if you want to defend the frozen-protocol
and fixed-seed discipline in this project. It evaluates superpixel *generation* only — no
clustering, no ARI, no texture.

### Also screened

- Boundary-complexity-guided adaptive weighting for single-image unsupervised superpixel
  segmentation, *Scientific Reports*, 2026 — BSDS500 + SBD, no training required.
- Differentiable double clustering with edge-aware superpixel fitting, *Displays*, 2024.
- Hampton, Stewart, Zare & Keller, *Comparison of Unsupervised Quantitative Metrics for
  Superpixel Segmentation*, SSRN, 2024 — metric-choice study on BSDS500.

### An important caveat about ARI — raise this before the examiner does

Across all of these, **essentially nobody reports ARI on BSDS500.** The field uses Boundary
Recall, ASA, Undersegmentation Error, Probabilistic Rand Index, Variation of Information
and Segmentation Covering. ARI is imposed by our sheet.

Two consequences, both worth stating:

1. **Our absolute numbers (~0.33) are not directly comparable to published BSDS500 figures.**
   Anything you quote from the literature will be a different metric. Say so rather than
   implying a comparison.
2. This does not weaken the project. The hypothesis is about a *difference* between two
   feature sets measured under one fixed metric, and a paired difference with a bootstrap CI
   is valid regardless of whether the wider field uses that metric. The comparison is
   internal by design.

Note also that the only directly comparable work found — a public GitHub project clustering
BSDS500 with k-means on colour vs colour+position and reporting ARI — is **not peer-reviewed
and does not satisfy the sheet's requirement.** It is worth a glance as a sanity check on
the magnitude of our numbers, nothing more.

## 9. Written analysis

A full draft is in [`ANALYSE.md`](ANALYSE.md) — verdict, ablation argument, the shape
interpretation and its limits, relation to Dy & Brodley and to Malik et al., threats to
validity, and conclusion. It is a draft to edit, not a finished submission.

Still yours to do:

- Read Giraud & Clément properly (`papers/`) and check we have not overstated §2.1 of the
  analysis.
- Decide the submission language; the draft is in English.
- Own the prose. You defend it, so the wording should be yours.
