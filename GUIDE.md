# Understanding this project — from zero

A guide for someone who has never touched image segmentation. No prior knowledge assumed.
Read it top to bottom; each part uses only what came before.

**Contents**

1. [The one-sentence version](#1-the-one-sentence-version)
2. [What problem are we solving?](#2-what-problem-are-we-solving)
3. [The dataset: BSDS500](#3-the-dataset-bsds500)
4. [Step 1 — Superpixels (SLIC)](#4-step-1--superpixels-slic)
5. [Step 2 — Describing each superpixel with numbers](#5-step-2--describing-each-superpixel-with-numbers)
6. [Step 3 — Putting descriptors on the same scale](#6-step-3--putting-descriptors-on-the-same-scale)
7. [Step 4 — Grouping with k-means](#7-step-4--grouping-with-k-means)
8. [Step 5 — Scoring the result with ARI](#8-step-5--scoring-the-result-with-ari)
9. [The experiment: what exactly is being compared](#9-the-experiment-what-exactly-is-being-compared)
10. [Doing science properly: val/test, seeds, confidence intervals](#10-doing-science-properly-valtest-seeds-confidence-intervals)
11. [What we found](#11-what-we-found)
12. [The two extra studies](#12-the-two-extra-studies)
13. [Reading the figures](#13-reading-the-figures)
14. [How to run it yourself](#14-how-to-run-it-yourself)
15. [Glossary](#15-glossary)

---

## 1. The one-sentence version

> People usually describe parts of an image by their **colour**. We asked: if we *also*
> describe them by their **texture** (rough? smooth? stripey?) and their **shape**, does an
> automatic program get better at splitting images into regions the way a human would?
>
> **Answer: no. It does not help, and some of it actively hurts.**

Everything below explains what each of those words means and how we proved it.

---

## 2. What problem are we solving?

### Image segmentation

Look at a photo of a dog on grass. You instantly see "dog" and "grass" as two separate
things. A computer sees a grid of a few hundred thousand coloured dots (pixels) and nothing
else.

**Image segmentation** is the task of getting the computer to split the image into regions
that correspond to the things a human would see. The output is a map: *"these pixels belong
to region 1, these to region 2..."*

We are doing **unsupervised** segmentation. "Unsupervised" means nobody tells the program
what the answer is while it works. It gets a photo and must group the pixels on its own. We
only use the human answers *afterwards*, to mark its work.

### Why this is hard

There is no single correct answer. Is a person one region, or is it head + body + legs? Two
humans given the same photo draw different boundaries. That's not a flaw in the dataset — it
is the honest nature of the problem, and we will come back to it.

---

## 3. The dataset: BSDS500

**BSDS500** = *Berkeley Segmentation Data Set, 500 images*. It's a standard benchmark from
UC Berkeley, used by researchers for 20+ years.

- 500 photographs of ordinary scenes — animals, people, buildings, landscapes.
- Each photo was segmented **by hand by about 5 different people**. So each image comes with
  roughly 5 different "correct" answers.
- Images are 481×321 pixels (or 321×481 for portrait) = about 154,000 pixels each.

The 500 images are split into three groups: 200 `train`, 100 `val`, 200 `test`. Our project
uses `val` and `test`. Section 10 explains why that split matters enormously.

**How different are the human answers?** We measured it: two annotators of the same image
agree at about **0.68** on the scale we use (section 8). Not 1.0. That number is a ceiling —
no program should be expected to beat the agreement humans have with each other.

---

## 4. Step 1 — Superpixels (SLIC)

### The problem with pixels

154,000 pixels per image is a lot to work with, and a single pixel tells you almost nothing —
it's one colour, with no context.

### The idea

Group neighbouring pixels that look similar into small patches called **superpixels**. Think
of it as turning a photograph into a stained-glass window, or a mosaic: instead of 154,000
pixels you now have ~400 small tiles, and each tile sits entirely inside one object (a tile
is all-dog or all-grass, never half-and-half).

This is a huge simplification — 154,000 things become 400 things — and almost no information
is lost, because the tiles follow the edges in the image.

### SLIC

**SLIC** (*Simple Linear Iterative Clustering*) is the standard algorithm for making
superpixels. You can see its output in the second panel of any `figures/qualitative_*.png` —
the yellow mesh over the photo.

Three settings, all fixed by the project sheet:

| setting | value | meaning |
|---|---|---|
| number of superpixels | 400 | how many tiles to aim for |
| compactness | 10 | how much to prefer neat, round tiles over tiles that hug edges exactly |
| sigma | 1 | slightly blur the image first, so noise doesn't create fake edges |

**One honest detail.** We ask for 400 but actually get 330–360. That's normal: SLIC treats
400 as a target, and it merges tiny fragments afterwards. We report the real counts.

**Remember "compactness = 10".** It becomes the key to the most interesting result in the
whole project (section 11.3).

---

## 5. Step 2 — Describing each superpixel with numbers

An algorithm can't work with "that tile looks like grass". We must turn each tile into a list
of numbers. Each number is a **descriptor** (also called a *feature*).

Our project uses **24 descriptors per superpixel**, in six groups.

### The 5 "base" descriptors — colour and position

| # | group | what it is |
|---|---|---|
| 3 | **colour** | the average colour of the tile |
| 2 | **position** | where the tile sits in the image (its centre: how far down, how far right) |

About colour: we don't use plain RGB (red/green/blue). We use **Lab**, a different way of
writing colour, designed so that *equal numerical distances look like equal colour
differences to a human eye*. In RGB, two colours 10 units apart might look identical or
wildly different depending on where you are in the colour space. Lab fixes that, which
matters because our algorithm measures distances between colours.

Why include **position**? Two patches of identical blue at opposite corners of a photo are
probably different things (sky vs. a blue car). Position keeps regions spatially coherent.

### The 19 "added" descriptors — texture and shape

This is what the project is testing.

| # | group | what it is | intuition |
|---|---|---|---|
| 3 | **Lab std** | how much the colour *varies* inside the tile | 0 = perfectly flat colour; high = mottled |
| 10 | **LBP** | a 10-number texture summary | see below |
| 3 | **gradient** | edge strength, measured at 3 zoom levels | fine detail vs. coarse structure |
| 3 | **shape** | the tile's area, elongation, and solidity | how big/stretched/dented the tile is |

**LBP** (*Local Binary Patterns*) deserves explanation. For each pixel, look at its 8
neighbours and ask of each: brighter or darker than me? That gives 8 yes/no answers = a
pattern. Those patterns sort into 10 standard categories (flat area, edge, corner, spot,
etc.). For each tile we count how many of its pixels fall into each of the 10 categories.
Result: 10 numbers describing the tile's texture. Brickwork, fur and smooth sky each produce
a distinctive signature.

**Gradient at 3 scales** measures how fast brightness changes — i.e. edge strength. We
measure it three times, at increasing amounts of blur (σ = 1, 2, 4). Fine blur catches
individual hairs; coarse blur catches the outline of the whole animal.

**Shape**: *area* (how many pixels), *eccentricity* (0 = circle, near 1 = long thin ellipse),
*solidity* (how much the tile fills its own convex hull — a star shape has low solidity, a
blob has high).

**Total: 3 + 2 + 3 + 10 + 3 + 3 = 24.**

So each image becomes a table: ~350 rows (one per tile) × 24 columns (one per descriptor).

---

## 6. Step 3 — Putting descriptors on the same scale

Here's a problem. Area is measured in pixels (values like 300, 450). Solidity is a ratio
(values like 0.91, 0.95). If we just throw both into a distance calculation, area will
dominate completely — not because it matters more, but because its numbers are bigger.

**Standardization** fixes this. For each column, we subtract the average and divide by the
spread. Afterwards every column has average 0 and spread 1, so every descriptor gets an
equal vote.

We do this **separately for each image**, as the sheet requires. A dark indoor photo and a
bright beach photo get their own scaling, so "brighter than average" means "brighter than
average *for this image*".

> **This has a consequence you should hold onto.** After standardization, all 24 descriptors
> carry *equal weight*. So the 10 LBP numbers collectively get **ten votes**, while colour
> gets only **three**. Texture outvotes colour 10-to-3 simply because we happen to have more
> texture numbers. Nobody decided that was a good idea — it falls out of the protocol. It
> turns out to matter a lot (section 11.2).

---

## 7. Step 4 — Grouping with k-means

Now we group the ~350 tiles into a handful of regions. We use **k-means**, the most common
clustering algorithm.

### How k-means works

Picture each tile as a dot in space. (With 24 descriptors it's 24-dimensional space, which
nobody can visualise — but the maths works the same as in 2D, so picture 2D.) Tiles with
similar descriptors sit close together.

You tell k-means how many groups you want — call it **k**. Then:

1. Drop `k` random markers into the space.
2. Assign every dot to its nearest marker.
3. Move each marker to the centre of the dots assigned to it.
4. Repeat 2–3 until nothing moves.

You end up with `k` clusters. Every tile gets a cluster number, and every pixel inherits the
number of its tile. **That's the segmentation.**

### Two wrinkles

**Choosing k.** How many regions should an image have? We don't know. The sheet says: try
k = 3, 4, 5, 6, 7, 8 and pick whichever works best — but pick it using the `val` images only
(section 10). We ended up with **k = 5** for most feature sets.

**Random starting points.** Step 1 drops markers *randomly*, so running twice can give
slightly different answers. To stop luck affecting our conclusions we run each image **5
times** with 5 fixed random starting configurations (called **seeds** 0, 1, 2, 3, 4) and
average the 5 scores. Fixed seeds also mean anyone re-running our code gets our exact
numbers.

---

## 8. Step 5 — Scoring the result with ARI

We now have the program's answer and ~5 human answers. How do we score agreement?

### The difficulty

We can't just compare labels. The program might call the sky "cluster 3" while the human
called it "region 1". The *names* are arbitrary — only the *grouping* matters.

### The trick: compare pairs

Pick any two pixels in the image. Ask two questions:

- Did the **program** put them in the same group?
- Did the **human** put them in the same group?

If both say yes, or both say no, they **agree** about that pair. Do this for every possible
pair of pixels and count the agreements. Label names never enter into it.

### Adjusting for luck

Raw agreement is misleadingly high, because even random guessing gets lots of pairs right.
The **Adjusted Rand Index (ARI)** subtracts the agreement you'd expect from pure chance:

- **ARI = 1** → perfect match
- **ARI = 0** → no better than random guessing
- **ARI can go slightly negative** → worse than random

### A tiny worked example

6 pixels. Human says: `A A A B B B`. Program says: `1 1 1 2 2 2`.
Different names, identical grouping → **ARI = 1.0**.

Now program says `1 1 2 2 3 3`. It split each human region in half → it gets the "different
group" pairs right but many "same group" pairs wrong → ARI drops well below 1.

### What we do with ~5 humans

Score against **each** human separately, then average. That's what the sheet requires.

### What counts as a good score?

**This is the single most important number for calibration:** two *humans* segmenting the
same image only agree with each other at about **ARI 0.68**.

Our program scores about **0.33**. That sounds poor in isolation. Against a human ceiling of
0.68, it is roughly *half as good as a person* — respectable for a simple algorithm with no
learning, no training and no knowledge of what objects are.

---

## 9. The experiment: what exactly is being compared

Now the actual question.

> **Hypothesis:** Adding the 19 texture and shape descriptors to the 5 colour and position
> descriptors does **not** improve ARI by more than 0.02.

So we run the whole pipeline twice on identical images:

- **Method A ("base 5")** — colour + position only.
- **Method B ("all 24")** — everything.

and compare the ARI scores.

### Why a *difference* and not just two numbers

Images vary wildly in difficulty. A photo of a white cup on a black table is easy; a forest
is brutal. If we compared the average of A against the average of B, that variation would
swamp everything.

Instead, for **each image** we compute `score(B) − score(A)` — the two methods saw the exact
same photo, so the difficulty cancels out. Then we average those per-image differences. This
is called a **paired comparison** and it is far more sensitive.

### The success criterion, fixed in advance

> The upper end of the 95 % confidence interval of ARI(24) − ARI(5) must be **below 0.02**.

Section 10 explains confidence intervals. The crucial point: **this criterion was written
before we ran anything and was never changed.** That's what makes the result trustworthy
rather than a story fitted to the data.

---

## 10. Doing science properly: val/test, seeds, confidence intervals

This section is about honesty, and it's most of what the project is actually graded on.

### Why there are two sets of images

We had a choice to make (which `k`?). If we tried all values of `k` on the test images and
reported the best, we'd be cheating — of course the best-of-six looks good, we picked it by
peeking at the answer.

So:

- **`val` (100 images)** — the practice set. We try everything here, as often as we like.
- **`test` (100 images)** — the exam. Touched **once**, with every setting already locked.

And critically: **both methods get the same tuning effort.** We tuned `k` separately for
base-5 and for all-24, on the same images with the same grid. Tuning only one of them would
have handicapped the other and rigged the comparison.

### Why 5 seeds and not 30

k-means has randomness, so you might think more repeats = better. But the sheet is firm, and
correct:

> Repeating a calculation 30 times on the same image does not give you 30 observations.

The **image** is the unit of measurement. Running the same photo 30 times tells you about
k-means' mood swings, not about whether texture helps in general. 5 seeds is plenty to
average out the randomness; what actually limits our precision is having only 100 images.

### Confidence intervals and the bootstrap

We measured an average difference of **−0.0038**. Is that real, or could we get it by
chance from a different sample of 100 photos?

A **confidence interval** answers that: a range of plausible values for the true difference.

The **bootstrap** is a clever way to compute it without any maths assumptions:

1. Take our 100 per-image differences.
2. Draw 100 of them **at random with replacement** (so some appear twice, some not at all).
   This simulates "what if we'd photographed a slightly different set of 100 scenes?"
3. Compute the average of that fake sample.
4. Do this **10,000 times**.
5. You now have 10,000 plausible averages. Throw away the lowest 2.5 % and highest 2.5 %.
   What remains is the **95 % confidence interval**.

### The three possible verdicts

The sheet allows exactly three, decided mechanically:

| verdict | when |
|---|---|
| **confirmed** | the whole interval sits below 0.02 |
| **refuted** | the whole interval sits above 0.02 |
| **undecided** | the interval straddles 0.02 |

> A cleanly refuted hypothesis is worth as much as a confirmed one. The grade is for the
> method, not for being right.

---

## 11. What we found

### 11.1 The headline — undecided, by a hair

| | |
|---|---|
| ARI with 5 descriptors | **0.3302** |
| ARI with 24 descriptors | **0.3264** |
| average difference | **−0.0038** |
| 95 % confidence interval | **[−0.0285, +0.0210]** |
| criterion | upper end below 0.0200 |
| **verdict** | **UNDECIDED** |

The upper end is 0.0210. We needed below 0.0200. **We missed by one thousandth.**

That is reported exactly as it stands. Moving the goalposts after seeing the result would
destroy the whole point.

But look closer and the picture is clear:

- The average difference is **negative** — the 19 extra descriptors made things slightly
  *worse*, not better.
- Of the 10,000 bootstrap samples, **97.07 %** came out below the 0.02 threshold.
- The criterion is satisfied at 94 % confidence; it fails at the required 95 %.

**Why is the interval so wide?** Because images differ enormously. The spread of the
per-image differences is 0.128 — about 34× the average difference itself. On one image the
extra descriptors helped by +0.41; on another they hurt by −0.32. With only 100 images, the
interval is roughly ±0.025 no matter what. More seeds wouldn't help at all; only more images
would, and the protocol fixes that at 100.

Honest summary: *the extra descriptors clearly don't help much, and probably don't help at
all, but with 100 images we can't quite rule out a tiny 0.02 improvement.*

### 11.2 The ablation — the genuinely interesting result

An **ablation study** means: remove one piece at a time and see what breaks. We removed each
of the six descriptor groups from the full 24 and re-measured.

Reading the table: **negative = removing it made things worse = that group was useful.**

| group removed | effect on ARI | is it real? |
|---|---|---|
| **colour** | **−0.0554** | **yes** — removing colour is a disaster |
| **position** | **−0.0129** | **yes** — removing position clearly hurts |
| Lab std | −0.0026 | no — could easily be noise |
| gradient | −0.0022 | no — could easily be noise |
| LBP | +0.0037 | no — could easily be noise |
| **shape** | **+0.0077** | **yes** — removing shape genuinely *helps* |

("Is it real?" means the confidence interval excludes zero.)

Three things fall out:

**Only colour and position matter.** Exactly the 5 base descriptors. Unsurprising but worth
confirming.

**The texture descriptors do nothing measurable.** Most striking: deleting all **10 LBP
numbers — 42 % of the entire feature space — changes the score by 0.0037**, indistinguishable
from zero. Nearly half the representation was dead weight.

**Shape is actively harmful.** Removing area, eccentricity and solidity *improves* the score,
and the effect is statistically real. This is the only group whose removal helps.

This also explains the headline. The 19 extra descriptors aren't *wrong* so much as
**uninformative** — and remember from section 6 that each one still gets an equal vote. 19
meaningless votes dilute 5 meaningful ones.

### 11.3 Why shape hurts — the best insight in the project

Here's the reasoning, and it's worth following.

The shape descriptors measure the **tiles**, not the image. And who made the tiles? SLIC
did — using `compactness = 10`, a setting we chose, which explicitly tells SLIC *"make the
tiles reasonably round and evenly sized."*

So when we measure a tile's area, elongation and solidity, we're substantially measuring
**how well SLIC followed our instruction**. That has nothing to do with whether the tile is
dog or grass. It's noise dressed up as information.

We found a 2026 paper (Giraud & Clément, *Computer Vision and Image Understanding*) that
supports this. It argues superpixel segmentation is fundamentally ill-posed *because of this
very shape-regularity constraint*, noting superpixels "approximately have the same size,
almost following a pseudo-grid tiling."

The clincher: that paper's recommended way to measure superpixel **regularity** is built from
a tile's **convex hull** and its **elongation** — which are exactly *solidity* and
*eccentricity*. In other words, **the three "shape" descriptors our project adds are, almost
precisely, the standard tools for measuring how regular SLIC made its tiles.** No wonder
feeding them to the clustering hurts.

**Important caveat, and don't skip it:** that paper never tests shape descriptors and never
clusters superpixels. It establishes the premise; the conclusion is ours and remains
untested. The clean experiment would be to vary compactness and see whether the harm tracks
it — but the protocol freezes compactness at 10, so we couldn't.

### 11.4 When texture helps and when it hurts

The averages hide a lot. Per image, the extra descriptors ranged from +0.41 to −0.32. Looking
at the extremes revealed one mechanism behind both.

**Texture HELPS on areas with changing colour but constant texture.**
Image `157032` (0.440 → **0.848**): lobsters and a bottle on a jetty. The sky and water form a
smooth brightness gradient. Colour-only cuts that gradient in half — it can't tell a gradual
change from a real boundary. With texture, the whole gradient reads as uniformly *smooth*, so
the program correctly keeps it as one surface.

**Texture HURTS on areas with constant colour but strong texture.**
Image `17067` (0.501 → **0.178**): a stone castle. The human drew the castle as a few big
blocks. With texture, the program shatters the walls into clusters following individual
stones.

These are the same thing from opposite sides. Texture descriptors measure surface detail, and
in both cases **they're correct about the image** — a graded sky really is one material, a
stone wall really does have internal structure.

The mismatch is with the *ground truth*. Humans in BSDS500 labelled **objects**. Texture sees
*materials*. They help when colour fails; they hurt when they see inside an object that a
human treats as one thing. Across 100 images these cancel out — which is the −0.004.

---

## 12. The two extra studies

### Ablation

Covered above (11.2) — remove one group at a time.

### PCA — can we compress the descriptors?

**PCA** (*Principal Component Analysis*) finds the directions in which your data varies most,
and lets you throw away the rest. Analogy: photographing a pencil. Shot from the side you see
a long thin object — most of the information. Shot end-on you see a dot — almost none. PCA
automatically finds the "side view" directions and discards the "end-on" ones.

We asked PCA to keep 95 % of the variation and discard the rest.

| | |
|---|---|
| descriptors kept | **14.66 of 24** on average |
| ARI before | 0.3264 |
| ARI after | 0.3258 |
| difference | **−0.0006** (interval [−0.0029, +0.0015]) |

**We threw away 39 % of the data and lost essentially nothing**, and here the interval is
tight enough to say so confidently.

This backs up the ablation from a different direction. If all 24 descriptors had been pulling
their weight, discarding nine dimensions would have cost something. It cost nothing.

---

## 13. Reading the figures

In `figures/`:

**`fig1_val_tuning.png`** — score vs. `k` for every method, on the practice images. One line
per method. The blue line (base 5) sits above all others at every `k` — the first hint of the
result. All peak around k = 5.

**`fig2_ablation_ci.png`** — the ablation as a bar chart. Bars below zero (red) = that group
was useful. Bars above zero (green) = removing it helped. The black whiskers are confidence
intervals: **if a whisker crosses zero, the result could be noise.** Colour's bar plunges;
shape's small green bar sits clear of zero.

**`fig3a_pca_before_after.png`** — three bars, base-5 / all-24 / PCA, essentially equal.

**`fig3b_pca_components.png`** — how many descriptors PCA kept per image (13 to 16).

**`qualitative_*.png`** — four image panels, five views each:
`original | SLIC tiles | base-5 result | all-24 result | one human's answer`.
Compare panels 3 and 4 against panel 5 to see where each method wins. These are the most
intuitive evidence in the project — start here if the numbers feel abstract.

---

## 14. How to run it yourself

```powershell
.\.venv\Scripts\python.exe -m mmproj.selftest
```
Checks the code is correct on 5 images (~1 minute). 13 checks, including verifying our fast
scoring code against the textbook implementation.

```powershell
.\.venv\Scripts\python.exe -m mmproj.main --smoke
```
The whole pipeline on 5 images (~2 minutes). Good for seeing the machinery work.

```powershell
.\.venv\Scripts\python.exe -m mmproj.main
```
The real thing (~53 minutes). Writes every CSV and figure.

Roughly where the time goes, per image: SLIC 0.44 s, computing the 24 descriptors 1.40 s,
k-means 0.06 s per run, scoring 0.002 s per run.

---

## 15. Glossary

| term | meaning |
|---|---|
| **ablation study** | removing one component at a time to see what it contributed |
| **annotator** | a human who hand-segmented an image |
| **ARI** | Adjusted Rand Index — agreement between two groupings; 1 = identical, 0 = random |
| **bootstrap** | estimating uncertainty by repeatedly resampling your data |
| **BSDS500** | the Berkeley dataset: 500 photos, each segmented by ~5 people |
| **compactness** | SLIC setting: how strongly to prefer round, even tiles |
| **confidence interval** | a range of plausible values for a quantity you estimated |
| **descriptor / feature** | one number describing a superpixel |
| **ground truth** | the human-made correct answer |
| **k-means** | algorithm that sorts points into `k` groups by nearness |
| **Lab** | a colour space where numeric distance matches perceived difference |
| **LBP** | Local Binary Patterns — a texture descriptor, 10 numbers here |
| **paired comparison** | comparing two methods image by image, then averaging the differences |
| **PCA** | compression that keeps the directions of greatest variation |
| **seed** | a fixed number making "random" choices reproducible |
| **segmentation** | splitting an image into regions |
| **SLIC** | the algorithm that produces superpixels |
| **standardization** | rescaling each descriptor to mean 0, spread 1, so all count equally |
| **superpixel** | a small patch of similar neighbouring pixels; a mosaic tile |
| **test set** | images used once, at the end, to measure honestly |
| **unsupervised** | the program gets no answers while it works |
| **val set** | images used for trying things out and choosing settings |

---

## Where to go next

- **[ANALYSE.md](ANALYSE.md)** — the formal write-up of the results and what they mean.
- **[README.md](README.md)** — technical reference: every design decision and why.
- **`results/`** — the raw numbers as CSV.
- **`papers/`** — the Giraud & Clément paper behind section 11.3.
