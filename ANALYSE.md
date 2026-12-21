# Analysis — draft

Projet 20. *K-means segmentation of superpixels: contribution of texture and shape descriptors.*
Abdennacer Elhamzaoui, Mohammed Laabioua.

> **This is a draft for you to edit, not a finished submission.** The numbers are measured
> and correct; the prose and the emphasis are yours to own, because you are the ones who
> will defend it. Every claim below is traceable to a file in `results/`.

---

## 1. Verdict on the hypothesis

> **Hypothesis.** Adding 19 texture and shape descriptors to colour and position does not
> improve ARI by more than 0.02.
> **Success criterion.** The upper bound of the 95 % CI of ARI(24) − ARI(5) is below 0.02.

On the 100 measurement images, with `k` frozen at 5 for both methods from the val sweep and
5 seeds averaged per image:

| | |
|---|---|
| ARI, 5 descriptors | 0.3302 |
| ARI, 24 descriptors | 0.3264 |
| mean paired difference | −0.0038 |
| 95 % bootstrap CI (10 000 resamples over images) | **[−0.0285, +0.0210]** |

**The conclusion is *undecided*.** The criterion requires an upper bound below 0.0200; we
measured 0.0210. The interval contains 0.02, so the experiment does not separate "no
improvement beyond 0.02" from "an improvement of exactly 0.02".

We report this as it stands. The criterion was written before the experiment and was not
changed afterwards; a miss of one thousandth is still a miss, and adjusting the threshold,
the image count or the seed count after seeing the result would invalidate the whole
protocol. Of the three admissible conclusions the sheet allows, this is the third.

Two observations make the outcome more informative than the bare word "undecided" suggests,
and neither requires bending the criterion.

**The point estimate is negative.** Our best single estimate is that the 19 additional
descriptors make the clustering slightly *worse* (−0.0038), not better. Nothing in the data
points towards the +0.02 improvement that the hypothesis excludes. Of the 10 000 bootstrap
resamples, **97.07 % fall below the 0.02 threshold** and 61.93 % fall below zero. The
failure is one of precision, not of direction: the criterion is satisfied at the 94 %
confidence level (upper bound +0.0199) and fails at the required 95 % (upper bound +0.0210).

That last sentence characterises *how narrowly* the criterion missed; it is **not** a claim
of success at 94 %. The confidence level was fixed at 95 % before the experiment, and
lowering it after seeing the result would be exactly the post-hoc adjustment the protocol
forbids. We report it because "undecided" alone would hide the fact that the miss is one
thousandth wide, and an examiner is entitled to know the margin.

**The imprecision is structural, not a defect of the experiment.** The per-image standard
deviation of the paired difference is 0.1279 — roughly 34 times the mean difference. With
100 images the standard error is therefore about 0.0128, and the interval is about ±0.025
*whatever the mean turns out to be*. No amount of extra computation would have narrowed it:
the sheet fixes the measurement set at 100 images, and it is explicit that repeating a
computation on the same image does not create new observations. Running 30 seeds instead of
5 would have reduced an already negligible source of variance while leaving the dominant
one — variation between images — untouched. The experiment is limited by the protocol's
sample size, which is exactly the point the sheet makes about the image being the unit of
measurement.

A fair statement of what we can conclude: *the 19 descriptors do not produce a large
improvement, and most likely produce none at all, but with 100 images we cannot exclude a
marginal improvement of 0.02 with 95 % confidence.*

---

## 2. The ablation study: where the real result is

Removing one descriptor group at a time, measured against the full 24 descriptors. A
**negative** difference means the group was carrying information and removing it hurt.

| group removed | dims left | k | ARI | difference | 95 % CI | CI excludes 0 |
|---|---|---|---|---|---|---|
| colour | 21 | 6 | 0.2709 | **−0.0554** | [−0.0691, −0.0424] | **yes** |
| position | 22 | 5 | 0.3135 | **−0.0129** | [−0.0208, −0.0053] | **yes** |
| Lab std | 21 | 6 | 0.3238 | −0.0026 | [−0.0145, +0.0087] | no |
| gradient | 21 | 5 | 0.3242 | −0.0022 | [−0.0095, +0.0053] | no |
| LBP | 14 | 5 | 0.3301 | +0.0037 | [−0.0137, +0.0213] | no |
| shape | 21 | 5 | 0.3340 | **+0.0077** | [+0.0030, +0.0129] | **yes** |

This table is the most informative result in the project, and it explains why the headline
comparison came out near zero.

**Only the two base groups carry demonstrable information.** Removing colour costs 0.055
ARI and removing position costs 0.013; both intervals exclude zero comfortably. The
ordering is also sensible — colour is the dominant cue in natural images, and position
supplies the spatial coherence that keeps clusters from scattering across the frame.

**No texture group has a detectable effect.** Lab standard deviation, multiscale gradient
and LBP all produce intervals straddling zero. The LBP result deserves emphasis: those ten
dimensions are 42 % of the feature space, and deleting all of them changes ARI by +0.0037,
which is indistinguishable from nothing. Ten dimensions of a 24-dimensional representation
contribute no measurable partition structure.

**Shape is actively harmful, and the effect is significant.** Removing area, eccentricity
and solidity *improves* ARI by 0.0077 with an interval that excludes zero. This is the only
group whose removal helps with statistical support.

Taken together, the ablation explains the headline result better than the headline result
explains itself. The 19 added descriptors are not so much *wrong* as **uninformative**:
after per-image standardization each contributes unit variance to the Euclidean distance
that k-means minimises, whether or not it carries any signal. Nineteen uninformative unit-
variance dimensions dilute five informative ones roughly in proportion to their number. The
near-zero headline difference is the sum of a small harmful contribution from shape and a
diffuse dilution from the rest, partially offset by genuine gains on a minority of images
(§4).

### 2.1 Why shape hurts

The interpretation we propose is that **area, eccentricity and solidity measured on SLIC
superpixels are largely properties of SLIC, not of the image.**

Giraud and Clément (*Computer Vision and Image Understanding*, 2026) argue that superpixel
segmentation is fundamentally ill-posed precisely because of an implicit regularity
constraint: superpixels "inherently try to balance capturing colors or textures while
maintaining shape regularity, leading to a contradictory objective", and they
"approximately have the same size, almost following a pseudo-grid tiling". Shape regularity
is imposed by the algorithm and tuned by its compactness parameter — in our frozen protocol,
compactness 10.

The connection is tighter than a general appeal to regularity. The regularity metric that
paper recommends, Global Regularity, is built from a per-superpixel term that "robustly
evaluates convexity, contour smoothness, and 2D balanced repartition of each superpixel
shape", computed from a discrete **convex hull** and from the ratio
`min(σx, σy) / max(σx, σy)` of pixel-position standard deviations. Convex-hull occupancy is
solidity; the ratio of positional spreads is elongation, which is what eccentricity
measures; and area is approximately constant by construction. **The three descriptors the
protocol asks us to add as "shape" are, up to normalisation, the quantities the superpixel
literature uses to measure how successfully the algorithm enforced its own constraint.**

If that is right, feeding them to k-means asks the clustering to separate superpixels by how
regular SLIC made them — a quantity uncorrelated with the human partition, and therefore
pure nuisance variance. The measured sign and significance of the shape ablation are
consistent with this.

**The limit of this argument must be stated.** Giraud and Clément do not test shape
descriptors, do not cluster superpixels into regions, and do not make this claim. Their
paper establishes the premise — superpixel shape is algorithm-imposed, and these are the
quantities used to measure it — while the inference to our ARI result is ours and remains
untested. A direct test would be to vary SLIC's compactness and check whether the harm from
the shape group varies with it; we did not run it, because the protocol freezes compactness
at 10.

---

## 3. PCA at 95 % of variance

| | |
|---|---|
| components kept | 14.66 of 24 on average (median 15, range 13–16) |
| ARI before | 0.3264 |
| ARI after | 0.3258 |
| paired difference | −0.0006, 95 % CI [−0.0029, +0.0015] |

PCA discards about 39 % of the dimensions at no measurable cost, and here the interval is
tight enough to assert that positively: ±0.003, an order of magnitude narrower than the
headline comparison. The intervals differ in width for a good reason — the two PCA-compared
methods see nearly the same information and agree image by image, so their paired difference
has little variance, whereas the 24-vs-5 comparison contrasts genuinely different
representations whose relative merit swings from image to image (§4).

This corroborates the ablation diagnosis from an independent direction. If the 24 descriptors
had each carried distinct partition structure, discarding nine dimensions of variance would
have cost something measurable. It cost nothing, which is what one expects when a large part
of the representation is redundant or uninformative. Note the two analyses are not
equivalent: PCA removes *variance*, the ablation removes *semantic groups*, and a direction
of high variance need not carry partition structure. They agree here, which is the useful
observation.

---

## 4. Where texture helps and where it hurts

The four required qualitative panels are in `figures/`. Inspecting them yields a single
mechanism that accounts for both directions.

**Texture helps on regions with a colour gradient but uniform texture.** On image `157032`
(ARI 0.440 → 0.848, **+0.408**) — bottle and lobsters on a wooden jetty over water — sky and
water form a smooth brightness gradient. The 5-descriptor model cuts that gradient into two
clusters, because mean Lab plus position cannot distinguish a gradual change from a
boundary. The 24-descriptor model keeps it whole: gradient and LBP responses are uniformly
*flat* across the entire gradient, so texture supplies the evidence that it is one surface.
Image `140006` (0.342 → 0.607) repeats the pattern with a graded sky.

**Texture hurts on regions with uniform colour but strong fine-scale texture.** On image
`17067` (0.501 → 0.178, **−0.324**), a stone castle, the annotator draws the building as a
few large blocks; the masonry's heavy texture makes the 24-descriptor model shatter the walls
into clusters following individual stones. Image `207038` (0.362 → 0.061) fails identically
on roof tiles and stonework.

These are the same property seen from opposite sides. Texture descriptors measure surface
homogeneity, and in both cases they are *right about the image*: a graded sky really is one
material, a stone wall really does have internal structure. They help when annotators group
by material and colour misleads; they hurt when annotators group by **object** and texture
sees inside it.

BSDS500 ground truth is object-level. That is the decisive fact. The descriptors are not
failing — they are answering a different question from the one the ground truth asks. Over
100 images the gains and the losses very nearly cancel, which is precisely the −0.004 of §1.

---

## 5. Relation to the reference articles

**Dy and Brodley (JMLR, 2004)** motivate measuring the contribution of a feature group to a
clustering. Our ablation is a wrapper-style evaluation in their sense — remove a subset,
re-cluster, re-score — with one deliberate difference: they score subsets with an internal
criterion (scatter separability, maximum likelihood) because no labels exist, whereas we
score externally with ARI against human annotators. Our setting is therefore easier and
stronger: we can say a group fails to help *the task*, not merely that it fails to improve
an internal cluster-quality proxy. This matters for the shape result in particular, since
shape descriptors would likely *improve* a compactness-based internal criterion — they
describe compact regions — while demonstrably harming agreement with humans.

**Malik, Belongie, Leung and Shi (IJCV, 2001)** add texture to colour for segmentation, and
our result appears to contradict them. It does not, and the distinction bounds our claim
correctly. They combine cues through textons and an explicit cue-combination framework that
decides *where* texture is informative, notably suppressing texture responses across object
boundaries. We concatenate raw descriptors into one Euclidean distance with uniform implicit
weight — a far cruder combination, and the one the frozen protocol specifies.

**Our negative result is therefore a result about naive concatenation under k-means, not
about texture as a cue.** §4 shows the texture information is genuinely present and
genuinely useful on some images; the clustering simply has no mechanism to use it where it
helps and ignore it where it does not. A weighted or adaptive combination is the obvious
next experiment, and it is outside this protocol.

---

## 6. Threats to validity

Stated plainly, because they bound what we may conclude.

1. **Metric convention.** ARI is imposed by the sheet, but the BSDS500 literature reports
   Boundary Recall, ASA, Undersegmentation Error, PRI, Variation of Information and
   Segmentation Covering. Our absolute values (~0.33) are therefore **not comparable to
   published BSDS500 figures**. This does not affect the hypothesis, which concerns a paired
   difference under one fixed metric, but it forbids us from claiming any external
   comparison of absolute performance.
2. **Sample size.** 100 images, fixed by the protocol, with between-image variance 34× the
   effect size. The experiment can detect effects of roughly 0.025 and no smaller. The
   hypothesis asks about 0.02, which sits just below that resolution — the undecided verdict
   is the direct consequence.
3. **One operating point.** SLIC at 400 segments and compactness 10, k ∈ [3, 8]. SLIC
   actually returns about 330–360 superpixels (`n_segments` is a target, not a guarantee).
   Conclusions about shape descriptors may well depend on compactness, which we did not vary.
4. **Fixed gradient scales.** σ = 1, 2, 4 is our choice; the sheet fixes only the count.
5. **Equal implicit weighting.** Per-image standardization gives every descriptor unit
   variance, so group size determines influence. The 10 LBP dimensions carry twice the weight
   of colour's 3 purely by count. This is a consequence of the protocol, and it is the most
   likely single explanation for the dilution in §2.
6. **Software.** Run on Python 3.15 with `scikit-image 0.27.0rc1`, a release candidate,
   because no stable scikit-image supports 3.15; the sheet imposes Python 3.12. SLIC and LBP
   both come from that package. All other libraries are stable releases. See README §6.

---

## 7. Conclusion

The hypothesis is **undecided** by the criterion fixed in advance: the 95 % CI of
ARI(24) − ARI(5) is [−0.0285, +0.0210] and its upper bound exceeds 0.02 by 0.001.

The experiment nevertheless answers the question it was built to ask. Adding 19 texture and
shape descriptors to colour and position does not improve k-means clustering of SLIC
superpixels on BSDS500; the point estimate is a small *degradation*, and the ablation shows
why. Only colour and position carry measurable information. The three texture groups have no
detectable effect, LBP included despite occupying 42 % of the feature space. Shape actively
harms the clustering, most plausibly because area, eccentricity and solidity measured on
superpixels describe SLIC's own regularity rather than image content. PCA confirms the
redundancy from another direction: 39 % of the dimensions can be discarded at no cost.

The qualitative evidence prevents the simple reading that texture is useless. It helps
substantially on images where colour alone fails and hurts substantially where it introduces
distinctions humans do not draw, and on object-level ground truth these effects cancel. The
honest summary is that **uniformly weighted concatenation is the wrong way to add texture to
colour** — not that texture is the wrong cue.
