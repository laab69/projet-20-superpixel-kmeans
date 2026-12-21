"""BSDS500 loader: images (JPEG) and human ground-truth segmentations (.mat).

Layout expected after extracting BSR_bsds500.tgz into data/:

    data/BSR/BSDS500/data/images/{train,val,test}/<id>.jpg
    data/BSR/BSDS500/data/groundTruth/{train,val,test}/<id>.mat

Each .mat holds a MATLAB 1xN cell array named ``groundTruth``; cell i is a
struct with fields ``Segmentation`` (HxW integer label map) and ``Boundaries``.
N is the number of human annotators for that image (about 5 on average).
Only ``Segmentation`` is used: the protocol measures ARI between partitions.

Split usage is imposed by the sheet and enforced here:
  * val  -> the 100 tuning images,
  * test -> the first 100 images sorted by name, used once, settings frozen.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.io import loadmat

from . import config


@dataclass(frozen=True)
class Sample:
    """One BSDS500 image with all of its human segmentations."""

    image_id: str
    split: str
    image: np.ndarray            # (H, W, 3) uint8 RGB
    ground_truths: list[np.ndarray]  # each (H, W) int32, labels 0..G-1

    @property
    def shape(self) -> tuple[int, int]:
        return self.image.shape[0], self.image.shape[1]

    @property
    def n_annotators(self) -> int:
        return len(self.ground_truths)


class BSDS500:
    """Thin, read-only accessor over the extracted BSDS500 tree."""

    SPLITS = ("train", "val", "test")

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root) if root is not None else config.BSDS_ROOT
        self.images_dir = self.root / "images"
        self.gt_dir = self.root / "groundTruth"
        if not self.images_dir.is_dir() or not self.gt_dir.is_dir():
            raise FileNotFoundError(
                f"BSDS500 not found under {self.root}.\n"
                "Expected data/BSR/BSDS500/data/{images,groundTruth}/<split>/ .\n"
                "Extract BSR_bsds500.tgz into the data/ directory."
            )

    # -- listing -----------------------------------------------------------

    def image_ids(self, split: str) -> list[str]:
        """Image ids of a split, sorted by name.

        Sorting is explicit because the sheet selects the measurement set as
        'the first 100 test images, in name order'.  BSDS ids are numeric
        strings of unequal length, so lexicographic order is used verbatim --
        that is what 'par ordre de nom' says, and it is what makes the
        selection reproducible by a third party.
        """
        if split not in self.SPLITS:
            raise ValueError(f"unknown split {split!r}")
        d = self.images_dir / split
        return sorted(p.stem for p in d.glob("*.jpg"))

    def tuning_ids(self) -> list[str]:
        """The 100 val images -- the only images any setting may be tuned on."""
        return self.image_ids("val")

    def measurement_ids(self) -> list[str]:
        """The first 100 test images by name -- used exactly once."""
        return self.image_ids("test")[: config.N_TEST_IMAGES]

    # -- loading -----------------------------------------------------------

    def load_image(self, split: str, image_id: str) -> np.ndarray:
        path = self.images_dir / split / f"{image_id}.jpg"
        with Image.open(path) as im:
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

    def load_ground_truths(self, split: str, image_id: str) -> list[np.ndarray]:
        """Return one relabelled (0..G-1) segmentation per human annotator."""
        path = self.gt_dir / split / f"{image_id}.mat"
        mat = loadmat(str(path), simplify_cells=False)
        cells = mat["groundTruth"]
        n = cells.size
        out: list[np.ndarray] = []
        for i in range(n):
            cell = cells.ravel()[i]
            seg = _extract_segmentation(cell)
            # Relabel to a dense 0..G-1 range.  ARI is invariant to label
            # names, but dense labels keep the contingency tables small.
            _, dense = np.unique(seg, return_inverse=True)
            out.append(dense.reshape(seg.shape).astype(np.int32, copy=False))
        if not out:
            raise ValueError(f"no ground truth in {path}")
        return out

    def load(self, split: str, image_id: str) -> Sample:
        return Sample(
            image_id=image_id,
            split=split,
            image=self.load_image(split, image_id),
            ground_truths=self.load_ground_truths(split, image_id),
        )

    def iter_samples(self, split: str, image_ids: list[str] | None = None):
        for image_id in image_ids if image_ids is not None else self.image_ids(split):
            yield self.load(split, image_id)


def _extract_segmentation(cell) -> np.ndarray:
    """Pull the Segmentation field out of one groundTruth cell.

    scipy returns MATLAB structs as 0-d or (1,1) structured arrays depending on
    the file; both shapes occur across BSDS500, so unwrap defensively.
    """
    arr = np.asarray(cell)
    if arr.dtype.names is not None and "Segmentation" in arr.dtype.names:
        seg = arr["Segmentation"]
        seg = np.asarray(seg)
        while seg.dtype == object or seg.ndim > 2:
            seg = np.asarray(seg.ravel()[0])
        return seg
    raise ValueError("groundTruth cell has no 'Segmentation' field")
