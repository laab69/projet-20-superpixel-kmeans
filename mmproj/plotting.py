"""Minimal charting with Pillow.

matplotlib is not on the sheet's software list, so the line charts, bar
charts and error bars are drawn directly with ``PIL.ImageDraw``.  This keeps
the project inside the imposed toolset (NumPy, Pillow, SciPy, scikit-image,
scikit-learn) at the cost of a small amount of plotting code.
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
GREY = (150, 150, 150)
LIGHT = (225, 225, 225)

PALETTE = [
    (31, 119, 180), (214, 39, 40), (44, 160, 44), (255, 127, 14),
    (148, 103, 189), (140, 86, 75), (227, 119, 194), (127, 127, 127),
    (188, 189, 34), (23, 190, 207),
]


def font(size: int = 14, bold: bool = False) -> ImageFont.ImageFont:
    for name in (("arialbd.ttf", "DejaVuSans-Bold.ttf") if bold else ("arial.ttf", "DejaVuSans.ttf")):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _nice_ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1.0
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10)), key=lambda s: abs(s - raw))
    start = math.floor(lo / step) * step
    out, v = [], start
    while v <= hi + step * 1e-9:
        if v >= lo - step * 1e-9:
            out.append(round(v, 10))
        v += step
    return out


class Axes:
    """A single cartesian panel with a left/bottom axis and a grid."""

    def __init__(self, width: int, height: int, title: str, xlabel: str, ylabel: str,
                 margin: tuple[int, int, int, int] = (78, 26, 20, 92)):
        self.img = Image.new("RGB", (width, height), WHITE)
        self.d = ImageDraw.Draw(self.img)
        self.w, self.h = width, height
        self.ml, self.mt, self.mr, self.mb = margin
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.x0, self.y0 = self.ml, self.mt
        self.x1, self.y1 = width - self.mr, height - self.mb
        self.xlim = (0.0, 1.0)
        self.ylim = (0.0, 1.0)

    def set_lim(self, xlim: tuple[float, float], ylim: tuple[float, float]) -> None:
        self.xlim, self.ylim = xlim, ylim

    def px(self, x: float) -> float:
        a, b = self.xlim
        return self.x0 + (x - a) / (b - a) * (self.x1 - self.x0) if b > a else self.x0

    def py(self, y: float) -> float:
        a, b = self.ylim
        return self.y1 - (y - a) / (b - a) * (self.y1 - self.y0) if b > a else self.y1

    def frame(self, xticks: list[float] | None = None, xtick_labels: list[str] | None = None,
              yticks: list[float] | None = None) -> None:
        f, fs = font(13), font(15, bold=True)
        if yticks is None:
            yticks = _nice_ticks(*self.ylim)
        for y in yticks:
            py = self.py(y)
            self.d.line([(self.x0, py), (self.x1, py)], fill=LIGHT)
            self.d.text((self.x0 - 8, py), f"{y:g}", fill=BLACK, font=f, anchor="rm")
        if xticks is not None:
            labels = xtick_labels or [f"{x:g}" for x in xticks]
            for x, lab in zip(xticks, labels):
                pxv = self.px(x)
                self.d.line([(pxv, self.y1), (pxv, self.y1 + 4)], fill=GREY)
                self.d.text((pxv, self.y1 + 8), lab, fill=BLACK, font=f, anchor="ma")
        self.d.rectangle([self.x0, self.y0, self.x1, self.y1], outline=GREY)
        self.d.text((self.x0, 8), self.title, fill=BLACK, font=fs, anchor="la")
        self.d.text(((self.x0 + self.x1) / 2, self.h - 8), self.xlabel, fill=BLACK, font=f, anchor="md")
        vert = Image.new("RGB", (self.y1 - self.y0, 20), WHITE)
        ImageDraw.Draw(vert).text(((self.y1 - self.y0) / 2, 10), self.ylabel, fill=BLACK, font=f, anchor="mm")
        self.img.paste(vert.rotate(90, expand=True), (6, self.y0))

    def line(self, xs, ys, color, label: str = "", marker: bool = True) -> None:
        pts = [(self.px(x), self.py(y)) for x, y in zip(xs, ys)]
        if len(pts) > 1:
            self.d.line(pts, fill=color, width=2, joint="curve")
        if marker:
            for cx, cy in pts:
                self.d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=color)
        del label

    def legend(self, entries: list[tuple[str, tuple[int, int, int]]], cols: int = 3) -> None:
        f = font(12)
        rows = math.ceil(len(entries) / cols)
        cw = (self.x1 - self.x0) / cols
        for i, (lab, col) in enumerate(entries):
            r, c = i % rows, i // rows
            x = self.x0 + c * cw
            y = self.y1 + 34 + r * 15
            self.d.rectangle([x, y - 4, x + 14, y + 4], fill=col)
            self.d.text((x + 19, y), lab, fill=BLACK, font=f, anchor="lm")

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.img.save(path)
        return path


def bar_chart_with_ci(path: Path, labels: list[str], means: list[float],
                      ci_low: list[float], ci_high: list[float],
                      title: str, ylabel: str, width: int = 900, height: int = 520) -> Path:
    """Horizontal-tick bar chart with a 95 % CI whisker on each bar."""
    ax = Axes(width, height, title, "", ylabel, margin=(78, 26, 24, 110))
    lo = min(0.0, min(ci_low)) ; hi = max(0.0, max(ci_high))
    pad = 0.12 * (hi - lo) if hi > lo else 0.01
    ax.set_lim((-0.5, len(labels) - 0.5), (lo - pad, hi + pad))
    ax.frame(xticks=list(range(len(labels))), xtick_labels=labels)

    zero = ax.py(0.0)
    ax.d.line([(ax.x0, zero), (ax.x1, zero)], fill=BLACK, width=1)
    bw = 0.58 * (ax.x1 - ax.x0) / len(labels)
    for i, (m, lo_i, hi_i) in enumerate(zip(means, ci_low, ci_high)):
        cx = ax.px(i)
        col = PALETTE[2] if m >= 0 else PALETTE[1]
        top, bot = sorted([ax.py(m), zero])
        ax.d.rectangle([cx - bw / 2, top, cx + bw / 2, bot], fill=col, outline=BLACK)
        ax.d.line([(cx, ax.py(lo_i)), (cx, ax.py(hi_i))], fill=BLACK, width=2)
        for yv in (lo_i, hi_i):
            ax.d.line([(cx - 7, ax.py(yv)), (cx + 7, ax.py(yv))], fill=BLACK, width=2)
    return ax.save(path)


def histogram(path: Path, counts: dict[int, int], title: str, xlabel: str, ylabel: str,
              width: int = 760, height: int = 460) -> Path:
    keys = sorted(counts)
    ax = Axes(width, height, title, xlabel, ylabel, margin=(78, 26, 24, 70))
    ax.set_lim((min(keys) - 0.7, max(keys) + 0.7), (0, max(counts.values()) * 1.15))
    ax.frame(xticks=keys, xtick_labels=[str(k) for k in keys])
    bw = 0.7 * (ax.x1 - ax.x0) / max(len(keys), 1)
    f = font(12)
    for k in keys:
        cx, base = ax.px(k), ax.py(0)
        ax.d.rectangle([cx - bw / 2, ax.py(counts[k]), cx + bw / 2, base],
                       fill=PALETTE[0], outline=BLACK)
        ax.d.text((cx, ax.py(counts[k]) - 4), str(counts[k]), fill=BLACK, font=f, anchor="md")
    return ax.save(path)
