"""Matplotlib figures that show how an image was made.

explain_figure: the rendered image, its region map (for compositions), and
                the formula used in each region, with tree and file stats.
poster:         a grid of rendered results with captions, for a whole run.
"""

from __future__ import annotations

import tempfile
import textwrap
from pathlib import Path

import numpy as np

from .compose import region_labels
from .render import tree_to_jxl
from .score import decode
from .tree import Image, count_nodes, depth, parse

BG = "#111111"
FG = "#cccccc"


def _render(img: Image) -> tuple[np.ndarray, int]:
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.jxl"
        n = tree_to_jxl(img.to_text(), p)
        return decode(p).astype(np.uint8), n


def _describe(img: Image) -> tuple[str, list[str]]:
    c = (img.comment or "").removeprefix("jxlart ")
    seed = ""
    if " seed=" in c:
        c, seed = c.rsplit(" seed=", 1)
    parts = [p.strip() for p in c.split(" || ")]
    title = parts[0] + (f"  (seed {seed})" if seed else "")
    return title, parts[1:]


def explain_figure(img: Image, out: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects

    rgb, nbytes = _render(img)
    labels = region_labels(img)
    title, regions = _describe(img)

    ncols = 3 if labels is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 6.6), facecolor=BG,
                             gridspec_kw={"width_ratios": [1] * (ncols - 1) + [0.9]})
    for ax in axes:
        ax.set_facecolor(BG)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

    axes[0].imshow(rgb, interpolation="nearest")
    axes[0].set_title(f"{nbytes} bytes · {count_nodes(img.tree)} nodes · depth {depth(img.tree)}",
                      color=FG, fontsize=11)

    if labels is not None:
        ax = axes[1]
        cmap = plt.get_cmap("tab10")
        grey = rgb.mean(axis=2) / 255
        over = cmap(labels % 10)[..., :3]
        ax.imshow(0.35 * grey[..., None] + 0.65 * over, interpolation="nearest")
        ax.set_title("regions (hidden channel)", color=FG, fontsize=11)
        for r in np.unique(labels):
            ys, xs = np.nonzero(labels == r)
            # label at the region pixel nearest its centroid (centroids of
            # rings/spirals can fall outside the region)
            cy, cx = ys.mean(), xs.mean()
            i = int(np.argmin((ys - cy) ** 2 + (xs - cx) ** 2))
            ax.text(xs[i], ys[i], f"r{r}", color="white", fontsize=13, weight="bold",
                    ha="center", va="center",
                    path_effects=[patheffects.withStroke(linewidth=3, foreground="black")])

    ax = axes[-1]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    lines = textwrap.wrap(title, 52)
    y = 0.97
    for ln in lines:
        ax.text(0.02, y, ln, color="white", fontsize=11, weight="bold", va="top", family="monospace")
        y -= 0.045
    y -= 0.02
    cmap = plt.get_cmap("tab10")
    for i, r in enumerate(regions):
        tag, _, body = r.partition(": ")
        col = cmap(i % 10) if labels is not None and tag.startswith("r") else FG
        wrapped = textwrap.wrap(body or tag, 50) or [""]
        ax.text(0.02, y, tag, color=col, fontsize=10, weight="bold", va="top", family="monospace")
        for ln in wrapped[:4]:
            ax.text(0.12, y, ln, color=FG, fontsize=8.5, va="top", family="monospace")
            y -= 0.035
        y -= 0.015
        if y < 0.05:
            break
    if img.options:
        opts = [o for o in img.options if not o[0].isdigit() and not o.startswith(("-", "Spline", "EndSpline"))]
        nspl = sum(o == "Spline" for o in img.options)
        tail = ", ".join(opts) + (f", {nspl} spline(s)" if nspl else "")
        ax.text(0.02, 0.02, tail, color="#888888", fontsize=8.5, family="monospace")

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=90, facecolor=BG)
    plt.close(fig)
    return out


def poster(txts: list[Path], out: Path, cols: int = 6, title: str = "") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = (len(txts) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3.35 * rows + 0.6), facecolor=BG,
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, t in zip(axes.flat, txts):
        img = parse(t.read_text())
        rgb, n = _render(img)
        ax.imshow(rgb, interpolation="nearest")
        head, _ = _describe(img)
        ax.set_title(f"{t.stem} · {n} B\n{textwrap.shorten(head, 44)}", color=FG, fontsize=7.5,
                     family="monospace")
    if title:
        fig.suptitle(title, color="white", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=80, facecolor=BG)
    plt.close(fig)
    return out


def explain_file(txt: Path, out: Path | None = None) -> Path:
    return explain_figure(parse(txt.read_text()), out or txt.with_suffix(".explain.png"))
