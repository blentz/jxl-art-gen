"""Compositions: one formula decides the regions, and every region gets its
own formula and colour scheme.

The trick is ``HiddenChannel 1``: jxl_from_tree adds an extra channel that
libjxl codes *before* R, G and B and that is never displayed. So in one
frame:

    channel 0 (hidden)  the region formula: a shape partition from
                        shapes.py, or any formula family cut at quantiles
    channel 1  R        reads the hidden value with Prev,  picks region i,
                        runs region i's red tree
    channel 2  G        same through PPrev (two channels back)
    channel 3  B        same through Prev3

    if c > 0
      if c > 1
        if c > 2   <decode Prev3 -> blue tree of region i>
                   <decode PPrev -> green tree of region i>
        <decode Prev -> red tree of region i>
      <region formula>

Each region's formula appears once, however scattered the region is. A
region's green and blue trees still recolour its own red through Prev /
PPrev (one and two channels back, unchanged), so palettes keep working.
Formulas run over the full frame and the region only windows them.
Neighbour-based formulas (CA, modular) read across region borders, so a CA
in a region that doesn't touch the top row is seeded by its border instead.
"""

from __future__ import annotations

import random
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .formulas import FAMILIES, _curve, palette, spline_block
from .motifs import GrammarParams
from .render import tree_to_jxl
from .score import decode
from .shapes import SHAPES, fit_partition, upscale
from .tree import If, Image, Leaf, Node, count_nodes, simplify, specialize, translate

CONTENT_WEIGHTS = {"ca": 3, "modular": 2, "quadtree": 2, "grammar": 3, "flat": 1}
FORMULA_PARTITIONS = ("ca", "quadtree", "modular", "grammar")


@dataclass
class Partition:
    hidden: Node              # hidden-channel tree
    bounds: list[int]         # region i <=> bounds[i-1] < hidden <= bounds[i]
    desc: str
    labels: np.ndarray        # full-resolution region index per pixel


def _strip(comment: str | None) -> str:
    c = (comment or "").removeprefix("jxlart ")
    return c.split(" seed=")[0]


def render_values(tree: Node, width: int, height: int) -> np.ndarray:
    """Channel-0 values of ``tree`` (clamped to 0..255 by the decoder)."""
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "h.jxl"
        tree_to_jxl(Image(tree, width, height).to_text(), p)
        return decode(p)[..., 0]


def shape_partition(rng: random.Random, gp: GrammarParams, k: int, budget: int,
                    name: str | None = None) -> Partition:
    name = name or rng.choice(list(SHAPES))
    make, desc = SHAPES[name](rng, k)

    def compact(g):                       # relabel to 0..n-1, dropping unused labels
        lab = make(g)
        _, inv = np.unique(lab, return_inverse=True)
        return inv.reshape(lab.shape).astype(np.int32)

    step = 255 // max(1, k)
    tree, lab, g = fit_partition(compact, lambda n: [i * step for i in range(n)],
                                 gp.width, gp.height, budget)
    n = int(lab.max()) + 1
    bounds = [i * step + step // 2 for i in range(n - 1)]
    return Partition(tree, bounds, f"{desc} grid={g}", upscale(lab, gp.width, gp.height))


def formula_partition(rng: random.Random, gp: GrammarParams, k: int, budget: int,
                      fam: str | None = None, exact: bool | None = None) -> Partition:
    """Regions from another formula's values, cut at quantiles.

    exact   the formula itself runs in the hidden channel: regions follow it
            pixel for pixel (best for quadtree fractals; CA and modular give
            pixel-fine fragments)
    coarse  the quantile map is sampled onto a grid and compressed like a
            shape, giving legible pixel-art regions from any formula
    """
    fam = fam or rng.choice(FORMULA_PARTITIONS)
    exact = (fam == "quadtree" and rng.random() < 0.6) if exact is None else exact
    img = FAMILIES[fam](rng.randrange(1 << 30), gp)
    hidden = specialize(img.tree, "c", 0)
    v = render_values(hidden, gp.width, gp.height)
    qs = sorted(set(int(q) for q in np.quantile(v, np.linspace(0, 1, k + 1)[1:-1])))
    bounds = [q for q in qs if q < 255]
    labels = np.searchsorted(np.array(bounds), v, side="left") if bounds else np.zeros(v.shape, int)
    name = _strip(img.comment)
    if exact or not bounds:
        return Partition(hidden, bounds, f"[{name}] exact quantiles", labels)

    def make(g):                          # sample the label map at grid-cell centres
        ys = ((np.arange(g) + 0.5) * gp.height / g).astype(int)
        xs = ((np.arange(g) + 0.5) * gp.width / g).astype(int)
        lab = labels[np.ix_(ys, xs)]
        _, inv = np.unique(lab, return_inverse=True)
        return inv.reshape(lab.shape).astype(np.int32)

    step = 255 // max(1, k)
    tree, lab, g = fit_partition(make, lambda n: [i * step for i in range(n)],
                                 gp.width, gp.height, budget)
    n = int(lab.max()) + 1
    return Partition(tree, [i * step + step // 2 for i in range(n - 1)],
                     f"[{name}] coarse grid={g}", upscale(lab, gp.width, gp.height))


def region_content(rng: random.Random, gp: GrammarParams, fam: str,
                   box: tuple[int, int, int, int] | None = None) -> tuple[tuple[Node, Node, Node], str]:
    """(red, green, blue) trees and a description. With ``box`` = (x0, y0,
    x1, y1) the formula is generated for the box's size and translated into
    it, so fractals fit the region and automata seed on its top edge;
    without, it runs in frame coordinates and the region is a window."""
    if fam == "flat":
        (r, g, b), = palette(rng, 1, dark_bg=rng.random() < 0.5)
        if rng.random() < 0.5:            # flat colour, or a soft ramp of it
            return (Leaf("Set", r), Leaf("Set", g), Leaf("Set", b)), f"flat #{r:02x}{g:02x}{b:02x}"
        pred = rng.choice(("N", "W", "AvgW+N"))
        o = rng.choice((-1, 1))
        return (Leaf(pred, o), Leaf(pred, o), Leaf(pred, o)), f"ramp {pred} {o:+d}"
    if box is None:
        img = FAMILIES[fam](rng.randrange(1 << 30), gp)
        return tuple(specialize(img.tree, "c", c) for c in range(3)), _strip(img.comment)
    x0, y0, x1, y1 = box
    local = GrammarParams(**{**gp.__dict__, "width": x1 - x0, "height": y1 - y0})
    img = FAMILIES[fam](rng.randrange(1 << 30), local)
    trees = tuple(translate(specialize(img.tree, "c", c), x0, y0) for c in range(3))
    return trees, f"{_strip(img.comment)} @box{box}"


def compose_image(seed: int, gp: GrammarParams | None = None, budget: int = 600) -> Image:
    gp = gp or GrammarParams()
    gp = GrammarParams(**{**gp.__dict__, "allow_upsample": False})   # one grid for all
    rng = random.Random(seed)
    k = rng.choice((2, 3, 3, 4, 4, 5))
    part = None
    if rng.random() < 0.3:
        part = formula_partition(rng, gp, k, budget)
        if not part.bounds:               # formula came out constant
            part = None
    if part is None:
        part = shape_partition(rng, gp, k, budget)
    n = len(part.bounds) + 1

    fams = list(CONTENT_WEIGHTS)
    contents, descs = [], []
    for i in range(n):
        ws = [CONTENT_WEIGHTS[f] * (0.3 if contents and f == descs[-1].split()[0] else 1) for f in fams]
        fam = rng.choices(fams, ws)[0]
        ys, xs = np.nonzero(part.labels == i)
        box = None
        if len(xs) and rng.random() < 0.7:
            box = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            if min(box[2] - box[0], box[3] - box[1]) < 16:
                box = None
        trees, desc = region_content(rng, gp, fam, box)
        contents.append(trees)
        descs.append(desc if desc.split()[0] in fams else f"{fam} {desc}")

    tree = assemble(part, contents)

    opts = ["HiddenChannel 1"]
    if rng.random() < 0.2:                 # a curve drawn across every region
        pts, cdesc = _curve(rng, gp.width, gp.height)
        (col,) = palette(rng, 1, dark_bg=False)
        opts += spline_block(rng, pts, col, rng.uniform(0.8, 3), rng.random() < 0.6)
        descs.append(f"overlay {cdesc}")
    comment = " || ".join([f"jxlart compose {part.desc}"] + [f"r{i}: {d}" for i, d in enumerate(descs)])
    return Image(simplify(tree), gp.width, gp.height, 8, opts, comment=f"{comment} seed={seed}")


def assemble(part: Partition, contents: list[tuple[Node, Node, Node]]) -> Node:
    """The composition tree: hidden channel = region formula; R, G, B decode
    the region from it (Prev / PPrev / Prev3) and run that region's trees.
    Needs the ``HiddenChannel 1`` header option."""
    from .formulas import balanced
    red = balanced("Prev", part.bounds, [t[0] for t in contents])
    green = balanced("PPrev", part.bounds, [t[1] for t in contents])
    blue = balanced("Prev3", part.bounds, [t[2] for t in contents])
    return If("c", 0, If("c", 1, If("c", 2, blue, green), red), part.hidden)


def region_labels(img: Image) -> np.ndarray | None:
    """Recover the region map of a composition: render the hidden tree and
    digitize it with the Prev thresholds of the red decode."""
    t = img.tree
    if not (isinstance(t, If) and t.prop == "c" and t.value == 0 and isinstance(t.gt, If)
            and any(o.startswith("HiddenChannel") for o in img.options)):
        return None
    red = t.gt.le
    bounds = sorted({n.value for _, n in _walk_prev(red)})
    v = render_values(t.le, img.width, img.height)
    return np.searchsorted(np.array(bounds), v, side="left") if bounds else np.zeros_like(v, int)


def _walk_prev(n: Node):
    if isinstance(n, If) and n.prop == "Prev":
        yield (), n
        yield from _walk_prev(n.gt)
        yield from _walk_prev(n.le)
