"""Grammar-based MA-tree generator.

Instead of sampling every split uniformly, trees are composed from *motifs*,
the idioms that hand-made JXL art is built from. Each motif is a small tree
with holes, and holes are filled recursively under a node budget:

  structure (near the root)
    channels    if c > 1 / if c > 0: a separate formula per colour channel
    panels      split on x or y: bands, quadrants, grids
    seed_row    if y > 0 <grow> else <first row>: a 1-D pattern on row 0 that
                the rest of the tree propagates downward (likewise seed_col)
    cross       if Prev > t: G/B branch on the channel decoded before them

  dynamics (anywhere)
    bounce      triangle wave on W or N: rise until > hi, fall until <= lo,
                with the direction remembered via W-WW / N-NN. Values stay
                in range, so it gives stripes and waves instead of a ramp
                that saturates
    sawtooth    ramp then reset (Set lo): hard-edged periodic stripes
    band        clamp P into [lo, hi] around a hole
    automaton   split on a neighbour difference (N-NE, W-NW, ...) near 0
                with N/NE/NW leaves: Sierpinski / cellular-automaton
                triangles and rule-90-like lattices
    weighted    split on WGH (the weighted predictor's error): organic grain
    magnitude   split on |N| or |W|: contour bands

  terminals
    drift       W/N/NE/NW/Avg*/Gradient + small offset: ramps, shears, smears
    const       Set v

Anything the grammar nests out of range is fixed by tree.simplify, which
prunes branches the decoder could never reach.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable

from .tree import If, Image, Leaf, Node, count_nodes, simplify

DIFFS = ("N-NE", "W-NW", "NW-N", "W-WW", "N-NN", "W+N-NW", "W-WW-NW+NWW")
DRIFT_PREDS = ("W", "N", "NE", "NW", "WW", "AvgW+N", "AvgN+NE", "AvgW+NW",
               "AvgN+NW", "AvgAll", "Gradient", "Select")
CA_PREDS = ("N", "NE", "NW", "AvgN+NE", "AvgN+NW", "W")


@dataclass
class GrammarParams:
    width: int = 512
    height: int = 512
    bitdepth: int = 8
    budget: int = 24          # rough cap on decision nodes
    max_offset: int = 4       # drift offsets; small is what makes texture
    min_splits: int = 3       # redraw trees smaller than this
    allow_upsample: bool = True   # False inside compositions (one shared grid)
    # Relative weights for motif choice. Structure motifs are favoured near
    # the root and fade with depth (see _choose).
    weights: dict[str, float] = field(default_factory=lambda: {
        "channels": 3, "panels": 2, "seed_row": 2, "seed_col": 1, "cross": 1.5,
        "bounce": 3, "sawtooth": 2, "band": 1, "automaton": 3, "weighted": 1, "magnitude": 1.5,
        "drift": 2, "const": 0.5,
    })


STRUCTURE = {"channels", "panels", "seed_row", "seed_col", "cross"}
TERMINAL = {"drift", "const"}


class Ctx:
    def __init__(self, rng: random.Random, gp: GrammarParams):
        self.rng = rng
        self.gp = gp
        self.used = 0
        self.vmax = (1 << gp.bitdepth) - 1
        self.in_channel: int | None = None  # set inside a channels branch
        self.seeded = False                 # inside the grow branch of a seed_row/col

    # -- helpers ----------------------------------------------------------
    def left(self) -> int:
        return self.gp.budget - self.used

    def split(self, prop: str, value: int, gt: Node, le: Node) -> Node:
        self.used += 1
        return If(prop, value, gt, le)

    def offset(self, lo: int = 1) -> int:
        o = self.rng.randint(lo, self.gp.max_offset)
        return o if self.rng.random() < 0.5 else -o

    # -- grammar ----------------------------------------------------------
    def hole(self, depth: int) -> Node:
        return MOTIFS[self._choose(depth)](self, depth + 1)

    def _choose(self, depth: int) -> str:
        names, ws = [], []
        for name, w in self.gp.weights.items():
            if self.left() <= 1 and name not in TERMINAL:
                continue
            if name in STRUCTURE:
                w *= 0.45 ** depth           # structure belongs near the root
            elif name not in TERMINAL:
                w *= 1 + 0.15 * depth        # dynamics get likelier deeper down
            if name == "channels" and self.in_channel is not None:
                continue
            if name == "cross" and not self.in_channel:
                continue                      # Prev needs an earlier channel
            names.append(name)
            ws.append(w)
        return self.rng.choices(names, ws)[0]


# ---- motifs ---------------------------------------------------------------

def m_drift(c: Ctx, d: int) -> Node:
    pred = c.rng.choice(DRIFT_PREDS)
    o = c.offset(0) if pred not in ("W", "N") else c.offset(1)
    return Leaf(pred, o)


def m_const(c: Ctx, d: int) -> Node:
    return Leaf("Set", c.rng.randint(0, c.vmax))


def m_channels(c: Ctx, d: int) -> Node:
    def branch(ch: int) -> Node:
        c.in_channel = ch
        try:
            return c.hole(d)
        finally:
            c.in_channel = None
    if c.rng.random() < 0.3:      # only split off one channel
        return c.split("c", c.rng.choice((0, 1)), branch(2), branch(0))
    b, g, r = branch(2), branch(1), branch(0)
    return c.split("c", 1, b, c.split("c", 0, g, r))


def m_panels(c: Ctx, d: int) -> Node:
    prop = c.rng.choice(("x", "y"))
    size = c.gp.width if prop == "x" else c.gp.height
    # Thirds, halves and golden-ish cuts read as composition, not noise.
    frac = c.rng.choice((0.5, 0.5, 1 / 3, 2 / 3, 0.25, 0.75, 0.382, 0.618))
    v = int(size * frac)
    if c.rng.random() < 0.35 and c.left() > 3:   # grid: split the other axis in both halves
        other = "y" if prop == "x" else "x"
        osize = c.gp.height if prop == "x" else c.gp.width
        ov = int(osize * c.rng.choice((0.5, 1 / 3, 2 / 3)))
        return c.split(prop, v,
                       c.split(other, ov, c.hole(d), c.hole(d)),
                       c.split(other, ov, c.hole(d), c.hole(d)))
    return c.split(prop, v, c.hole(d), c.hole(d))


def _row_pattern(c: Ctx, d: int, along: str) -> Node:
    """A 1-D pattern for the first row (along='x') or first column ('y')."""
    pred = "W" if along == "x" else "N"
    size = c.gp.width if along == "x" else c.gp.height
    kind = c.rng.choice(("dots", "dots", "saw", "bounce", "bounce", "const"))
    if kind == "dots":            # sparse impulses: CA seeds
        n = c.rng.randint(1, 4)
        node: Node = Leaf("Set", 0)
        for _ in range(n):
            p = c.rng.randrange(1, size - 1)
            node = c.split(along, p, c.split(along, p + 1, node, Leaf("Set", c.vmax)), node)
        return node
    if kind == "saw":
        return m_sawtooth(c, d, axis=pred)
    if kind == "bounce":
        return m_bounce(c, d, axis=pred)
    return Leaf("Set", c.rng.randint(0, c.vmax))


def _seeded(c: Ctx, d: int, grow) -> Node:
    old, c.seeded = c.seeded, True
    try:
        return grow(c, d)
    finally:
        c.seeded = old


def m_seed_row(c: Ctx, d: int) -> Node:
    return c.split("y", 0, _seeded(c, d, Ctx.hole), _row_pattern(c, d, "x"))


def m_seed_col(c: Ctx, d: int) -> Node:
    return c.split("x", 0, _seeded(c, d, Ctx.hole), _row_pattern(c, d, "y"))


def m_cross(c: Ctx, d: int) -> Node:
    prop = c.rng.choice(("Prev", "Prev", "PPrev", "PrevErr"))
    t = c.rng.randint(c.vmax // 8, c.vmax * 7 // 8) if "Err" not in prop else c.rng.randint(-4, 4)
    return c.split(prop, t, c.hole(d), c.hole(d))


# axis -> (value property, its "direction" property, predictors that move along it)
AXES = {
    "W": ("W", "W-WW", ("W", "W", "AvgW+NW", "AvgW+N")),
    "N": ("N", "N-NN", ("N", "N", "AvgN+NE", "AvgN+NW", "NE", "NW")),
}


def m_bounce(c: Ctx, d: int, axis: str | None = None) -> Node:
    """Triangle wave: rise until > hi, fall until <= lo. The direction is
    remembered through W-WW / N-NN (did the previous step go up?), so the
    value keeps sweeping instead of settling. Leaves may use a slanted
    predictor (AvgN+NE, NW, ...), which bends the stripes into waves."""
    axis = axis or c.rng.choice(("W", "N"))
    prop, dprop, preds = AXES[axis]
    lo = c.rng.randint(0, c.vmax // 3)
    hi = c.rng.randint(c.vmax * 2 // 3, c.vmax - 1)
    k = c.rng.randint(1, max(2, c.gp.max_offset * 2))
    rise = Leaf(c.rng.choice(preds), k)
    fall = Leaf(c.rng.choice(preds), -k)
    if c.left() > 4 and c.rng.random() < 0.25:     # modulate one phase
        rise = c.hole(d)
    return c.split(prop, hi, Leaf(axis, -k),
                   c.split(prop, lo, c.split(dprop, 0, rise, fall), Leaf(axis, k)))


def m_sawtooth(c: Ctx, d: int, axis: str | None = None) -> Node:
    """Ramp up by k, reset to lo once above hi: hard-edged periodic stripes."""
    axis = axis or c.rng.choice(("W", "N"))
    prop, _, preds = AXES[axis]
    lo = c.rng.randint(0, c.vmax // 2)
    hi = c.rng.randint(lo + 16, c.vmax)
    k = c.rng.randint(1, max(2, c.gp.max_offset * 3))
    reset = Leaf("Set", lo) if c.rng.random() < 0.7 else c.hole(d)
    return c.split(prop, hi, reset, Leaf(c.rng.choice(preds), k))


def m_band(c: Ctx, d: int) -> Node:
    """Clamp a property into [lo, hi] and let the middle be anything."""
    prop = c.rng.choice(("N", "W", "W+N-NW"))
    pred = {"N": "N", "W": "W"}.get(prop, c.rng.choice(("N", "W", "AvgW+N")))
    lo = c.rng.randint(0, c.vmax // 3)
    hi = c.rng.randint(c.vmax * 2 // 3, c.vmax - 1)
    k = c.rng.randint(1, max(2, c.gp.max_offset * 2))
    middle = c.hole(d) if c.left() > 2 else Leaf(pred, c.offset())
    return c.split(prop, hi, Leaf(pred, -k), c.split(prop, lo, middle, Leaf(pred, k)))


def _ca_off(c: Ctx) -> int:
    # Mostly zero: nonzero offsets on CA leaves accumulate row after row
    # and wash the pattern out to black or white.
    return 0 if c.rng.random() < 0.6 else c.rng.choice((-2, -1, 1, 2))


def m_automaton(c: Ctx, d: int) -> Node:
    # From an all-zero start an automaton with zero offsets stays zero, so
    # unless an ancestor already seeds row 0, seed one here.
    if not c.seeded and c.left() > 2:
        return c.split("y", 0, _seeded(c, d, _automaton), _row_pattern(c, d, "x"))
    return _automaton(c, d)


def _automaton(c: Ctx, d: int) -> Node:
    prop = c.rng.choice(DIFFS)
    t = c.rng.randint(-2, 2)
    a, b = c.rng.sample(CA_PREDS, 2)
    o = _ca_off(c)
    gt = Leaf(a, o)
    le = Leaf(b, -o if c.rng.random() < 0.7 else _ca_off(c))   # balanced: no net drift
    if c.left() > 2 and c.rng.random() < 0.5:   # second rule layer
        if c.rng.random() < 0.5:
            gt = c.hole(d)
        else:
            le = c.split(c.rng.choice(DIFFS), c.rng.randint(-3, 3),
                         Leaf(c.rng.choice(CA_PREDS), _ca_off(c)), le)
    return c.split(prop, t, gt, le)


def m_weighted(c: Ctx, d: int) -> Node:
    t = c.rng.randint(-8, 24)
    inner = c.hole(d) if c.left() > 2 and c.rng.random() < 0.5 else Leaf("Weighted", c.offset(0))
    return c.split("WGH", t, inner, Leaf(c.rng.choice(("Weighted", "Gradient", "N")), c.offset(0)))


def m_magnitude(c: Ctx, d: int) -> Node:
    prop = c.rng.choice(("|N|", "|W|"))
    t = c.rng.randint(c.vmax // 8, c.vmax * 3 // 4)
    return c.split(prop, t, c.hole(d), c.hole(d))


MOTIFS: dict[str, Callable[[Ctx, int], Node]] = {
    "channels": m_channels, "panels": m_panels, "seed_row": m_seed_row,
    "seed_col": m_seed_col, "cross": m_cross, "bounce": m_bounce, "sawtooth": m_sawtooth, "band": m_band,
    "automaton": m_automaton, "weighted": m_weighted, "magnitude": m_magnitude,
    "drift": m_drift, "const": m_const,
}


def grammar_tree(rng: random.Random, gp: GrammarParams) -> Node:
    return simplify(Ctx(rng, gp).hole(0))


def grammar_image(seed: int, gp: GrammarParams | None = None) -> Image:
    gp = gp or GrammarParams()
    rng = random.Random(seed)
    opts: list[str] = []
    up = rng.choice((2, 4)) if rng.random() < 0.15 else 1
    if not gp.allow_upsample:
        up = 1
    if up > 1:
        opts.append(f"Upsample {up}")
    # With Upsample k, Width/Height are the grid the tree runs on and the
    # decoded image is k times larger (jxl_from_tree sets
    # already_downsampled), so shrink the grid to keep the output size.
    grid = GrammarParams(**{**gp.__dict__, "width": gp.width // up, "height": gp.height // up})
    for _ in range(32):          # redraw trivially small trees (stays seed-deterministic)
        tree = grammar_tree(rng, grid)
        if count_nodes(tree) >= 2 * gp.min_splits + 1:
            break
    r = rng.random()
    if r < 0.25:
        opts.append(f"RCT {rng.choice((1, 6, 13, 20, 27, 34, 41))}")
    elif r < 0.33:
        opts.append("XYB")
    return Image(tree, grid.width, grid.height, gp.bitdepth, opts,
                 comment=f"jxlart grammar seed={seed}")
