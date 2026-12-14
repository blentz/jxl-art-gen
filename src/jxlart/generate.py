"""Seeded random MA-tree generators."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .tree import INT32_MAX, INT32_MIN, If, Image, Leaf, Node

# Weighted property choices. Position/channel splits give structure;
# neighbour-difference splits give texture and self-similar growth.
_PROPS = [
    ("x", 4), ("y", 4), ("c", 2),
    ("N", 2), ("W", 2), ("W-NW", 2), ("NW-N", 2), ("N-NE", 2),
    ("W+N-NW", 1), ("W-WW", 1), ("N-NN", 1), ("|N|", 1), ("|W|", 1), ("WGH", 1),
]
_PREDS = [
    ("Set", 3), ("W", 3), ("N", 3), ("NE", 2), ("NW", 2), ("AvgW+N", 2),
    ("AvgN+NE", 1), ("AvgW+NW", 1), ("Gradient", 2), ("Select", 1),
    ("Weighted", 1), ("AvgAll", 1),
]


@dataclass
class Params:
    width: int = 1024
    height: int = 1024
    max_depth: int = 6
    leaf_prob: float = 0.25   # chance to stop early at each level (after depth 1)
    max_offset: int = 8
    bitdepth: int = 8


def _pick(rng: random.Random, table: list[tuple[str, int]]) -> str:
    names, weights = zip(*table)
    return rng.choices(names, weights)[0]


def _natural_range(prop: str, p: Params) -> tuple[int, int]:
    """Half-open [lo, hi) range of split values worth sampling for a property."""
    if prop == "x":
        return 0, p.width - 1
    if prop == "y":
        return 0, p.height - 1
    if prop == "c":
        return 0, 2
    hi = (1 << p.bitdepth) - 1
    if prop.startswith("|"):
        return 0, hi // 2
    return -hi // 4, hi // 4 + 1


def _split_value(rng: random.Random, prop: str, p: Params,
                 ranges: dict[str, tuple[int, int]]) -> int | None:
    """Sample v with lo <= v < hi, intersected with ancestor ranges (see
    tree.validate). None if no valid split remains for this property."""
    nlo, nhi = _natural_range(prop, p)
    alo, ahi = ranges.get(prop, (INT32_MIN, INT32_MAX))
    lo, hi = max(nlo, alo), min(nhi, ahi)
    return rng.randrange(lo, hi) if lo < hi else None


def _leaf(rng: random.Random, p: Params) -> Leaf:
    pred = _pick(rng, _PREDS)
    if pred == "Set":
        return Leaf("Set", rng.randint(-(1 << p.bitdepth) // 2, (1 << p.bitdepth) - 1))
    return Leaf(pred, rng.randint(-p.max_offset, p.max_offset))


def random_tree(rng: random.Random, p: Params, depth: int = 0,
                ranges: dict[str, tuple[int, int]] | None = None) -> Node:
    ranges = ranges or {}
    if depth >= p.max_depth or (depth > 1 and rng.random() < p.leaf_prob):
        return _leaf(rng, p)
    for _ in range(8):
        prop = _pick(rng, _PROPS)
        v = _split_value(rng, prop, p, ranges)
        if v is not None:
            break
    else:
        return _leaf(rng, p)
    lo, hi = ranges.get(prop, (INT32_MIN, INT32_MAX))
    return If(prop, v,
              random_tree(rng, p, depth + 1, {**ranges, prop: (v + 1, hi)}),
              random_tree(rng, p, depth + 1, {**ranges, prop: (lo, v)}))


def random_image(seed: int, p: Params | None = None) -> Image:
    p = p or Params()
    rng = random.Random(seed)
    opts: list[str] = []
    if rng.random() < 0.5:
        opts.append("RCT %d" % rng.randrange(0, 42))
    if rng.random() < 0.2:
        opts.append("XYB")
    return Image(random_tree(rng, p), p.width, p.height, p.bitdepth,
                 opts, comment=f"jxlart random seed={seed}")
