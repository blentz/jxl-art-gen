"""Search for interesting trees: sample many, score them, keep the best
diverse set; then optionally evolve them by mutation and crossover."""

from __future__ import annotations

import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .motifs import DIFFS, Ctx, GrammarParams, grammar_image
from .render import tree_to_jxl
from .score import Metrics, decode, metrics
from .tree import (If, Image, Leaf, PREDICTORS, count_nodes, iter_paths,
                   replace_at, simplify)


@dataclass
class Result:
    image: Image
    metrics: Metrics | None
    nbytes: int
    thumb: np.ndarray | None  # 16x16x3, for diversity checks
    error: str | None = None
    lineage: int = -1        # index of the original ancestor (evolve)

    @property
    def score(self) -> float:
        return self.metrics.score if self.metrics else -1.0


def evaluate(img: Image) -> Result:
    with tempfile.TemporaryDirectory() as d:
        jxl = Path(d) / "a.jxl"
        try:
            n = tree_to_jxl(img.to_text(), jxl)
            a = decode(jxl)
        except RuntimeError as e:
            return Result(img, None, 0, None, str(e))
    h, w, _ = a.shape
    thumb = a[: h // 16 * 16, : w // 16 * 16].reshape(16, h // 16, 16, w // 16, 3).mean(axis=(1, 3))
    return Result(img, metrics(a, n), n, thumb)


def evaluate_many(imgs: list[Image], workers: int | None = None) -> list[Result]:
    workers = workers or os.cpu_count() or 4
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(evaluate, imgs, chunksize=8))


def pick_diverse(results: list[Result], k: int, min_dist: float = 18.0,
                 per_lineage: int | None = None) -> list[Result]:
    """Best-first, skipping anything whose 16x16 thumbnail is within
    ``min_dist`` (RMS, 0-255 scale) of one already kept, and (if
    ``per_lineage``) anything whose ancestor family already has that many."""
    kept: list[Result] = []
    fam: dict[int, int] = {}
    for r in sorted((r for r in results if r.metrics), key=lambda r: -r.score):
        if per_lineage is not None and fam.get(r.lineage, 0) >= per_lineage:
            continue
        if all(np.sqrt(((r.thumb - q.thumb) ** 2).mean()) >= min_dist for q in kept):
            kept.append(r)
            fam[r.lineage] = fam.get(r.lineage, 0) + 1
            if len(kept) >= k:
                break
    return kept


def family_of(img: Image) -> str:
    """Family name from the provenance comment ("jxlart <family> ...")."""
    c = (img.comment or "").split()
    return c[1] if len(c) > 1 and c[0] == "jxlart" else "?"


def pick_stratified(results: list[Result], k: int, **kw) -> list[Result]:
    """Give each family an equal share of the k slots (one scoring formula
    cannot judge curves and stripes fairly), filled best-first within the
    family; leftover slots go to the best remaining overall."""
    groups: dict[str, list[Result]] = {}
    for r in results:
        groups.setdefault(family_of(r.image), []).append(r)
    share = max(1, k // max(1, len(groups)))
    kept: list[Result] = []
    for g in groups.values():
        kept += pick_diverse(g, share, **kw)
    if len(kept) < k:
        rest = [r for r in results if not any(r is q for q in kept)]
        for r in pick_diverse(rest, k, **kw):
            if len(kept) >= k:
                break
            kept.append(r)
    return sorted(kept, key=lambda r: -r.score)[:k]


# ---- mutation -------------------------------------------------------------

def mutate(img: Image, rng: random.Random, gp: GrammarParams) -> Image:
    # grow new motifs in this image's own grid (it may be upsampled)
    gp = GrammarParams(**{**gp.__dict__, "width": img.width, "height": img.height,
                          "bitdepth": img.bitdepth})
    tree = img.tree
    paths = list(iter_paths(tree))
    path, node = rng.choice(paths)
    op = rng.random()
    if isinstance(node, Leaf):
        if op < 0.45:
            new: object = Leaf(node.predictor, node.offset + rng.choice((-2, -1, 1, 2)))
        elif op < 0.75:
            pred = rng.choice(PREDICTORS)
            off = node.offset
            if (pred == "Set") != (node.predictor == "Set"):   # constant vs. drift scales differ
                off = rng.randint(0, (1 << img.bitdepth) - 1) if pred == "Set" else rng.randint(-gp.max_offset, gp.max_offset)
            new = Leaf(pred, off)
        else:   # grow: replace the leaf with a fresh motif
            c = Ctx(rng, GrammarParams(**{**gp.__dict__, "budget": rng.randint(1, 4)}))
            new = c.hole(2)
    else:
        if op < 0.4:
            span = max(1, abs(node.value) // 4, 2)
            new = If(node.prop, node.value + rng.randint(-span, span), node.gt, node.le)
        elif op < 0.55:
            new = If(node.prop, node.value, node.le, node.gt)        # swap branches
        elif op < 0.7 and node.prop in DIFFS:
            new = If(rng.choice(DIFFS), node.value, node.gt, node.le)
        elif op < 0.85:
            new = rng.choice((node.gt, node.le))                     # prune
        else:
            c = Ctx(rng, GrammarParams(**{**gp.__dict__, "budget": rng.randint(2, 6)}))
            new = c.hole(1)                                          # regrow subtree
    tree = simplify(replace_at(tree, path, new))  # type: ignore[arg-type]
    return Image(tree, img.width, img.height, img.bitdepth, list(img.options), img.comment)


def crossover(a: Image, b: Image, rng: random.Random) -> Image:
    pa, _ = rng.choice(list(iter_paths(a.tree)))
    _, nb = rng.choice(list(iter_paths(b.tree)))
    tree = simplify(replace_at(a.tree, pa, nb))
    return Image(tree, a.width, a.height, a.bitdepth, list(a.options), a.comment)


def evolve(pop: list[Image], generations: int, rng: random.Random, gp: GrammarParams,
           keep: int, children: int, per_lineage: int = 3, log=print,
           stratified: bool = True) -> list[Result]:
    """(mu + lambda) evolution. Survivors are picked best-first under a
    thumbnail-distance filter and a cap of ``per_lineage`` per ancestor
    family, so one lucky lineage cannot take over the population. With
    ``stratified`` each formula family also keeps an equal share."""
    select = pick_stratified if stratified else pick_diverse
    results = evaluate_many(pop)
    for i, r in enumerate(results):
        r.lineage = i
    survivors = select(results, keep, per_lineage=per_lineage)
    for g in range(generations):
        kids: list[Image] = []
        lineages: list[int] = []
        for _ in range(children):
            if len(survivors) > 1 and rng.random() < 0.25:
                a, b = rng.sample(survivors, 2)
                kid, lin = crossover(a.image, b.image, rng), a.lineage
            else:
                # tournament: better parents breed more
                parent = max(rng.sample(survivors, min(3, len(survivors))), key=lambda r: r.score)
                kid, lin = parent.image, parent.lineage
                for _ in range(rng.choice((1, 1, 2, 3))):
                    kid = mutate(kid, rng, gp)
            if count_nodes(kid.tree) <= 4 * gp.budget:
                kids.append(kid)
                lineages.append(lin)
        kid_results = evaluate_many(kids)
        for r, lin in zip(kid_results, lineages):
            r.lineage = lin
        survivors = select(survivors + kid_results, keep, per_lineage=per_lineage)
        best = survivors[0]
        log(f"gen {g + 1}/{generations}: best {best.score:.3f}  "
            f"mean {np.mean([s.score for s in survivors]):.3f}  "
            f"families {len({s.lineage for s in survivors})}  ({best.nbytes} B)")
    return survivors


def sample(n: int, base_seed: int, gp: GrammarParams,
           families: tuple[str, ...] | None = None) -> list[Image]:
    from .formulas import family_image
    out = []
    for s in range(base_seed, base_seed + n):
        img = family_image(s, gp, families)
        if isinstance(img.tree, If) or any(o.startswith("Spline") for o in img.options):
            out.append(img)            # skip trivial single-leaf trees
    return out
