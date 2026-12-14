import random
from pathlib import Path

import numpy as np
import pytest

from jxlart.motifs import GrammarParams, grammar_image
from jxlart.render import find_tool, tree_to_jxl
from jxlart.score import decode, metrics
from jxlart.search import crossover, mutate
from jxlart.tree import If, Image, Leaf, count_nodes, parse, simplify, validate


def _have_tools():
    try:
        find_tool("jxl_from_tree"), find_tool("djxl")
        return True
    except FileNotFoundError:
        return False


needs_tools = pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
GP = GrammarParams(width=128, height=128)


@pytest.mark.parametrize("seed", range(300))
def test_grammar_trees_valid_and_roundtrip(seed):
    img = grammar_image(seed, GP)
    assert validate(img.tree) == []
    assert count_nodes(img.tree) >= 2 * GP.min_splits + 1 or seed < 0
    assert parse(img.to_text()).to_text() == img.to_text()


def test_grammar_deterministic():
    assert grammar_image(9, GP).to_text() == grammar_image(9, GP).to_text()


def test_simplify_prunes_unreachable():
    t = If("x", 10, If("x", 5, Leaf("N", 1), Leaf("W", 2)), Leaf("Set", 0))
    # inside x > 10, "x > 5" is always true
    assert simplify(t) == If("x", 10, Leaf("N", 1), Leaf("Set", 0))
    assert simplify(If("y", 3, Leaf("N"), Leaf("N"))) == Leaf("N")


@pytest.mark.parametrize("seed", range(100))
def test_mutation_and_crossover_stay_valid(seed):
    rng = random.Random(seed)
    a, b = grammar_image(seed, GP), grammar_image(seed + 1000, GP)
    for _ in range(5):
        a = mutate(a, rng, GP)
        assert validate(a.tree) == []
    assert validate(crossover(a, b, rng).tree) == []


@needs_tools
def test_simplify_preserves_pixels(tmp_path):
    # Valid but redundant: both branches of "y > 30" are the same subtree.
    sub = If("c", 0, Leaf("N", 2), Leaf("W", 1))
    raw = If("x", 40, If("y", 30, sub, sub), Leaf("AvgW+N", 3))
    imgs = []
    for i, t in enumerate((raw, simplify(raw))):
        p = tmp_path / f"{i}.jxl"
        tree_to_jxl(Image(t, 64, 64).to_text(), p)
        imgs.append(decode(p))
    assert simplify(raw) != raw
    assert np.array_equal(*imgs)


def test_metrics_rank_flat_and_noise_below_structure():
    rng = np.random.default_rng(0)
    flat = np.full((128, 128, 3), 128, np.float32)
    noise = rng.integers(0, 256, (128, 128, 3)).astype(np.float32)
    yy, xx = np.mgrid[:128, :128]
    stripes = np.stack([(np.sin(xx / 4 + yy / 9) * 100 + 128),
                        (np.sin(yy / 6) * 100 + 128),
                        np.full_like(xx, 60.0)], axis=2).astype(np.float32)
    s = {k: metrics(v).score for k, v in (("flat", flat), ("noise", noise), ("stripes", stripes))}
    assert s["stripes"] > s["noise"] and s["stripes"] > s["flat"], s


@needs_tools
@pytest.mark.parametrize("seed", range(10))
def test_grammar_images_decode(tmp_path, seed):
    p = tmp_path / "a.jxl"
    tree_to_jxl(grammar_image(seed, GP).to_text(), p)
    assert decode(p).shape == (128, 128, 3)
