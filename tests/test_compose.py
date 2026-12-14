"""Compositions: the k-d compression is exact, the hidden channel selects
regions exactly, and translated formulas land in their boxes."""
import random

import numpy as np
import pytest

from jxlart.compose import (Partition, assemble, compose_image, region_labels, render_values,
                            shape_partition)
from jxlart.formulas import palette, palette_channels, quadtree_states, quadtree_tree, TEMPLATES
from jxlart.motifs import GrammarParams
from jxlart.render import find_tool, tree_to_jxl
from jxlart.score import decode
from jxlart.shapes import SHAPES, label_tree, upscale
from jxlart.tree import If, Image, Leaf, count_nodes, simplify, specialize, translate, validate


def _have_tools():
    try:
        find_tool("jxl_from_tree"), find_tool("djxl")
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
GP = GrammarParams(width=96, height=96)


def render(img, tmp_path):
    p = tmp_path / "a.jxl"
    tree_to_jxl(img.to_text(), p)
    return decode(p).astype(int)


@pytest.mark.parametrize("name", sorted(SHAPES))
def test_label_tree_is_exact(name):
    rng = random.Random(3)
    make, _ = SHAPES[name](rng, 4)
    lab = make(24)
    _, inv = np.unique(lab, return_inverse=True)
    lab = inv.reshape(lab.shape)
    levels = [i * 40 for i in range(lab.max() + 1)]
    t = label_tree(lab, levels, 96, 80)
    assert validate(t) == []
    got = render_values(t, 96, 80)
    want = np.array(levels)[upscale(lab, 96, 80)]
    assert np.array_equal(got, want)


def _flat(rgb):
    return tuple(Leaf("Set", v) for v in rgb)


def test_hidden_channel_selects_regions_exactly(tmp_path):
    rng = random.Random(5)
    part = shape_partition(rng, GP, 3, 400, name="voronoi")
    n = len(part.bounds) + 1
    cols = [(10 + 70 * i, 200 - 50 * i, 30 * i) for i in range(n)]
    img = Image(assemble(part, [_flat(c) for c in cols]), GP.width, GP.height, 8, ["HiddenChannel 1"])
    a = render(img, tmp_path)
    want = np.array(cols)[part.labels]
    assert np.array_equal(a, want)
    assert np.array_equal(region_labels(img), part.labels)


def test_region_windows_its_formula_and_palette(tmp_path):
    """A position-only formula (quadtree, Set leaves) composed into a region
    must equal the standalone formula on that region's pixels, palette
    channels included (they read Prev / PPrev, now one and two back)."""
    rng = random.Random(8)
    part = shape_partition(rng, GP, 2, 400, name="rings")
    n, mask = TEMPLATES["carpet"]
    cols = palette(random.Random(1), 4)
    lv = [c[0] for c in cols]
    qt = palette_channels(quadtree_tree(n, mask, 3, GP.width, GP.height, lambda d: Leaf("Set", lv[d])), lv, cols)
    content = tuple(specialize(qt, "c", c) for c in range(3))
    img = Image(assemble(part, [content, _flat((0, 0, 0))]), GP.width, GP.height, 8, ["HiddenChannel 1"])
    a = render(img, tmp_path)
    standalone = np.array(cols)[np.array(quadtree_states(n, mask, 3, GP.width, GP.height))]
    m = part.labels == 0
    assert m.any() and np.array_equal(a[m], standalone[m])


def test_translate_moves_formula_into_box():
    n, mask = TEMPLATES["sierpinski"]
    t = quadtree_tree(n, mask, 3, 40, 32, lambda d: Leaf("Set", d * 50))
    moved = translate(t, 30, 20)
    got = render_values(simplify(moved), 96, 80)
    want = np.array(quadtree_states(n, mask, 3, 40, 32)) * 50
    assert np.array_equal(got[20:52, 30:70], want)


@pytest.mark.parametrize("seed", range(12))
def test_compositions_valid_and_decode(tmp_path, seed):
    img = compose_image(seed, GrammarParams(width=128, height=128), budget=300)
    assert validate(img.tree) == []
    assert "HiddenChannel 1" in img.options
    assert render(img, tmp_path).shape == (128, 128, 3)
    labels = region_labels(img)
    assert labels is not None and labels.shape == (128, 128)


def test_specialize_removes_every_channel_split():
    t = If("c", 1, Leaf("Set", 3), If("c", 0, Leaf("Set", 2), Leaf("Set", 1)))
    assert [specialize(t, "c", c) for c in range(3)] == [Leaf("Set", 1), Leaf("Set", 2), Leaf("Set", 3)]
