"""The formula families claim to compute their formula *exactly*. These tests
render them through jxl_from_tree + djxl and compare every pixel with a
pure-Python reference."""
import random

import numpy as np
import pytest

from jxlart.formulas import (TEMPLATES, ca_spec, ca_tree, curves_image, family_image,
                             modular_channel, palette, palette_channels, quadtree_states,
                             quadtree_tree, simulate_ca, FAMILIES)
from jxlart.motifs import GrammarParams
from jxlart.render import find_tool, tree_to_jxl
from jxlart.score import decode
from jxlart.tree import If, Image, Leaf, simplify, validate


def _have_tools():
    try:
        find_tool("jxl_from_tree"), find_tool("djxl")
        return True
    except FileNotFoundError:
        return False


pytestmark = pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
W = H = 48


def render(tree, tmp_path, w=W, h=H, opts=()):
    p = tmp_path / "t.jxl"
    tree_to_jxl(Image(simplify(tree), w, h, 8, list(opts)).to_text(), p)
    return decode(p).astype(int)


KINDS = ("elementary", "totalistic", "additive", "pascal2d", "reversible", "causal2d")


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", range(6))
def test_ca_matches_reference(tmp_path, kind, seed):
    rng = random.Random(seed)
    spec = ca_spec(rng, kind)
    tree, info = ca_tree(rng, spec, W, H)
    assert validate(simplify(tree)) == []
    a = render(tree, tmp_path)
    states = simulate_ca(info, W, H)
    lv, cols = info["levels"], info["colours"]
    want = np.array([[cols[s] for s in row] for row in states])
    assert np.array_equal(a[..., 0], np.array([[lv[s] for s in row] for row in states])), spec
    assert np.array_equal(a, want), "palette channels"


def test_rule90_is_sierpinski(tmp_path):
    rng = random.Random(0)
    spec = {"kind": "elementary", "k": 2, "rule_no": 90, "nbs": ("NW", "N", "NE"), "seed": "dot"}
    tree, info = ca_tree(rng, spec, 64, 32)
    p = 32                       # centred, so the triangle never reaches an edge
    states = simulate_ca({**info, "row0": [int(x == p) for x in range(64)]}, 64, 32)
    from math import comb
    for y in range(32):          # rule 90 from one cell = Pascal's triangle mod 2
        for x in range(64):
            d = x - p
            want = (comb(y, (y + d) // 2) % 2) if abs(d) <= y and (y + d) % 2 == 0 else 0
            assert states[y][x] == want


def test_pascal2d_is_binomial_mod_k(tmp_path):
    from math import comb
    for k in (2, 3, 5):
        spec = {"kind": "pascal2d", "k": k, "nbs": ("W", "N"), "coefs": [1, 1], "seed": "uniform"}
        tree, info = ca_tree(random.Random(k), spec, W, H)
        a = render(tree, tmp_path)[..., 0]
        lv = info["levels"]
        for y in range(1, H):
            for x in range(1, W):
                assert a[y, x] == lv[comb(x + y, x) % k]


@pytest.mark.parametrize("mode", ("plain", "chirp", "product"))
@pytest.mark.parametrize("seed", range(4))
def test_modular_matches_formula(tmp_path, mode, seed):
    rng = random.Random(seed)
    m = rng.choice((16, 32, 64, 128))
    tree, info = modular_channel(rng, H, m, mode)
    a = render(tree, tmp_path)[..., 0]           # same tree in every channel
    s, b = info["s"], info["b"]
    for y in range(H):
        if mode == "product":
            ay = info["a"] + info["c"] * y
        elif mode == "chirp":
            nb = info["bands"]
            j = max(j for j in range(nb) if H * j // nb <= y)   # last band starting at or before y
            ay = info["a"] + j * info["da"]
        else:
            ay = info["a"]
        for x in range(W):
            assert a[y, x] == s * (((y + 1) * b + x * ay) % m), (x, y, info)


@pytest.mark.parametrize("name", sorted(TEMPLATES))
def test_quadtree_matches_reference(tmp_path, name):
    n, mask = TEMPLATES[name]
    depth = 3 if n == 3 else 4
    size = 81 if n == 3 else 64
    cols = palette(random.Random(1), depth + 1)
    lv = [c[0] for c in cols]
    ch0 = quadtree_tree(n, mask, depth, size, size, lambda d: Leaf("Set", lv[d]))
    a = render(palette_channels(ch0, lv, cols), tmp_path, size, size)
    want = np.array([[cols[s] for s in row] for row in quadtree_states(n, mask, depth, size, size)])
    assert np.array_equal(a, want)


def test_curves_draw_something(tmp_path):
    for seed in range(4):
        img = curves_image(seed, GrammarParams(width=128, height=128))
        p = tmp_path / "c.jxl"
        tree_to_jxl(img.to_text(), p)
        assert decode(p).shape == (128, 128, 3)


@pytest.mark.parametrize("fam", sorted(FAMILIES))
@pytest.mark.parametrize("seed", range(5))
def test_every_family_encodes_and_decodes(tmp_path, fam, seed):
    img = family_image(seed, GrammarParams(width=96, height=96), (fam,))
    assert validate(img.tree) == []
    p = tmp_path / "f.jxl"
    tree_to_jxl(img.to_text(), p)
    decode(p)
