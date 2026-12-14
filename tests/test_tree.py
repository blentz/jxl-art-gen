import random

import pytest

from jxlart import If, Image, Leaf, Params, random_image, validate
from jxlart.render import jxl_to_png
from jxlart.render import find_tool, tree_to_jxl


def test_to_text_layout():
    img = Image(If("x", 10, Leaf("W", 1), Leaf("Set", -5)), width=64, height=32)
    assert img.to_text() == (
        "Bitdepth 8\nWidth 64\nHeight 32\n\n"
        "if x > 10\n  - W 1\n  - Set -5\n"
    )


def test_rejects_unknown_names():
    with pytest.raises(ValueError):
        Leaf("Bogus")
    with pytest.raises(ValueError):
        If("z", 0, Leaf("W"), Leaf("N"))
    If("Prev3AbsErr", 0, Leaf("W"), Leaf("N"))  # PrevN forms are valid


def test_random_is_deterministic():
    p = Params(width=128, height=128)
    assert random_image(42, p).to_text() == random_image(42, p).to_text()
    assert random_image(42, p).to_text() != random_image(43, p).to_text()


def _have_tool():
    try:
        find_tool("jxl_from_tree")
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have_tool(), reason="jxl_from_tree not built")
@pytest.mark.parametrize("seed", range(20))
def test_random_trees_encode(tmp_path, seed):
    text = random_image(seed, Params(width=128, height=128)).to_text()
    assert tree_to_jxl(text, tmp_path / "a.jxl") > 0
    jxl_to_png(tmp_path / "a.jxl", tmp_path / "a.png")  # must also decode


def test_validate_catches_out_of_range_nested_split():
    bad = If("W", 2, Leaf("N"), If("W", 10, Leaf("N"), Leaf("W")))
    assert validate(bad)
    ok = If("W", 2, If("W", 10, Leaf("N"), Leaf("W")), If("W", -5, Leaf("N"), Leaf("W")))
    assert validate(ok) == []


@pytest.mark.parametrize("seed", range(500))
def test_random_trees_are_valid(seed):
    assert validate(random_image(seed, Params(width=64, height=64, max_depth=8)).tree) == []
