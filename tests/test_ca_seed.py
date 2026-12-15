"""CA seed rows must work at any region width: compose fits families into
sub-regions, so a cellular automaton can be asked for a row a few pixels
wide. Pure Python, no libjxl tools needed."""
import random

import pytest

from jxlart.formulas import _seed_row, ca_spec, ca_tree

STYLES = ("dot", "dots", "uniform", "random")
WIDTHS = (1, 2, 3, 8, 47, 48, 49, 200)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("width", WIDTHS)
def test_seed_row_any_width(style, width):
    for seed in range(60):
        k = 2 + seed % 3
        _node, row = _seed_row(random.Random(seed), k, list(range(k)), width, style)
        assert len(row) == width and all(0 <= s < k for s in row)


@pytest.mark.parametrize("width", (3, 9, 30, 48))
def test_ca_tree_narrow_regions(width):
    for seed in range(40):
        rng = random.Random(seed)
        ca_tree(rng, ca_spec(rng), width, 16)
