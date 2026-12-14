"""A small DSL for JPEG XL meta-adaptive (MA) trees, serialized to the text
format read by libjxl's ``jxl_from_tree`` (the same language the online
JXL Art tool uses).

Semantics (from tools/jxl_from_tree.cc):
  if PROP > VALUE      decision node; the FIRST child is taken when
    <true branch>      PROP > VALUE, the second otherwise.
    <false branch>
  - PRED +/-OFFSET     leaf: pixel = predictor + offset (zero residuals,
                       so the pixel costs ~0 bits).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Union

# Property names accepted by jxl_from_tree (index in parentheses in libjxl).
PROPERTIES = (
    "c", "g", "y", "x", "|N|", "|W|", "N", "W",
    "W-WW-NW+NWW", "W+N-NW", "W-NW", "NW-N", "N-NE", "N-NN", "W-WW", "WGH",
    "Prev", "PrevAbs", "PrevErr", "PrevAbsErr",
    "PPrev", "PPrevAbs", "PPrevErr", "PPrevAbsErr",
)

PREDICTORS = (
    "Set", "W", "N", "AvgW+N", "Select", "Gradient", "Weighted",
    "NE", "NW", "WW", "AvgW+NW", "AvgN+NW", "AvgN+NE", "AvgAll",
)


@dataclass(frozen=True)
class Leaf:
    predictor: str
    offset: int = 0

    def __post_init__(self) -> None:
        if self.predictor not in PREDICTORS:
            raise ValueError(f"unknown predictor {self.predictor!r}")


@dataclass(frozen=True)
class If:
    prop: str
    value: int
    gt: "Node"   # taken when prop > value
    le: "Node"   # taken otherwise

    def __post_init__(self) -> None:
        if self.prop not in PROPERTIES and not _is_prevN(self.prop):
            raise ValueError(f"unknown property {self.prop!r}")


Node = Union[Leaf, If]


def _is_prevN(p: str) -> bool:
    # Prev1..Prev19 with optional Abs/Err/AbsErr suffix.
    import re
    return re.fullmatch(r"Prev([1-9]|1[0-9])(Abs|Err|AbsErr)?", p) is not None


@dataclass
class Image:
    """Header options + tree. ``options`` holds extra raw header lines such as
    ``"XYB"``, ``"Upsample 4"``, ``"GroupShift 3"``, ``"RCT 1"``."""

    tree: Node
    width: int = 1024
    height: int = 1024
    bitdepth: int = 8
    options: list[str] = field(default_factory=list)
    comment: str | None = None

    def to_text(self) -> str:
        lines: list[str] = []
        if self.comment:
            lines.append(f"/* {self.comment} */")
        lines += [f"Bitdepth {self.bitdepth}", f"Width {self.width}", f"Height {self.height}"]
        lines += self.options
        lines.append("")
        _emit(self.tree, 0, lines)
        return "\n".join(lines) + "\n"


def _emit(n: Node, depth: int, out: list[str]) -> None:
    pad = "  " * depth
    if isinstance(n, Leaf):
        out.append(f"{pad}- {n.predictor} {n.offset}")
    else:
        out.append(f"{pad}if {n.prop} > {n.value}")
        _emit(n.gt, depth + 1, out)
        _emit(n.le, depth + 1, out)


INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


def validate(n: Node) -> list[str]:
    """Mirror libjxl's decoder check (modular/encoding/dec_ma.cc ValidateTree):
    each split value v must satisfy lo <= v < hi for the range [lo, hi]
    (inclusive) its ancestors leave for that property (true branch:
    lo = v+1, false branch: hi = v). v == hi would be an always-false test.
    jxl_from_tree does NOT check this, so a violating tree encodes fine but
    the file fails to decode. Returns a list of problems (empty = valid)."""
    errs: list[str] = []

    def walk(n: Node, ranges: dict[str, tuple[int, int]], path: str) -> None:
        if isinstance(n, Leaf):
            return
        lo, hi = ranges.get(n.prop, (INT32_MIN, INT32_MAX))
        if not (lo <= n.value < hi):
            errs.append(f"{path or 'root'}: {n.prop} > {n.value} outside [{lo}, {hi})")
        walk(n.gt, {**ranges, n.prop: (n.value + 1, hi)}, path + "T")
        walk(n.le, {**ranges, n.prop: (lo, n.value)}, path + "F")

    walk(n, {}, "")
    return errs


def count_nodes(n: Node) -> int:
    return 1 if isinstance(n, Leaf) else 1 + count_nodes(n.gt) + count_nodes(n.le)


def specialize(n: Node, prop: str, value: int) -> Node:
    """The subtree a pixel with ``prop == value`` actually uses, e.g.
    specialize(tree, "c", 1) is the green channel's tree."""
    # Ranges follow libjxl's decoder: (lo, hi) means lo <= p <= hi, and a
    # split value v is live only if lo <= v < hi. So (value, value) pins p.
    return simplify(n, {prop: (value, value)})


def simplify(n: Node, ranges: dict[str, tuple[int, int]] | None = None) -> Node:
    """Make a tree decoder-valid without changing what it renders.

    A split whose value falls outside the range its ancestors allow is
    constant: if v < lo the test is always true, if v >= hi it is always
    false. Replacing it by the branch that is always taken fixes the tree
    (see validate) and is exact. Splits whose two branches are identical
    collapse too. Grammar-based generators can therefore nest freely and
    call this afterwards. ``ranges`` seeds known property ranges
    ((lo, hi) inclusive, as in validate), which is how specialize() works."""

    def walk(n: Node, ranges: dict[str, tuple[int, int]]) -> Node:
        if isinstance(n, Leaf):
            return n
        lo, hi = ranges.get(n.prop, (INT32_MIN, INT32_MAX))
        if n.value < lo:
            return walk(n.gt, ranges)
        if n.value >= hi:
            return walk(n.le, ranges)
        gt = walk(n.gt, {**ranges, n.prop: (n.value + 1, hi)})
        le = walk(n.le, {**ranges, n.prop: (lo, n.value)})
        return gt if gt == le else If(n.prop, n.value, gt, le)

    return walk(n, dict(ranges or {}))


def depth(n: Node) -> int:
    return 0 if isinstance(n, Leaf) else 1 + max(depth(n.gt), depth(n.le))


Path = tuple[int, ...]  # 0 = gt child, 1 = le child


def iter_paths(n: Node, path: Path = ()):
    """Yield (path, node) for every node, pre-order."""
    yield path, n
    if isinstance(n, If):
        yield from iter_paths(n.gt, path + (0,))
        yield from iter_paths(n.le, path + (1,))


def get_at(n: Node, path: Path) -> Node:
    for step in path:
        assert isinstance(n, If)
        n = n.gt if step == 0 else n.le
    return n


def replace_at(n: Node, path: Path, new: Node) -> Node:
    if not path:
        return new
    assert isinstance(n, If)
    if path[0] == 0:
        return If(n.prop, n.value, replace_at(n.gt, path[1:], new), n.le)
    return If(n.prop, n.value, n.gt, replace_at(n.le, path[1:], new))


def parse(text: str) -> Image:
    """Parse jxl_from_tree text back into an Image. Header lines other than
    Width/Height/Bitdepth are kept verbatim in ``options``."""
    import re
    comment_m = re.search(r"/\*(.*?)\*/", text, re.S)
    body = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    lines = body.splitlines()
    header: list[str] = []
    i = 0
    while i < len(lines):
        toks = lines[i].split()
        if toks and toks[0] in ("if", "-"):
            break
        if toks:
            header.append(lines[i].strip())
        i += 1
    tokens = " ".join(lines[i:]).split()
    pos = 0

    def tok() -> str:
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError("unexpected end of tree")
        pos += 1
        return tokens[pos - 1]

    def node() -> Node:
        t = tok()
        if t == "if":
            prop = tok()
            if tok() != ">":
                raise ValueError("expected '>'")
            v = int(tok())
            return If(prop, v, node(), node())
        if t == "-":
            pred = tok()
            o = tok()
            if o in ("+", "-"):
                o = o + tok()
            return Leaf(pred, int(o))
        raise ValueError(f"unexpected token {t!r}")

    tree = node()
    img = Image(tree, options=[],
                comment=comment_m.group(1).strip() if comment_m else None)
    for h in header:
        k, *rest = h.split()
        if k == "Width":
            img.width = int(rest[0])
        elif k == "Height":
            img.height = int(rest[0])
        elif k == "Bitdepth":
            img.bitdepth = int(rest[0])
        else:
            img.options.append(h)
    return img


def translate(n: Node, dx: int, dy: int) -> Node:
    """Shift a tree's coordinate frame: x splits move by dx, y splits by dy.
    A formula generated for a w x h frame then draws into the box at
    (dx, dy), with its "x > 0" / "y > 0" seed edges on the box's edges."""
    if isinstance(n, Leaf):
        return n
    v = n.value + (dx if n.prop == "x" else dy if n.prop == "y" else 0)
    return If(n.prop, v, translate(n.gt, dx, dy), translate(n.le, dx, dy))
