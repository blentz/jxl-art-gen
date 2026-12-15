"""Formula families: trees that compute something exactly.

The grammar in motifs.py composes loose idioms. The families here compile a
formula into an MA tree whose output is exactly that formula, which the
tests check pixel for pixel against reference implementations:

  ca        cellular automata over a few exact grey levels ("states") in
            channel 0. Neighbour states are decoded from properties: N and W
            directly; NW, NE and NN from NW-N, N-NE and N-NN once N is known.
            The rule then picks a Set leaf. Kinds:
              elementary  Wolfram rules 0-255 on (NW, N, NE): 90, 30, 110, ...
              totalistic  k-colour, the next state depends on the neighbour sum
              additive    sum(coef * neighbour) mod k: Pascal's triangle mod
                          k and other linear-CA fractals (Sierpinski for k=2)
              pascal2d    (W + N) mod k with all-ones edges = C(x+y, x) mod k,
                          the Sierpinski / Pascal fractal over the whole frame
              reversible  elementary rule XOR NN (second-order, Fredkin)
              causal2d    random 16-entry rule on (W, NW, N, NE)
  modular   f = (a*x + b*y) mod m per channel, folded exactly with a split on
            the predicted neighbour; "chirp" varies a by y-band, so the
            stripes bend into multiplication-table moire
  quadtree  recursive n x n subdivision with a mask: Sierpinski carpet,
            Vicsek, Cantor dust, Sierpinski triangle, T-square-like, random
  curves    parametric curves drawn as JXL splines over a background:
            roses, Lissajous figures, hypo/epitrochoids, spirals, the
            superformula, the butterfly curve

Channels 1 and 2 recolour the channel-0 state through Prev / PPrev splits,
so every family gets a k-colour palette without breaking the decode
(channel 0 levels must stay distinct, the other two need not).
"""

from __future__ import annotations

import colorsys
import math
import random
from typing import Callable

from .motifs import GrammarParams, grammar_image
from .tree import If, Image, Leaf, Node, simplify

# ---- palettes -------------------------------------------------------------


def palette(rng: random.Random, k: int, dark_bg: bool | None = None) -> list[tuple[int, int, int]]:
    """k colours from a random harmonic scheme. Red values are made distinct
    (at least 6 apart) because channel 0 doubles as the state."""
    scheme = rng.choice(("ramp", "analog", "complement", "triad", "mono", "rainbow",
                         "cmap", "cmap", "cmap"))
    if scheme == "cmap":
        return _distinct_red(cmap_palette(rng, k, dark_bg))
    h0 = rng.random()
    cols = []
    for i in range(k):
        t = i / (k - 1) if k > 1 else 0.0
        if scheme == "ramp":
            h, s, v = h0 + 0.35 * t, 0.55 + 0.45 * rng.random(), 0.15 + 0.85 * t
        elif scheme == "analog":
            h, s, v = h0 + 0.18 * (t - 0.5), 0.5 + 0.5 * rng.random(), 0.25 + 0.75 * rng.random()
        elif scheme == "complement":
            h, s, v = h0 + 0.5 * (i % 2) + rng.uniform(-0.04, 0.04), 0.6 + 0.4 * rng.random(), 0.35 + 0.65 * rng.random()
        elif scheme == "triad":
            h, s, v = h0 + (i % 3) / 3, 0.6 + 0.4 * rng.random(), 0.4 + 0.6 * rng.random()
        elif scheme == "mono":
            h, s, v = h0, 0.35 + 0.5 * rng.random(), 0.08 + 0.92 * t
        else:
            h, s, v = h0 + t * 0.85, 0.85, 0.95
        cols.append(tuple(int(round(255 * c)) for c in colorsys.hsv_to_rgb(h % 1.0, s, v)))
    if dark_bg if dark_bg is not None else rng.random() < 0.6:
        r, g, b = cols[0]
        cols[0] = (r // 6, g // 6, b // 6)
    return _distinct_red(cols)


CMAPS = ("viridis", "magma", "inferno", "plasma", "cividis", "twilight", "turbo",
         "Spectral", "coolwarm", "cubehelix", "gist_earth", "ocean", "terrain",
         "YlGnBu", "RdPu", "PuBuGn", "BuPu", "YlOrBr", "copper", "bone", "pink",
         "spring", "summer", "autumn", "winter", "cool", "Wistia", "hsv", "gnuplot2",
         "CMRmap", "nipy_spectral", "afmhot", "Set2", "Dark2", "Pastel1", "tab10")


def cmap_palette(rng: random.Random, k: int, dark_bg: bool | None = None,
                 name: str | None = None) -> list[tuple[int, int, int]]:
    """k colours sampled from a matplotlib colormap: a random sub-range,
    sometimes reversed; qualitative maps take k distinct entries."""
    import matplotlib
    name = name or rng.choice(CMAPS)
    cm = matplotlib.colormaps[name]
    if getattr(cm, "N", 256) < 32:                    # qualitative: pick entries
        idx = rng.sample(range(cm.N), min(k, cm.N)) + [rng.randrange(cm.N) for _ in range(k - cm.N)]
        ts = [(i + 0.5) / cm.N for i in idx]
    else:
        lo = rng.uniform(0, 0.3)
        hi = rng.uniform(0.7, 1.0)
        ts = [lo + (hi - lo) * i / max(1, k - 1) for i in range(k)]
        if rng.random() < 0.3:
            ts.reverse()
    cols = [tuple(int(round(255 * c)) for c in cm(t)[:3]) for t in ts]
    if dark_bg:
        r, g, b = cols[0]
        cols[0] = (r // 6, g // 6, b // 6)
    return cols


def _distinct_red(cols: list[tuple[int, int, int]], gap: int = 6) -> list[tuple[int, int, int]]:
    order = sorted(range(len(cols)), key=lambda i: cols[i][0])
    reds = [cols[i][0] for i in order]
    for j in range(1, len(reds)):
        reds[j] = max(reds[j], reds[j - 1] + gap)
    over = reds[-1] - 255
    if over > 0:                                   # shift down, then re-space
        reds = [max(0, r - over) for r in reds]
        for j in range(1, len(reds)):
            reds[j] = max(reds[j], reds[j - 1] + gap)
        if reds[-1] > 255:                         # k too large for the gap: spread evenly
            reds = [round(j * 255 / (len(reds) - 1)) for j in range(len(reds))]
    out = list(cols)
    for j, i in enumerate(order):
        out[i] = (reds[j], cols[i][1], cols[i][2])
    return out


# ---- tree builders --------------------------------------------------------


def balanced(prop: str, bounds: list[int], leaves: list[Node]) -> Node:
    """Leaf i is taken when bounds[i-1] < prop <= bounds[i] (bounds sorted
    ascending, len(leaves) == len(bounds) + 1). Balanced binary splits."""
    assert len(leaves) == len(bounds) + 1

    def rec(lo: int, hi: int) -> Node:
        if lo == hi:
            return leaves[lo]
        m = (lo + hi) // 2
        return If(prop, bounds[m], rec(m + 1, hi), rec(lo, m))

    return rec(0, len(leaves) - 1)


def segments(prop: str, segs: list[tuple[int, Node]]) -> Node:
    """Piecewise along x or y: segs = [(start, node), ...], first start 0."""
    merged: list[tuple[int, Node]] = []
    for start, node in segs:
        while merged and start <= merged[-1][0]:   # earlier segment has zero width
            merged.pop()
        if merged and merged[-1][1] == node:
            continue
        merged.append((start, node))
    return balanced(prop, [s - 1 for s, _ in merged[1:]], [n for _, n in merged])


def palette_channels(ch0: Node, levels0: list[int], cols: list[tuple[int, int, int]]) -> Node:
    """Channel 0 = ch0; channels 1 and 2 map the channel-0 state (Prev /
    PPrev) to the palette's G and B."""
    def mapping(prop: str, ch: int) -> Node:
        order = sorted(range(len(levels0)), key=levels0.__getitem__)
        bounds = [(levels0[order[j]] + levels0[order[j + 1]]) // 2 for j in range(len(order) - 1)]
        return balanced(prop, bounds, [Leaf("Set", cols[s][ch]) for s in order])
    return If("c", 0, If("c", 1, mapping("PPrev", 2), mapping("Prev", 1)), ch0)


# neighbour -> (property, base neighbour or None, sign) with
# property value = sign * (neighbour - base)   (or the neighbour itself)
NB = {
    "N": ("N", None, 1), "W": ("W", None, 1),
    "NW": ("NW-N", "N", 1), "NE": ("N-NE", "N", -1),
    "NN": ("N-NN", "N", -1), "WW": ("W-WW", "W", -1),
}
_NB_ORDER = ("N", "W", "NW", "NE", "NN", "WW")


def decode_rule(nbs: tuple[str, ...], levels: list[int],
                rule: Callable[[dict[str, int]], int]) -> Node:
    """Tree that reads the states of ``nbs`` (exact values from ``levels``)
    and sets rule(states). Bases (N, W) are decoded first, even if the rule
    ignores them. simplify() later drops splits whose branches are equal."""
    need = set(nbs)
    for nb in nbs:
        if NB[nb][1]:
            need.add(NB[nb][1])
    order = [nb for nb in _NB_ORDER if nb in need]
    k = len(levels)

    def rec(i: int, known: dict[str, int]) -> Node:
        if i == len(order):
            return Leaf("Set", levels[rule(known)])
        nb = order[i]
        prop, base, sgn = NB[nb]
        b = levels[known[base]] if base else 0
        vals = {s: (levels[s] if base is None else sgn * (levels[s] - b)) for s in range(k)}
        st = sorted(range(k), key=vals.__getitem__)
        bounds = [(vals[st[j]] + vals[st[j + 1]]) // 2 for j in range(k - 1)]
        return balanced(prop, bounds, [rec(i + 1, {**known, nb: s}) for s in st])

    return rec(0, {})


# ---- cellular automata ----------------------------------------------------

GOOD_ELEMENTARY = (18, 22, 26, 30, 45, 54, 57, 60, 62, 73, 75, 86, 89, 90, 101, 102,
                   105, 106, 110, 120, 122, 124, 126, 129, 135, 137, 146, 147, 149,
                   150, 153, 154, 161, 165, 169, 182, 193, 195, 225)


def _interior(rng: random.Random, width: int) -> int:
    """A random column away from the edges, or the centre of a row too
    narrow to have an interior (width < 3)."""
    return rng.randrange(1, width - 1) if width > 2 else width // 2


def _seed_row(rng: random.Random, k: int, levels: list[int], width: int, style: str) -> tuple[Node, list[int]]:
    """Row-0 pattern as a tree, plus the state list (for reference sims).
    Works at any width: compose can fit a CA into a narrow region. Rows
    wide enough for the full pattern draw the same random numbers as
    before, so existing seeds still give the same images."""
    row = [0] * width
    if style == "dot":
        p = width // 2 if rng.random() < 0.6 else _interior(rng, width)
        row[p] = rng.randrange(1, k)
    elif style == "dots":
        for _ in range(rng.randint(2, 6)):
            row[_interior(rng, width)] = rng.randrange(1, k)
    elif style == "uniform":
        row = [1] * width
    else:   # random blocks; at most one cut per gap between columns
        n = rng.randint(8, 48)
        cuts = sorted(rng.sample(range(1, width), min(n, width - 1)))
        starts = [0] + cuts
        for a, b in zip(starts, starts[1:] + [width]):
            s = rng.randrange(k)
            row[a:b] = [s] * (b - a)
    segs = [(x, Leaf("Set", levels[s])) for x, s in enumerate(row) if x == 0 or row[x - 1] != s]
    return segments("x", segs), row


def ca_spec(rng: random.Random, kind: str | None = None) -> dict:
    """Pick a CA: neighbourhood, number of states, rule table."""
    kind = kind or rng.choices(
        ("elementary", "totalistic", "additive", "pascal2d", "reversible", "causal2d"),
        (4, 2, 3, 2, 1.5, 1.5))[0]
    spec: dict = {"kind": kind}
    if kind in ("elementary", "reversible"):
        r = rng.choice(GOOD_ELEMENTARY) if rng.random() < 0.75 else rng.randrange(256)
        spec.update(k=2, rule_no=r, nbs=("NW", "N", "NE") + (("NN",) if kind == "reversible" else ()),
                    seed=rng.choice(("dot", "random")) if kind == "elementary" else "random")
    elif kind == "totalistic":
        k, n = rng.choice(((2, 3), (3, 3), (4, 3), (2, 4), (3, 4)))
        nbs = ("NW", "N", "NE", "NN")[:n]
        table = [rng.randrange(k) for _ in range(n * (k - 1) + 1)]
        if rng.random() < 0.8:
            table[0] = 0
        spec.update(k=k, nbs=nbs, table=table, seed=rng.choice(("dot", "dots", "random")))
    elif kind in ("additive", "pascal2d"):
        if kind == "pascal2d":
            nbs = rng.choice((("W", "N"), ("W", "N"), ("W", "N", "NW"), ("W", "NE")))
        else:
            nbs = rng.choice((("NW", "NE"), ("NW", "N"), ("N", "NE"), ("NW", "N", "NE"), ("N", "NN", "NW")))
        ks = (2, 3, 4, 5, 6, 7) if len(nbs) == 2 else (2, 3, 4)
        k = rng.choice(ks)
        coefs = [1] * len(nbs) if rng.random() < 0.5 else [rng.randrange(1, k) for _ in nbs]
        spec.update(k=k, nbs=nbs, coefs=coefs,
                    seed="uniform" if kind == "pascal2d" else rng.choice(("dot", "dot", "random")))
    else:  # causal2d
        table = [rng.randrange(2) for _ in range(16)]
        table[0] = 0
        spec.update(k=2, nbs=("W", "NW", "N", "NE"), table=table, seed=rng.choice(("dot", "dots", "random")))
    return spec


def ca_rule(spec: dict) -> Callable[[dict[str, int]], int]:
    kind, nbs, k = spec["kind"], spec["nbs"], spec["k"]
    if kind in ("elementary", "reversible"):
        r = spec["rule_no"]
        def f(s):
            v = (r >> (4 * s["NW"] + 2 * s["N"] + s["NE"])) & 1
            return v ^ s["NN"] if kind == "reversible" else v
        return f
    if kind == "totalistic":
        t = spec["table"]
        return lambda s: t[sum(s[n] for n in nbs)]
    if kind in ("additive", "pascal2d"):
        cs = spec["coefs"]
        return lambda s: sum(c * s[n] for c, n in zip(cs, nbs)) % k
    t = spec["table"]
    return lambda s: t[8 * s["W"] + 4 * s["NW"] + 2 * s["N"] + s["NE"]]


def ca_tree(rng: random.Random, spec: dict, width: int, height: int) -> tuple[Node, dict]:
    k = spec["k"]
    cols = palette(rng, k)
    levels = [c[0] for c in cols]
    seed_node, row = _seed_row(rng, k, levels, width, spec["seed"])
    body = decode_rule(spec["nbs"], levels, ca_rule(spec))
    if spec["kind"] == "pascal2d":       # all-ones left edge too: C(x+y, x) mod k
        body = If("x", 0, body, Leaf("Set", levels[1]))
    ch0 = If("y", 0, body, seed_node)
    info = {**spec, "levels": levels, "row0": row, "colours": cols}
    return palette_channels(ch0, levels, cols), info


def ca_image(seed: int, gp: GrammarParams | None = None, kind: str | None = None) -> Image:
    gp = gp or GrammarParams()
    rng = random.Random(seed)
    spec = ca_spec(rng, kind)
    tree, _ = ca_tree(rng, spec, gp.width, gp.height)
    desc = " ".join(f"{a}={spec[a]}" for a in ("kind", "k", "rule_no", "nbs", "coefs", "table", "seed") if a in spec)
    return Image(simplify(tree), gp.width, gp.height, 8, [],
                 comment=f"jxlart ca {desc} seed={seed}".replace("'", ""))


def simulate_ca(info: dict, width: int, height: int) -> list[list[int]]:
    """Reference: the state grid the tree should produce, with libjxl's edge
    rules (W at x=0 is N; NW at x=0 is W; NE at the last column is N; NN at
    y=1 is N)."""
    rule = ca_rule(info)
    rows = [list(info["row0"])]
    for y in range(1, height):
        up = rows[-1]
        upup = rows[-2] if y >= 2 else up
        cur: list[int] = []
        for x in range(width):
            n = up[x]
            w = cur[x - 1] if x else n
            nw = up[x - 1] if x else w
            ne = up[x + 1] if x + 1 < width else n
            nn = upup[x] if y >= 2 else n
            if info["kind"] == "pascal2d" and x == 0:
                cur.append(1)
                continue
            cur.append(rule({"N": n, "W": w, "NW": nw, "NE": ne, "NN": nn}))
        rows.append(cur)
    return rows


# ---- modular arithmetic ---------------------------------------------------


def _fold(prop: str, a: int, m: int, s: int) -> Node:
    """value = s * ((f + a) mod m) where the neighbour holds s * f."""
    if a % m == 0:
        return Leaf(prop, 0)
    a %= m
    return If(prop, (m - 1 - a) * s, Leaf(prop, (a - m) * s), Leaf(prop, a * s))


def modular_channel(rng: random.Random, height: int, m: int, mode: str,
                    small: int = 4) -> tuple[Node, dict]:
    """f = (a*x + b*y [+ c*x*y]) mod m, displayed as s*f.

    plain    one fold on W (x > 0) and on N (x = 0)
    chirp    the x-step a varies by y band: a_j = a + j*da
    product  one band per row with a_y = a + c*y: exactly (c*x*y + a*x + b*y)
             mod m, the x*y-mod-m hyperbola moire. Costs ~2 nodes per row,
             so callers pair it with Upsample to shrink the grid.
    Steps are kept small relative to m: a step of a/m per pixel is a stripe
    period of m/a pixels, and anything under ~8 px reads as mush."""
    s = 255 // (m - 1)
    a, b = rng.randint(1, small), rng.randint(0, small)
    info = {"m": m, "s": s, "a": a, "b": b}
    if mode == "chirp":
        nb = rng.choice((4, 8, 16, 32, 64))
        da = rng.randint(1, max(1, small // 2))
        bands = [(height * j // nb, _fold("W", a + j * da, m, s)) for j in range(nb)]
        xbranch = segments("y", bands)
        info.update(bands=nb, da=da)
    elif mode == "product":
        c = rng.randint(1, 3)
        xbranch = segments("y", [(y, _fold("W", a + c * y, m, s)) for y in range(height)])
        info.update(c=c)
    else:
        xbranch = _fold("W", a, m, s)
    return If("x", 0, xbranch, _fold("N", b, m, s)), info


def modular_image(seed: int, gp: GrammarParams | None = None) -> Image:
    gp = gp or GrammarParams()
    rng = random.Random(seed)
    style = rng.choice(("plaid", "plaid", "palette"))
    mode = rng.choices(("plain", "chirp", "product"), (1, 2, 2))[0]
    up = rng.choice((2, 4)) if mode == "product" else 1
    if not gp.allow_upsample and up > 1:
        # product needs ~2 nodes per row; without Upsample keep it small
        mode, up = ("product", 1) if gp.height <= 160 else ("chirp", 1)
    W, H = gp.width // up, gp.height // up
    opts = [f"Upsample {up}"] if up > 1 else []
    if style == "plaid":                 # independent formula per channel: moire
        ms = (32, 48, 64, 96, 128, 192, 256)
        chans = [modular_channel(rng, H, rng.choice(ms), mode) for _ in range(3)]
        tree = If("c", 0, If("c", 1, chans[2][0], chans[1][0]), chans[0][0])
        desc = " | ".join(" ".join(f"{k}={v}" for k, v in c[1].items()) for c in chans)
    else:                                # one formula, palette-mapped
        m = rng.choice((8, 12, 16, 24, 32, 40))
        ch0, info = modular_channel(rng, H, m, mode, small=2)
        levels = [f * info["s"] for f in range(m)]
        cols = [(levels[i], g, b) for i, (_, g, b) in enumerate(palette(rng, m, dark_bg=False))]
        tree = palette_channels(ch0, levels, cols)
        desc = " ".join(f"{k}={v}" for k, v in info.items())
    return Image(simplify(tree), W, H, 8, opts,
                 comment=f"jxlart modular {style} {mode} {desc} seed={seed}")


# ---- recursive subdivision fractals ----------------------------------------

TEMPLATES = {
    "carpet":     (3, ((1, 1, 1), (1, 0, 1), (1, 1, 1))),
    "vicsek":     (3, ((0, 1, 0), (1, 1, 1), (0, 1, 0))),
    "saltire":    (3, ((1, 0, 1), (0, 1, 0), (1, 0, 1))),
    "cantor":     (3, ((1, 0, 1), (0, 0, 0), (1, 0, 1))),
    "sierpinski": (2, ((1, 0), (1, 1))),
    "tsquare":    (2, ((1, 1), (1, 0))),
    "diagonal":   (2, ((1, 0), (0, 1))),
}


def _random_template(rng: random.Random) -> tuple[int, tuple]:
    n = rng.choice((2, 3, 3, 4))
    while True:
        mask = tuple(tuple(int(rng.random() < 0.55) for _ in range(n)) for _ in range(n))
        ones = sum(map(sum, mask))
        if 2 <= ones < n * n:
            return n, mask


def quadtree_states(n: int, mask: tuple, depth: int, width: int, height: int) -> list[list[int]]:
    """Reference: per-pixel state of the subdivision fractal."""
    g = [[0] * width for _ in range(height)]

    def cell(x0, x1, y0, y1, d):
        if d == depth or x1 - x0 < 2 * n or y1 - y0 < 2 * n:
            for y in range(y0, y1):
                g[y][x0:x1] = [d] * (x1 - x0)
            return
        xs = [x0 + (x1 - x0) * i // n for i in range(n + 1)]
        ys = [y0 + (y1 - y0) * j // n for j in range(n + 1)]
        for j in range(n):
            for i in range(n):
                if mask[j][i]:
                    cell(xs[i], xs[i + 1], ys[j], ys[j + 1], d + 1)
                else:
                    for y in range(ys[j], ys[j + 1]):
                        g[y][xs[i]:xs[i + 1]] = [d] * (xs[i + 1] - xs[i])

    cell(0, width, 0, height, 0)
    return g


def quadtree_tree(n: int, mask: tuple, depth: int, width: int, height: int,
                  leaf: Callable[[int], Node]) -> Node:
    """State of a pixel = depth at which its cell stopped subdividing (0 is
    a hole in the top level; ``depth`` is the innermost surviving cell)."""
    def cell(x0, x1, y0, y1, d):
        if d == depth or x1 - x0 < 2 * n or y1 - y0 < 2 * n:
            return leaf(d)
        xs = [x0 + (x1 - x0) * i // n for i in range(n + 1)]
        ys = [y0 + (y1 - y0) * j // n for j in range(n + 1)]
        cols = []
        for i in range(n):
            cells = [cell(xs[i], xs[i + 1], ys[j], ys[j + 1], d + 1) if mask[j][i] else leaf(d)
                     for j in range(n)]
            cols.append(segments("y", list(zip(ys[:n], cells))))
        return segments("x", list(zip(xs[:n], cols)))

    return cell(0, width, 0, height, 0)


def quadtree_image(seed: int, gp: GrammarParams | None = None, max_splits: int = 900) -> Image:
    gp = gp or GrammarParams()
    rng = random.Random(seed)
    if rng.random() < 0.7:
        name = rng.choice(list(TEMPLATES))
        n, mask = TEMPLATES[name]
    else:
        name = "random"
        n, mask = _random_template(rng)
    ones = sum(map(sum, mask))
    # deepest level whose split count fits; at least 2
    dmax, grids = 1, 1
    while dmax < 6 and (grids + ones ** dmax) * (n * n - 1) <= max_splits \
            and min(gp.width, gp.height) // n ** (dmax + 1) >= 2:
        grids += ones ** dmax
        dmax += 1
    depth = rng.randint(min(2, dmax), dmax)
    cols = palette(rng, depth + 1)
    levels = [c[0] for c in cols]
    textured = rng.random() < 0.35
    tex = [Leaf(rng.choice(("AvgN+NE", "AvgW+N", "N", "W", "AvgAll")), rng.randint(-3, 3))
           for _ in range(depth + 1)]

    def leaf(d: int) -> Node:
        if textured and d % 2 == 1:
            return tex[d]
        return Leaf("Set", levels[d])

    ch0 = quadtree_tree(n, mask, depth, gp.width, gp.height, leaf)
    tree = palette_channels(ch0, levels, cols)
    return Image(simplify(tree), gp.width, gp.height, 8, [],
                 comment=f"jxlart quadtree {name} n={n} mask={mask} depth={depth} "
                         f"textured={textured} seed={seed}".replace(" ", " "))


# ---- parametric curves as splines ------------------------------------------


def _curve(rng: random.Random, W: int, H: int) -> tuple[list[tuple[float, float]], str]:
    kind = rng.choice(("rose", "lissajous", "hypotrochoid", "epitrochoid", "spiral",
                       "superformula", "butterfly"))
    cx, cy = W / 2 + rng.uniform(-0.1, 0.1) * W, H / 2 + rng.uniform(-0.1, 0.1) * H
    R = min(W, H) * rng.uniform(0.25, 0.45)
    pts: list[tuple[float, float]] = []
    if kind == "rose":
        p, q = rng.randint(1, 9), rng.randint(1, 5)
        g = math.gcd(p, q)
        p, q = p // g, q // g
        T = math.pi * q * (1 if (p * q) % 2 else 2)
        N = 24 * max(p, 2) * q
        for i in range(N + 1):
            t = T * i / N
            r = R * math.cos(p / q * t)
            pts.append((cx + r * math.cos(t), cy + r * math.sin(t)))
        desc = f"rose {p}/{q}"
    elif kind == "lissajous":
        a, b = rng.randint(1, 7), rng.randint(1, 7)
        if a == b:
            b += 1
        d = rng.choice((0, math.pi / 2, math.pi / 4, rng.uniform(0, math.pi)))
        N = 16 * (a + b)
        for i in range(N + 1):
            t = 2 * math.pi * i / N
            pts.append((cx + R * math.sin(a * t + d), cy + R * math.sin(b * t)))
        desc = f"lissajous {a}:{b}"
    elif kind in ("hypotrochoid", "epitrochoid"):
        big, small = rng.randint(3, 11), rng.randint(1, 7)
        if big == small:
            big += 1
        dd = rng.uniform(0.3, 1.5) * small
        turns = small // math.gcd(big, small)
        N = min(400, 40 * turns + 40)
        sgn = -1 if kind == "hypotrochoid" else 1
        raw = []
        for i in range(N + 1):
            t = 2 * math.pi * turns * i / N
            rr = big + sgn * small
            raw.append((rr * math.cos(t) - sgn * dd * math.cos(rr / small * t),
                        rr * math.sin(t) - dd * math.sin(rr / small * t)))
        sc = R / max(math.hypot(x, y) for x, y in raw)
        pts = [(cx + x * sc, cy + y * sc) for x, y in raw]
        desc = f"{kind} {big},{small},{dd:.2f}"
    elif kind == "spiral":
        turns = rng.uniform(2, 9)
        log = rng.random() < 0.4
        N = int(32 * turns)
        for i in range(N + 1):
            t = i / N
            th = 2 * math.pi * turns * t
            r = R * (math.exp(4 * (t - 1)) if log else t)
            pts.append((cx + r * math.cos(th), cy + r * math.sin(th)))
        desc = f"{'log' if log else 'arch'} spiral {turns:.1f}"
    elif kind == "superformula":
        m = rng.randint(2, 12)
        n1, n2, n3 = rng.uniform(0.2, 8), rng.uniform(0.2, 8), rng.uniform(0.2, 8)
        raw = []
        N = 24 * m
        for i in range(N + 1):
            t = 2 * math.pi * i / N
            v = abs(math.cos(m * t / 4)) ** n2 + abs(math.sin(m * t / 4)) ** n3
            r = v ** (-1 / n1) if v > 1e-9 else 0
            raw.append((r * math.cos(t), r * math.sin(t)))
        mx = max(math.hypot(x, y) for x, y in raw) or 1
        pts = [(cx + R * x / mx, cy + R * y / mx) for x, y in raw]
        desc = f"superformula m={m} n={n1:.1f},{n2:.1f},{n3:.1f}"
    else:
        N = 360
        raw = []
        for i in range(N + 1):
            t = 12 * math.pi * i / N
            e = math.exp(math.cos(t)) - 2 * math.cos(4 * t) - math.sin(t / 12) ** 5
            raw.append((math.sin(t) * e, -math.cos(t) * e))
        mx = max(math.hypot(x, y) for x, y in raw)
        pts = [(cx + R * x / mx, cy + R * y / mx) for x, y in raw]
        desc = "butterfly"
    W1, H1 = W - 1, H - 1
    pts = [(min(max(x, 0), W1), min(max(y, 0), H1)) for x, y in pts]
    # The decoder rejects near-duplicate consecutive control points (they
    # quantize to zero-length segments: spiral centres, clamped edges).
    out = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) >= 1.5:
            out.append(p)
    return out, desc


def spline_block(rng: random.Random, pts: list[tuple[float, float]], rgb: tuple[int, int, int],
                 sigma: float, vary: bool) -> list[str]:
    """jxl_from_tree Spline syntax: 3 x 32 colour DCT rows (channel order
    matches R, G, B in a non-XYB image), 32 sigma DCT, points, EndSpline."""
    rows = []
    for ch in range(3):
        coef = [0.0] * 32
        coef[0] = rgb[ch] / 255 * 1.4
        if vary:                        # colour drifts along the curve
            for j in range(1, 4):
                coef[j] = rng.uniform(-0.5, 0.5) * max(coef[0], 0.3)
        rows.append(" ".join(f"{c:.3f}" for c in coef))
    sig = [0.0] * 32
    sig[0] = sigma
    if vary and rng.random() < 0.5:
        sig[1] = rng.uniform(-0.5, 0.5) * sigma
    rows.append(" ".join(f"{c:.3f}" for c in sig))
    rows.append(" ".join(f"{x:.1f} {y:.1f}" for x, y in pts))
    return ["Spline"] + rows + ["EndSpline"]


def curves_image(seed: int, gp: GrammarParams | None = None) -> Image:
    gp = gp or GrammarParams()
    rng = random.Random(seed)
    ncurves = rng.choice((1, 1, 2, 3))
    cols = palette(rng, ncurves + 1, dark_bg=True)
    opts: list[str] = []
    descs = []
    for i in range(ncurves):
        pts, desc = _curve(rng, gp.width, gp.height)
        opts += spline_block(rng, pts, cols[i + 1], rng.uniform(0.8, 5), rng.random() < 0.6)
        descs.append(desc)
    if rng.random() < 0.55:              # dark flat background in the palette's bg colour
        r, g, b = cols[0]
        tree: Node = If("c", 0, If("c", 1, Leaf("Set", b), Leaf("Set", g)), Leaf("Set", r))
        bg = "flat"
    else:                                # any other family underneath
        sub = family_image(rng.randrange(1 << 30), gp, exclude=("curves", "compose"))
        tree, bg = sub.tree, (sub.comment or "").split(" seed=")[0].replace("jxlart ", "")
    return Image(tree, gp.width, gp.height, 8, opts,
                 comment=f"jxlart curves {'; '.join(descs)} over [{bg}] seed={seed}")


# ---- dispatcher -------------------------------------------------------------

def _compose(seed: int, gp: GrammarParams | None = None) -> Image:
    from .compose import compose_image
    return compose_image(seed, gp)


FAMILIES: dict[str, Callable[..., Image]] = {
    "grammar": grammar_image,
    "ca": ca_image,
    "modular": modular_image,
    "quadtree": quadtree_image,
    "curves": curves_image,
    "compose": _compose,
}
DEFAULT_WEIGHTS = {"grammar": 3, "ca": 3, "modular": 1.5, "quadtree": 1.5, "curves": 1.5,
                   "compose": 4}


def family_image(seed: int, gp: GrammarParams | None = None,
                 families: tuple[str, ...] | None = None,
                 exclude: tuple[str, ...] = ()) -> Image:
    names = [f for f in (families or tuple(DEFAULT_WEIGHTS)) if f not in exclude]
    rng = random.Random(seed ^ 0x5EED)
    fam = rng.choices(names, [DEFAULT_WEIGHTS.get(f, 1) for f in names])[0]
    return FAMILIES[fam](seed, gp)
