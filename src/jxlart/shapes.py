"""Region maps ("partitions") as label rasters, and their compression into
MA trees.

A partition is a small integer image (labels 0..k-1) at a coarse grid
resolution. It is drawn with matplotlib (text, stars, polygons, filled
curves) or computed with numpy (Voronoi cells, rings, spirals, Truchet tiles,
Mandelbrot and Julia escape bands, plasma, metaballs). ``label_tree`` turns it
into x/y splits with a greedy k-d decomposition, and ``fit_partition``
lowers the grid resolution until the tree fits a node budget.
"""

from __future__ import annotations

import math
import random
from typing import Callable

import numpy as np

from .tree import If, Leaf, Node, count_nodes

# ---- k-d compression ------------------------------------------------------


def label_tree(lab: np.ndarray, levels: list[int], width: int, height: int) -> Node:
    """Rectilinear decomposition of ``lab`` (g_h x g_w labels) into x/y
    splits, scaled to a width x height frame. At each step it cuts along
    the grid line that the most label boundaries lie on (ties go to the
    middle), so straight edges become single splits."""
    gh, gw = lab.shape
    xs = [width * i // gw for i in range(gw + 1)]
    ys = [height * j // gh for j in range(gh + 1)]

    def rec(y0: int, y1: int, x0: int, x1: int) -> Node:
        sub = lab[y0:y1, x0:x1]
        v = int(sub.flat[0])
        if (sub == v).all():
            return Leaf("Set", levels[v])
        best = (-1.0, "", 0)
        if x1 - x0 > 1:
            t = (sub[:, 1:] != sub[:, :-1]).sum(axis=0).astype(float)
            t -= 1e-3 * np.abs(np.arange(1, x1 - x0) - (x1 - x0) / 2)
            j = int(t.argmax())
            best = max(best, (float(t[j]), "x", x0 + j + 1))
        if y1 - y0 > 1:
            t = (sub[1:, :] != sub[:-1, :]).sum(axis=1).astype(float)
            t -= 1e-3 * np.abs(np.arange(1, y1 - y0) - (y1 - y0) / 2)
            j = int(t.argmax())
            best = max(best, (float(t[j]), "y", y0 + j + 1))
        _, axis, p = best
        if axis == "x":
            return If("x", xs[p] - 1, rec(y0, y1, p, x1), rec(y0, y1, x0, p))
        return If("y", ys[p] - 1, rec(p, y1, x0, x1), rec(y0, p, x0, x1))

    return rec(0, gh, 0, gw)


def upscale(lab: np.ndarray, width: int, height: int) -> np.ndarray:
    """The full-resolution label image label_tree's tree produces."""
    gh, gw = lab.shape
    xi = np.array([min(gw - 1, max(i for i in range(gw) if width * i // gw <= x)) for x in range(width)])
    yi = np.array([min(gh - 1, max(j for j in range(gh) if height * j // gh <= y)) for y in range(height)])
    return lab[np.ix_(yi, xi)]


def fit_partition(make: Callable[[int], np.ndarray], levels_for: Callable[[int], list[int]],
                  width: int, height: int, budget: int,
                  grids=(160, 128, 96, 80, 64, 48, 40, 32, 24, 16)) -> tuple[Node, np.ndarray, int]:
    """Largest grid (finest detail) whose tree fits ``budget`` nodes."""
    for g in grids:
        if g > min(width, height):
            continue
        lab = make(g)
        k = int(lab.max()) + 1
        t = label_tree(lab, levels_for(k), width, height)
        if count_nodes(t) <= budget:
            return t, lab, g
    return t, lab, g  # coarsest, even if over budget


# ---- numpy partitions -----------------------------------------------------


def _grid(g: int, aspect: float = 1.0):
    y, x = np.mgrid[0:g, 0:g]
    return (x + 0.5) / g, (y + 0.5) / g


def _quantize(f: np.ndarray, k: int) -> np.ndarray:
    """k bands of (roughly) equal area."""
    qs = np.quantile(f, np.linspace(0, 1, k + 1)[1:-1])
    return np.searchsorted(qs, f, side="right").astype(np.int32)


def voronoi(rng: random.Random, k: int):
    n = rng.randint(max(k, 4), 14)
    pts = np.array([[rng.random(), rng.random()] for _ in range(n)])
    lab_of = np.array([i % k for i in range(n)])
    rng.shuffle(lab_of)
    metric = rng.choice(("euclid", "manhattan", "chebyshev"))

    def make(g):
        x, y = _grid(g)
        dx = x[..., None] - pts[:, 0]
        dy = y[..., None] - pts[:, 1]
        d = {"euclid": np.hypot(dx, dy), "manhattan": abs(dx) + abs(dy),
             "chebyshev": np.maximum(abs(dx), abs(dy))}[metric]
        return lab_of[d.argmin(-1)]
    return make, f"voronoi n={n} {metric}"


def rings(rng: random.Random, k: int):
    cx, cy = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
    w = rng.uniform(0.04, 0.12)
    sq = rng.random() < 0.25     # square / diamond rings via other norms
    p = rng.choice((1, 2, 2, 2, math.inf)) if sq else 2

    def make(g):
        x, y = _grid(g)
        dx, dy = abs(x - cx), abs(y - cy)
        r = np.maximum(dx, dy) if p == math.inf else (dx ** p + dy ** p) ** (1 / p)
        return (np.floor(r / w).astype(np.int32)) % k
    return make, f"rings w={w:.2f} p={p}"


def spiral(rng: random.Random, k: int):
    cx, cy = rng.uniform(0.35, 0.65), rng.uniform(0.35, 0.65)
    arms = rng.randint(1, 6)
    pitch = rng.uniform(0.06, 0.25)
    log = rng.random() < 0.4

    def make(g):
        x, y = _grid(g)
        r = np.hypot(x - cx, y - cy) + 1e-6
        th = np.arctan2(y - cy, x - cx)
        rr = np.log(r) * 0.3 if log else r
        return (np.floor(th / (2 * np.pi) * arms + rr / pitch).astype(np.int32)) % k
    return make, f"spiral arms={arms} pitch={pitch:.2f}{' log' if log else ''}"


def sectors(rng: random.Random, k: int):
    cx, cy = rng.uniform(0.3, 0.7), rng.uniform(0.3, 0.7)
    n = k * rng.randint(1, 4)
    twist = rng.choice((0, 0, rng.uniform(-6, 6)))

    def make(g):
        x, y = _grid(g)
        th = np.arctan2(y - cy, x - cx) + twist * np.hypot(x - cx, y - cy)
        return (np.floor((th + np.pi) / (2 * np.pi) * n).astype(np.int32)) % k
    return make, f"sectors n={n} twist={twist:.1f}"


def truchet(rng: random.Random, k: int):
    tiles = rng.choice((4, 6, 8, 10, 12))
    flips = np.array([[rng.random() < 0.5 for _ in range(tiles)] for _ in range(tiles)])
    width = rng.uniform(0.18, 0.4)

    def make(g):
        x, y = _grid(g)
        tx, ty = np.minimum((x * tiles).astype(int), tiles - 1), np.minimum((y * tiles).astype(int), tiles - 1)
        u, v = x * tiles - tx, y * tiles - ty
        u = np.where(flips[ty, tx], 1 - u, u)
        d = np.minimum(abs(np.hypot(u, v) - 0.5), abs(np.hypot(u - 1, v - 1) - 0.5))
        band = d < width / 2
        if k == 2:
            return band.astype(np.int32)
        return np.where(band, 1 + (tx + ty) % (k - 1), 0).astype(np.int32)
    return make, f"truchet {tiles}x{tiles}"


VIEWS = ((-0.75, 0.0, 1.5), (-0.745, 0.11, 0.06), (-1.25, 0.03, 0.12), (-0.16, 1.04, 0.07),
         (0.28, 0.01, 0.06), (-1.77, 0.0, 0.05), (-0.53, -0.62, 0.08))


def escape(rng: random.Random, k: int):
    julia = rng.random() < 0.5
    if julia:
        c = complex(*rng.choice(((-0.8, 0.156), (0.285, 0.01), (-0.4, 0.6), (-0.70176, -0.3842),
                                 (0.355, 0.355), (-0.835, -0.2321), (0.37, 0.1))))
        cx, cy, span = 0.0, 0.0, rng.uniform(1.2, 1.7)
    else:
        cx, cy, span = rng.choice(VIEWS)
    it = 48
    mode = rng.choice(("mod", "quantile"))

    def make(g):
        x, y = _grid(g)
        z0 = (cx + (x - 0.5) * 2 * span) + 1j * (cy + (y - 0.5) * 2 * span)
        z = z0.copy() if julia else np.zeros_like(z0)
        cc = c if julia else z0
        n = np.zeros(z0.shape, np.int32)
        alive = np.ones(z0.shape, bool)
        for i in range(it):
            z[alive] = z[alive] ** 2 + (cc if julia else cc[alive])
            esc = alive & (abs(z) > 2)
            n[esc] = i
            alive &= ~esc
        n[alive] = it
        if mode == "mod":
            return np.where(alive, 0, 1 + n % (k - 1)).astype(np.int32) if k > 2 else alive.astype(np.int32)
        return _quantize(n + 1e-3 * np.arange(n.size).reshape(n.shape) / n.size, k)
    name = f"julia c={c.real:.3f}{c.imag:+.3f}i" if julia else f"mandelbrot at {cx},{cy} span {span}"
    return make, f"{name} {mode}"


def plasma(rng: random.Random, k: int):
    waves = [(rng.uniform(2, 9), rng.uniform(0, 2 * np.pi), rng.uniform(0, 6.3), rng.uniform(0.5, 1))
             for _ in range(rng.randint(2, 5))]
    radial = rng.random() < 0.4

    def make(g):
        x, y = _grid(g)
        f = np.zeros_like(x)
        for fr, ang, ph, amp in waves:
            f += amp * np.sin(fr * (x * np.cos(ang) + y * np.sin(ang)) * 2 + ph)
        if radial:
            f += np.sin(np.hypot(x - 0.5, y - 0.5) * waves[0][0] * 4)
        return _quantize(f, k)
    return make, f"plasma {len(waves)} waves{' +radial' if radial else ''}"


def metaballs(rng: random.Random, k: int):
    balls = [(rng.random(), rng.random(), rng.uniform(0.05, 0.2)) for _ in range(rng.randint(3, 9))]

    def make(g):
        x, y = _grid(g)
        f = sum(r * r / ((x - bx) ** 2 + (y - by) ** 2 + 1e-4) for bx, by, r in balls)
        th = np.linspace(0.6, 3.0, k)[:-1] if k > 1 else []
        return np.searchsorted(th, f).astype(np.int32)
    return make, f"metaballs n={len(balls)}"


# ---- matplotlib partitions ------------------------------------------------


def _paint(g: int, draw: Callable) -> np.ndarray:
    """Rasterize with matplotlib Agg at g x g, no antialiasing. ``draw(ax,
    fc)`` adds artists, using fc(label) as their colour; the label is read
    back from the red channel."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    fig = Figure(figsize=(1, 1), dpi=g)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 1)
    ax.set_ylim(1, 0)             # image coordinates: y down
    ax.axis("off")
    fig.patch.set_facecolor((0, 0, 0))
    draw(ax, lambda lab: (lab / 255, 0, 0))
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[:g, :g, 0].astype(np.int32)


GLYPHS = ("JXL", "XL", "ART", "jxl", "∞", "π", "λ", "Ω", "Σ", "♥", "★", "☯", "♠", "♣",
          "☀", "&", "@", "?", "8", "0", "%", "∂", "∴")


def text(rng: random.Random, k: int):
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import PathPatch
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D
    word = rng.choice(GLYPHS)
    weight = rng.choice(("bold", "bold", "normal"))
    style = rng.choice(("normal", "normal", "italic"))
    fill = rng.uniform(0.6, 0.9)
    path = TextPath((0, 0), word, size=1, prop=FontProperties(family="DejaVu Sans", weight=weight, style=style))
    ext = path.get_extents()
    sc = fill / max(ext.width, ext.height)
    tf = (Affine2D().translate(-ext.x0 - ext.width / 2, -ext.y0 - ext.height / 2)
          .scale(sc, -sc).translate(0.5, 0.5))
    bands = rng.choice(("none", "h", "v", "diag")) if k > 2 else "none"

    def draw(ax, fc):
        from matplotlib.patches import Polygon
        if bands != "none":               # split the background into k-1 bands
            for i in range(k - 1):
                a, b = i / (k - 1), (i + 1) / (k - 1)
                poly = {"h": [(0, a), (1, a), (1, b), (0, b)],
                        "v": [(a, 0), (b, 0), (b, 1), (a, 1)],
                        "diag": [(2 * a - 0.5, -0.5), (2 * b - 0.5, -0.5), (2 * b - 1.5, 1.5), (2 * a - 1.5, 1.5)]}[bands]
                ax.add_patch(Polygon(poly, closed=True, fc=fc(i), ec="none", antialiased=False))
        ax.add_patch(PathPatch(tf.transform_path(path), fc=fc(k - 1 if bands != "none" else 1),
                               ec="none", antialiased=False))
    return (lambda g: _paint(g, draw)), f"text {word!r} {weight}{' ' + bands if bands != 'none' else ''}"


def stars(rng: random.Random, k: int):
    from matplotlib.patches import Polygon
    n = rng.randint(3, 9)
    inner = rng.uniform(0.25, 0.8)
    rings_ = rng.randint(2, 7)
    rot = rng.uniform(0, 2 * np.pi)
    spin = rng.choice((0.0, rng.uniform(-0.5, 0.5)))
    cx, cy = rng.uniform(0.4, 0.6), rng.uniform(0.4, 0.6)

    def draw(ax, fc):
        for j in range(rings_):
            R = 0.48 * (1 - j / rings_)
            pts = []
            for i in range(2 * n):
                r = R if i % 2 == 0 else R * inner
                a = rot + spin * j + np.pi * i / n
                pts.append((cx + r * np.cos(a), cy + r * np.sin(a)))
            ax.add_patch(Polygon(pts, closed=True, fc=fc(1 + j % (k - 1)), ec="none", antialiased=False))
    return (lambda g: _paint(g, draw)), f"stars {n}-point x{rings_}"


def blobs(rng: random.Random, k: int):
    """Filled superformula / rose shapes scattered over the frame."""
    from matplotlib.patches import Polygon
    shapes = []
    for _ in range(rng.randint(2, 6)):
        m = rng.randint(2, 9)
        n1, n2, n3 = rng.uniform(0.3, 6), rng.uniform(0.3, 6), rng.uniform(0.3, 6)
        shapes.append((rng.random(), rng.random(), rng.uniform(0.12, 0.35), m, n1, n2, n3, rng.randrange(1, k)))

    def draw(ax, fc):
        t = np.linspace(0, 2 * np.pi, 361)
        for cx, cy, R, m, n1, n2, n3, lab in shapes:
            v = abs(np.cos(m * t / 4)) ** n2 + abs(np.sin(m * t / 4)) ** n3
            r = v ** (-1 / n1)
            r = R * r / r.max()
            ax.add_patch(Polygon(np.c_[cx + r * np.cos(t), cy + r * np.sin(t)], closed=True,
                                 fc=fc(lab), ec="none", antialiased=False))
    return (lambda g: _paint(g, draw)), f"superformula blobs x{len(shapes)}"


SHAPES = {
    "voronoi": voronoi, "rings": rings, "spiral": spiral, "sectors": sectors,
    "truchet": truchet, "escape": escape, "plasma": plasma, "metaballs": metaballs,
    "text": text, "stars": stars, "blobs": blobs,
}
