"""jxlart command line.

  jxlart render examples/rings.txt --png          # hand-written tree -> out/rings.jxl (+ .png)
  jxlart random --seed 7 --count 32 --png         # seeded trees, all families -> out/random/
  jxlart random --family ca,quadtree --png        # only some families (grammar ca modular quadtree curves)
  jxlart search --count 2000 --keep 48            # sample + score, keep best diverse -> out/search/
  jxlart evolve out/search --generations 20       # mutate/crossover the kept ones -> out/evolve/
  jxlart random --family compose --png            # region formula + a formula/palette per region
  jxlart explain out/random/seed-7.txt            # figure: image, region map, formulas per region
  jxlart poster out/search -o out/poster.png      # captioned grid of a whole run
  jxlart wallpaper                                # new background per monitor, each sized to it
  jxlart wallpaper --install-timer                # ...and generate a new one every 10 minutes
  jxlart wallpaper --restore                      # put the previous background back
  jxlart gallery out/random                       # write index.html of the PNGs
"""

from __future__ import annotations

import argparse
import html
import json
import random
import sys
from pathlib import Path

from .generate import Params, random_image
from .formulas import FAMILIES, family_image
from .motifs import GrammarParams
from .render import MAX_FRAME, jxl_to_png, tree_to_jxl
from .score import as_dict
from .tree import parse


def _render_one(text: str, jxl: Path, png: bool) -> None:
    size = tree_to_jxl(text, jxl)
    if png:
        jxl_to_png(jxl, jxl.with_suffix(".png"))
    print(f"{jxl}  {size} bytes")


def cmd_render(a: argparse.Namespace) -> int:
    for src in a.trees:
        src = Path(src)
        out = Path(a.out) / (src.stem + ".jxl")
        _render_one(src.read_text(), out, a.png)
    return 0


def _fams(a: argparse.Namespace) -> tuple[str, ...] | None:
    if a.family in (None, "all"):
        return None
    fams = tuple(f.strip() for f in a.family.split(","))
    bad = [f for f in fams if f not in FAMILIES]
    if bad:
        raise SystemExit(f"unknown family {bad}; choose from {', '.join(FAMILIES)}")
    return fams


def _gp(a: argparse.Namespace) -> GrammarParams:
    return GrammarParams(width=a.size, height=a.size, budget=a.budget, max_offset=a.max_offset)


def cmd_random(a: argparse.Namespace) -> int:
    p = Params(width=a.size, height=a.size, max_depth=a.depth, max_offset=a.max_offset)
    base = a.seed if a.seed is not None else random.randrange(1 << 31)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    for seed in range(base, base + a.count):
        img = random_image(seed, p) if a.style == "uniform" else family_image(seed, _gp(a), _fams(a))
        text = img.to_text()
        (outdir / f"seed-{seed}.txt").write_text(text)
        try:
            _render_one(text, outdir / f"seed-{seed}.jxl", a.png)
        except RuntimeError as e:
            print(f"seed {seed}: {e}", file=sys.stderr)
    return 0


def _save_results(results, outdir: Path, png: bool) -> None:
    """Write rank-NNN.{txt,jxl,png} plus scores.json, then a gallery."""
    from .score import Metrics  # noqa: F401  (results carry Metrics)
    outdir.mkdir(parents=True, exist_ok=True)
    for old in outdir.glob("rank-*"):
        old.unlink()
    scores = {}
    for i, r in enumerate(results):
        name = f"rank-{i:03d}"
        text = r.image.to_text()
        (outdir / f"{name}.txt").write_text(text)
        tree_to_jxl(text, outdir / f"{name}.jxl")
        if png:
            jxl_to_png(outdir / f"{name}.jxl", outdir / f"{name}.png")
        scores[name] = {"bytes": r.nbytes, **as_dict(r.metrics)}
    (outdir / "scores.json").write_text(json.dumps(scores, indent=1))
    _write_gallery(outdir)


def cmd_search(a: argparse.Namespace) -> int:
    from .search import evaluate_many, pick_diverse, pick_stratified, sample
    base = a.seed if a.seed is not None else random.randrange(1 << 31)
    imgs = sample(a.count, base, _gp(a), _fams(a))
    print(f"scoring {len(imgs)} trees (seeds {base}..{base + a.count - 1})", file=sys.stderr)
    results = evaluate_many(imgs)
    bad = sum(r.metrics is None for r in results)
    if bad:
        print(f"{bad} failed to encode/decode", file=sys.stderr)
    kept = (pick_diverse if a.mix == "global" else pick_stratified)(results, a.keep)
    _save_results(kept, Path(a.out), not a.no_png)
    print(f"kept {len(kept)}; best {kept[0].score:.3f} -> {a.out}/index.html")
    return 0


def cmd_evolve(a: argparse.Namespace) -> int:
    from .search import evolve
    pop = []
    for src in a.sources:
        src = Path(src)
        files = sorted(src.glob("*.txt")) if src.is_dir() else [src]
        pop += [parse(f.read_text()) for f in files]
    if not pop:
        print("no trees found", file=sys.stderr)
        return 1
    rng = random.Random(a.seed)
    out = evolve(pop, a.generations, rng, _gp(a), a.keep, a.children, a.per_lineage,
                 log=lambda m: print(m, file=sys.stderr), stratified=a.mix == "stratified")
    _save_results(out, Path(a.out), not a.no_png)
    print(f"best {out[0].score:.3f} -> {a.out}/index.html")
    return 0


def cmd_explain(a: argparse.Namespace) -> int:
    from .explain import explain_file
    for t in a.trees:
        t = Path(t)
        print(explain_file(t, Path(a.out) / f"{t.stem}.explain.png" if a.out else None))
    return 0


def cmd_poster(a: argparse.Namespace) -> int:
    from .explain import poster
    txts = []
    for src in a.sources:
        src = Path(src)
        txts += sorted(src.glob("*.txt")) if src.is_dir() else [src]
    out = Path(a.out)
    print(poster(txts[: a.limit], out, cols=a.cols, title=a.title))
    return 0


def cmd_wallpaper(a: argparse.Namespace) -> int:
    from . import wallpaper as wp
    log = lambda m: print(m, file=sys.stderr)  # noqa: E731
    if a.restore:
        return 0 if wp.restore(log) else 1
    if a.uninstall_timer:
        wp.uninstall_timer(log)
        return 0
    extra = []
    for flag, val in (("--pixel", a.pixel), ("--count", a.count), ("--family", a.family),
                      ("--format", a.format), ("--keep", a.keep)):
        if val not in (None, "all"):
            extra += [flag, str(val)]
    if a.span:
        extra.append("--span")
    extra += ["--workers", str(a.timer_workers)]
    size = None
    if a.size:
        w, h = a.size.lower().split("x")
        size = (int(w), int(h))
    pixel = None if a.pixel in (None, "auto") else int(a.pixel)
    outs = wp.run(size, pixel, a.span, a.count, a.seed, _fams(a), a.format, not a.no_set,
                  a.keep, Path(a.out) if a.out else None, log, a.workers)
    for out in outs:
        print(out)
    if a.install_timer:
        wp.install_timer(Path(__file__).resolve().parents[2], a.every, extra, log=log)
    return 0


def cmd_gallery(a: argparse.Namespace) -> int:
    print(_write_gallery(Path(a.dir)))
    return 0


def _write_gallery(d: Path) -> Path:
    scores = {}
    if (d / "scores.json").exists():
        scores = json.loads((d / "scores.json").read_text())
    cells = []
    for png in sorted(d.glob("*.png")):
        jxl = png.with_suffix(".jxl")
        size = jxl.stat().st_size if jxl.exists() else "?"
        name = html.escape(png.stem)
        sc = scores.get(png.stem)
        tip = html.escape(json.dumps(sc)) if sc else ""
        extra = f" &middot; {sc['score']:.3f}" if sc else ""
        cells.append(f'<figure><a href="{name}.txt"><img src="{name}.png" loading="lazy" title="{tip}"></a>'
                     f"<figcaption>{name} &middot; {size} B{extra}</figcaption></figure>")
    (d / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>jxlart</title><style>"
        "body{background:#111;color:#ccc;font:13px monospace;display:grid;"
        "grid-template-columns:repeat(auto-fill,minmax(256px,1fr));gap:12px;padding:12px}"
        "img{width:100%;image-rendering:pixelated}figure{margin:0}</style>"
        + "".join(cells))
    return d / "index.html"


def _frame_size(v: str) -> int:
    n = int(v)
    if not 1 <= n <= MAX_FRAME:
        raise argparse.ArgumentTypeError(
            f"{n}: must be 1..{MAX_FRAME}; a tree's x and y restart every {MAX_FRAME} pixels, "
            "so a larger image repeats instead of continuing")
    return n


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="jxlart")
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("render", help="encode tree text files")
    r.add_argument("trees", nargs="+")
    r.add_argument("-o", "--out", default="out")
    r.add_argument("--png", action="store_true", help="also decode to PNG")
    r.set_defaults(fn=cmd_render)

    def gen_opts(p, offset_default):
        p.add_argument("--seed", type=int)
        p.add_argument("--size", type=_frame_size, default=512,
                       help=f"image side, at most {MAX_FRAME} (larger trees repeat themselves)")
        p.add_argument("--budget", type=int, default=24, help="grammar: max decision nodes (approx)")
        p.add_argument("--max-offset", type=int, default=offset_default)
        p.add_argument("--family", default="all",
                       help=f"comma list of {','.join(FAMILIES)} (default all)")

    g = sub.add_parser("random", help="generate random trees (no scoring)")
    gen_opts(g, 4)
    g.add_argument("--style", choices=("families", "uniform"), default="families")
    g.add_argument("--count", type=int, default=16)
    g.add_argument("--depth", type=int, default=6, help="uniform: max tree depth")
    g.add_argument("-o", "--out", default="out/random")
    g.add_argument("--png", action="store_true")
    g.set_defaults(fn=cmd_random)

    s = sub.add_parser("search", help="sample many grammar trees, keep the best diverse set")
    gen_opts(s, 4)
    s.add_argument("--count", type=int, default=2000)
    s.add_argument("--keep", type=int, default=48)
    s.add_argument("--mix", choices=("stratified", "global"), default="stratified",
                   help="stratified: equal slots per family; global: best overall")
    s.add_argument("-o", "--out", default="out/search")
    s.add_argument("--no-png", action="store_true")
    s.set_defaults(fn=cmd_search)

    e = sub.add_parser("evolve", help="evolve trees from .txt files or directories")
    gen_opts(e, 4)
    e.add_argument("sources", nargs="+")
    e.add_argument("--generations", type=int, default=20)
    e.add_argument("--keep", type=int, default=32)
    e.add_argument("--children", type=int, default=256)
    e.add_argument("--per-lineage", type=int, default=3, help="max survivors per ancestor")
    e.add_argument("--mix", choices=("stratified", "global"), default="stratified")
    e.add_argument("-o", "--out", default="out/evolve")
    e.add_argument("--no-png", action="store_true")
    e.set_defaults(fn=cmd_evolve)

    x = sub.add_parser("explain", help="matplotlib figure: image, region map, per-region formulas")
    x.add_argument("trees", nargs="+")
    x.add_argument("-o", "--out", help="output directory (default: next to each .txt)")
    x.set_defaults(fn=cmd_explain)

    pz = sub.add_parser("poster", help="matplotlib grid of rendered trees with captions")
    pz.add_argument("sources", nargs="+", help=".txt files or directories")
    pz.add_argument("-o", "--out", default="out/poster.png")
    pz.add_argument("--cols", type=int, default=6)
    pz.add_argument("--limit", type=int, default=36)
    pz.add_argument("--title", default="")
    pz.set_defaults(fn=cmd_poster)

    w = sub.add_parser("wallpaper", help="generate a wallpaper for the current screen and set it (GNOME or niri)")
    w.add_argument("--size", help="WxH instead of asking Mutter or niri for the monitor size")
    w.add_argument("--pixel", default="auto", help="art pixel size (auto: about 1280 wide, at most 1024 on each side)")
    w.add_argument("--span", action="store_true", help="one image across all monitors (default: one per monitor, each at its own size)")
    w.add_argument("--count", type=int, default=96, help="candidates to score")
    w.add_argument("--seed", type=int)
    w.add_argument("--family", default="all")
    w.add_argument("--format", choices=("jxl", "png"), default="jxl",
                   help="wallpaper file: lossless JPEG XL at screen size (GNOME reads it natively) or PNG")
    w.add_argument("--no-set", action="store_true", help="generate only, don't change the background")
    w.add_argument("--keep", type=int, default=24, help="old wallpapers to keep")
    w.add_argument("-o", "--out", help="output directory (default ~/.local/share/backgrounds/jxlart)")
    w.add_argument("--restore", action="store_true", help="put back the wallpaper from before jxlart")
    w.add_argument("--install-timer", action="store_true",
                   help="install a systemd user timer that generates a new one every --every")
    w.add_argument("--every", default="10min", help="timer interval, a systemd time span (10min, 1h)")
    w.add_argument("--uninstall-timer", action="store_true")
    w.add_argument("--workers", type=int, help="parallel scorers (default: all cores)")
    w.add_argument("--timer-workers", type=int, default=8, help="timer: parallel scorers")
    w.set_defaults(fn=cmd_wallpaper)

    v = sub.add_parser("gallery", help="write index.html for a directory of PNGs")
    v.add_argument("dir")
    v.set_defaults(fn=cmd_gallery)

    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
