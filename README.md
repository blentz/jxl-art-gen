# jxl-art-gen

Procedurally generate [JXL art](https://jpegxl.info/art/): images that are
entirely described by a JPEG XL modular **meta-adaptive (MA) tree**, so every
pixel is predicted exactly and the file is often well under 100 bytes.

You write or generate the tree in Python, it is serialized to the text format
used by libjxl's `jxl_from_tree` (the same language as the
[online JXL Art editor](https://www.januschka.com/jxl-art/)), and that tool
encodes it.

## Examples

One of the best of 300 candidates from each family (`jxlart search --family F
--seed 7 --size 384 --count 300`), with the size of the whole JPEG XL file.
The tree behind each one is in [`docs/examples/`](docs/examples/).

| | | |
|:-:|:-:|:-:|
| ![grammar](docs/examples/grammar.png) | ![ca](docs/examples/ca.png) | ![modular](docs/examples/modular.png) |
| `grammar`, 68 B | `ca`, 157 B | `modular`, 354 B |
| ![quadtree](docs/examples/quadtree.png) | ![curves](docs/examples/curves.png) | ![compose](docs/examples/compose.png) |
| `quadtree`, 377 B | `curves`, 449 B | `compose`, 620 B |

The `grammar` image is the whole of this tree, 68 bytes once encoded:

```
/* jxlart grammar seed=84 */
Bitdepth 8
Width 384
Height 384
RCT 27

if |W| > 158
  if |W| > 186
    if N > 229
      - N -7
      if N > 67
        if N-NN > 0
          - NW 7
          - AvgN+NE -7
        - N 7
    if N > 235
      - N -1
      if N > 5
        if N-NN > 0
          - N 1
          - N -1
        - N 1
  if y > 0
    if N-NN > -2
      if W > 179
        - W -8
        if W > 69
          if W-WW > 0
            - W 8
            - W -8
          - W 8
      - NE 0
    - Set 246
```

## Setup

```sh
scripts/build-jxl-tools.sh   # clones libjxl v0.13.0 into third_party/, builds
                             # jxl_from_tree + cjxl + djxl into bin/ (static)
uv sync
uv run pytest
```

Distro `libjxl` packages don't include `jxl_from_tree`, because it is a
devtool. Tools are looked up in this order: `$JXL_JXL_FROM_TREE` / `$JXL_DJXL`,
then `./bin`, then `$PATH`.

## Usage

```sh
uv run jxlart render examples/*.txt --png        # -> out/<name>.jxl + .png
uv run jxlart random --seed 1 --count 64 --png   # -> out/random/seed-N.{txt,jxl,png}  (unscored)
uv run jxlart search --count 3000 --keep 32      # sample, score, keep best diverse -> out/search/
uv run jxlart evolve out/search --generations 10 # mutate + crossover them -> out/evolve/
uv run jxlart search --family compose --count 600 --keep 24 -o out/compose
uv run jxlart explain out/compose/rank-000.txt   # -> figure: image, region map, formula per region
uv run jxlart poster out/compose -o out/poster.png --title "my run"
uv run jxlart gallery out/random                 # -> index.html (search/evolve write their own)
```

`search` and `evolve` run in parallel on all cores: 3000 candidates take about
a minute, and 10 generations of 192 children about 30s. Their output is
`rank-NNN.{txt,jxl,png}` plus `scores.json`. Hover a gallery image to see its
metrics.

## Wallpaper (GNOME and niri)

```sh
uv run jxlart wallpaper                  # generate for the current screen and set it
uv run jxlart wallpaper --install-timer  # also generate a new one every 10 minutes
uv run jxlart wallpaper --restore        # put back the wallpaper you had before jxlart
uv run jxlart wallpaper --uninstall-timer
```

- **Size.** Monitor sizes come from Mutter (`org.gnome.Mutter.DisplayConfig`
  `GetCurrentState`, via `busctl --json`), or in a niri session
  (`XDG_CURRENT_DESKTOP=niri`) from `niri msg --json outputs`: each active
  monitor's current mode in physical pixels, with rotation accounted for.
- **Multiple monitors.** Each monitor gets its own image, generated and
  scored at its own size and art resolution, so a laptop panel and an
  ultrawide each get art that fits them instead of a crop of one big image.
  niri shows each on its own output (below). GNOME can show only one picture,
  so there the per-monitor images are also laid out at the monitors'
  positions into one `<run>.spanned.jxl`, set as `spanned`. `--span` makes one
  image across the whole layout instead, and `--size WxH` makes one image of
  that size and skips detection.
  For example, one run on a 2560x1600 laptop panel above a 3840x1100 strip
  (shown at 1/4 scale, in their layout):

  ![two monitors, one image each](docs/examples/wallpaper-two-monitors.png)
- **Art resolution.** Candidates are generated and scored at screen ÷
  `--pixel`. The default is `auto`, aiming for about 1280 wide, the scale the
  generators and scorer are tuned at, but never more than 1024 on either side
  (1920x1080 → 2, 2560x1600 → 3, 3840x2160 → 4). The cap is a JPEG XL limit,
  not a taste: modular images are coded in groups of at most 1024x1024, and a
  tree's `x` and `y` restart at each group's corner, so 1280-wide art would
  draw columns 1024 onward as a copy of its left edge instead of continuing
  the picture. A `--pixel` too small for the cap is raised, with a note. The art
  is upscaled with nearest neighbour to exactly the screen size, so it stays
  crisp, and saved as lossless JPEG XL, which GNOME reads natively (glycin).
  `--format png` writes a PNG instead.
- **Choice.** `--count` candidates (default 96, all families) are scored in
  parallel, and one of the top 5 is picked, weighted by score.
- **Files.** Images go to `~/.local/share/backgrounds/jxlart/` as `.txt`
  (tree), `.jxl` (the art, usually under 2 KB) and `.wallpaper.jxl` (screen
  size), keeping the newest `--keep` (24) runs. With several monitors each
  file carries the connector, as in `jxlart-20261217-201406.eDP-1.wallpaper.jxl`. The wallpaper is written under a
  temporary name and renamed, and the background is set only after that.
  State is kept in `~/.local/state/jxlart/wallpaper.json`, including the
  pre-jxlart settings for `--restore`. A lock file serializes runs.
- **Timer.** `--install-timer` writes `~/.config/systemd/user/jxlart-wallpaper.{service,timer}`.
  Every `--every` (10min), and 45s after login, it generates a new wallpaper,
  sized to the screen at that moment. Generation runs at `Nice=15` with
  `--timer-workers` (8) scorers, about 15-25s. Logs:
  `journalctl --user -u jxlart-wallpaper`.
- **niri.** niri draws no background, so `--install-timer` also writes
  `jxlart-swaybg.service`, which runs `swaybg -m fill` on
  `~/.local/share/backgrounds/jxlart/current` for every output, and on
  `current-<connector>` for each output that has one, and is added to
  `niri.service`'s wants, so it runs only in niri sessions. Every run that
  sets the background points `current` at the new file (the largest
  monitor's), and `current-<connector>` at each monitor's own, removing
  links for monitors not in the run. It does this in GNOME too, so niri
  starts with the newest ones, and in a niri session it restarts swaybg to
  show them. A shell that draws its own wallpaper can replace swaybg with a
  drop-in on that unit that reads the same links. For DankMaterialShell, run
  `dms ipc call wallpaper setFor <connector> <file>` for each one.
  swaybg reads JPEG XL through gdk-pixbuf's JXL loader. `--span` is not
  supported there; swaybg fills each output.

## How generation works

Every image comes from one of six **families**. Pick some with
`--family ca,quadtree` (default: all):

| Family | What it computes | Looks like |
|---|---|---|
| `grammar` | loose composition of tree idioms (below) | stripes, lattices, smears, panels |
| `ca` | exact cellular automata: Wolfram elementary rules, k-colour totalistic, additive (`sum coef*nb mod k`), 2-D Pascal `C(x+y,x) mod k`, second-order reversible, random 2-D causal rules | Sierpinski triangles, rule-30 chaos, rule-110 gliders, Pascal-mod-p fractals |
| `modular` | exact `(a*x + b*y) mod m` per channel; `chirp` varies `a` by band; `product` gives `(c*x*y + a*x + b*y) mod m`, one band per row, with `Upsample` | plaid, moire, x*y-mod-m zone plates |
| `quadtree` | recursive n x n subdivision with a mask: carpet, Vicsek, saltire, Cantor dust, Sierpinski, T-square, random | self-similar grids, optionally textured |
| `curves` | parametric curves as JXL splines: roses, Lissajous, hypo/epitrochoids, spirals, superformula, butterfly | glowing strokes over a flat background or another family |
| `compose` | one formula decides the regions, each region gets its own formula and colour scheme (below) | glyphs, stars, Voronoi cells, Truchet tiles, Julia bands... each filled differently |

**Compositions (`compose.py`, `shapes.py`).** `HiddenChannel 1` adds an extra
channel that libjxl codes *before* R, G and B and never displays. Channel 0
computes the region map. R, G and B read it at the same pixel through
`Prev`, `PPrev` and `Prev3`, decode which region they are in, and run that
region's tree:

```
if c > 0
  if c > 1
    if c > 2   <Prev3 -> region i -> blue of formula i>
               <PPrev -> region i -> green of formula i>
    <Prev -> region i -> red of formula i>
  <region formula>
```

Each region's formula appears once, however scattered the region is. Its
green and blue still recolour its red through `Prev`/`PPrev`, so palettes
keep working. Region maps come from:

- **Shapes**, rasterized at a coarse grid and compressed into x/y splits by a
  greedy k-d decomposition. Each cut is made along the grid line that the
  most region boundaries lie on, and the grid is refined while the tree fits
  `budget`. matplotlib draws text glyphs (`TextPath`), nested stars and
  superformula blobs. numpy computes Voronoi cells (three metrics), rings,
  spirals, twisted sectors, Truchet tiles, Mandelbrot and Julia escape bands,
  plasma and metaballs.
- **Formulas**: any family's values cut at quantiles, either *exact* (the
  formula runs in the hidden channel; good for quadtree fractals) or
  *coarse* (sampled onto a grid and compressed like a shape, which gives
  legible regions from a CA or plasma).

Each region's formula is usually generated for the region's bounding box and
translated into place (`tree.translate`), so fractals fit the region and
automata seed on its top edge. The rest of the time the region is a window
onto a full-frame formula. Neighbour-based formulas read across region
borders, so borders seed them. An optional spline curve is drawn across all
regions. Palettes now also come from 36 matplotlib colormaps.
`tests/test_compose.py` checks that the k-d compression renders its label map
exactly, that the hidden channel selects regions exactly, and that a
position-only formula composed into a region equals the standalone formula
on that region's pixels, palette included.

**Figures (`explain.py`).** `jxlart explain` draws the image, its region map
(recovered from the tree by rendering the hidden channel) and the formula in
each region, with byte and node counts. `jxlart poster` draws a captioned
grid of a whole run.

**Exact formulas (`formulas.py`).** An MA tree can't do arithmetic beyond
`neighbour + constant`, and `Gradient` is clamped. So formulas run over a few
exact grey levels ("states") in channel 0, with neighbours decoded from
properties. `N` and `W` are read directly. `NW`, `NE` and `NN` come from
`NW-N`, `N-NE` and `N-NN` once `N` is known. A lookup of the rule then
emits a `Set` leaf. Modular arithmetic folds with one split on the
neighbour (`if W > (m-1-a)s: W - (m-a)s else W + as`). Channels 1 and 2
recolour the state through `Prev`/`PPrev`, which gives every exact family a
palette. `tests/test_formulas.py` renders each family through
libjxl and compares every pixel with a pure-Python reference (the CA
simulation, binomials mod k, the modular formula, and the subdivision mask).

**Selection.** `search` and `evolve` are stratified by default: each family
gets an equal share of the kept slots, because one heuristic score can't
judge thin curves against full-frame stripes. Use `--mix global` for
best-overall.

**Grammar (`motifs.py`).** Trees are built from the idioms hand-made JXL art
uses, not from uniformly random splits. Each motif is a small tree with holes
that are filled recursively under a node budget (`--budget`):

| Motif | Tree shape | Visual result |
|---|---|---|
| `channels` | `if c > 1 / if c > 0` | a separate formula per colour channel |
| `panels` | split `x`/`y` at 1/2, 1/3, 0.618... | bands, quadrants, grids |
| `seed_row` / `seed_col` | `if y > 0 <grow> else <row pattern>` | a 1-D pattern (impulses, saw, wave) propagated down/across |
| `cross` | split on `Prev`/`PPrev` | later channels react to earlier ones |
| `bounce` | rise until `> hi`, fall until `<= lo`, direction from `W-WW`/`N-NN` | triangle waves and bent stripes that never saturate |
| `sawtooth` | `if W > hi: Set lo else W + k` | hard-edged periodic stripes |
| `automaton` | split a neighbour difference near 0, `N`/`NE`/`NW` leaves | Sierpinski / cellular-automaton lattices (self-seeding) |
| `weighted`, `magnitude`, `band` | `WGH`, `\|N\|`, clamp around a hole | grain, contour bands |
| `drift`, `const` | leaves | ramps, shears, smears, flat fills |

Structure motifs are favoured near the root and dynamics deeper down. Weights
are in `GrammarParams.weights`. The old uniform generator is still available
as `random --style uniform`.

**Validity (`tree.simplify`).** The libjxl decoder rejects a split whose value
lies outside the range its ancestors leave for that property (`dec_ma.cc`
`ValidateTree`), and `jxl_from_tree` encodes such trees without complaint.
Such a split is always true or always false, so `simplify` replaces it with
the branch that is always taken. The result renders identically and is valid.
Generators and mutations nest freely and then simplify.

**Scoring (`score.py`).** The image is decoded and scored on heuristics:
coverage (the share of tiles with variation), a bump on zlib compressibility
(flat and noise both score low), multi-scale structure, tonal entropy,
colourfulness, a clipping penalty, a *grain* penalty (detail a 2x2 blur
removes, relative to contrast, which flags pixel-level static), and a gentle
penalty on file size. It is
heuristic, so expect it to favour stripes and lattices. Tune the formula in
`metrics()`.

**Search (`search.py`).** Selection is best-first with a diversity filter:
16x16 thumbnails must differ by an RMS of at least 18. `evolve` is a
(mu+lambda) loop with tournament-picked parents, mutations (nudge a value or
offset, swap a predictor or property, swap branches, prune, regrow a
subtree), and subtree crossover. Each ancestor family keeps at most
`--per-lineage` survivors (default 3), so one lineage can't take over.

Every random tree is saved as `.txt`, so you can paste a good one into the
online editor or edit it by hand.

From Python:

```python
from jxlart import Image, If, Leaf
from jxlart.render import tree_to_jxl
from pathlib import Path

img = Image(If("c", 0, Leaf("W", 1), Leaf("N", 2)), width=256, height=256)
tree_to_jxl(img.to_text(), Path("out/mine.jxl"))
```

## Tree language cheat sheet

```
Bitdepth 8            header options; also: RCT n, XYB, CbYCr, Upsample 1|2|4|8,
Width 1024            GroupShift n, Orientation n, Alpha, Gaborish, EPF n,
Height 1024           Spline ... EndSpline, NotLast/FramePos (layers), ...

if PROP > VALUE       first child: PROP > VALUE; second child: otherwise
  - PRED OFFSET       leaf: pixel = predictor + offset
  - PRED OFFSET
```

- **Properties:** `c` (channel), `g`, `y`, `x`, `N`, `W`, `|N|`, `|W|`,
  `W-WW-NW+NWW`, `W+N-NW`, `W-NW`, `NW-N`, `N-NE`, `N-NN`, `W-WW`, `WGH`,
  `Prev`/`PPrev`/`PrevN` (`Abs`/`Err`/`AbsErr`) for earlier channels.
- **Predictors:** `Set` (constant), `W`, `N`, `NE`, `NW`, `WW`, `AvgW+N`,
  `AvgW+NW`, `AvgN+NW`, `AvgN+NE`, `AvgAll`, `Select`, `Gradient`, `Weighted`.

The authoritative reference is `third_party/libjxl/tools/jxl_from_tree.cc`.

## Layout

- `src/jxlart/tree.py`: the `Leaf`, `If` and `Image` DSL, the serializer and `parse`, `validate`, `simplify`, and path editing
- `src/jxlart/motifs.py`: the grammar generator
- `src/jxlart/formulas.py`: the exact formula families (CA, modular, quadtree, curves), palettes (including matplotlib colormaps) and the family dispatcher
- `src/jxlart/compose.py`: compositions (hidden-channel region formula plus a formula per region)
- `src/jxlart/shapes.py`: region maps (matplotlib and numpy) and the k-d label-map compressor
- `src/jxlart/explain.py`: matplotlib explain figures and posters
- `src/jxlart/display.py`: monitor layout from Mutter's DisplayConfig or niri's IPC
- `src/jxlart/wallpaper.py`: wallpaper generation, gsettings and swaybg, state, and the systemd units
- `src/jxlart/generate.py`: the original uniform random generator
- `src/jxlart/score.py`: decoding and the interestingness metrics
- `src/jxlart/search.py`: parallel evaluation, diverse selection, mutation, crossover and evolution
- `scripts/contact_sheet.py`: tiles PNGs into one image (`uv run --with pillow python scripts/contact_sheet.py out.png a.png b.png ...`)
- `src/jxlart/render.py`: wrappers for `jxl_from_tree` and `djxl`
- `src/jxlart/cli.py`: the `jxlart` CLI
- `examples/`: hand-written trees
- `docs/examples/`: the README's example images and their trees

## License

Copyright (C) 2026 the jxl-art-gen authors.

This program is free software: you can redistribute it and/or modify it
under the terms of the GNU Affero General Public License as published by the
Free Software Foundation, either version 3 of the License, or (at your option)
any later version. See [LICENSE](LICENSE).

libjxl, which `scripts/build-jxl-tools.sh` downloads and builds, is
BSD-3-Clause and is not part of this repository.
