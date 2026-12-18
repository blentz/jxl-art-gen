"""Generate a wallpaper that fits the current screen and set it as the
background, in GNOME and in niri.

1. Ask the compositor (Mutter, or niri in a niri session) for the active
   monitors. With several, each one gets its own image at its own size
   (physical pixels); ``span`` makes one image across the whole layout
   instead, and ``size`` one image of that size.
2. Generate at the *art resolution* (screen / pixel): the generators and
   scorer are tuned at ~1280 wide. On a 2560x1600 laptop panel, 1-pixel
   formula features would otherwise read as grain. The art is also kept to
   at most 1024 on each side (render.MAX_FRAME): a tree's x and y restart
   in every 1024-pixel group, so wider art would repeat its left edge
   instead of being drawn across the whole width.
3. Sample candidates, score them in parallel, pick among the best (per
   monitor).
4. Write <name>.txt (tree), <name>.jxl (the art) and the wallpaper: the art
   upscaled with nearest neighbour to exactly the screen size, so it stays
   crisp, saved as lossless JPEG XL (<name>.wallpaper.jxl), which GNOME
   reads natively through glycin. ``fmt="png"`` writes a PNG instead. Per
   monitor, <name> is <run>.<connector>, e.g. jxlart-20261217-201043.eDP-1.
5. Once every file is completely written (the wallpaper is renamed into place),
   set gsettings picture-uri, picture-uri-dark, picture-options. The first
   run saves the previous values so ``restore`` can put them back. GNOME
   shows one picture on every monitor, so in a GNOME session with several
   monitors the per-monitor images are also laid out into one
   <run>.spanned.<ext> at the layout's positions, set as "spanned".
6. Point the ``current`` symlink in the output directory at the wallpaper
   (the largest monitor's), and ``current-<connector>`` at each monitor's
   own; links for monitors not in this run are removed. niri has no
   background of its own: swaybg (``jxlart-swaybg.service``, started with
   ``niri.service``) shows ``current`` on every output and
   ``current-<connector>`` on that output, and in a niri session it is
   restarted to pick up the new files. Runs in GNOME update the links too,
   so niri starts with the newest wallpapers.

State lives in $XDG_STATE_HOME/jxlart/wallpaper.json, images in
$XDG_DATA_HOME/backgrounds/jxlart/ (old ones are pruned).
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .display import (Monitor, auto_pixel, layout, min_pixel, monitors, primary, session,
                      target_size)
from .motifs import GrammarParams
from .render import MAX_FRAME, find_tool, tree_to_jxl
from .score import decode
from .tree import Image

SCHEMA = "org.gnome.desktop.background"
KEYS = ("picture-uri", "picture-uri-dark", "picture-options")
SWAYBG_UNIT = "jxlart-swaybg.service"


def _xdg(var: str, default: str) -> Path:
    return Path(os.environ.get(var) or Path.home() / default)


def data_dir() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share") / "backgrounds" / "jxlart"


def state_path() -> Path:
    return _xdg("XDG_STATE_HOME", ".local/state") / "jxlart" / "wallpaper.json"


def load_state(path: Path | None = None) -> dict:
    p = path or state_path()
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(state: dict, path: Path | None = None) -> None:
    p = path or state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(p)


# ---- gsettings --------------------------------------------------------------

def gsettings_get(key: str) -> str:
    return subprocess.run(["gsettings", "get", SCHEMA, key], capture_output=True,
                          text=True, check=True).stdout.strip()


def gsettings_set(key: str, value: str) -> None:
    subprocess.run(["gsettings", "set", SCHEMA, key, value], check=True)


def _unquote(v: str) -> str:
    return v[1:-1] if len(v) >= 2 and v[0] == v[-1] == "'" else v


def set_background(path: Path, options: str = "zoom") -> None:
    uri = path.resolve().as_uri()
    gsettings_set("picture-uri", uri)
    gsettings_set("picture-uri-dark", uri)
    gsettings_set("picture-options", options)


# ---- niri (swaybg) ----------------------------------------------------------

def link_current(path: Path, outdir: Path, name: str = "current") -> Path:
    """Atomically point <outdir>/<name> at ``path`` (relative when it lives
    in ``outdir``), so swaybg never sees a missing or half-made link."""
    link = outdir / name
    target = path.name if path.parent.resolve() == outdir.resolve() else str(path.resolve())
    tmp = outdir / f".{name}.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(link)
    return link


def link_outputs(per_output: dict[str, Path], outdir: Path) -> None:
    """``current-<connector>`` for each monitor's own wallpaper, and no
    others: a link left from a monitor that isn't in this run is removed,
    so a single-picture run leaves only ``current``."""
    for conn, path in per_output.items():
        link_current(path, outdir, f"current-{conn}")
    for link in outdir.glob("current-*"):
        if link.name.removeprefix("current-") not in per_output:
            link.unlink()


def restart_swaybg(log=print) -> None:
    """Make swaybg reload ``current``. It has no reload signal, so restart
    it; starting it is also what we want if it isn't running yet."""
    r = subprocess.run(["systemctl", "--user", "restart", SWAYBG_UNIT],
                       capture_output=True, text=True)
    if r.returncode != 0:
        log(f"could not restart {SWAYBG_UNIT}: {r.stderr.strip()}")


# ---- generation -------------------------------------------------------------

@dataclass
class Plan:
    width: int          # screen pixels
    height: int
    pixel: int          # art pixel size
    span: bool
    connector: str | None = None    # the monitor this image is for, when one per monitor

    @property
    def art(self) -> tuple[int, int]:
        # ceil, so the upscaled art covers the screen; the PNG is cropped to fit
        return -(-self.width // self.pixel), -(-self.height // self.pixel)


def plan(size: tuple[int, int] | None = None, pixel: int | None = None, span: bool = False,
         log=print, connector: str | None = None) -> Plan:
    """Screen size and art-pixel size. An explicit ``pixel`` too small for the
    art to fit in one 1024 frame is raised (min_pixel): past 1024 the tree
    would repeat itself across the screen instead of filling it."""
    if size is None:
        size = target_size(monitors(), span)
    w, h = size
    if pixel and pixel < min_pixel(w, h):
        log(f"pixel size {pixel} would make the art wider or taller than {MAX_FRAME}, "
            f"which repeats instead of filling the screen; using {min_pixel(w, h)}")
        pixel = min_pixel(w, h)
    return Plan(w, h, pixel or auto_pixel(w, h), span, connector)


def plans(size: tuple[int, int] | None = None, pixel: int | None = None, span: bool = False,
          log=print, mons: list[Monitor] | None = None) -> list[Plan]:
    """One plan per active monitor, each at that monitor's own size, so
    every display gets art made for it rather than a crop of another's. A
    single plan instead with ``size`` (that size), ``span`` (the whole
    layout) or one monitor. The largest monitor's plan comes first."""
    if size is not None:
        return [plan(size, pixel, span, log)]
    mons = monitors() if mons is None else mons
    if span or len(mons) <= 1:
        return [plan(target_size(mons, span), pixel, span, log,
                     None if span else mons[0].connector)]
    first = primary(mons)
    ordered = [first] + [m for m in mons if m is not first]
    return [plan((m.width, m.height), pixel, False, log, m.connector) for m in ordered]


def choose(pl: Plan, count: int, seed: int | None, families: tuple[str, ...] | None,
           top: int = 5, log=print, workers: int | None = None):
    """Sample ``count`` candidates at art resolution and pick one of the
    ``top`` best, weighted by score, so repeated runs don't always settle
    on the same kind of image."""
    from .search import evaluate_many, family_of, sample
    aw, ah = pl.art
    gp = GrammarParams(width=aw, height=ah, allow_upsample=False)
    base = seed if seed is not None else random.randrange(1 << 31)
    imgs = sample(count, base, gp, families)
    t = time.time()
    results = [r for r in evaluate_many(imgs, workers) if r.metrics]
    log(f"scored {len(results)} candidates at {aw}x{ah} in {time.time() - t:.1f}s")
    if not results:
        raise RuntimeError("no candidate encoded and decoded")
    results.sort(key=lambda r: -r.score)
    best = results[:top]
    rng = random.Random(base)
    pick = rng.choices(best, [max(r.score, 1e-6) for r in best])[0]
    log(f"picked {family_of(pick.image)} (score {pick.score:.3f}, {pick.nbytes} B); "
        f"best was {best[0].score:.3f}")
    return pick


def upscale_nearest(a: np.ndarray, pixel: int, width: int, height: int) -> np.ndarray:
    big = a.repeat(pixel, axis=0).repeat(pixel, axis=1) if pixel > 1 else a
    return big[:height, :width]


def write(img: Image, pl: Plan, outdir: Path, stem: str, fmt: str = "jxl",
          pixels: dict | None = None) -> dict[str, Path]:
    """<stem>.txt (tree) and <stem>.jxl (the art at art resolution), plus the
    wallpaper itself at exactly the screen size, nearest-upscaled so it stays
    crisp: <stem>.wallpaper.jxl, lossless (GNOME reads JPEG XL natively), or
    <stem>.png. It is written under a temporary name and renamed into place,
    so GNOME is never pointed at a half-written file."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {"txt": outdir / f"{stem}.txt", "jxl": outdir / f"{stem}.jxl"}
    paths["txt"].write_text(img.to_text())
    tree_to_jxl(img.to_text(), paths["jxl"])
    big = upscale_nearest(decode(paths["jxl"]).astype(np.uint8), pl.pixel, pl.width, pl.height)
    paths["screen"] = save_image(big, outdir, f"{stem}.wallpaper" if fmt == "jxl" else stem, fmt)
    if pixels is not None:
        pixels["screen"] = big
    return paths


def save_image(a: np.ndarray, outdir: Path, stem: str, fmt: str = "jxl") -> Path:
    """<stem>.jxl (lossless) or <stem>.png, written under a temporary name
    and renamed into place."""
    import tempfile
    if fmt not in ("jxl", "png"):
        raise ValueError(f"unknown format {fmt!r}")
    out = outdir / f"{stem}.{fmt}"
    tmp = outdir / f".{stem}.part.{fmt}"
    if fmt == "jxl":
        with tempfile.TemporaryDirectory() as td:
            ppm = Path(td) / "w.ppm"
            h, w, _ = a.shape
            ppm.write_bytes(b"P6\n%d %d\n255\n" % (w, h) + a.tobytes())
            subprocess.run([find_tool("cjxl"), "-d", "0", "-e", "7", "--quiet", str(ppm), str(tmp)],
                           check=True, capture_output=True)
    else:
        from PIL import Image as PILImage
        PILImage.fromarray(a).save(tmp, format="PNG", optimize=True)
    tmp.replace(out)
    return out


def compose_spanned(screens: dict[str, np.ndarray], mons: list[Monitor]) -> np.ndarray:
    """One picture for GNOME's "spanned" mode, which can show only one: each
    monitor's own wallpaper (screen-sized pixels) resized with nearest
    neighbour into its rectangle of the layout (display.layout). Gaps
    between monitors stay black."""
    from PIL import Image as PILImage
    (cw, ch), rects = layout(mons)
    canvas = np.zeros((ch, cw, 3), np.uint8)
    for m, x, y, w, h in rects:
        a = screens[m.connector]
        if a.shape[:2] != (h, w):
            a = np.asarray(PILImage.fromarray(a).resize((w, h), PILImage.NEAREST))
        canvas[y:y + h, x:x + w] = a
    return canvas


def prune(outdir: Path, keep: int, protect: set[Path]) -> int:
    """Delete all but the newest ``keep`` wallpapers (by stem)."""
    stems = sorted({p.name.split(".")[0] for p in outdir.glob("jxlart-*")}, reverse=True)
    removed = 0
    for stem in stems[keep:]:
        for p in outdir.glob(stem + ".*"):
            if p.resolve() not in protect:
                p.unlink()
                removed += 1
    return removed


def run(size=None, pixel=None, span=False, count=96, seed=None, families=None, fmt="jxl",
        apply=True, keep=24, outdir: Path | None = None, log=print,
        workers: int | None = None) -> list[Path]:
    """Generate a wallpaper per monitor (or one, see plans) and, once every
    file is completely written, set them. Returns the screen-sized files,
    the largest monitor's first. Always generates; there is no age check.
    Runs are serialized by a lock file, so a timer run and a manual run
    can't interleave."""
    import fcntl
    lock = state_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return _run_locked(size, pixel, span, count, seed, families, fmt, apply,
                           keep, outdir, log, workers)


def _run_locked(size, pixel, span, count, seed, families, fmt, apply, keep, outdir,
                log, workers) -> list[Path]:
    mons = None if size is not None else monitors()
    pls = plans(size, pixel, span, log, mons)
    outdir = outdir or data_dir()
    stem = base = time.strftime("jxlart-%Y%m%d-%H%M%S")
    n = 1
    while list(outdir.glob(stem + ".*")):      # two runs in the same second
        n += 1
        stem = f"{base}-{n}"
    per_monitor = len(pls) > 1
    made = []                                  # (plan, pick, paths, screen pixels)
    for i, pl in enumerate(pls):
        log(f"{pl.connector + ': ' if per_monitor else ''}screen {pl.width}x{pl.height}"
            f"{' (spanned)' if span else ''}, art {pl.art[0]}x{pl.art[1]} at pixel size {pl.pixel}")
        # with a seed, give each monitor its own run of seeds
        pick = choose(pl, count, None if seed is None else seed + i * count, families,
                      log=log, workers=workers)
        px = {}
        paths = write(pick.image, pl, outdir, f"{stem}.{pl.connector}" if per_monitor else stem,
                      fmt, px if per_monitor else None)
        made.append((pl, pick, paths, px.get("screen")))
    screens = [paths["screen"] for _, _, paths, _ in made]
    shown, options = screens[0], "spanned" if span else "zoom"
    in_niri = session() == "niri"
    if per_monitor and not in_niri:            # GNOME shows one picture: lay them out
        canvas = compose_spanned({pl.connector: a for pl, _, _, a in made}, mons)
        shown = save_image(canvas, outdir, f"{stem}.spanned", fmt)
        options = "spanned"
        log(f"GNOME: laid the {len(made)} monitors' images out as one "
            f"{canvas.shape[1]}x{canvas.shape[0]} spanned picture")
    state = load_state()
    if apply:                                  # only now, with every file complete
        if "previous" not in state:          # remember what to restore, once
            state["previous"] = {k: gsettings_get(k) for k in KEYS}
        set_background(shown, options)
        link_current(screens[0], outdir)
        link_outputs({pl.connector: paths["screen"] for pl, _, paths, _ in made}
                     if per_monitor else {}, outdir)
        if in_niri:
            if span:
                log("niri: swaybg fills each output; --span is not supported there")
            restart_swaybg(log)
    pl, pick, paths, _ = made[0]
    state["current"] = {
        "file": str(shown), "txt": str(paths["txt"]), "width": pl.width, "height": pl.height,
        "span": span, "pixel": pl.pixel, "time": time.time(), "score": pick.score,
        "comment": pick.image.comment, "applied": apply,
        "outputs": [{"connector": pl.connector, "file": str(paths["screen"]),
                     "txt": str(paths["txt"]), "width": pl.width, "height": pl.height,
                     "pixel": pl.pixel, "score": pick.score, "comment": pick.image.comment}
                    for pl, pick, paths, _ in made]}
    save_state(state)
    n = prune(outdir, keep, {p.resolve() for p in screens + [shown]})
    for p in screens + ([shown] if shown not in screens else []):
        log(f"wrote {p}")
    if n:
        log(f"pruned {n} old files")
    return screens


def restore(log=print) -> bool:
    state = load_state()
    prev = state.get("previous")
    if not prev:
        log("no saved previous wallpaper")
        return False
    gsettings_set("picture-uri", _unquote(prev["picture-uri"]))
    gsettings_set("picture-uri-dark", _unquote(prev["picture-uri-dark"]))
    gsettings_set("picture-options", _unquote(prev["picture-options"]))
    uri = _unquote(prev["picture-uri"])
    if uri.startswith("file://"):
        from urllib.parse import unquote, urlparse
        out = data_dir()
        out.mkdir(parents=True, exist_ok=True)
        link_current(Path(unquote(urlparse(uri).path)), out)
        link_outputs({}, out)
        if session() == "niri":
            restart_swaybg(log)
    state.pop("current", None)
    save_state(state)
    log(f"restored {_unquote(prev['picture-uri'])}")
    return True


# ---- systemd user timer ------------------------------------------------------

SERVICE = """[Unit]
Description=Generate a JXL-art wallpaper sized to the current screen
After=graphical-session.target

[Service]
Type=oneshot
ExecStart={exec}
Nice=15
CPUWeight=20
"""

SWAYBG = """[Unit]
Description=Show the current JXL-art wallpaper (swaybg) in niri
PartOf=graphical-session.target
After=graphical-session.target
Requisite=graphical-session.target
ConditionPathExists={link}

[Service]
# every output shows current, and an output with its own current-<connector> shows that
ExecStart=/bin/sh -c 'cd "{dir}" || exit 1; set -- -m fill -i current; for l in current-*; do [ -e "$$l" ] && set -- "$$@" -o "$${{l#current-}}" -m fill -i "$$l"; done; exec /usr/bin/swaybg "$$@"'
Restart=on-failure
"""

TIMER = """[Unit]
Description=Generate a new JXL-art wallpaper every {every}

[Timer]
OnStartupSec=45s
OnUnitActiveSec={every}
AccuracySec=30s

[Install]
WantedBy=timers.target
"""


def install_timer(project: Path, every: str = "10min",
                  extra_args: list[str] | None = None, enable: bool = True, log=print) -> Path:
    """A timer that generates a new wallpaper every ``every`` (a systemd
    time span such as 10min or 1h), and 45s after login. The interval counts
    from when the previous run started."""
    import shlex
    import shutil
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    args = [uv, "run", "--project", str(project), "jxlart", "wallpaper"] + (extra_args or [])
    unit_dir = _xdg("XDG_CONFIG_HOME", ".config") / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    (unit_dir / "jxlart-wallpaper.service").write_text(SERVICE.format(exec=shlex.join(args)))
    (unit_dir / "jxlart-wallpaper.timer").write_text(TIMER.format(every=every))
    (unit_dir / SWAYBG_UNIT).write_text(SWAYBG.format(link=data_dir() / "current", dir=data_dir()))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    # swaybg runs with the niri session only (GNOME draws its own background)
    if subprocess.run(["systemctl", "--user", "cat", "niri.service"],
                      capture_output=True).returncode == 0:
        subprocess.run(["systemctl", "--user", "add-wants", "niri.service", SWAYBG_UNIT],
                       check=True, capture_output=True)
    if enable:
        subprocess.run(["systemctl", "--user", "enable", "jxlart-wallpaper.timer"], check=True)
        # restart so a changed interval takes effect now
        subprocess.run(["systemctl", "--user", "restart", "jxlart-wallpaper.timer"], check=True)
    log(f"installed {unit_dir}/jxlart-wallpaper.{{service,timer}} and {SWAYBG_UNIT}")
    return unit_dir


def uninstall_timer(log=print) -> None:
    unit_dir = _xdg("XDG_CONFIG_HOME", ".config") / "systemd" / "user"
    subprocess.run(["systemctl", "--user", "disable", "--now", "jxlart-wallpaper.timer"], check=False)
    subprocess.run(["systemctl", "--user", "stop", SWAYBG_UNIT], check=False, capture_output=True)
    (unit_dir / "niri.service.wants" / SWAYBG_UNIT).unlink(missing_ok=True)
    for n in ("jxlart-wallpaper.service", "jxlart-wallpaper.timer", SWAYBG_UNIT):
        (unit_dir / n).unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    log("removed jxlart-wallpaper timer")
