"""Generate a wallpaper that fits the current screen and set it as the
background, in GNOME and in niri.

1. Ask the compositor (Mutter, or niri in a niri session) for the active
   monitors and size the wallpaper to the largest one (physical pixels), or
   to the whole layout with ``span``.
2. Generate at the *art resolution* (screen / pixel): the generators and
   scorer are tuned at ~1280 wide. On a 2560x1600 laptop panel, 1-pixel
   formula features would otherwise read as grain. The art is also kept to
   at most 1024 on each side (render.MAX_FRAME): a tree's x and y restart
   in every 1024-pixel group, so wider art would repeat its left edge
   instead of being drawn across the whole width.
3. Sample candidates, score them in parallel, pick among the best.
4. Write <name>.txt (tree), <name>.jxl (the art) and the wallpaper: the art
   upscaled with nearest neighbour to exactly the screen size, so it stays
   crisp, saved as lossless JPEG XL (<name>.wallpaper.jxl), which GNOME
   reads natively through glycin. ``fmt="png"`` writes a PNG instead.
5. Once every file is completely written (the wallpaper is renamed into place),
   set gsettings picture-uri, picture-uri-dark, picture-options. The first
   run saves the previous values so ``restore`` can put them back.
6. Point the ``current`` symlink in the output directory at it. niri has no
   background of its own: swaybg (``jxlart-swaybg.service``, started with
   ``niri.service``) shows ``current``, and in a niri session it is
   restarted to pick up the new file. Runs in GNOME update the link too, so
   niri starts with the newest wallpaper.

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

from .display import auto_pixel, min_pixel, monitors, session, target_size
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

def link_current(path: Path, outdir: Path) -> Path:
    """Atomically point <outdir>/current at ``path`` (relative when it lives
    in ``outdir``), so swaybg never sees a missing or half-made link."""
    link = outdir / "current"
    target = path.name if path.parent.resolve() == outdir.resolve() else str(path.resolve())
    tmp = outdir / ".current.tmp"
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(link)
    return link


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

    @property
    def art(self) -> tuple[int, int]:
        # ceil, so the upscaled art covers the screen; the PNG is cropped to fit
        return -(-self.width // self.pixel), -(-self.height // self.pixel)


def plan(size: tuple[int, int] | None = None, pixel: int | None = None, span: bool = False,
         log=print) -> Plan:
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
    return Plan(w, h, pixel or auto_pixel(w, h), span)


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


def write(img: Image, pl: Plan, outdir: Path, stem: str, fmt: str = "jxl") -> dict[str, Path]:
    """<stem>.txt (tree) and <stem>.jxl (the art at art resolution), plus the
    wallpaper itself at exactly the screen size, nearest-upscaled so it stays
    crisp: <stem>.wallpaper.jxl, lossless (GNOME reads JPEG XL natively), or
    <stem>.png. It is written under a temporary name and renamed into place,
    so GNOME is never pointed at a half-written file."""
    import tempfile
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {"txt": outdir / f"{stem}.txt", "jxl": outdir / f"{stem}.jxl"}
    paths["txt"].write_text(img.to_text())
    tree_to_jxl(img.to_text(), paths["jxl"])
    big = upscale_nearest(decode(paths["jxl"]).astype(np.uint8), pl.pixel, pl.width, pl.height)
    if fmt == "jxl":
        paths["screen"] = outdir / f"{stem}.wallpaper.jxl"
        tmp = outdir / f".{stem}.part.jxl"
        with tempfile.TemporaryDirectory() as td:
            ppm = Path(td) / "w.ppm"
            h, w, _ = big.shape
            ppm.write_bytes(b"P6\n%d %d\n255\n" % (w, h) + big.tobytes())
            subprocess.run([find_tool("cjxl"), "-d", "0", "-e", "7", "--quiet", str(ppm), str(tmp)],
                           check=True, capture_output=True)
    elif fmt == "png":
        from PIL import Image as PILImage
        paths["screen"] = outdir / f"{stem}.png"
        tmp = outdir / f".{stem}.part.png"
        PILImage.fromarray(big).save(tmp, format="PNG", optimize=True)
    else:
        raise ValueError(f"unknown format {fmt!r}")
    tmp.replace(paths["screen"])
    return paths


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
        workers: int | None = None) -> Path:
    """Generate one wallpaper and, once it is completely written, set it.
    Always generates; there is no age check. Runs are serialized by a lock
    file, so a timer run and a manual run can't interleave."""
    import fcntl
    lock = state_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return _run_locked(size, pixel, span, count, seed, families, fmt, apply,
                           keep, outdir, log, workers)


def _run_locked(size, pixel, span, count, seed, families, fmt, apply, keep, outdir,
                log, workers) -> Path:
    pl = plan(size, pixel, span, log)
    log(f"screen {pl.width}x{pl.height}{' (spanned)' if span else ''}, art "
        f"{pl.art[0]}x{pl.art[1]} at pixel size {pl.pixel}")
    pick = choose(pl, count, seed, families, log=log, workers=workers)
    outdir = outdir or data_dir()
    stem = base = time.strftime("jxlart-%Y%m%d-%H%M%S")
    n = 1
    while list(outdir.glob(stem + ".*")):      # two runs in the same second
        n += 1
        stem = f"{base}-{n}"
    paths = write(pick.image, pl, outdir, stem, fmt)
    state = load_state()
    if apply:                                  # only now, with every file complete
        if "previous" not in state:          # remember what to restore, once
            state["previous"] = {k: gsettings_get(k) for k in KEYS}
        set_background(paths["screen"], "spanned" if span else "zoom")
        link_current(paths["screen"], outdir)
        if session() == "niri":
            if span:
                log("niri: swaybg fills each output; --span is not supported there")
            restart_swaybg(log)
    state["current"] = {"file": str(paths["screen"]), "txt": str(paths["txt"]), "width": pl.width,
                        "height": pl.height, "span": span, "pixel": pl.pixel, "time": time.time(),
                        "score": pick.score, "comment": pick.image.comment, "applied": apply}
    save_state(state)
    n = prune(outdir, keep, {paths["screen"].resolve()})
    log(f"wrote {paths['screen']}" + (f" (pruned {n} old files)" if n else ""))
    return paths["screen"]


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
ExecStart=/usr/bin/swaybg -m fill -i {link}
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
    (unit_dir / SWAYBG_UNIT).write_text(SWAYBG.format(link=data_dir() / "current"))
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
