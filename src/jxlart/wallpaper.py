"""Generate a wallpaper that fits the current screen and set it as the GNOME
background.

1. Ask Mutter for the active monitors and size the wallpaper to the
   largest one (physical pixels), or to the whole layout with ``span``.
2. Generate at the *art resolution* (screen / pixel): the generators and
   scorer are tuned at ~1280 wide. On a 2560x1600 laptop panel, 1-pixel
   formula features would otherwise read as grain.
3. Sample candidates, score them in parallel, pick among the best.
4. Write <name>.txt / .jxl / .png. The PNG is upscaled with nearest
   neighbour to exactly the screen size, so the pixel art stays crisp.
   ``fmt="jxl"`` instead writes a native-size JXL with Upsample, which GNOME
   reads through its glycin JXL loader; it is softer, but it's the tiny file
   itself.
5. gsettings: picture-uri, picture-uri-dark, picture-options. The first run
   saves the previous values so ``restore`` can put them back.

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

from .display import auto_pixel, monitors, target_size
from .motifs import GrammarParams
from .render import tree_to_jxl
from .score import decode
from .tree import Image

SCHEMA = "org.gnome.desktop.background"
KEYS = ("picture-uri", "picture-uri-dark", "picture-options")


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


def plan(size: tuple[int, int] | None = None, pixel: int | None = None, span: bool = False) -> Plan:
    if size is None:
        size = target_size(monitors(), span)
    w, h = size
    return Plan(w, h, pixel or auto_pixel(w), span)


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


def write(img: Image, pl: Plan, outdir: Path, stem: str, fmt: str = "png") -> dict[str, Path]:
    from PIL import Image as PILImage
    outdir.mkdir(parents=True, exist_ok=True)
    paths = {"txt": outdir / f"{stem}.txt", "jxl": outdir / f"{stem}.jxl"}
    paths["txt"].write_text(img.to_text())
    tree_to_jxl(img.to_text(), paths["jxl"])
    if fmt == "jxl":
        if pl.pixel in (2, 4, 8):        # native upsampling to screen size
            extra = [f"Upsample {pl.pixel}"]
            if any(o.startswith("HiddenChannel") for o in img.options):
                extra.append(f"Upsample_EC {pl.pixel}")
            big = Image(img.tree, img.width, img.height, img.bitdepth, img.options + extra, img.comment)
            paths["screen"] = outdir / f"{stem}.screen.jxl"
            (outdir / f"{stem}.screen.txt").write_text(big.to_text())
            tree_to_jxl(big.to_text(), paths["screen"])
        else:
            paths["screen"] = paths["jxl"]
    else:
        a = decode(paths["jxl"]).astype(np.uint8)
        paths["screen"] = outdir / f"{stem}.png"
        PILImage.fromarray(upscale_nearest(a, pl.pixel, pl.width, pl.height)).save(paths["screen"], optimize=True)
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


def is_fresh(state: dict, pl: Plan, max_age: float | None, now: float | None = None) -> bool:
    cur = state.get("current")
    if not cur or max_age is None:
        return False
    now = now or time.time()
    same = (cur.get("width"), cur.get("height"), cur.get("span", False)) == (pl.width, pl.height, pl.span)
    return same and now - cur.get("time", 0) < max_age and Path(cur.get("file", "")).exists()


def run(size=None, pixel=None, span=False, count=96, seed=None, families=None, fmt="png",
        apply=True, max_age=None, keep=24, outdir: Path | None = None, log=print,
        workers: int | None = None) -> Path | None:
    """One generation. Runs are serialized by a lock file, so a timer run
    and a manual run can't interleave; a run that waited re-checks
    freshness after getting the lock."""
    import fcntl
    lock = state_path().with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with open(lock, "w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        return _run_locked(size, pixel, span, count, seed, families, fmt, apply, max_age,
                           keep, outdir, log, workers)


def _run_locked(size, pixel, span, count, seed, families, fmt, apply, max_age, keep, outdir,
                log, workers) -> Path | None:
    pl = plan(size, pixel, span)
    state = load_state()
    if is_fresh(state, pl, max_age):
        log(f"wallpaper is current ({pl.width}x{pl.height}); nothing to do")
        return None
    log(f"screen {pl.width}x{pl.height}{' (spanned)' if span else ''}, art "
        f"{pl.art[0]}x{pl.art[1]} at pixel size {pl.pixel}")
    pick = choose(pl, count, seed, families, log=log, workers=workers)
    outdir = outdir or data_dir()
    stem = time.strftime("jxlart-%Y%m%d-%H%M%S")
    paths = write(pick.image, pl, outdir, stem, fmt)
    if apply:
        if "previous" not in state:          # remember what to restore, once
            state["previous"] = {k: gsettings_get(k) for k in KEYS}
        set_background(paths["screen"], "spanned" if span else "zoom")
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
    state.pop("current", None)
    save_state(state)
    log(f"restored {_unquote(prev['picture-uri'])}")
    return True


def parse_duration(s: str) -> float:
    """'90s', '30m', '10min', '1h', '2d' -> seconds."""
    import re
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(s|sec|m|min|h|hr|d)?\s*", s)
    if not m:
        raise ValueError(f"bad duration {s!r}")
    return float(m.group(1)) * {"s": 1, "sec": 1, "m": 60, "min": 60, "h": 3600, "hr": 3600,
                                "d": 86400, None: 1}[m.group(2)]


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

TIMER = """[Unit]
Description=Refresh the JXL-art wallpaper (hourly, and on resolution change)

[Timer]
OnStartupSec=45s
OnUnitActiveSec={check}
AccuracySec=30s

[Install]
WantedBy=timers.target
"""


def install_timer(project: Path, every: str = "1h", check: str = "10min",
                  extra_args: list[str] | None = None, enable: bool = True, log=print) -> Path:
    """The timer fires every ``check``; the job regenerates only when the
    wallpaper is older than ``every`` or the screen size changed, so a
    resolution change is picked up within ``check``."""
    import shlex
    import shutil
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    args = [uv, "run", "--project", str(project), "jxlart", "wallpaper", "--max-age", every] + (extra_args or [])
    unit_dir = _xdg("XDG_CONFIG_HOME", ".config") / "systemd" / "user"
    unit_dir.mkdir(parents=True, exist_ok=True)
    (unit_dir / "jxlart-wallpaper.service").write_text(SERVICE.format(exec=shlex.join(args)))
    (unit_dir / "jxlart-wallpaper.timer").write_text(TIMER.format(check=check))
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    if enable:
        subprocess.run(["systemctl", "--user", "enable", "--now", "jxlart-wallpaper.timer"], check=True)
    log(f"installed {unit_dir}/jxlart-wallpaper.{{service,timer}}")
    return unit_dir


def uninstall_timer(log=print) -> None:
    unit_dir = _xdg("XDG_CONFIG_HOME", ".config") / "systemd" / "user"
    subprocess.run(["systemctl", "--user", "disable", "--now", "jxlart-wallpaper.timer"], check=False)
    for n in ("jxlart-wallpaper.service", "jxlart-wallpaper.timer"):
        (unit_dir / n).unlink(missing_ok=True)
    subprocess.run(["systemctl", "--user", "daemon-reload"], check=False)
    log("removed jxlart-wallpaper timer")
