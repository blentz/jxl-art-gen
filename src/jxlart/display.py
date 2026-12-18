"""Current monitor layout, from the running compositor: GNOME Mutter
(org.gnome.Mutter.DisplayConfig GetCurrentState over the session bus, read
with busctl's JSON output) or niri (``niri msg --json outputs``)."""

from __future__ import annotations

import json
import os
import subprocess
from dataclasses import dataclass

from .render import MAX_FRAME


@dataclass
class Monitor:
    connector: str
    width: int          # physical pixels of the current mode, after rotation
    height: int
    scale: float
    primary: bool
    x: int              # logical position
    y: int


def _current_state_json() -> dict:
    r = subprocess.run(
        ["busctl", "--user", "--json=short", "call", "org.gnome.Mutter.DisplayConfig",
         "/org/gnome/Mutter/DisplayConfig", "org.gnome.Mutter.DisplayConfig", "GetCurrentState"],
        capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError(f"cannot query Mutter DisplayConfig: {r.stderr.strip()}")
    return json.loads(r.stdout)


def parse_state(state: dict) -> list[Monitor]:
    """Active monitors from a GetCurrentState reply (busctl JSON).

    Signature (ua((ssss)a(siiddada{sv})a{sv})a(iiduba(ssss)a{sv})a{sv}):
    monitors carry their modes, with "is-current" in the mode properties;
    logical monitors carry position, scale, transform, primary and the
    connectors they show. Monitors without a current mode are off."""
    _serial, monitors, logical, _props = state["data"]
    placed = {}
    for x, y, scale, transform, primary, specs, _ in logical:
        for spec in specs:
            placed[spec[0]] = (x, y, scale, transform, primary)
    out = []
    for spec, modes, _mprops in monitors:
        conn = spec[0]
        cur = [m for m in modes if m[6].get("is-current", {}).get("data")]
        if not cur or conn not in placed:
            continue
        w, h = cur[0][1], cur[0][2]
        x, y, scale, transform, primary = placed[conn]
        if transform % 2 == 1:           # 90/270 degrees (also flipped variants)
            w, h = h, w
        out.append(Monitor(conn, w, h, scale, bool(primary), x, y))
    return out


def session(env: dict | None = None) -> str:
    """"niri" in a niri session, else "gnome". Read from
    XDG_CURRENT_DESKTOP, which niri-session imports into the systemd user
    environment (and unsets on logout), so timer runs see it too."""
    env = os.environ if env is None else env
    desktops = env.get("XDG_CURRENT_DESKTOP", "").lower().split(":")
    return "niri" if "niri" in desktops else "gnome"


def _niri_outputs_json() -> dict:
    r = subprocess.run(["niri", "msg", "--json", "outputs"],
                       capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError(f"cannot query niri outputs: {r.stderr.strip()}")
    return json.loads(r.stdout)


def parse_niri(outputs: dict) -> list[Monitor]:
    """Active monitors from ``niri msg --json outputs``: a map of connector
    name to output, where ``modes[current_mode]`` is the physical mode and
    ``logical`` holds position, scale and transform ("Normal", "90",
    "Flipped270", ...). Outputs that are off have no current mode or no
    logical part. niri has no primary monitor."""
    out = []
    for name, o in sorted(outputs.items()):
        cur, logical = o.get("current_mode"), o.get("logical")
        if cur is None or not logical:
            continue
        w, h = o["modes"][cur]["width"], o["modes"][cur]["height"]
        if logical["transform"].endswith(("90", "270")):
            w, h = h, w
        out.append(Monitor(name, w, h, logical["scale"], False, logical["x"], logical["y"]))
    return out


def monitors() -> list[Monitor]:
    if session() == "niri":
        return parse_niri(_niri_outputs_json())
    return parse_state(_current_state_json())


def target_size(mons: list[Monitor], span: bool = False) -> tuple[int, int]:
    """Wallpaper size in physical pixels. GNOME (and swaybg on niri) draws
    one picture per monitor ("zoom" / "fill"), so by default this is the largest active monitor and
    the others crop it; ``span`` covers the whole layout instead
    ("spanned"), sized by logical positions at the largest scale."""
    if not mons:
        raise RuntimeError("no active monitors reported")
    if not span or len(mons) == 1:
        m = primary(mons)
        return m.width, m.height
    return layout(mons)[0]


def primary(mons: list[Monitor]) -> Monitor:
    """The monitor a single picture is sized for: the largest, primary first on ties."""
    return max(mons, key=lambda m: (m.width * m.height, m.primary))


def layout(mons: list[Monitor]) -> tuple[tuple[int, int], list[tuple[Monitor, int, int, int, int]]]:
    """The spanned canvas: logical positions at the largest scale, as GNOME's
    "spanned" maps one picture across the layout. Returns the canvas size and
    each monitor's rectangle (x, y, w, h) in it."""
    s = max(m.scale for m in mons)
    x0 = min(m.x for m in mons)
    y0 = min(m.y for m in mons)
    rects = [(m, round((m.x - x0) * s), round((m.y - y0) * s),
              round(m.width / m.scale * s), round(m.height / m.scale * s)) for m in mons]
    return (max(x + w for _, x, _, w, _ in rects), max(y + h for _, _, y, _, h in rects)), rects


def min_pixel(width: int, height: int, frame: int = MAX_FRAME) -> int:
    """Smallest art-pixel size whose art fits in one ``frame`` (MAX_FRAME)
    on both sides; a larger tree repeats itself instead of filling the width."""
    return max(1, -(-width // frame), -(-height // frame))


def auto_pixel(width: int, height: int = 0) -> int:
    """Art-pixel size so the art resolution lands near 1280 wide, the scale
    the generators and the scorer are tuned at, but no larger than 1024 on
    either side (see min_pixel): 1280 -> 2 (640 wide), 1920 -> 2, 2560 -> 3,
    3840 -> 4."""
    return max(int(width / 1280 + 0.25), min_pixel(width, height))
