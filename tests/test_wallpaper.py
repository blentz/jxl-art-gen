import time
from pathlib import Path

import numpy as np
import pytest

from jxlart import wallpaper as wp
from jxlart.display import (Monitor, auto_pixel, layout, min_pixel, parse_niri, parse_state,
                            session, target_size)
from jxlart.render import MAX_FRAME, find_tool


def _mode(w, h, current):
    return [f"{w}x{h}", w, h, 60.0, 1.0, [1.0], {"is-current": {"type": "b", "data": current}}]


# A synthetic GetCurrentState reply: a landscape laptop panel, a monitor
# rotated 90 degrees, and one that is connected but switched off.
STATE = {"type": "(ua((ssss)a(siiddada{sv})a{sv})a(iiduba(ssss)a{sv})a{sv})", "data": [
    7,
    [
        [["eDP-1", "ACME", "P1", "0"], [_mode(1920, 1200, False), _mode(2560, 1600, True)], {}],
        [["DP-1", "ACME", "P2", "1"], [_mode(3840, 2160, True)], {}],
        [["DP-2", "ACME", "P3", "2"], [_mode(1920, 1080, False)], {}],
    ],
    [
        [0, 0, 2.0, 0, True, [["eDP-1", "ACME", "P1", "0"]], {}],
        [1280, 0, 1.0, 1, False, [["DP-1", "ACME", "P2", "1"]], {}],
    ],
    {"layout-mode": {"type": "u", "data": 1}},
]}


def test_parse_state_rotation_and_off_monitors():
    mons = parse_state(STATE)
    assert [m.connector for m in mons] == ["eDP-1", "DP-1"]
    assert (mons[0].width, mons[0].height, mons[0].scale, mons[0].primary) == (2560, 1600, 2.0, True)
    assert (mons[1].width, mons[1].height) == (2160, 3840)       # transform 1 = 90 degrees


def test_target_size():
    mons = parse_state(STATE)
    assert target_size(mons) == (2160, 3840)                      # largest area
    assert target_size([mons[0]]) == (2560, 1600)
    w, h = target_size(mons, span=True)                           # 1280+2160 logical, x2 scale
    assert (w, h) == (round((1280 + 2160) * 2), round(3840 * 2))


def _niri_out(name, w, h, current=0, logical=True, scale=1.0, x=0, y=0, transform="Normal"):
    return {"name": name, "make": "ACME", "model": "P", "serial": None, "physical_size": None,
            "modes": [{"width": 1280, "height": 800, "refresh_rate": 60000, "is_preferred": False},
                      {"width": w, "height": h, "refresh_rate": 240000, "is_preferred": True}],
            "current_mode": current, "is_custom_mode": False, "vrr_supported": False,
            "vrr_enabled": False,
            "logical": {"x": x, "y": y, "width": round(w / scale), "height": round(h / scale),
                        "scale": scale, "transform": transform} if logical else None}


# Shaped like `niri msg --json outputs` (captured from niri 26.04): a laptop
# panel, a monitor rotated 90 degrees, and one that is connected but off.
NIRI = {
    "eDP-1": _niri_out("eDP-1", 2560, 1600, current=1, scale=1.0),
    "DP-1": _niri_out("DP-1", 3840, 2160, current=1, scale=2.0, x=2560, transform="90"),
    "DP-3": _niri_out("DP-3", 3840, 1100, current=None, logical=False),
}


def test_parse_niri_rotation_and_off_outputs():
    mons = {m.connector: m for m in parse_niri(NIRI)}
    assert set(mons) == {"eDP-1", "DP-1"}
    assert (mons["eDP-1"].width, mons["eDP-1"].height, mons["eDP-1"].scale) == (2560, 1600, 1.0)
    assert (mons["DP-1"].width, mons["DP-1"].height, mons["DP-1"].x) == (2160, 3840, 2560)
    assert target_size([mons["eDP-1"]]) == (2560, 1600)


def test_session_from_xdg_current_desktop():
    assert session({"XDG_CURRENT_DESKTOP": "niri"}) == "niri"
    assert session({"XDG_CURRENT_DESKTOP": "GNOME"}) == "gnome"
    assert session({"XDG_CURRENT_DESKTOP": "foo:niri"}) == "niri"
    assert session({}) == "gnome"


def test_link_current_is_relative_and_replaced(tmp_path):
    a, b = tmp_path / "jxlart-1.wallpaper.jxl", tmp_path / "jxlart-2.wallpaper.jxl"
    a.write_text("a"), b.write_text("b")
    link = wp.link_current(a, tmp_path)
    assert link.is_symlink() and str(link.readlink()) == a.name
    wp.link_current(b, tmp_path)
    assert link.read_text() == "b" and not (tmp_path / ".current.tmp").exists()
    elsewhere = tmp_path / "other"
    elsewhere.mkdir()
    wp.link_current(a, elsewhere)
    assert (elsewhere / "current").readlink() == a.resolve()


def test_auto_pixel():
    sizes = [(1024, 768), (1280, 800), (1920, 1080), (2560, 1600), (3840, 2160), (5120, 2880)]
    assert [auto_pixel(w, h) for w, h in sizes] == [1, 2, 2, 3, 4, 5]
    assert auto_pixel(1080, 1920) == 2                            # portrait: height decides
    assert auto_pixel(5120, 1440) == 5                            # super-ultrawide


@pytest.mark.parametrize("w,h", [(1920, 1080), (2560, 1600), (3440, 1440), (5120, 1440),
                                 (1080, 1920), (7680, 2160), (1025, 1025)])
@pytest.mark.parametrize("pixel", [None, 1, 2])
def test_plan_art_fits_one_frame(w, h, pixel):
    """The art never exceeds MAX_FRAME, even with an explicit --pixel."""
    notes = []
    pl = wp.plan((w, h), pixel, log=notes.append)
    aw, ah = pl.art
    assert aw <= MAX_FRAME and ah <= MAX_FRAME
    assert aw * pl.pixel >= w and ah * pl.pixel >= h
    assert pl.pixel == min_pixel(w, h) or pixel is None or pixel >= min_pixel(w, h)
    assert bool(notes) == (pixel is not None and pixel < min_pixel(w, h))


def test_plan_keeps_a_large_enough_pixel():
    assert wp.plan((2560, 1600), 4, log=pytest.fail).pixel == 4


def test_tree_repeats_past_max_frame(tmp_path):
    """Why MAX_FRAME exists: x restarts at each 1024-pixel group, so a tree
    one frame wide or narrower draws every column, and a wider one repeats."""
    from jxlart.render import tree_to_jxl
    from jxlart.score import decode
    tree = "Width {w}\nHeight 8\nif x > 600\n - Set 255\n - Set 0\n"
    tree_to_jxl(tree.format(w=1280), tmp_path / "wide.jxl")
    row = decode(tmp_path / "wide.jxl")[0, :, 0]
    assert row[1023] == 255 and row[1024] == 0                   # the left edge again
    tree_to_jxl(tree.format(w=MAX_FRAME), tmp_path / "ok.jxl")
    row = decode(tmp_path / "ok.jxl")[0, :, 0]
    assert (row[:601] == 0).all() and (row[601:] == 255).all()


def test_plan_art_covers_screen():
    pl = wp.Plan(2560, 1600, 3, False)
    aw, ah = pl.art
    assert aw * 3 >= 2560 and ah * 3 >= 1600 and (aw - 1) * 3 < 2560


def test_upscale_nearest_exact_size():
    a = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(4, 3, 3)
    b = wp.upscale_nearest(a, 3, 8, 11)
    assert b.shape == (11, 8, 3)
    assert (b[0:3, 0:3] == a[0, 0]).all() and (b[10, 7] == a[3, 2]).all()


def test_prune_keeps_newest(tmp_path):
    for i in range(5):
        for ext in ("txt", "jxl", "png"):
            (tmp_path / f"jxlart-2026010{i}-000000.{ext}").write_text("x")
    protect = {(tmp_path / "jxlart-20260100-000000.png").resolve()}
    wp.prune(tmp_path, 2, protect)
    left = sorted(p.name for p in tmp_path.iterdir())
    assert "jxlart-20260104-000000.png" in left and "jxlart-20260103-000000.txt" in left
    assert "jxlart-20260101-000000.png" not in left
    assert "jxlart-20260100-000000.png" in left                   # the one in use survives


def _have_tools():
    try:
        find_tool("jxl_from_tree"), find_tool("djxl")
        return True
    except FileNotFoundError:
        return False


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
@pytest.mark.parametrize("fmt,pixel", [("jxl", 2), ("jxl", 3), ("png", 2)])
def test_run_writes_screen_sized_wallpaper(tmp_path, monkeypatch, fmt, pixel):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    from PIL import Image as PILImage
    from jxlart.score import decode
    out, = wp.run(size=(301, 157), pixel=pixel, count=6, seed=3, fmt=fmt, apply=False,
                 outdir=tmp_path / "bg", log=lambda m: None)
    if fmt == "png":
        assert PILImage.open(out).size == (301, 157)
    else:
        assert out.name.endswith(".wallpaper.jxl")
    a = np.asarray(PILImage.open(out).convert("RGB")) if fmt == "png" else decode(out)
    assert a.shape == (157, 301, 3)
    art = decode(out.with_name(out.name.replace(".wallpaper.jxl", ".jxl").replace(".png", ".jxl")))
    assert np.array_equal(a, wp.upscale_nearest(art, pixel, 301, 157))   # exact, crisp
    st = wp.load_state()
    assert st["current"]["width"] == 301 and "previous" not in st     # apply=False: no gsettings
    assert not list((tmp_path / "bg").glob(".*part*"))                # no temp files left
    # no age check: a second run always makes a new one
    again, = wp.run(size=(301, 157), pixel=pixel, count=6, fmt=fmt, apply=False,
                   outdir=tmp_path / "bg", log=lambda m: None)
    assert again != out and again.exists() and out.exists()


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
def test_background_set_only_after_file_complete(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    seen = []

    def fake_set(path, options="zoom"):
        from jxlart.score import decode
        seen.append(decode(path).shape[:2])        # must already be a complete file

    monkeypatch.setattr(wp, "set_background", fake_set)
    monkeypatch.setattr(wp, "gsettings_get", lambda k: "'file:///old.png'")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
    monkeypatch.setattr(wp, "restart_swaybg", lambda log=print: pytest.fail("GNOME: no swaybg"))
    out, = wp.run(size=(120, 80), pixel=1, count=4, apply=True, outdir=tmp_path / "bg",
                  log=lambda m: None)
    assert seen == [(80, 120)]
    assert wp.load_state()["previous"]["picture-uri"] == "'file:///old.png'"
    assert (tmp_path / "bg" / "current").resolve() == out.resolve()   # niri's link kept fresh


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
def test_niri_session_restarts_swaybg_after_link(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "niri")
    monkeypatch.setattr(wp, "set_background", lambda path, options="zoom": None)
    monkeypatch.setattr(wp, "gsettings_get", lambda k: "'file:///old.png'")
    restarted = []
    monkeypatch.setattr(wp, "restart_swaybg",
                        lambda log=print: restarted.append((tmp_path / "bg" / "current").resolve()))
    out, = wp.run(size=(120, 80), pixel=1, count=4, apply=True, outdir=tmp_path / "bg",
                  log=lambda m: None)
    assert restarted == [out.resolve()]                # link already points at the new file
    # --no-set leaves both the link and swaybg alone
    wp.run(size=(120, 80), pixel=1, count=4, apply=False, outdir=tmp_path / "bg", log=lambda m: None)
    assert len(restarted) == 1 and (tmp_path / "bg" / "current").resolve() == out.resolve()


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
def test_concurrent_runs_serialize(tmp_path, monkeypatch):
    """A timer run and a manual run at the same moment: the lock makes them
    take turns, and each gets its own files even within the same second."""
    import threading
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    out = []

    def go():
        out.extend(wp.run(size=(160, 100), pixel=1, count=4, apply=False,
                          outdir=tmp_path / "bg", log=lambda m: None, workers=2))

    ts = [threading.Thread(target=go) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(set(out)) == 2 and all(p.exists() for p in out)
    assert len(list((tmp_path / "bg").glob("*.wallpaper.jxl"))) == 2


# The layout this was written for: a 2560x1600 laptop panel at scale 1, and
# a 3840x1100 strip at scale 2 below it (logical 1920x550 at 320,1600).
TWO = [Monitor("eDP-1", 2560, 1600, 1.0, False, 0, 0),
       Monitor("DP-3", 3840, 1100, 2.0, False, 320, 1600)]


def test_plans_one_per_monitor_at_its_own_size():
    pls = wp.plans(mons=TWO, log=pytest.fail)
    assert [(p.connector, p.width, p.height) for p in pls] == [
        ("DP-3", 3840, 1100), ("eDP-1", 2560, 1600)]             # largest first
    for p in pls:
        assert p.art[0] <= MAX_FRAME and p.art[1] <= MAX_FRAME
    assert [p.pixel for p in pls] == [4, 3]                       # each tuned to its own width
    assert len(wp.plans(mons=TWO, span=True)) == 1                # --span: one across the layout
    assert len(wp.plans((800, 600), mons=TWO)) == 1               # --size: one of that size
    one, = wp.plans(mons=TWO[:1])
    assert (one.connector, one.width) == ("eDP-1", 2560)


def test_layout_and_compose_spanned():
    (cw, ch), rects = layout(TWO)
    assert (cw, ch) == (5120, 4300)                               # logical bbox at scale 2
    assert [r[1:] for r in rects] == [(0, 0, 5120, 3200), (640, 3200, 3840, 1100)]
    small = [Monitor("A", 4, 2, 1.0, False, 0, 0), Monitor("B", 2, 2, 1.0, False, 4, 1)]
    a = np.full((2, 4, 3), 10, np.uint8)
    b = np.full((2, 2, 3), 20, np.uint8)
    c = wp.compose_spanned({"A": a, "B": b}, small)
    assert c.shape == (3, 6, 3)
    assert (c[0:2, 0:4] == 10).all() and (c[1:3, 4:6] == 20).all()
    assert (c[2, 0:4] == 0).all() and (c[0, 4:6] == 0).all()     # gaps stay black


def test_link_outputs_drops_stale(tmp_path):
    a, b = tmp_path / "jxlart-1.A.wallpaper.jxl", tmp_path / "jxlart-1.B.wallpaper.jxl"
    a.write_text("a"), b.write_text("b")
    (tmp_path / "current-GONE").symlink_to("nowhere")
    wp.link_outputs({"A": a, "B": b}, tmp_path)
    assert sorted(p.name for p in tmp_path.glob("current-*")) == ["current-A", "current-B"]
    assert (tmp_path / "current-B").read_text() == "b"
    wp.link_outputs({}, tmp_path)
    assert not list(tmp_path.glob("current-*"))


def test_swaybg_unit_gives_each_output_its_own_image(tmp_path):
    """Run the unit's ExecStart (systemd's $$ unescaped) with swaybg swapped for echo."""
    import shlex
    import subprocess
    unit = wp.SWAYBG.format(link=tmp_path / "current", dir=tmp_path)
    cmd = next(l for l in unit.splitlines() if l.startswith("ExecStart="))[len("ExecStart="):]
    argv = [w.replace("$$", "$").replace("/usr/bin/swaybg", "echo") for w in shlex.split(cmd)]
    for n in ("current", "current-eDP-1", "current-DP-3"):
        (tmp_path / n).write_text("x")
    (tmp_path / "current-OLD").symlink_to("pruned")              # dangling: skipped
    got = subprocess.run(argv, capture_output=True, text=True, check=True).stdout.split()
    assert got == ["-m", "fill", "-i", "current", "-o", "DP-3", "-m", "fill", "-i", "current-DP-3",
                   "-o", "eDP-1", "-m", "fill", "-i", "current-eDP-1"]


SMALL_TWO = [Monitor("eDP-1", 160, 100, 1.0, False, 0, 0),
             Monitor("DP-3", 300, 60, 2.0, False, 20, 100)]


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
@pytest.mark.parametrize("desktop", ["niri", "GNOME"])
def test_run_per_monitor(tmp_path, monkeypatch, desktop):
    from jxlart.score import decode
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", desktop)
    monkeypatch.setattr(wp, "monitors", lambda: SMALL_TWO)
    set_to = []
    monkeypatch.setattr(wp, "set_background", lambda path, options="zoom": set_to.append(
        (decode(path).shape[:2], options)))
    monkeypatch.setattr(wp, "gsettings_get", lambda k: "'file:///old.png'")
    restarted = []
    monkeypatch.setattr(wp, "restart_swaybg", lambda log=print: restarted.append(1))
    bg = tmp_path / "bg"
    outs = wp.run(count=4, seed=5, apply=True, outdir=bg, log=lambda m: None, workers=2)
    assert [o.name.split(".")[1] for o in outs] == ["DP-3", "eDP-1"]
    assert [decode(o).shape[:2] for o in outs] == [(60, 300), (100, 160)]   # each its own size
    assert len({o.name.split(".")[0] for o in outs}) == 1                   # one run, pruned together
    assert (bg / "current").resolve() == outs[0].resolve()
    assert (bg / "current-eDP-1").resolve() == outs[1].resolve()
    assert (bg / "current-DP-3").resolve() == outs[0].resolve()
    st = wp.load_state()["current"]
    assert [o["connector"] for o in st["outputs"]] == ["DP-3", "eDP-1"]
    if desktop == "niri":
        assert restarted == [1] and set_to == [((60, 300), "zoom")]
    else:
        (cw, ch), _ = layout(SMALL_TWO)
        assert not restarted and set_to == [((ch, cw), "spanned")]
        assert st["file"].endswith(".spanned.jxl")
    # back to one monitor: its link goes, only current is left
    monkeypatch.setattr(wp, "monitors", lambda: SMALL_TWO[:1])
    one, = wp.run(count=4, apply=True, outdir=bg, log=lambda m: None, workers=2)
    assert not list(bg.glob("current-*")) and (bg / "current").resolve() == one.resolve()
