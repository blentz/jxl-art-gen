import time
from pathlib import Path

import numpy as np
import pytest

from jxlart import wallpaper as wp
from jxlart.display import Monitor, auto_pixel, parse_state, target_size
from jxlart.render import find_tool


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


def test_auto_pixel():
    assert [auto_pixel(w) for w in (1280, 1920, 2560, 3840, 5120)] == [1, 1, 2, 3, 4]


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
    out = wp.run(size=(301, 157), pixel=pixel, count=6, seed=3, fmt=fmt, apply=False,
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
    again = wp.run(size=(301, 157), pixel=pixel, count=6, fmt=fmt, apply=False,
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
    wp.run(size=(120, 80), pixel=1, count=4, apply=True, outdir=tmp_path / "bg", log=lambda m: None)
    assert seen == [(80, 120)]
    assert wp.load_state()["previous"]["picture-uri"] == "'file:///old.png'"


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
def test_concurrent_runs_serialize(tmp_path, monkeypatch):
    """A timer run and a manual run at the same moment: the lock makes them
    take turns, and each gets its own files even within the same second."""
    import threading
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    out = []

    def go():
        out.append(wp.run(size=(160, 100), pixel=1, count=4, apply=False,
                          outdir=tmp_path / "bg", log=lambda m: None, workers=2))

    ts = [threading.Thread(target=go) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(set(out)) == 2 and all(p.exists() for p in out)
    assert len(list((tmp_path / "bg").glob("*.wallpaper.jxl"))) == 2
