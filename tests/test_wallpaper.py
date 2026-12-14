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


def test_parse_duration():
    assert [wp.parse_duration(s) for s in ("90s", "30m", "10min", "1h", "2d", "15")] == \
        [90, 1800, 600, 3600, 172800, 15]
    with pytest.raises(ValueError):
        wp.parse_duration("soon")


def test_plan_art_covers_screen():
    pl = wp.Plan(2560, 1600, 3, False)
    aw, ah = pl.art
    assert aw * 3 >= 2560 and ah * 3 >= 1600 and (aw - 1) * 3 < 2560


def test_upscale_nearest_exact_size():
    a = np.arange(4 * 3 * 3, dtype=np.uint8).reshape(4, 3, 3)
    b = wp.upscale_nearest(a, 3, 8, 11)
    assert b.shape == (11, 8, 3)
    assert (b[0:3, 0:3] == a[0, 0]).all() and (b[10, 7] == a[3, 2]).all()


def test_is_fresh(tmp_path):
    f = tmp_path / "x.png"
    f.write_bytes(b"")
    pl = wp.Plan(100, 50, 1, False)
    now = time.time()
    st = {"current": {"file": str(f), "width": 100, "height": 50, "span": False, "time": now - 100}}
    assert wp.is_fresh(st, pl, 3600, now)
    assert not wp.is_fresh(st, pl, 60, now)                       # too old
    assert not wp.is_fresh(st, wp.Plan(200, 50, 1, False), 3600, now)  # resolution changed
    assert not wp.is_fresh(st, pl, None, now)                     # no max-age: always regenerate
    f.unlink()
    assert not wp.is_fresh(st, pl, 3600, now)                     # file gone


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
@pytest.mark.parametrize("fmt,pixel", [("png", 2), ("png", 3), ("jxl", 2)])
def test_run_writes_screen_sized_wallpaper(tmp_path, monkeypatch, fmt, pixel):
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    from PIL import Image as PILImage
    from jxlart.score import decode
    out = wp.run(size=(301, 157), pixel=pixel, count=6, seed=3, fmt=fmt, apply=False,
                 outdir=tmp_path / "bg", log=lambda m: None)
    if fmt == "png":
        assert PILImage.open(out).size == (301, 157)
    else:                                   # native JXL, Upsample to ~screen size
        h, w, _ = decode(out).shape
        assert w >= 301 and h >= 157 and w < 301 + pixel and h < 157 + pixel
    st = wp.load_state()
    assert st["current"]["width"] == 301 and "previous" not in st     # apply=False: no gsettings
    # a second run with max-age is a no-op
    assert wp.run(size=(301, 157), pixel=pixel, count=6, fmt=fmt, apply=False, max_age=3600,
                  outdir=tmp_path / "bg", log=lambda m: None) is None


@pytest.mark.skipif(not _have_tools(), reason="libjxl tools not built")
def test_concurrent_runs_serialize(tmp_path, monkeypatch):
    """A timer run and a manual run at the same moment: the lock makes the
    second wait, then find the wallpaper current and skip."""
    import threading
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    out = []

    def go():
        out.append(wp.run(size=(160, 100), pixel=1, count=4, apply=False, max_age=3600,
                          outdir=tmp_path / "bg", log=lambda m: None, workers=2))

    ts = [threading.Thread(target=go) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(o is None for o in out) == [False, True]
    assert len(list((tmp_path / "bg").glob("*.png"))) == 1
