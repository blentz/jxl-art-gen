"""Run libjxl's jxl_from_tree / djxl."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Largest width and height a tree can draw without repeating. Modular images
# are coded in groups of at most 1024x1024 ("GroupShift 3", the largest
# jxl_from_tree accepts), and the tree's x and y properties count from each
# group's own corner: a 1280-wide tree runs again from x=0 at x=1024, so
# columns 1024.. repeat columns 0.. instead of continuing the picture.
MAX_FRAME = 1024


def find_tool(name: str) -> str:
    """$JXL_<NAME> env var, then ./bin in the project, then $PATH."""
    env = os.environ.get("JXL_" + name.upper())
    if env:
        return env
    local = ROOT / "bin" / name
    if local.is_file() and os.access(local, os.X_OK):
        return str(local)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"{name} not found; run scripts/build-jxl-tools.sh or set JXL_{name.upper()}")


def tree_to_jxl(tree_text: str, out: Path, drawing: Path | None = None) -> int:
    """Encode tree text to ``out``. Returns the file size in bytes."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write(tree_text)
        src = f.name
    try:
        cmd = [find_tool("jxl_from_tree"), src, str(out)]
        if drawing:
            cmd.append(str(drawing))
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"jxl_from_tree failed:\n{r.stderr.strip()}")
    finally:
        os.unlink(src)
    return out.stat().st_size


def jxl_to_png(jxl: Path, png: Path) -> None:
    r = subprocess.run([find_tool("djxl"), str(jxl), str(png), "--quiet"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"djxl failed:\n{r.stderr.strip()}")
