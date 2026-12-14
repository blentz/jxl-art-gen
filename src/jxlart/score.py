"""Score how interesting a rendered image is, so search can keep the good ones.

Heuristic, no ML. The image is decoded to PPM and these are measured:
  coverage     fraction of 16x16-grid tiles that have visible variation
               (penalizes "one small interesting corner, rest flat")
  complexity   zlib ratio of the pixels, scored as a bump in log space
               (flat compresses to ~0, noise to ~1; art is in between)
  structure    the same ratio on a 4x downsample, relative to full size;
               noise stays incompressible at every scale, structure doesn't
  entropy      luminance histogram entropy (tonal range used)
  colour       Hasler-Suesstrunk colourfulness
  clipping     fraction of channel values stuck at 0 or max
  grain        detail lost by a 2x2 blur, relative to contrast: high means
               pixel-level static (penalized softly above ~0.3)
"""

from __future__ import annotations

import math
import os
import subprocess
import tempfile
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .render import find_tool


def read_pnm(path: Path) -> np.ndarray:
    data = path.read_bytes()
    parts, pos = [], 0
    while len(parts) < 4:            # magic, w, h, maxval (skip comments)
        while data[pos:pos + 1].isspace():
            pos += 1
        if data[pos:pos + 1] == b"#":
            pos = data.index(b"\n", pos) + 1
            continue
        end = pos
        while not data[end:end + 1].isspace():
            end += 1
        parts.append(data[pos:end])
        pos = end
    pos += 1
    magic, w, h, maxv = parts[0], int(parts[1]), int(parts[2]), int(parts[3])
    ch = 3 if magic == b"P6" else 1
    dt = np.dtype(">u2") if maxv > 255 else np.uint8
    a = np.frombuffer(data, dtype=dt, count=w * h * ch, offset=pos).reshape(h, w, ch)
    a = a.astype(np.float32) * (255.0 / maxv)
    return np.repeat(a, 3, axis=2) if ch == 1 else a


def decode(jxl: Path) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "o.ppm"
        r = subprocess.run([find_tool("djxl"), str(jxl), str(out), "--quiet"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip() or "djxl failed")
        return read_pnm(out)


@dataclass
class Metrics:
    coverage: float
    complexity: float
    structure: float
    entropy: float
    colour: float
    clipping: float
    grain: float
    score: float


def _zratio(a: np.ndarray) -> float:
    b = np.clip(a, 0, 255).astype(np.uint8).tobytes()
    return len(zlib.compress(b, 6)) / max(1, len(b))


def _bump(x: float, center: float, width: float) -> float:
    return math.exp(-((x - center) / width) ** 2)


def metrics(a: np.ndarray, nbytes: int | None = None) -> Metrics:
    h, w, _ = a.shape
    lum = a.mean(axis=2)

    # coverage: tiles with visible variation (std > 3 of 255)
    th, tw = max(1, h // 16), max(1, w // 16)
    t = lum[: th * 16, : tw * 16].reshape(16, th, 16, tw)
    tile_std = t.std(axis=(1, 3))
    coverage = float((tile_std > 3).mean())

    zr = _zratio(a)
    complexity = _bump(math.log10(max(zr, 1e-4)), -1.0, 0.55)

    small = a[: h // 4 * 4, : w // 4 * 4].reshape(h // 4, 4, w // 4, 4, 3).mean(axis=(1, 3))
    zs = _zratio(small)
    # noise: zs ~ zr ~ 1. structure: small image is relatively *less*
    # compressible than the full one is (detail concentrates), but not noise.
    noise = max(0.0, min(1.0, (zr - 0.45) / 0.4))
    structure = (1 - noise) * min(1.0, zs / max(zr, 1e-4) / 2.5)

    hist = np.histogram(lum, bins=64, range=(0, 256))[0].astype(np.float64)
    p = hist[hist > 0] / hist.sum()
    entropy = float(-(p * np.log2(p)).sum() / 6.0)

    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    rg, yb = r - g, 0.5 * (r + g) - b
    colour = float(min(1.0, (math.hypot(rg.std(), yb.std())
                             + 0.3 * math.hypot(rg.mean(), yb.mean())) / 90.0))

    clipping = float(((a <= 0.5) | (a >= 254.5)).mean())

    l2 = lum[: h // 2 * 2, : w // 2 * 2]
    blur = l2.reshape(h // 2, 2, w // 2, 2).mean(axis=(1, 3)).repeat(2, 0).repeat(2, 1)
    grain = float(np.abs(l2 - blur).mean() / (l2.std() + 1))

    s = (coverage ** 0.7
         * complexity
         * (0.4 + 0.6 * structure)
         * (0.3 + 0.7 * entropy)
         * (0.6 + 0.4 * colour)
         * (1 - 0.7 * max(0.0, clipping - 0.25) / 0.75)
         * math.exp(-(max(0.0, grain - 0.3) / 0.1) ** 2))
    if nbytes is not None:             # gentle preference for tiny files
        s *= 1 / (1 + max(0, nbytes - 400) / 2000)
    return Metrics(coverage, complexity, structure, entropy, colour, clipping, grain, float(s))


def score_jxl(jxl: Path) -> Metrics:
    return metrics(decode(jxl), os.path.getsize(jxl))


def as_dict(m: Metrics) -> dict:
    return {k: round(v, 4) for k, v in asdict(m).items()}
