"""Tile PNGs into one contact sheet: contact_sheet.py OUT.png [--cols N] [--size PX] PNG..."""
import argparse
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("pngs", nargs="+")
ap.add_argument("--cols", type=int, default=8)
ap.add_argument("--size", type=int, default=160)
a = ap.parse_args()
S, C = a.size, a.cols
rows = (len(a.pngs) + C - 1) // C
sheet = Image.new("RGB", (C * S, rows * (S + 12)), (17, 17, 17))
d = ImageDraw.Draw(sheet)
for i, f in enumerate(a.pngs):
    x, y = (i % C) * S, (i // C) * (S + 12)
    sheet.paste(Image.open(f).convert("RGB").resize((S - 4, S - 4)), (x + 2, y + 2))
    d.text((x + 3, y + S - 2), f.rsplit("/", 1)[-1][:24], fill=(170, 170, 170))
sheet.save(a.out)
