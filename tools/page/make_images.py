"""
Draw the logo, a path under arches of wisteria, and the tab icon, and write them as C++ byte lists.

Run:  python tools/page/make_images.py [folder to look at the results in]      (needs Pillow)
"""

import io
import math
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
END = (.5, .7)   # where the path ends, as parts of the width and height: style.css zooms towards it


def mix(a: str, b: str, t: float) -> tuple[int, ...]:
    x, y = (tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in (a, b))
    return tuple(round(p + (q - p) * t) for p, q in zip(x, y))


def cluster(d: ImageDraw.ImageDraw, r: random.Random, x: float, y: float, long: float, light: tuple, dark: tuple) -> None:
    """Hanging flowers: wide at the top, one petal at the tip."""
    rows = 11
    petal = long / rows * .8
    for k in range(rows):
        t = k / (rows - 1)
        wide = long * .2 * math.sin(math.pi * min(1, .3 + t * .7)) ** .8
        n = max(1, round(wide * 2 / petal * 1.2))
        for i in range(n):
            px = x + (0 if n == 1 else (i / (n - 1) * 2 - 1) * wide) + r.uniform(-.2, .2) * petal
            py = y + t * long + r.uniform(-.25, .25) * petal
            shade = min(1, max(0, .25 + .6 * t + r.uniform(-.35, .35)))
            size = petal * (.85 - .3 * t)
            d.ellipse((px - size, py - size, px + size, py + size), fill=tuple(round(a + (b - a) * shade) for a, b in zip(light, dark)))


def tunnel(w: int, h: int, arches: int, near: float) -> Image.Image:
    """Arches from far to near, each around the last. Far ones are pale, as in mist."""
    r = random.Random(4)
    im = Image.new("RGB", (w, h), "#fff6da")
    d = ImageDraw.Draw(im)
    ex, ey = END[0] * w, END[1] * h
    d.rectangle((0, ey, w, h), fill="#7fae62")
    d.polygon([(ex - .015 * w, ey), (ex + .015 * w, ey), (ex + .40 * w, h), (ex - .40 * w, h)], fill="#f3e6d3")
    for _ in range(90):                            # fallen petals, larger when nearer
        t = r.random() ** .7
        x, y, z = ex + r.uniform(-.55, .55) * t * w, ey + t * (h - ey), (.002 + .009 * t) * w
        d.ellipse((x - z * 1.5, y - z * .7, x + z * 1.5, y + z * .7), fill=r.choice(("#c3a6f2", "#a684e0", "#e0d0fb")))
    for k in range(arches):
        t = k / (arches - 1)
        s = .11 * (near / .11) ** t * w            # half the opening
        top, foot = ey - s * 1.12, ey + s * .34    # where the round part begins is one s below its top
        body = mix("#d9caf5", "#54389c", t)
        ring = Image.new("L", (w, h), 0)
        m = ImageDraw.Draw(ring)
        m.rectangle((0, 0, w, foot), fill=255)
        m.ellipse((ex - s, top - s * .1, ex + s, top + s * 1.9), fill=0)
        m.rectangle((ex - s, top + s * .9, ex + s, h), fill=0)
        im.paste(body, (0, 0), ring)
        leaf = mix("#b5d39a", "#3f7a35", t)
        for side in (-1, 1):                       # bushes at the foot of the arch
            for i in range(18):
                x, y, z = ex + side * s * (1.0 + i * .13), foot - s * r.uniform(0, .16), s * r.uniform(.09, .15)
                d.ellipse((x - z, y - z, x + z, y + z), fill=mix("#cfe3b4", "#4f8a3c", min(1, t + r.uniform(-.15, .15)) if t > .15 else t) if i % 2 else leaf)
        light, dark = mix("#eee4ff", "#c3a6f2", t), mix("#c9b3f0", "#6a3fb0", t)
        for i in range(13):                        # flowers along the arch, and more above it
            a = math.pi * (1.06 + .88 * i / 12)
            for out in (1.32, 1.02):
                x, y = ex + math.cos(a) * s * out, top + s * .9 + math.sin(a) * s * out
                cluster(d, r, x + r.uniform(-.04, .04) * s, y - s * .1, s * r.uniform(.42, .66), light, dark)
    return im


def write(name: str, data: bytes) -> None:
    lines = [",".join(map(str, data[i:i + 32])) for i in range(0, len(data), 32)]
    (HERE / f"{name}.inc").write_text(",\n".join(lines) + "\n", newline="\n")
    print(f"{name}: {len(data) / 1024:.0f} KB")


def encode(image: Image.Image, kind: str, **options) -> bytes:
    out = io.BytesIO()
    image.save(out, kind, **options)
    return out.getvalue()


# Drawn four times as large, for smooth edges.
logo = tunnel(448 * 4, 560 * 4, 5, .62).resize((448, 560), Image.LANCZOS)
write("wisteria.jpg", encode(logo, "JPEG", quality=86, optimize=True))

icon = tunnel(1024, 1024, 3, .46).resize((64, 64), Image.LANCZOS).convert("RGBA")   # fewer arches: it is seen at 16 pixels
mask = Image.new("L", (256, 256))
ImageDraw.Draw(mask).rounded_rectangle((0, 0, 255, 255), 64, fill=255)
icon.putalpha(mask.resize(icon.size, Image.LANCZOS))
write("icon.png", encode(icon, "PNG", optimize=True))

if len(sys.argv) > 1:
    look = Image.new("RGB", (448 + 20 + 256, 560), "white")
    look.paste(logo, (0, 0))
    big = icon.resize((256, 256), Image.NEAREST)
    look.paste(big, (468, 0), big)
    small = icon.resize((16, 16), Image.LANCZOS)
    look.paste(small, (468, 280), small)
    head = logo.resize((30, 37), Image.LANCZOS)
    look.paste(head, (520, 280))
    look.save(Path(sys.argv[1]) / "look.png")
