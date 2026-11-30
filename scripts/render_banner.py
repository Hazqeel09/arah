"""Render the arah README banner and GitHub social-preview image.

The image is drawn entirely from code: a pinned font (Inter 4, SIL OFL, in ``assets/fonts``)
and geometric shapes. No network access, system fonts or generative models are involved, so a
checkout renders the same picture on every machine with the pinned Pillow version.

Each shape is drawn at ``SUPERSAMPLE``x resolution and then downsampled with a Lanczos filter.
That gives antialiased edges without depending on platform rasterizer settings.

The motif is an 8x8 weight matrix. Most cells are quiet. The diagonal is a faint identity, the
base recipe. A bright chevron overlay points right. "Arah" means "direction" in Malay, and the
overlay stands for an authored edit to a region of the weights.

Usage (memory-capped, as every Python run in this repo)::

    systemd-run --user --scope -q -p MemoryMax=2G .venv/bin/python scripts/render_banner.py

Outputs:

- ``assets/brand/arah-social.png``: 1280x640, GitHub's recommended social-preview size.
- ``assets/brand/manifest.json``: copy, sizes, and SHA-256 hashes of every input and output.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Final

import PIL
from PIL import Image, ImageDraw, ImageFont

ROOT: Final = Path(__file__).resolve().parent.parent
FONT_PATH: Final = ROOT / "assets" / "fonts" / "InterVariable.ttf"
OUT_DIR: Final = ROOT / "assets" / "brand"
OUT_PNG: Final = OUT_DIR / "arah-social.png"
MANIFEST: Final = OUT_DIR / "manifest.json"

WIDTH: Final = 1280
HEIGHT: Final = 640
SUPERSAMPLE: Final = 3  # 3x keeps 1px hairlines crisp after the Lanczos downsample.

# Copy is kept here, in one place, so the manifest records exactly what was rendered.
TITLE: Final = "Arah"
SUBTITLE: Final = ("Create and edit AI by writing its weights,", "with LLMs, not training loops.")
PILLARS: Final = ("Recipes", "Provenance", "Claims", "Verified checkpoints")
FOOTER: Final = "Open source  ·  Built on PyTorch"

# Palette: deep ink background, cool neutrals, one teal accent. Contrast of every text colour
# against the background stays at or above WCAG AA for its size.
BG: Final = (11, 15, 25)
BG_GLOW: Final = (18, 30, 44)
TEXT: Final = (240, 244, 248)
MUTED: Final = (148, 160, 176)
FAINT: Final = (96, 108, 124)
CELL_IDLE: Final = (26, 34, 48)
CELL_DIAG: Final = (44, 60, 78)
ACCENT: Final = (45, 212, 191)
ACCENT_SOFT: Final = (20, 98, 92)
RULE: Final = (40, 50, 66)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    """Inter at ``size`` px (pre-supersampling) and an exact variable ``weight``."""
    font = ImageFont.truetype(str(FONT_PATH), size * SUPERSAMPLE)
    axes = font.get_variation_axes()
    values = []
    for axis in axes:
        name = axis.get("name", b"")
        name = name.decode() if isinstance(name, bytes) else str(name)
        if name.lower().startswith("weight"):
            values.append(weight)
        elif name.lower().startswith("optical"):
            values.append(min(max(size, axis["minimum"]), axis["maximum"]))
        else:
            values.append(axis["default"])
    font.set_variation_by_axes(values)
    return font


def _s(v: float) -> int:
    """Scale a layout coordinate to the supersampled canvas."""
    return round(v * SUPERSAMPLE)


def _glow(img: Image.Image) -> None:
    """Soft radial glow behind the matrix, drawn as concentric low-alpha ellipses."""
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    cx, cy = _s(980), _s(320)
    steps = 40
    for i in range(steps, 0, -1):
        r = _s(40 + i * 9)
        alpha = round(5 * (1 - i / steps) + 1)
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(*BG_GLOW, alpha))
    img.alpha_composite(layer)


def _matrix(draw: ImageDraw.ImageDraw) -> None:
    """8x8 weight matrix: idle cells, a faint identity diagonal, a bright chevron overlay."""
    n = 8
    cell = 46
    gap = 10
    size = n * cell + (n - 1) * gap
    x0 = 980 - size / 2
    y0 = 320 - size / 2
    # Chevron pointing right: rows 1..6, column offset peaks at the middle rows.
    chevron = {(1, 2), (2, 3), (3, 4), (4, 4), (5, 3), (6, 2)}
    # The overlay region (an authored edit) is the bounding block of the chevron.
    region = (1, 2, 6, 4)  # row0, col0, row1, col1 inclusive
    r0, c0, r1, c1 = region
    pad = 6
    draw.rounded_rectangle(
        (
            _s(x0 + c0 * (cell + gap) - pad),
            _s(y0 + r0 * (cell + gap) - pad),
            _s(x0 + c1 * (cell + gap) + cell + pad),
            _s(y0 + r1 * (cell + gap) + cell + pad),
        ),
        radius=_s(14),
        outline=ACCENT_SOFT,
        width=_s(2),
    )
    for r in range(n):
        for c in range(n):
            if (r, c) in chevron:
                fill = ACCENT
            elif r0 <= r <= r1 and c0 <= c <= c1:
                fill = ACCENT_SOFT
            elif r == c:
                fill = CELL_DIAG
            else:
                fill = CELL_IDLE
            x = x0 + c * (cell + gap)
            y = y0 + r * (cell + gap)
            draw.rounded_rectangle(
                (_s(x), _s(y), _s(x + cell), _s(y + cell)), radius=_s(9), fill=fill
            )


def _text(draw: ImageDraw.ImageDraw) -> None:
    left = 96
    top = 22  # vertical offset that balances the top and bottom margins
    title_font = _font(132, 700)
    sub_font = _font(34, 450)
    pillar_font = _font(22, 550)
    footer_font = _font(20, 450)

    draw.text((_s(left), _s(150 + top)), TITLE, font=title_font, fill=TEXT, anchor="ls")
    # Small accent bar under the wordmark.
    draw.rounded_rectangle(
        (_s(left + 4), _s(178 + top), _s(left + 76), _s(184 + top)), radius=_s(3), fill=ACCENT
    )
    y = 252 + top
    for line in SUBTITLE:
        draw.text((_s(left), _s(y)), line, font=sub_font, fill=TEXT, anchor="ls")
        y += 48

    # Pillars as a single muted row separated by accent dots.
    x = left
    y = 392 + top
    for i, word in enumerate(PILLARS):
        if i:
            draw.ellipse((_s(x + 10), _s(y - 10), _s(x + 16), _s(y - 4)), fill=ACCENT)
            x += 26
        draw.text((_s(x), _s(y)), word, font=pillar_font, fill=MUTED, anchor="ls")
        x += draw.textlength(word, font=pillar_font) / SUPERSAMPLE

    draw.line((_s(left), _s(520 + top), _s(left + 520), _s(520 + top)), fill=RULE, width=_s(1))
    draw.text((_s(left), _s(560 + top)), FOOTER, font=footer_font, fill=FAINT, anchor="ls")


def render() -> dict[str, object]:
    """Render the banner to ``OUT_PNG`` and write ``MANIFEST``; return the manifest."""
    canvas = Image.new("RGBA", (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE), (*BG, 255))
    _glow(canvas)
    draw = ImageDraw.Draw(canvas)
    _matrix(draw)
    _text(draw)
    final = canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS).convert("RGB")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PNG.with_suffix(".png.partial")
    final.save(tmp, format="PNG", optimize=True)
    tmp.replace(OUT_PNG)

    manifest: dict[str, object] = {
        "output": OUT_PNG.relative_to(ROOT).as_posix(),
        "width": WIDTH,
        "height": HEIGHT,
        "bytes": OUT_PNG.stat().st_size,
        "sha256": _sha256(OUT_PNG),
        "copy": {
            "title": TITLE,
            "subtitle": list(SUBTITLE),
            "pillars": list(PILLARS),
            "footer": FOOTER,
        },
        "inputs": {
            "renderer": {
                "path": "scripts/render_banner.py",
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "font": {
                "path": FONT_PATH.relative_to(ROOT).as_posix(),
                "sha256": _sha256(FONT_PATH),
                "license": "SIL OFL 1.1",
            },
        },
        "pillow": PIL.__version__,
        "supersample": SUPERSAMPLE,
    }
    tmp_manifest = MANIFEST.with_suffix(".json.partial")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    tmp_manifest.replace(MANIFEST)
    return manifest


if __name__ == "__main__":
    print(json.dumps(render(), indent=2, sort_keys=True))
