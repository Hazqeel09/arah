"""Render the arah README banner and GitHub social-preview image.

Everything is drawn from code: a pinned font (Inter 4, SIL OFL, in ``assets/fonts``) and
geometry. No network access, system fonts or generative models are involved, so any checkout
renders the same picture with the pinned Pillow version.

Each shape is drawn at ``SUPERSAMPLE``x and downsampled with a Lanczos filter, which gives clean
antialiased edges without relying on platform rasterizer settings.

Layout: a light, editorial card. Wordmark top left, a two-line headline, one supporting line and
the repository URL. On the right is a figure drawn the way a paper would draw it:

- a weight matrix in hairline cells;
- the identity it starts from, in a quiet tone;
- one authored edit, outlined in the accent colour, with a callout giving its reason.

That is the idea of the project in one picture: weights you can read, edit and explain.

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
SUPERSAMPLE: Final = 3

# All copy lives here, so the manifest records exactly what was rendered.
WORDMARK: Final = "arah"
HEADLINE: Final = ("Write AI weights.", "Don't train them.")
SUPPORT: Final = ("A PyTorch toolkit for building and editing", "models with LLMs, line by line.")
URL: Final = "github.com/Hazqeel09/arah"
CALLOUT: Final = ("why: features 4\u20135 now read 0\u20131", "author: claude")

# Palette: warm paper, near-black ink, one deep accent. Every text colour meets WCAG AA on PAPER.
PAPER: Final = (247, 246, 243)
INK: Final = (20, 22, 28)
INK_SOFT: Final = (82, 86, 98)
ACCENT: Final = (196, 72, 32)  # deep vermilion, about 4.9:1 on PAPER
HAIRLINE: Final = (214, 212, 206)
CELL_BASE: Final = (232, 230, 225)
CELL_DIAG: Final = (178, 176, 170)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    """Inter at ``size`` px (pre-supersampling) with an exact variable ``weight``."""
    font = ImageFont.truetype(str(FONT_PATH), size * SUPERSAMPLE)
    values = []
    for axis in font.get_variation_axes():
        raw = axis.get("name", b"")
        name = (raw.decode() if isinstance(raw, bytes) else str(raw)).lower()
        if name.startswith("weight"):
            values.append(weight)
        elif name.startswith("optical"):
            values.append(min(max(size, axis["minimum"]), axis["maximum"]))
        else:
            values.append(axis["default"])
    font.set_variation_by_axes(values)
    return font


def _s(v: float) -> int:
    """Scale a layout coordinate to the supersampled canvas."""
    return round(v * SUPERSAMPLE)


def _mark(draw: ImageDraw.ImageDraw, x: float, y: float, size: float) -> None:
    """Logo mark: a 3x3 matrix whose diagonal is ink and whose last cell is the accent."""
    gap = size * 0.12
    cell = (size - 2 * gap) / 3
    for r in range(3):
        for c in range(3):
            if r == c == 2:
                fill = ACCENT
            elif r == c:
                fill = INK
            else:
                fill = CELL_DIAG
            cx = x + c * (cell + gap)
            cy = y + r * (cell + gap)
            draw.rounded_rectangle(
                (_s(cx), _s(cy), _s(cx + cell), _s(cy + cell)), radius=_s(cell * 0.22), fill=fill
            )


def _figure(draw: ImageDraw.ImageDraw) -> None:
    """A 6x6 weight matrix: identity base, one outlined edit, and its reason in a callout."""
    n = 6
    cell = 52
    gap = 8
    size = n * cell + (n - 1) * gap
    x0, y0 = 760, 150
    edit = (4, 0, 5, 1)  # rows 4..5, cols 0..1: the authored overlay region
    r0, c0, r1, c1 = edit
    for r in range(n):
        for c in range(n):
            x = x0 + c * (cell + gap)
            y = y0 + r * (cell + gap)
            box = (_s(x), _s(y), _s(x + cell), _s(y + cell))
            if r0 <= r <= r1 and c0 <= c <= c1:
                draw.rounded_rectangle(box, radius=_s(6), fill=ACCENT)
            elif r == c:
                draw.rounded_rectangle(box, radius=_s(6), fill=CELL_DIAG)
            else:
                draw.rounded_rectangle(
                    box, radius=_s(6), fill=CELL_BASE, outline=HAIRLINE, width=_s(1)
                )
    # Outline of the edited region, offset slightly outward.
    pad = 7
    ex0 = x0 + c0 * (cell + gap) - pad
    ey0 = y0 + r0 * (cell + gap) - pad
    ex1 = x0 + c1 * (cell + gap) + cell + pad
    ey1 = y0 + r1 * (cell + gap) + cell + pad
    draw.rounded_rectangle(
        (_s(ex0), _s(ey0), _s(ex1), _s(ey1)), radius=_s(11), outline=ACCENT, width=_s(2)
    )
    # Leader line from the region down to the callout below the matrix.
    lx = (ex0 + ex1) / 2
    ly0 = ey1
    ly1 = y0 + size + 34
    draw.line((_s(lx), _s(ly0), _s(lx), _s(ly1)), fill=ACCENT, width=_s(2))
    draw.ellipse((_s(lx - 4), _s(ly1 - 4), _s(lx + 4), _s(ly1 + 4)), fill=ACCENT)
    font = _font(19, 500)
    tx = lx + 16
    ty = ly1 + 7
    for i, line in enumerate(CALLOUT):
        draw.text(
            (_s(tx), _s(ty + i * 26)),
            line,
            font=font,
            fill=INK if i == 0 else INK_SOFT,
            anchor="ls",
        )


def _text(draw: ImageDraw.ImageDraw) -> None:
    left = 80
    _mark(draw, left, 62, 34)
    draw.text((_s(left + 48), _s(91)), WORDMARK, font=_font(34, 650), fill=INK, anchor="ls")

    head = _font(68, 640)
    draw.text((_s(left), _s(262)), HEADLINE[0], font=head, fill=INK, anchor="ls")
    draw.text((_s(left), _s(346)), HEADLINE[1], font=head, fill=ACCENT, anchor="ls")

    support = _font(27, 420)
    for i, line in enumerate(SUPPORT):
        draw.text((_s(left), _s(426 + i * 40)), line, font=support, fill=INK_SOFT, anchor="ls")

    draw.text((_s(left), _s(574)), URL, font=_font(22, 520), fill=ACCENT, anchor="ls")


def render() -> dict[str, object]:
    """Render the banner to ``OUT_PNG`` and write ``MANIFEST``; return the manifest."""
    canvas = Image.new("RGB", (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE), PAPER)
    draw = ImageDraw.Draw(canvas)
    _figure(draw)
    _text(draw)
    final = canvas.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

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
            "wordmark": WORDMARK,
            "headline": list(HEADLINE),
            "support": list(SUPPORT),
            "url": URL,
            "callout": list(CALLOUT),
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
