"""PDF-first drawing helpers for the worked examples.

All coordinates use a 1000-unit-wide artboard with the origin at top left.
At the intended 6.8-inch print width, 17 drawing units are 8.32 pt.
"""

import shutil
from math import atan2, cos, sin
from pathlib import Path

import matplotlib
import pypdfium2 as pdfium
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

ROOT = Path(__file__).resolve().parents[1]
INK, WHITE, SLATE = "#132C46", "#FFFFFF", "#445D74"
PT = 6.8 * 72 / 1000
DPI = 360
ALIGN = {"l": 0, "c": -0.5, "r": -1}


def mix(a, b, t):
    """Linear interpolation between two #RRGGBB colors."""
    return "#" + "".join(
        f"{round(int(a[i : i + 2], 16) * (1 - t) + int(b[i : i + 2], 16) * t):02X}"
        for i in (1, 3, 5)
    )


def _fonts(mode):
    bundled = ROOT / "resources" / "fonts"
    math_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    family = "ComicNeue" if mode == "sketch" else "Roboto"
    paths = {
        "body": bundled / f"{family}-Regular.ttf",
        "medium": bundled / ("ComicNeue-Bold.ttf" if mode == "sketch" else "Roboto-Medium.ttf"),
        "bold": bundled / f"{family}-Bold.ttf",
        "math": math_dir / "STIXGeneral.ttf",
        "italic": math_dir / "STIXGeneralItalic.ttf",
        "math_bold": math_dir / "STIXGeneralBol.ttf",
        "variable": math_dir / "STIXGeneralBolIta.ttf",
    }
    for file in paths.values():
        if file.stem not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(file.stem, str(file)))
    return {role: file.stem for role, file in paths.items()}


class Figure:
    def __init__(self, name, height, mode):
        if mode not in ("editorial", "sketch"):
            raise ValueError(f"Unknown mode: {mode}")
        self.name = name
        self.sketch = mode == "sketch"
        self.fonts = _fonts(mode)
        self.canvas = Canvas(
            None, pagesize=(1000 * PT, height * PT), initialFontName=self.fonts["body"], invariant=1
        )
        c = self.canvas
        c.setTitle(name.replace("_", " "))
        c.translate(0, height * PT)
        c.scale(PT, -PT)
        c.setLineJoin(1)
        c.setLineCap(1)
        self.box(0, 0, 1000, height, "#FFFEFA" if self.sketch else WHITE)

    def save(self, output_dir=None):
        """An explicit directory keeps user figures separate from bundled examples."""
        out = Path(output_dir) if output_dir is not None else ROOT / "examples" / "out"
        out.mkdir(parents=True, exist_ok=True)
        pdf = out / (self.name + ".pdf")
        png = out / (self.name + ".png")
        data = self.canvas.getpdfdata()
        with pdfium.PdfDocument(data) as doc:
            image = doc[0].render(scale=DPI / 72).to_pil().convert("RGB")
            image.save(png, dpi=(DPI, DPI))
        pdf.write_bytes(data)
        asset = png
        if output_dir is None:
            asset = ROOT / "assets" / png.name
            asset.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(png, asset)
        print(f"Saved: {asset}\nSaved: {pdf}")
        return asset, pdf

    def _style(self, fill, stroke, width):
        if fill:
            self.canvas.setFillColor(HexColor(fill))
        if stroke:
            self.canvas.setStrokeColor(HexColor(stroke))
            self.canvas.setLineWidth(width)
        return {"fill": int(bool(fill)), "stroke": int(bool(stroke))}

    def path(self, points, fill=None, stroke=None, width=2, close=False):
        """Pairs are endpoints; six numbers describe a cubic Bézier segment."""
        p = self.canvas.beginPath()
        p.moveTo(*points[0])
        for segment in points[1:]:
            if len(segment) == 2:
                p.lineTo(*segment)
            else:
                p.curveTo(*segment)
        if close:
            p.close()
        self.canvas.drawPath(p, **self._style(fill, stroke, width))

    def box(self, x, y, w, h, fill=None, r=0, stroke=None, width=1.6):
        self.canvas.roundRect(x, y, w, h, r, **self._style(fill, stroke, width))

    def circle(self, x, y, r, fill=None, stroke=None, width=2):
        self.canvas.circle(x, y, r, **self._style(fill, stroke, width))

    def oval(self, x, y, rx, ry, fill=None, stroke=None, width=2):
        self.canvas.ellipse(x - rx, y - ry, x + rx, y + ry, **self._style(fill, stroke, width))

    def line(self, points, color=INK, width=2, dash=None):
        if dash:
            self.canvas.setDash(dash)
        self.path(points, None, color, width)
        if dash:
            self.canvas.setDash([])

    def head(self, x, y, angle, color=INK, size=10):
        u, v = size * cos(angle), size * sin(angle)
        tip = (x, y)
        left = (x - u - 0.47 * v, y - v + 0.47 * u)
        right = (x - u + 0.47 * v, y - v - 0.47 * u)
        if self.sketch:
            self.line([left, tip, right], color, 2.6)
        else:
            self.path([tip, left, (x - 0.87 * u, y - 0.87 * v), right], color, close=True)

    def arrow(self, points, color=INK, width=2.5, size=11, dash=None):
        last = points[-1]
        x, y = last[-2:]
        x0, y0 = last[2:4] if len(last) == 6 else points[-2][-2:]
        angle = atan2(y - y0, x - x0)
        trim = 0 if self.sketch else 0.6 * size
        endpoint = last[:-2] + (x - trim * cos(angle), y - trim * sin(angle))
        self.line([*points[:-1], endpoint], color, width, dash)
        self.head(x, y, angle, color, size)

    def text(self, x, y, value, size=20, font="medium", color=INK, align="c", angle=0):
        face = self.fonts[font]
        glyphs = pdfmetrics.getFont(face).face.charToGlyph
        missing = {ch for ch in value if not glyphs.get(ord(ch))}
        if missing:
            raise ValueError(f"Missing glyphs {missing} in {face}")
        width = pdfmetrics.stringWidth(value, face, size)
        c = self.canvas
        c.saveState()
        c.translate(x, y)
        c.scale(1, -1)
        c.rotate(angle)
        c.setFont(face, size)
        c.setFillColor(HexColor(color))
        c.drawString(ALIGN[align] * width, -0.335 * size, value)
        c.restoreState()
        return width

    def formula(self, x, y, runs, align="c"):
        """Each run contains text, font role, size, optional color and baseline shift."""
        x += ALIGN[align] * sum(
            pdfmetrics.stringWidth(s, self.fonts[font], size) for s, font, size, *_ in runs
        )
        for value, font, size, *style in runs:
            color = style[0] if style else INK
            dy = style[1] if len(style) > 1 else 0
            x += self.text(x, y + dy, value, size, font, color, "l")

    def plus(self, x, y, r):
        self.circle(x, y, r, WHITE, INK, 2.7)
        for a, b in [(1, 0), (0, 1)]:
            self.line(
                [(x - r * 0.48 * a, y - r * 0.48 * b), (x + r * 0.48 * a, y + r * 0.48 * b)],
                INK,
                2.8,
            )
