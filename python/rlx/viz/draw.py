"""Drawing on one video frame with Pillow.

Coordinates and sizes are in final pixels; the picture is drawn at ``SS`` times
that size and shrunk at the end, which is what smooths the edges.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from rlx.viz import style
from rlx.viz.style import Color

WIDTH, HEIGHT, FPS = 1280, 720, 30
SS = 2  # supersampling
REF_CELL = 66  # the cell size that the measures below refer to

GLOW_SHRINK, GLOW_BLUR, GLOW_STRENGTH = 4, 4, 0.55

# (file, index inside a .ttc collection), most wanted first. Pillow looks for
# these names in the font folders of Windows, macOS and Linux.
FONTS = {
    False: [
        ("consola.ttf", 0),
        ("Menlo.ttc", 0),
        ("DejaVuSansMono.ttf", 0),
        ("LiberationMono-Regular.ttf", 0),
        ("UbuntuMono-R.ttf", 0),
        ("NotoSansMono-Regular.ttf", 0),
        ("cour.ttf", 0),
        ("Courier New.ttf", 0),
    ],
    True: [
        ("consolab.ttf", 0),
        ("Menlo.ttc", 1),
        ("DejaVuSansMono-Bold.ttf", 0),
        ("LiberationMono-Bold.ttf", 0),
        ("UbuntuMono-B.ttf", 0),
        ("NotoSansMono-Bold.ttf", 0),
        ("courbd.ttf", 0),
        ("Courier New Bold.ttf", 0),
    ],
}

Point = tuple[float, float]


@lru_cache
def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """The first monospace font installed, or Pillow's own as a last resort."""
    for name, index in FONTS[bold]:
        try:
            return ImageFont.truetype(name, size * SS, index=index)
        except OSError:
            continue
    return ImageFont.load_default(size * SS)


class Frame:
    def __init__(self, base: Frame | None = None) -> None:
        """A blank frame, or a copy of ``base`` to draw on top of."""
        if base is None:
            self.image = Image.new("RGB", (WIDTH * SS, HEIGHT * SS), style.BG)
        else:
            self.image = base.image.copy()
        self._draw = ImageDraw.Draw(self.image, "RGBA")  # RGBA: fills may be translucent

    # --------------------------------------------------------- primitives
    def rect(
        self, x: float, y: float, w: float, h: float, fill: Color, edge: Color | None = None,
        edge_width: float = 1,
    ) -> None:  # fmt: skip
        # Pillow includes the last pixel, hence the -1.
        box = (x * SS, y * SS, (x + w) * SS - 1, (y + h) * SS - 1)
        self._draw.rectangle(box, fill, edge, round(edge_width * SS) if edge else 0)

    def circle(
        self, x: float, y: float, r: float, fill: Color | None = None,
        edge: Color | tuple[int, int, int, int] | None = None, edge_width: float = 0,
    ) -> None:  # fmt: skip
        box = ((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS)
        self._draw.ellipse(box, fill, edge, round(edge_width * SS))

    def polygon(self, points: Sequence[Point], fill: Color) -> None:
        self._draw.polygon([(x * SS, y * SS) for x, y in points], fill)

    def line(self, a: Point, b: Point, color: Color, width: float) -> None:
        pts = (a[0] * SS, a[1] * SS, b[0] * SS, b[1] * SS)
        self._draw.line(pts, color, round(width * SS))

    def text(
        self, x: float, y: float, text: str, color: Color, size: int, bold: bool = False,
        anchor: str = "lm",
    ) -> None:  # fmt: skip
        f = font(size, bold)
        if not isinstance(f, ImageFont.FreeTypeFont):
            anchor = "la"  # bitmap fonts know no other anchor
        self._draw.text((x * SS, y * SS), text, color, f, anchor=anchor)

    # ------------------------------------------- the pieces of a grid world
    def arrow(self, x: float, y: float, dx: int, dy: int, centred: bool) -> None:
        """Centred on the cell when alone, otherwise starting from its middle."""
        tail, tip = (-11, 11) if centred else (0, 15)
        neck, half = tip - 7, 6
        self.line((x + dx * tail, y + dy * tail), (x + dx * neck, y + dy * neck), style.ARROW, 3)
        nx, ny = x + dx * neck, y + dy * neck
        head = [
            (x + dx * tip, y + dy * tip),
            (nx - dy * half, ny + dx * half),
            (nx + dy * half, ny - dx * half),
        ]
        self.polygon(head, style.ARROW)

    def goal(self, x: float, y: float, r: float = 20) -> None:
        self.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], style.YELLOW)

    def hole(self, x: float, y: float) -> None:
        self.circle(x, y, 20, style.PIT, style.MAGENTA, 4)

    def agent(self, x: float, y: float) -> None:
        self.circle(x, y, 17, style.AGENT_EDGE)
        self.circle(x, y, 14, style.YELLOW)
        self.circle(x - 4, y - 4, 4, style.SHINE)

    def trail(self, points: Sequence[Point]) -> None:
        for p in points:
            self.circle(*p, 2, style.YELLOW)  # rounds the corners and the ends
        for a, b in zip(points, points[1:], strict=False):
            if a != b:
                self.line(a, b, style.YELLOW, 4)

    def ring(self, x: float, y: float, t: float) -> None:
        """The goal's shockwave; ``t`` goes from 0 to 1."""
        r = 16 + 60 * (1 - (1 - t) ** 3)
        self.circle(x, y, r, edge=(*style.YELLOW, round(255 * (1 - t))), edge_width=4)

    # ------------------------------------------------------------- output
    def render(self) -> Image.Image:
        """The finished picture: shrunk, with the glow added once over everything."""
        small = self.image.reduce(SS)
        glow = small.reduce(GLOW_SHRINK).filter(ImageFilter.GaussianBlur(GLOW_BLUR))
        glow = glow.resize(small.size, Image.Resampling.BICUBIC)
        return ImageChops.add(small, glow.point(lambda v: v * GLOW_STRENGTH))

    def to_bytes(self) -> bytes:
        return self.render().tobytes()
