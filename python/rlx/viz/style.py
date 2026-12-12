"""The neon palette and the colour of a value. The site uses the same colour rule
for values (``web/src/components/lab/colors.ts``): keep the two in step.
"""

from __future__ import annotations

import numpy as np

Color = tuple[int, int, int]

BG: Color = (5, 5, 10)
TILE: Color = (14, 16, 28)
WALL: Color = (24, 27, 44)
WALL_EDGE: Color = (52, 57, 86)
TEXT: Color = (235, 240, 255)
MUTED: Color = (130, 138, 165)
CYAN: Color = (0, 243, 255)
MAGENTA: Color = (255, 0, 85)
YELLOW: Color = (255, 184, 0)
VIOLET: Color = (84, 40, 190)
VALUE_HIGH: Color = (0, 190, 215)
ARROW: Color = (240, 248, 255)
PIT: Color = (20, 0, 8)
SHINE: Color = (255, 240, 200)
AGENT_EDGE: Color = (18, 14, 6)

# When all values share a sign, the worst one is drawn at this point of the scale
# (violet): at 0 it would look like a cell without a value.
LOW = 0.2
EPS = 1e-9


def mix(a: Color, b: Color, t: float) -> Color:
    r, g, b_ = (int(x + (y - x) * t) for x, y in zip(a, b, strict=True))
    return r, g, b_


def value_color(x: float) -> Color:
    """``x`` in [-1, 1]: magenta below zero, then dark -> violet -> cyan."""
    if x <= 0:
        return mix(TILE, MAGENTA, min(1, -x) * 0.8)
    u = min(1, x) ** 0.55
    low = mix(TILE, VIOLET, min(1, u * 2))
    return mix(low, VALUE_HIGH, max(0, u * 2 - 1))


def cell_color(x: float) -> Color:
    """The colour a cell is filled with: ``value_color`` sunk a little into the background."""
    return mix(value_color(x), BG, 0.25)


def scale_values(values: np.ndarray, free: np.ndarray) -> np.ndarray:
    """Map raw values to the [-1, 1] that ``value_color`` expects.

    ``free`` masks the cells that count: walls and terminals are always 0 and
    would skew the range. With both signs present, divide by max ``|v|``, so zero
    stays dark. With one sign, stretch [min, max] so that the best value is cyan;
    positive values keep ``v / max`` while that alone puts the worst one below ``LOW``.
    """
    v = np.asarray(values, dtype=float)
    lo, hi = v[free].min(), v[free].max()
    if lo < -EPS and hi > EPS:
        x = v / max(-lo, hi)
    elif lo >= -EPS and hi <= EPS:
        x = np.zeros_like(v)  # nothing learnt yet
    else:
        low = min(LOW, max(0.0, lo) / hi) if hi > EPS else LOW
        x = low + (1 - low) * (v - lo) / (hi - lo) if hi - lo > EPS else np.full_like(v, low)
    return np.where(free, x, 0.0)
