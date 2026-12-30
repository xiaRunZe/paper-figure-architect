"""Schematic glyphs for network structure. Matrix textures do not encode observations."""

from math import cos, pi, sin

from vector_figure import INK, WHITE, mix

BLUE = "#255CA9"
SKY = "#589EE1"
VIOLET = "#6846C4"
RED = "#C24532"
TEAL = "#007971"
GOLD = "#EEAD30"
HAIR = "#A8BACE"


def matrix(f, x, y, cols, rows, pitch, color, *, mask=False, depth=0, offset=0):
    """Schematic tensors. Masked cells show diagonal hatching instead of scores."""
    width, height = cols * pitch, rows * pitch
    if depth:
        f.path(
            [(x, y), (x + depth, y - depth), (x + width + depth, y - depth), (x + width, y)],
            mix(color, WHITE, 0.57),
            close=True,
        )
        f.path(
            [
                (x + width, y),
                (x + width + depth, y - depth),
                (x + width + depth, y + height - depth),
                (x + width, y + height),
            ],
            mix(color, INK, 0.17),
            close=True,
        )
    for row in range(rows):
        for col in range(cols):
            px, py = x + col * pitch, y + row * pitch
            t = ((row * 5 + col * 7 + row * col * 3 + offset) % 13) / 13
            fill = mix(color, WHITE, 0.08 + 0.67 * t)
            if mask and col > row:
                fill = "#E6ECF1"
            f.box(px, py, pitch - 1.1, pitch - 1.1, fill, 1)
            if mask and col > row:
                f.line([(px + 1.5, py + pitch - 2.5), (px + pitch - 2.5, py + 1.5)], "#BAC7D2", 0.9)


def node(f, x, y, width, height, label, accent=BLUE, *, solid=False, vertical=False, size=18):
    f.box(
        x - width / 2,
        y - height / 2,
        width,
        height,
        accent if solid else mix(accent, WHITE, 0.84),
        5,
    )
    f.text(x, y, label, size, "bold", WHITE if solid else accent, angle=90 if vertical else 0)


def skip(f, x, y, end, rail):
    f.circle(x, y, 3.4, INK)
    f.arrow(
        [
            (x, y),
            (x, rail + 8),
            (x, rail + 2, x + 2, rail, x + 8, rail),
            (end - 8, rail),
            (end - 2, rail, end, rail + 2, end, rail + 8),
            (end, y - 13),
        ],
        INK,
        2,
        9,
    )
    f.plus(end, y, 12)


def feed_forward(f, x, y, width, height, color):
    """Three layers with explicit connections, centered on (x, y)."""

    def layer(x, n):
        return [(x, y + height * (i / (n - 1) - 0.5) * (1 if n > 4 else 0.62)) for i in range(n)]

    a, b, c = layer(x - width / 2, 4), layer(x, 7), layer(x + width / 2, 4)
    for u in a + c:
        for v in b:
            f.line([u, v], mix(color, WHITE, 0.57), 1)
    for u in a + b + c:
        f.circle(*u, min(4.6, height / 12), color if u in b else mix(color, WHITE, 0.27), WHITE, 1)


def frost(fig, x, y, r, co):
    for i in range(6):
        ang = i * pi / 3 + pi / 6
        u = cos(ang)
        v = sin(ang)

        def pt(t, h=0, u=u, v=v):
            return (x + r * (u * t + v * h), y + r * (v * t - u * h))

        fig.line([pt(0), pt(1)], co, 2.6)
        fig.line([pt(0.81, -0.22), pt(0.58), pt(0.81, 0.22)], co, 2.3)


def adapter(f, x, y, reverse, color):
    """Eight channels converge to or expand from the two latent coordinates."""

    def coord(u):
        return x + (-u if reverse else u)

    for i in range(8):
        a, b = (i - 4) * 11, (i - 4) * 3
        shade = mix(color, WHITE, 0.51 - 0.48 * i / 7)
        f.path(
            [
                (coord(0), y + a),
                (coord(49), y + a, coord(68), y + b, coord(117), y + b),
                (coord(117), y + b + 3),
                (coord(68), y + b + 3, coord(49), y + a + 11, coord(0), y + a + 11),
            ],
            shade,
            WHITE,
            0.75,
            True,
        )
        f.circle(coord(-6), y + a + 5.5, 3.9, shade)
    f.arrow([(coord(70 if reverse else 17), y), (coord(17 if reverse else 70), y)], WHITE, 2.5, 10)
