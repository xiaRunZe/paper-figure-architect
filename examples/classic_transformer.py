#!/usr/bin/env python3
"""Modern pre-norm decoder layer and a worked example of one causal attention head."""

import argparse
import sys
from math import isclose, sin
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from figure_primitives import PALETTES  # noqa: E402
from vector_figure import INK, SLATE, WHITE, Figure, mix  # noqa: E402


def _decoder(fig, palette):
    deep = INK
    blue = "#2763BD"
    aqua = "#028576"
    iris = "#6746B9"
    fire = "#D14C31"
    ocher = "#AB520A"
    if palette:
        blue, aqua, iris = palette["a1"], palette["a3"], palette["a2"]
        fire, ocher = palette["a2"], palette["a2_dark"]

    def dot(x, y):
        fig.circle(x, y, 4, deep)

    def stack(cx, y, col, step=23, w=30):
        for j in range(5):
            for i in range(3):
                fig.box(
                    cx - w / 2 + i * w / 3,
                    y + (j - 2.5) * step,
                    w / 3 - 1.2,
                    step - 2,
                    mix(col, WHITE, ((3 * i + 2 * j + 1) % 7) * 0.106),
                    1.3,
                )

    def mul(x, y):
        fig.circle(x, y, 16, WHITE, deep, 2.8)
        fig.circle(x, y, 4.6, deep)

    def join(x, y, z):
        fig.arrow([(x, y), (z, y)], deep, 2.6, 10)

    def wlabel(x, y, ch, color):
        fig.formula(x, y, [("W", "variable", 26, color), (ch, "italic", 17, color, 7)])

    Y = 214
    for left, right, label in [
        (65, 502, "Causal multi-head attention"),
        (530, 918, "SwiGLU feed-forward"),
    ]:
        fig.text((left + right) * 0.5, 23, label, 24, "bold", deep)
        fig.arrow(
            [
                (left, Y),
                (left, 68),
                (left, 57, left + 6, 52, left + 15, 52),
                (right - 15, 52),
                (right - 4, 52, right, 56, right, 68),
                (right, Y - 18),
            ],
            deep,
            2.45,
            12,
        )
        dot(left, Y)
        fig.plus(right, Y, 16)
        L = left + 22
        fig.box(L, Y - 72, 42, 144, "#DAE6EF", 8)
        fig.text(L + 21, Y, "RMSNorm", 19, "bold", deep, angle=90)
        join(left, Y, L - 2)
    for X, co, label in [(25, "#365E80", "x"), (973, "#254E74", "h")]:
        stack(X, Y, co, 25, 33)
        fig.text(X, 125, label, 29, "variable")
    fig.line([(42, Y), (65, Y)], deep, 2.6)
    fig.line([(518, Y), (530, Y)], deep, 2.6)
    join(934, Y, 951)
    # per-head masked attention times head values
    join(129, Y, 189)
    for j, (cy, co) in enumerate(zip([111, Y, 317], [blue, aqua, iris])):
        if j != 1:
            sign = 1 if j == 0 else -1
            fig.arrow(
                [
                    (149, Y),
                    (161, Y, 160, Y - sign * 15, 160, Y - sign * 31),
                    (160, cy + sign * 13),
                    (160, cy + sign * 2, 166, cy, 178, cy),
                    (189, cy),
                ],
                co,
                2.7,
                10,
            )
        weights = [
            [1],
            [0.62, 0.38],
            [0.06, 0.25, 0.69],
            [0.48, 0.07, 0.33, 0.12],
            [0.13, 0.12, 0.52, 0.16, 0.07],
        ]
        for k in range(5):
            for i in range(5):
                val = weights[k][(i + j) % (k + 1)]
                x = 192 + i * 15.1
                y = cy + (k - 2.5) * 15.1
                color = mix("#F1F6FA", co, min(1, (val * 1.4) ** 0.71))
                fig.box(x, y, 13.7, 13.7, color if i <= k else "#ECF1F5", 1.4)
                if i > k:
                    fig.line([(x + 3, y + 10.7), (x + 10.7, y + 3)], "#D3DDE6", 1.1)
        fig.text(281, cy, "×", 23, "math", deep)
        stack(308, cy, co, 15.1, 28)
        ey = Y + (j - 1) * 22
        fig.arrow([(324, cy), (358, cy, 339, ey, 374, ey)], co, 2.6, 10)
        for r in range(5):
            for i in range(2):
                fig.box(
                    377 + 18 * j + i * 8.9,
                    Y - 55 + r * 22,
                    7.8,
                    20.5,
                    mix(co, WHITE, 0.12 + ((i + 3 * r) % 5) * 0.12),
                    1,
                )
    fig.text(405, 133, "Concat", 18.5, "medium", deep)
    wlabel(458, 191, "O", deep)
    join(430, Y, 482)

    # branched gates
    def stream(X, cy, n, h, pal, co):
        for j in range(n):
            t = (j - (n - 1) * 0.5) / (n - 1)
            center = cy + h * t
            fig.box(X - 9, center - 4.3, 19, 8.6, mix(pal, co, (1 + sin(2.8 * j + 1.3)) * 0.5), 2)

    for j, cy in enumerate([125, 303]):
        co, pal = (fire, mix(fire, WHITE, 0.6)) if not j else (ocher, mix(ocher, "#FFDD75", 0.9))
        fig.arrow([(594, Y), (626, Y, 599, cy, 637, cy), (655, cy)], co, 2.9, 12)
        wlabel(627, cy - 24 if not j else cy + 25, "g" if not j else "u", co)
        stream(668, cy, 9, 90, pal, co)
        if j == 0:
            fig.line([(684, cy), (694, cy)], co, 2.8)
            fig.line([(698, cy + 5), (765, cy + 5)], "#A3AEBC", 1.4)
            fig.line([(731, cy + 24), (731, cy - 37)], "#A3AEBC", 1.4)
            fig.line(
                [
                    (699, cy + 6),
                    (711, cy + 6, 720, cy + 17, 731, cy + 5),
                    (745, cy - 12, 751, cy - 21, 762, cy - 37),
                ],
                co,
                3.5,
            )
            fig.text(730, cy + 39, "SiLU", 19, "bold", co)
            fig.arrow([(769, cy), (783, cy, 789, cy + 4, 789, cy + 21), (789, Y - 20)], co, 2.7, 11)
        else:
            fig.arrow(
                [(683, cy), (769, cy), (784, cy, 789, cy - 4, 789, cy - 20), (789, Y + 20)],
                co,
                2.7,
                11,
            )
    mul(789, Y)
    join(805, Y, 824)
    stream(836, Y, 9, 90, mix(fire, "#FFDC97", 0.7), fire)
    wlabel(874, Y - 24, "d", deep)
    join(849, Y, 899)
    # diagram labels
    fig.formula(229, 378, [("A", "variable", 23, INK), ("i", "italic", 17, INK, 6)])
    fig.formula(307, 378, [("V", "variable", 23, INK), ("i", "italic", 17, INK, 6)])

    fig.text(858, 292, "Gated state", 18, "medium", fire)
    return fig.save()


def contrast_text(fill, dark):
    """Pick a readable text color for each cell, including custom palettes."""
    rgb = [int(fill[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in rgb]
    luminance = sum(c * k for c, k in zip(linear, (0.2126, 0.7152, 0.0722)))
    return WHITE if luminance < 0.23 else dark


def _attention(fig, palette):
    # Illustrative causal probabilities and values, not model measurements.
    teal = "#007666"
    dark = "#0A3851"
    orange = "#CD4C22"
    pale = "#EBF0F4"
    if palette:
        teal, orange = palette["a1"], palette["a2"]
    words = ["The", "small", "bird", "sings", "at", "dawn"]
    probs = [
        [1],
        [0.34, 0.66],
        [0.14, 0.47, 0.39],
        [0.05, 0.15, 0.60, 0.20],
        [0.07, 0.04, 0.13, 0.51, 0.25],
        [0.04, 0.07, 0.17, 0.22, 0.32, 0.18],
    ]
    for i, row in enumerate(probs):
        if len(row) != i + 1 or min(row) < 0 or not isclose(sum(row), 1):
            raise ValueError(f"Invalid causal attention row {i + 1}: {row}")
    weights = probs[3]
    dominant = weights.index(max(weights))
    x = 115
    y = 88
    w = 61
    h = 53
    highlight = y + 3.5 * h
    accent_fill = mix(orange, WHITE, 0.9) if palette else "#FFF1E4"
    fig.text(x + 3 * w, 24, "Keys", 24, "bold", dark)
    for a, b in [(x, x + 3 * w - 42), (x + 3 * w + 42, x + 6 * w)]:
        fig.line([(a, 25), (b, 25)], "#9CB3BF", 1.65)
    fig.text(18, y + 3 * h, "Queries", 22, "bold", dark, angle=90)
    for a, b in [(y, y + 3 * h - 57), (y + 3 * h + 57, y + 6 * h)]:
        fig.line([(18, a), (18, b)], "#9CB3BF", 1.6)
    fig.box(37, highlight - 28, 450, 56, accent_fill, 8, orange, 2.2)
    for i in range(6):
        cx = x + (i + 0.5) * w
        cy = y + (i + 0.5) * h
        fig.text(cx, 62, words[i], 18.8, "medium", dark)
        fig.text(
            x - 12,
            cy,
            words[i],
            20.5,
            "bold" if i == 3 else "medium",
            orange if i == 3 else dark,
            "r",
        )
        for j in range(6):
            X = x + j * w
            Y = y + i * h
            if j > i:
                fig.box(X + 1, Y + 1, w - 3, h - 3, pale, 4)
                for k in range(5):
                    u = k * 12 + 5
                    fig.line(
                        [
                            (X + max(5, u - 25), Y + min(47, u + 22)),
                            (X + min(55, u + 18), Y + max(4, u - 33)),
                        ],
                        "#D3DFE6",
                        1.55,
                    )
            else:
                v = probs[i][j]
                co = mix("#ECFAF7", teal, min(1, 1.25 * v**0.72))
                if i == 3:
                    co = mix("#FFEFDB", orange, min(1, v**0.78 * 1.49))
                fig.box(X + 1, Y + 1, w - 3, h - 3, co, 4)
                fig.text(
                    X + (w - 1) / 2,
                    Y + (h - 1) / 2,
                    f"{v:.2f}",
                    18.2,
                    "bold" if i == 3 else "medium",
                    contrast_text(co, dark),
                )
    # mask annotation, only within upper triangle
    fig.box(339, 101, 128, 34, "#F6FAFC", 5)
    fig.text(402, 118, "Masked", 19.5, "bold", SLATE)
    # Expand row four into a weighted sum of value vectors.
    fig.text(752, 26, "One head at “sings”", 26, "bold", dark)
    for s, X in [("Weight", 604), ("Value", 764)]:
        fig.text(X, 68, s, 20, "medium", SLATE)
    fig.arrow(
        [
            (489, highlight),
            (518, highlight),
            (535, highlight, 535, highlight - 12, 535, highlight - 18),
            (535, 188),
            (535, 176, 541, 172, 554, 172),
        ],
        orange,
        2.7,
        12,
    )
    values = [
        [0.8, -0.55, 0.13, 0.3, -0.8, 0.7, 0.4, 0.05],
        [-0.14, 0.8, 0.52, -0.59, -0.27, 0.8, -0.9, 0.5],
        [0.92, 0.2, -0.95, -0.4, 0.88, -0.3, 0.59, -0.61],
        [-0.23, 0.89, 0.29, -0.45, 0.07, 0.92, 0.52, -0.21],
    ]

    def vec(x, y, vs):
        for j, val in enumerate(vs):
            co = mix("#F1EFF6", "#4443A6" if val < 0 else teal, abs(val) ** 0.83)
            fig.box(x + j * 22.5, y - 16, 20.9, 32, co, 2)

    for i in range(len(weights)):
        Y = 105 + i * 46
        if i == dominant:
            fig.box(557, Y - 22, 409, 44, accent_fill, 8)
        fig.text(604, Y, f"{weights[i]:.2f}", 23, "bold", orange if i == dominant else dark)
        fig.text(652, Y, "×", 24, "math", SLATE)
        vec(680, Y, values[i])
        fig.text(
            878,
            Y,
            words[i],
            20,
            "bold" if i == dominant else "medium",
            orange if i == dominant else dark,
            "l",
        )
    fig.line([(561, 277), (960, 277)], dark, 2.2)
    fig.text(564, 242, "+", 22, "math_bold", dark)
    out = [sum(w * v for w, v in zip(weights, column)) for column in zip(*values)]
    vec(680, 312, out)
    fig.text(657, 312, "Output", 22, "bold", dark, "r")
    fig.formula(880, 312, [("o", "variable", 29, dark), ("4", "math", 18, dark, 7)], "l")
    # Use the same row for the formula and the weighted sum.
    terms = [("o", "variable", 30), ("4", "math", 19, INK, 7), (" = ", "math", 25)]
    for i, weight in enumerate(weights):
        if i:
            terms.append((" + ", "math", 23))
        color = orange if i == dominant else INK
        terms.extend(
            [
                (f"{weight:.2f}", "math_bold" if i == dominant else "math", 23, color),
                ("v", "variable", 24, color),
                (str(i + 1), "math", 17, color, 7),
            ]
        )
    fig.formula(751, 382, terms)
    return fig.save()


def render_transformer(mode="editorial", palette=None, view="block"):
    """Render one view. The CLI generates both by default."""
    colors = PALETTES[palette] if palette else None
    suffix = palette.split("_")[0] if palette else "indigo"
    if view == "block":
        return _decoder(Figure(f"transformer_{mode}_{suffix}", 399, mode), colors)
    if view == "attention":
        name = f"transformer_attention_{mode}"
        if palette:
            name += f"_{suffix}"
        return _attention(Figure(name, 421, mode), colors)
    raise ValueError(f"Invalid view: {view}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["editorial", "sketch", "both"], default="editorial")
    parser.add_argument(
        "--palette", choices=sorted(PALETTES), help="Override the example's custom colors."
    )
    parser.add_argument("--view", choices=["block", "attention", "both"], default="both")
    args = parser.parse_args()
    for mode in ["editorial", "sketch"] if args.mode == "both" else [args.mode]:
        for view in ["block", "attention"] if args.view == "both" else [args.view]:
            render_transformer(mode, args.palette, view)


if __name__ == "__main__":
    main()
