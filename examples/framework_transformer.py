"""Post-norm Transformer with an enlarged view of a masked attention head."""

from math import pi, sin

from diagram_parts import (
    BLUE,
    TEAL,
    VIOLET,
    feed_forward,
    matrix,
    node,
)
from vector_figure import INK, SLATE, WHITE, Figure, mix


def transformer(output_dir=None):
    f = Figure("transformer_framework", 672, "editorial")
    _translation(f)
    _masked_attention(f)
    return f.save(output_dir)


def _up(f, x, a, b, c=INK):
    f.arrow([(x, a), (x, b)], c, 2.2, 9)


def _translation(f):
    def label(x, y, text, col=INK):
        f.text(x, y, text, 18, "bold", col)

    def stack(x, top, col):
        for d in (10, 5, 0):
            f.box(
                x - 112 + d,
                top - d,
                224,
                491 - top,
                mix(col, WHITE, 0.79 if d else 0.945),
                12,
                mix(col, WHITE, 0.46 if not d else 0.66),
                1.4,
            )

    enc, dec = 126, 415
    # Zoom leaders leave the right edge of the masked self-attention block.
    f.path([(504, 395), (590, 51), (590, 654), (504, 465)], "#FFF3D4", close=True)
    for a, b in [(395, 51), (465, 654)]:
        f.line([(504, a), (590, b)], "#D6A150", 1.6, [5, 4])
    stack(enc, 199, BLUE)
    stack(dec, 106, TEAL)
    f.text(enc, 26, "Source memory", 23, "bold", BLUE)
    for i, (src, tgt) in enumerate(zip(["I", "love", "music"], ["Ich", "liebe", "Musik"])):
        f.text(enc + (i - 1) * 63, 63, src, 17, "medium", SLATE)
        node(f, dec + (i - 1) * 68, 22, 64, 30, tgt, TEAL, size=17)
    # The same positional coordinates are added to two different embedding sequences.
    for x, words, col, caption in [
        (enc, ["I", "love", "music"], BLUE, "Source tokens"),
        (dec, ["<s>", "Ich", "liebe"], TEAL, "Shifted target"),
    ]:
        f.text(x, 652, caption, 19, "bold", col)
        for i, word in enumerate(words):
            node(f, x + (i - 1) * 69, 614, 64, 32, word, col, size=18)
        _up(f, x, 597, 581)
        node(f, x, 562, 190, 36, "Token embedding", col)
        _up(f, x, 544, 528)
        f.plus(x, 516, 11)
        f.line([(x - 107, 516), (x - 13, 516)], SLATE, 1.5)
        for j, hue in enumerate([BLUE, "#D97229"]):
            f.line([(x - 107 + i, 516 + sin(i / 7 + j * pi / 2) * 9) for i in range(62)], hue, 2.0)
        f.head(x - 12, 516, 0, SLATE, 8)
        f.text(x + 24, 518, "Position", 17, "medium", SLATE, "l")
        _up(f, x, 505, 457)

    # A residual enters each Add & Norm from the right, bypassing only its sublayer.
    def sublayer(x, cy, title, col, kind, start):
        rail = x + 100
        end = cy - 53
        f.circle(x, start, 3.1, INK)
        f.arrow(
            [
                (x, start),
                (rail - 8, start),
                (rail, start, rail, start - 3, rail, start - 9),
                (rail, end + 7),
                (rail, end + 2, rail - 2, end, rail - 7, end),
                (x + 77, end),
            ],
            INK,
            1.9,
            8,
        )
        fill = mix(col, WHITE, 0.85)
        f.box(x - 91, cy - 26, 174, 52, fill, 6, mix(col, WHITE, 0.32), 1.5)
        if kind == "ff":
            feed_forward(f, x - 65, cy, 30, 35, col)
        else:
            for j in [1, 0]:
                f.box(x - 84 + j * 5, cy - 14 - j * 5, 34, 34, WHITE)
                matrix(
                    f,
                    x - 83 + j * 5,
                    cy - 13 - j * 5,
                    4,
                    4,
                    8.5,
                    col,
                    mask=kind == "causal",
                    offset=4 * j,
                )
        label(x + 18, cy, title, col)
        f.line([(x, cy - 26), (x, end + 14)], INK, 2.3)
        node(f, x, end, 150, 30, "Add & Norm", col, solid=True, size=17)

    sublayer(enc, 429, "Self-attn", BLUE, "full", 476)
    _up(f, enc, 361, 320)
    sublayer(enc, 292, "Feed-forward", BLUE, "ff", 343)
    sublayer(dec, 429, "Masked attn", "#985109", "causal", 476)
    _up(f, dec, 361, 345)
    sublayer(dec, 318, "Cross-attn", VIOLET, "cross", 354)
    _up(f, dec, 250, 234)
    sublayer(dec, 207, "Feed-forward", TEAL, "ff", 242)
    _up(f, enc, 224, 157, BLUE)
    f.text(203, 214, "× N", 18, "bold", BLUE)
    f.text(483, 124, "× N", 18, "bold", TEAL)
    f.text(33, 214, "Encoder", 19, "bold", BLUE, "l")
    f.text(322, 123, "Decoder", 19, "bold", TEAL, "l")
    for i in range(3):
        matrix(f, 62, 89 + i * 22, 12, 2, 11, BLUE, depth=3, offset=i * 5)
    # Encoder memory supplies K,V; the decoder stream supplies Q.
    f.arrow(
        [
            (200, 120),
            (266, 120),
            (275, 120, 275, 125, 275, 133),
            (275, 307),
            (275, 318, 279, 318, 287, 318),
            (323, 318),
        ],
        BLUE,
        3,
        11,
    )
    f.text(261, 245, "Keys & values", 18, "bold", BLUE, angle=90)

    _up(f, dec, 139, 91)
    node(f, dec, 72, 194, 35, "Linear + softmax", TEAL)
    _up(f, dec, 54, 39)


def _masked_attention(f):
    # Magnified causal attention, using the same three shifted target tokens as below.
    gold = "#99540E"
    f.box(589, 47, 399, 614, "#FFFBF0", 14, "#E1BC75", 1.7)
    f.text(788, 24, "Masked multi-head attention", 23, "bold", gold)
    for j, (cx, co, s) in enumerate([(659, BLUE, "Q"), (785, VIOLET, "K"), (918, TEAL, "V")]):
        matrix(f, cx - 30, 547, 5, 3, 12, co, depth=4, offset=j * 7)
        f.text(cx, 522, s, 23, "variable", co)
        _up(f, cx, 617, 587, co)
        f.formula(cx + 28, 598, [("W", "variable", 18, co), (s, "italic", 17, co, 6)], "l")
    f.line([(659, 617), (918, 617)], INK, 1.9)
    _up(f, 785, 631, 617)
    f.text(784, 646, "Decoder states", 18, "bold")
    for x, c in [(659, BLUE), (785, VIOLET)]:
        _up(f, x, 508, 485, c)
    # Scaled score matrix and an additive triangular mask.
    f.formula(
        726,
        466,
        [
            ("QK", "variable", 24),
            ("T", "math", 17, INK, -8),
            (" / √", "math", 23),
            ("d", "italic", 23),
            ("k", "italic", 17, INK, 6),
        ],
    )
    matrix(f, 692, 377, 3, 3, 23, "#5D76B7")
    f.text(768, 409, "+", 24, "math_bold")
    for row in range(3):
        for col in range(3):
            xx, yy = 784 + col * 33, 374 + row * 25
            future = col > row
            f.box(xx, yy, 32, 24, "#FBD5B0" if future else "#F1EBDE", 2)
            f.text(
                xx + 16,
                yy + 12,
                "−∞" if future else "0",
                17,
                "math_bold",
                gold if future else SLATE,
            )
    f.text(834, 467, "Mask", 17, "bold", gold)
    f.text(676, 411, "Scores", 17, "medium", SLATE, "r")
    _up(f, 763, 370, 297, gold)
    node(f, 763, 335, 118, 28, "Softmax", gold, solid=True, size=17)
    # A single head shown in detail, then concatenate its output with the other heads.
    for i, (word, values) in enumerate(
        zip(["<s>", "Ich", "liebe"], [[1], [0.25, 0.75], [0.1, 0.6, 0.3]])
    ):
        f.text(660, 211 + 33 * i, word, 17, "medium", SLATE, "r")
        for j in range(3):
            xx = 672 + j * 54
            yy = 195 + i * 33
            if j > i:
                f.box(xx, yy, 52, 31, "#E9E7E0", 3)
                f.line([(xx + 14, yy + 25), (xx + 38, yy + 6)], "#B1ABA2", 1.4)
            else:
                weight = values[j]
                f.box(xx, yy, 52, 31, mix("#FDE7BA", "#B75010", weight), 3)
                f.text(xx + 26, yy + 15, f"{weight:g}", 17, "bold", WHITE if weight >= 0.6 else INK)
    f.text(850, 243, "×", 25, "math_bold")
    matrix(f, 874, 210, 3, 3, 21, TEAL)
    f.arrow([(953, 565), (962, 565), (962, 242), (940, 242)], TEAL, 2.4, 9)
    f.text(951, 419, "Values", 17, "bold", TEAL, angle=90)
    f.line([(749, 192), (749, 177), (905, 177), (905, 205)], INK, 2.1)
    _up(f, 784, 177, 150)
    for j, co in enumerate([BLUE, gold, TEAL]):
        matrix(f, 679 + j * 72, 113, 6, 3, 11, co, offset=j * 4)
    f.text(663, 129, "Heads", 17, "bold", SLATE, "r")
    _up(f, 785, 111, 96)
    node(f, 785, 78, 216, 34, "Concat + project", gold, solid=True)
