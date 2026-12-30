#!/usr/bin/env python3
"""LoRA: a frozen projection and a trainable low-rank bypass."""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from diagram_parts import frost
from figure_primitives import PALETTES  # noqa: E402
from vector_figure import INK, SLATE, WHITE, Figure, mix  # noqa: E402


def tile(fig, x, y, w, h, co, dx=5, dy=-4, r=1.5):
    if fig.sketch:
        fig.box(x, y, w - 1, h - 1, co, 3, INK, 1.0)
        fig.line([(x + 3, y + h - 5), (x + w - 4, y + 3)], mix(co, WHITE, 0.5), 1.4)
        return
    fig.path(
        [(x, y), (x + dx, y + dy), (x + w + dx, y + dy), (x + w, y)], mix(co, WHITE, 0.33), close=1
    )
    fig.path(
        [(x + w, y), (x + w + dx, y + dy), (x + w + dx, y + h + dy), (x + w, y + h)],
        mix(co, INK, 0.25),
        close=1,
    )
    fig.box(x, y, w, h, co, r)


def render_lora(mode="editorial", palette=None):
    """Follow a vector through a frozen square matrix and a rank-two adapter."""
    fig = Figure(f"lora_{mode}", 425, mode)
    base = "#256ABC"
    vio = "#6445CB"
    coral = "#D14C26"
    if palette:
        p = PALETTES[palette]
        base, vio, coral = p["a1"], p["a3"], p["a2"]
    # Two projections share a single input.
    mid = 204
    top = 93
    bot = 297
    for yy, co in [(top, base), (bot, vio)]:
        fig.arrow(
            [(92, mid), (166, mid, 108, yy, 206, yy), (396 if yy == top else 234, yy)], co, 4, 15
        )
    fig.arrow([(581, top), (757, top), (846, top, 790, mid, 871, mid)], base, 4, 15)
    fig.arrow([(754, bot), (829, bot, 814, mid + 26, 876, mid + 14)], coral, 4, 15)
    # Texture only, not measured weights. Keep it stable across style changes.
    rng = random.Random(38)
    for j in range(8):
        for i in reversed(range(8)):
            x = 415 + i * 20.2
            y = 24 + j * 18.5
            tile(
                fig,
                x,
                y,
                18.8,
                17.2,
                mix(mix(base, WHITE, 0.73), base, rng.random() ** 1.1),
                6,
                -5,
                1,
            )
    frost(fig, 232, 55, 16, base)
    fig.text(261, 56, "Frozen", 25, "bold", base, "l")
    fig.formula(
        667,
        54,
        [("W", "variable", 34, base), ("0", "math", 20, base, 9), (" x", "italic", 31, base)],
    )
    fig.text(496, 194, "d × d", 23, "italic", SLATE)

    # Mirror the same bundle of curves around the bottleneck.
    def arc(t):
        return bot + (t - 4) * 20, bot + (t - 4) * 5.6

    for flip, pal in [
        (False, [mix(vio, WHITE, 0.55), vio]),
        (True, [mix(coral, "#FFD389", 0.78), coral]),
    ]:

        def X(u, flip=flip):
            return 990 - u if flip else u

        for i in range(8):
            y, yf = arc(i)
            ye, yfe = arc(i + 1)
            fig.path(
                [
                    (X(251), y),
                    (X(334), y, X(380), yf, X(455), yf),
                    (X(455), yfe),
                    (X(380), yfe, X(334), ye, X(251), ye),
                ],
                mix(*pal, i / 7),
                WHITE,
                1.05,
                1,
            )
            fig.circle(X(244), y + 10, 6.8, mix(*pal, 0.25 + 0.75 * i / 7), WHITE, 1.2)
        left, right = sorted([X(277), X(355)])
        fig.arrow([(left, bot), (right, bot)], WHITE, 3.2, 13)
        if not flip:
            fig.arrow([(455, bot), (474, bot)], vio, 2.8, 10)
        else:
            fig.arrow([(513, bot), (535, bot)], coral, 2.8, 10)
        fig.formula(
            X(307),
            187,
            [
                ("B" if flip else "A", "variable", 35, coral if flip else vio),
                ("   ", "body", 18),
                ("r → d" if flip else "d → r", "math", 24, INK),
            ],
        )
    for j, color in enumerate(["#FEBE3F", "#F89A2C"]):
        tile(fig, 478, bot - 28 + 30 * j, 29, 26, color, 5, -4)
    fig.formula(495, 246, [("rank ", "medium", 21, "#955109"), ("r", "variable", 26, "#955109")])
    fig.text(495, 371, "Trainable adapter", 24, "bold")
    for x, pal in [
        (35, [mix(base, WHITE, 0.6), base]),
        (935, [mix("#007E82", WHITE, 0.5), "#007E82"]),
    ]:
        for j, v in enumerate([0.38, 0.72, 0.1, 0.88, 0.32, 0.55, 0.96, 0.24]):
            tile(fig, x, mid - 98 + 25 * j, 27, 23, mix(*pal, v), 6, -5)
        fig.text(x + 16, mid - 132, "x" if x == 35 else "h", 36, "variable")
    fig.circle(92, mid, 5.4, INK)
    fig.line([(69, mid), (92, mid)], INK, 3)
    fig.plus(889, mid, 18)
    fig.arrow([(907, mid), (931, mid)], INK, 3, 10)
    fig.text(806, 312, "×", 26, "math", coral)
    fig.text(829, 299, "α", 23, "variable", coral)
    fig.line([(815, 312), (843, 312)], coral, 1.65)
    fig.text(829, 326, "r", 23, "variable", coral)
    return fig.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["editorial", "sketch", "both"], default="both")
    parser.add_argument(
        "--palette", choices=sorted(PALETTES), help="Override the example's custom colors."
    )

    args = parser.parse_args()
    for mode in ["editorial", "sketch"] if args.mode == "both" else [args.mode]:
        render_lora(mode, args.palette)


if __name__ == "__main__":
    main()
