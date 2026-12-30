#!/usr/bin/env python3
"""Direct preference optimization: a pair of responses and their reward margin."""

import argparse
import sys
from math import pi
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from astronomy import planet, star, telescope
from figure_primitives import PALETTES  # noqa: E402
from vector_figure import SLATE, WHITE, Figure, mix  # noqa: E402

NAVY = "#222D49"


def render_dpo(mode="sketch", palette=None):
    """Compare two illustrative implicit rewards for the same astronomy question."""
    suffix = palette.split("_")[0] if palette else "teal"
    fig = Figure(f"dpo_{mode}_{suffix}", 424, mode)
    cold, hot = "#127965", "#BF4435"
    if palette:
        cold, hot = PALETTES[palette]["a1"], PALETTES[palette]["a2"]
    for a in [
        (42, 52, 11),
        (152, 56, 9),
        (203, 21, 5),
        (33, 275, 7),
        (205, 246, 12),
        (278, 186, 6),
        (431, 28, 9),
        (300, 334, 9),
        (454, 348, 6),
        (246, 373, 6),
        (56, 118, 5),
    ]:
        star(fig, *a)
    for a, b in [
        (108, 33),
        (30, 139),
        (74, 87),
        (142, 91),
        (240, 220),
        (319, 198),
        (348, 214),
        (415, 212),
        (398, 393),
        (65, 259),
        (177, 72),
        (276, 225),
        (274, 70),
        (284, 378),
        (135, 14),
    ]:
        fig.circle(a, b, 2.7, "#727FC4")
    telescope(fig, 117, 201)
    # prompt branches
    fig.arrow([(210, 148), (237, 124, 234, 72, 294, 66)], NAVY, 2.7, 14, [7, 7])
    fig.arrow([(210, 148), (275, 157, 213, 303, 307, 303)], NAVY, 2.7, 14, [7, 7])
    fig.circle(210, 148, 4.6, NAVY)
    planet(fig, 372, 107, True)
    planet(fig, 374, 305, False)
    fig.text(121, 360, "Which planet", 26, "bold", NAVY)
    fig.text(121, 391, "has rings?", 26, "bold", NAVY)
    for win, yy, answer, label in [
        (True, 110, "Saturn", "Preferred"),
        (False, 305, "Mars", "Rejected"),
    ]:
        co = cold if win else hot
        fl = mix(co, WHITE, 0.8) if palette else ("#BCEBCE" if win else "#FFDBCD")
        x = 495 if win else 488
        fig.path(
            [
                (x - 19, yy + 10),
                (x + 16, yy + 6, x + 70, yy + 6, x + 111, yy + 5),
                (x + 114, yy + 32),
                (x + 69, yy + 33, x + 25, yy + 29, x - 21, yy + 35),
            ],
            fl,
            close=1,
        )
        fig.text(x + 56, yy - 19, answer, 28, "bold", NAVY)
        fig.text(x + 48, yy + 20, label, 19.5, "bold", co)
        fig.circle(x - 13, yy - 20, 15, co)
        if win:
            fig.line([(x - 20, yy - 19), (x - 15, yy - 14), (x - 6, yy - 26)], WHITE, 3.3)
        else:
            for t in [-1, 1]:
                fig.line([(x - 19, yy - 20 - 6 * t), (x - 7, yy - 20 + 6 * t)], WHITE, 3.2)
    # reward comparison
    fig.formula(
        723,
        35,
        [("r", "variable", 27, NAVY), ("(y)", "italic", 25, NAVY), (" = β log", "math", 23, NAVY)],
    )
    for y, b in [(19, True), (51, False)]:
        fig.formula(
            871,
            y,
            [
                ("π", "italic", 26, NAVY),
                ("θ" if b else "ref", "italic", 17, NAVY, 7),
                (" (y | x)", "italic", 23, NAVY),
            ],
        )
    fig.line([(801, 35), (943, 35)], NAVY, 1.7)
    # Horizontal positions are illustrative scores on a common scale.
    rejected, zero, preferred = 650, 775, 947
    fig.line([(zero, 78), (zero, 340)], "#A5ACBE", 1.8, [5, 5])
    for x, y, co, fl in [
        (preferred, 110, cold, mix(cold, WHITE, 0.46) if palette else "#80D5B4"),
        (rejected, 305, hot, mix(hot, WHITE, 0.46) if palette else "#FF9883"),
    ]:
        left = min(x, zero)
        w = abs(x - zero)
        fig.path(
            [
                (left, y - 18),
                (left + w * 0.3, y - 21, left + w * 0.64, y - 16, left + w, y - 19),
                (left + w, y + 19),
                (left + w * 0.65, y + 21, left + w * 0.34, y + 16, left, y + 19),
            ],
            fl,
            co,
            2.5,
            1,
        )
        for i in range(int((w - 30) / 9)):
            X = left + 7 + i * 9
            fig.line([(X, y + 14), (X + 13, y - 14)], mix(co, WHITE, 0.36), 1.7)
        fig.line([(x, y + (19 if y < 200 else -19)), (x, 205)], co, 1.9, [5, 5])
        fig.circle(x, y, 5.5, co)
    fig.text(zero, 354, "0", 18, "medium", SLATE)
    fig.line([(rejected, 205), (preferred, 205)], NAVY, 2.3)
    for x, ang in [(rejected, pi), (preferred, 0)]:
        fig.head(x, 205, ang, NAVY, 13)
    fig.box(741, 174, 106, 66, WHITE, 7)
    fig.text(795, 189, "Margin", 21, "bold", NAVY)
    fig.text(795, 219, "Δr", 30, "variable", NAVY)
    fig.formula(
        797,
        391,
        [
            ("Loss  ", "bold", 23, NAVY),
            ("= −log σ(", "math", 24, NAVY),
            ("Δr", "variable", 26, NAVY),
            (")", "math", 24, NAVY),
        ],
    )
    return fig.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["editorial", "sketch", "both"], default="sketch")
    parser.add_argument(
        "--palette", choices=sorted(PALETTES), help="Override the example's custom colors."
    )

    args = parser.parse_args()
    for mode in ["editorial", "sketch"] if args.mode == "both" else [args.mode]:
        render_dpo(mode, args.palette)


if __name__ == "__main__":
    main()
