"""DPO with one shared prompt, two responses and an illustrative update."""

from math import exp, log

from astronomy import planet, star, telescope
from diagram_parts import (
    BLUE,
    HAIR,
    feed_forward,
    frost,
    matrix,
)
from vector_figure import INK, SLATE, WHITE, Figure, mix

NAVY = "#252E4E"
GREEN = "#00725D"
RED = "#B33A33"
PURPLE = "#6140AC"


def dpo(output_dir=None):
    f = Figure("dpo_framework", 610, "sketch")
    policy = (0.60, 0.10)
    reference = (0.30, 0.20)
    beta = 1.0
    rewards = [beta * log(p / q) for p, q in zip(policy, reference)]
    delta = rewards[0] - rewards[1]
    probability = 1 / (1 + exp(-delta))
    loss = -log(probability)

    _pair_and_scores(f, policy, reference)
    _rewards(f, beta, rewards, delta)
    _preference(f, delta, probability)
    _policy_update(f, loss)
    return f.save(output_dir)


def _pair_and_scores(f, policy, reference):
    # One preference pair; each model scores both completions.
    def draw_icon(draw, x, y, scale, *args):
        f.canvas.saveState()
        f.canvas.translate(x, y)
        f.canvas.scale(scale, scale)
        draw(f, 0, 0, *args)
        f.canvas.restoreState()

    draw_icon(telescope, 117, 144, 0.68)
    for s in [(61, 55, 10), (133, 41, 7), (68, 185, 6), (306, 115, 6), (192, 55, 6), (327, 254, 7)]:
        star(f, *s)
    for point in [(94, 46), (156, 65), (69, 98), (183, 203), (191, 244), (302, 26), (187, 47)]:
        f.circle(*point, 2.2, PURPLE)
    f.text(120, 254, "Which planet", 21, "bold", NAVY)
    f.text(120, 278, "has rings?", 21, "bold", NAVY)
    f.arrow([(181, 108), (198, 93, 195, 49, 223, 43)], NAVY, 2, 10, [4, 5])
    f.arrow([(181, 108), (211, 117, 191, 208, 223, 208)], NAVY, 2, 10, [4, 5])
    draw_icon(planet, 268, 78, 0.61, True)
    draw_icon(planet, 265, 210, 0.66, False)
    for win, cy, name, tag, color in [
        (True, 78, "Saturn", "Winner", GREEN),
        (False, 210, "Mars", "Loser", RED),
    ]:
        f.text(372, cy - 12, name, 23, "bold", NAVY)
        f.path(
            [(323, cy + 5), (426, cy + 2), (427, cy + 31), (321, cy + 33)],
            mix(color, WHITE, 0.84),
            close=True,
        )
        f.formula(
            374,
            cy + 17,
            [
                (tag + " ", "bold", 17, color),
                ("y", "variable", 19, color),
                ("w" if win else "l", "italic", 17, color, 4),
            ],
        )
        f.line([(432, cy), (448, cy)], color, 2.5)
    f.line([(448, 78), (448, 210)], NAVY, 2.2)
    f.circle(448, 144, 4, NAVY)
    f.text(337, 144, "Response pair", 17, "medium", SLATE)
    for train, cy, co, dist in [(True, 84, PURPLE, policy), (False, 220, BLUE, reference)]:
        f.arrow([(451, 144), (478, 144, 453, cy, 492, cy)], NAVY, 2.3, 10)
        # Repeated language model layers, with a token strip and triangular self-attention.
        for d in (8, 4, 0):
            f.box(
                497 + d,
                cy - 48 - d,
                228,
                104,
                mix(co, WHITE, 0.93 if not d else 0.75),
                9,
                mix(co, WHITE, 0.35),
                1.6,
            )
        if train:
            f.text(610, cy - 27, "Trainable policy", 21, "bold", co)
        else:
            frost(f, 516, cy - 27, 10, co)
            f.text(621, cy - 27, "Frozen reference", 20, "bold", co)
        for j in range(4):
            f.box(513, cy - 4 + j * 13, 25, 10, [co, co, GREEN, RED][j], 2)
        f.arrow([(542, cy + 18), (562, cy + 18)], co, 2, 8)
        matrix(f, 566, cy - 5, 5, 5, 9.6, co, mask=True)
        f.arrow([(617, cy + 18), (638, cy + 18)], co, 2, 8)
        feed_forward(f, 674, cy + 18, 53, 46, co)
        f.arrow([(735, cy), (760, cy)], NAVY, 2, 9)
        f.formula(
            858,
            cy - 33,
            [
                ("π", "variable", 24, co),
                ("θ" if train else "ref", "italic", 17, co, 6),
                (" (y | x)", "italic", 21, co),
            ],
        )
        for j, (v, color) in enumerate(zip(dist, [GREEN, RED])):
            yy = cy + j * 36
            f.formula(
                777,
                yy,
                [("y", "variable", 22, color), ("w" if not j else "l", "italic", 17, color, 5)],
            )
            f.box(803, yy - 8, 92, 16, mix(color, WHITE, 0.88), 4)
            f.box(803, yy - 8, 92 * v, 16, color, 4)
            f.text(927, yy, f"{v:.2f}", 19, "bold", color)
        f.line([(952, cy - 4), (960, cy - 4), (960, cy + 40), (952, cy + 40)], SLATE, 1.9)
        f.line([(960, cy + 18), (978, cy + 18)], SLATE, 2.1)
    f.arrow(
        [(978, 102), (978, 293), (978, 301, 973, 304, 965, 304), (841, 304), (841, 328)],
        NAVY,
        2.5,
        11,
    )


def _rewards(f, beta, rewards, delta):
    # Read the lower row from the two distributions back to the policy.
    f.box(48, 324, 928, 271, "#F2F6FC", 20)
    f.text(832, 350, "Implicit rewards", 22, "bold", NAVY)
    f.text(755, 424, f"β = {beta:g}", 17, "math", SLATE)
    f.formula(
        761,
        398,
        [("r", "variable", 22, NAVY), ("(y)", "italic", 22, NAVY), (" = β log", "math", 21, NAVY)],
    )
    for is_policy, y in [(True, 381), (False, 414)]:
        f.formula(
            891,
            y,
            [
                ("π", "variable", 22, NAVY),
                ("θ" if is_policy else "ref", "italic", 17, NAVY, 5),
                (" (y | x)", "italic", 20, NAVY),
            ],
        )
    f.line([(828, 397), (952, 397)], NAVY, 1.6)
    # Diverging bars use a signed log-ratio scale.
    origin = 828
    f.line([(origin, 438), (origin, 526)], HAIR, 1.7)
    for j, (v, color) in enumerate(zip(rewards, [GREEN, RED])):
        target = origin + v * 96
        y = 459 + j * 44
        f.box(
            min(origin, target),
            y - 11,
            abs(target - origin),
            22,
            mix(color, WHITE, 0.42),
            2,
            color,
            1.5,
        )
        for k in range(7):
            left = min(origin, target) + 3 + k * 8
            f.line([(left, y + 8), (left + 6, y - 8)], color, 1)
        f.text(target + (39 if not j else -39), y, f"{v:+.3f}", 19, "bold", color)
    f.formula(
        826,
        558,
        [
            ("Δr", "variable", 22, PURPLE),
            (" = ", "math", 21),
            ("r", "variable", 21, GREEN),
            ("w", "italic", 17, GREEN, 6),
            (" − ", "math", 21),
            ("r", "variable", 21, RED),
            ("l", "italic", 17, RED, 6),
            (f" = {delta:.3f}", "math", 22, PURPLE),
        ],
    )
    f.arrow([(692, 468), (650, 468)], NAVY, 2.3, 11)


def _preference(f, delta, probability):
    # A scalar reward margin defines the model's preference probability.
    f.text(490, 350, "Preference probability", 22, "bold", NAVY)
    f.formula(
        491,
        388,
        [
            ("P", "variable", 23),
            (" (", "math", 21),
            ("y", "italic", 21),
            ("w", "italic", 17, INK, 6),
            (" ≻ ", "math", 21),
            ("y", "italic", 21),
            ("l", "italic", 17, INK, 6),
            (") = σ(", "math", 21),
            ("Δr", "variable", 22, PURPLE),
            (")", "math", 21),
        ],
    )
    left, base, width, height = 380, 547, 227, 126

    def point(z):
        return left + width * (z + 4) / 8, base - height / (1 + exp(-z))

    f.arrow([(left, base + 2), (left, 410)], SLATE, 1.9, 8)
    f.arrow([(left, base), (left + width + 12, base)], SLATE, 1.9, 8)
    f.text(366, base - height, "1", 17, "medium", SLATE)
    f.text(367, base, "0", 17, "medium", SLATE)
    f.line(
        [
            (left, base - height / 2),
            (left + width / 2, base - height / 2),
            (left + width / 2, base),
        ],
        HAIR,
        1.7,
        [4, 4],
    )
    f.text(left + width / 2, base + 19, "0", 17, "medium", SLATE)
    curve = [point(-4 + i * 0.1) for i in range(81)]
    f.line(curve, PURPLE, 4)
    px, py = point(delta)
    f.line([(left, py), (px, py), (px, base)], GREEN, 1.8, [4, 4])
    f.circle(px, py, 6.7, GREEN, WHITE, 2)
    f.text(418, py - 16, f"{probability:.2f}", 20, "bold", GREEN)
    f.text(px, base + 20, f"{delta:.3f}", 18, "bold", GREEN)
    f.text(623, base + 18, "Δr", 20, "variable", NAVY)
    f.arrow([(341, 468), (294, 468)], NAVY, 2.3, 11)


def _policy_update(f, loss):
    # Only the trainable model receives a parameter update.
    f.text(172, 350, "DPO loss", 22, "bold", NAVY)
    f.formula(
        170, 395, [("−log σ(", "math", 24), ("Δr", "variable", 24, PURPLE), (")", "math", 24)]
    )
    f.text(170, 438, f"{loss:.3f}", 36, "bold", PURPLE)
    f.arrow([(170, 464), (170, 486)], PURPLE, 2.7, 11)
    f.text(169, 513, "Update policy", 20, "bold", PURPLE)
    f.formula(
        170,
        554,
        [
            ("θ  ←  θ − η∇", "math", 23, PURPLE),
            ("θ", "italic", 17, PURPLE, 6),
            (" L", "variable", 25, PURPLE),
        ],
    )
    f.arrow(
        [
            (94, 513),
            (30, 513),
            (17, 513, 15, 507, 15, 498),
            (15, 30),
            (15, 19, 18, 13, 33, 13),
            (595, 13),
            (610, 13, 610, 14, 610, 26),
        ],
        PURPLE,
        2.7,
        10,
        [8, 6],
    )
