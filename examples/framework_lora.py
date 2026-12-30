"""LoRA fine-tuning, zoomed projection and merged inference."""

from diagram_parts import (
    BLUE,
    GOLD,
    HAIR,
    RED,
    SKY,
    TEAL,
    VIOLET,
    adapter,
    feed_forward,
    frost,
    matrix,
    node,
    skip,
)
from vector_figure import INK, SLATE, WHITE, Figure


def lora(output_dir=None):
    f = Figure("lora_framework", 626, "editorial")
    _backbone(f)
    _trainable_projection(f)
    _inference(f)
    return f.save(output_dir)


def _backbone(f):
    # One repeated pre-norm block. Q and V have separate adapter parameters.
    for d, fill in [(12, "#D3DFEE"), (6, "#E3ECF7"), (0, "#F3F7FC")]:
        f.box(162 + d, 23 - d, 617, 250, fill, 12, "#B3C7DF", 1.3)
    f.text(182, 46, "Transformer block", 21, "bold", INK, "l")
    f.text(746, 46, "× N", 22, "bold", BLUE)
    frost(f, 452, 46, 10, BLUE)
    f.text(470, 46, "Frozen", 17, "medium", BLUE, "l")
    f.box(559, 37, 18, 18, "#EF7852", 4)
    f.text(586, 46, "LoRA", 17, "bold", RED, "l")
    f.text(78, 63, "Input tokens", 19, "bold")
    for j, word in enumerate(["The", "sky", "is"]):
        y = 119 + j * 39
        node(f, 37, y, 60, 30, word)
        f.arrow([(71, y), (92, y)], BLUE, 1.9, 8)
        matrix(f, 96, y - 14, 4, 3, 10, SKY, offset=j * 4)
    f.text(77, 247, "Embedding", 18, "medium", SLATE)
    y = 158
    f.arrow([(138, y), (200, y)], INK, 2.3, 9)
    node(f, 217, y, 32, 98, "Norm", BLUE, vertical=True)
    skip(f, 181, y, 550, 73)
    for i, (s, cy) in enumerate([("Q", 106), ("K", 158), ("V", 210)]):
        f.arrow([(233, y), (250, y, 241, cy, 263, cy), (271, cy)], INK, 2, 8)
        f.box(274, cy - 19, 101, 38, WHITE, 6, RED if i != 1 else HAIR, 1.6)
        f.formula(302, cy, [("W", "variable", 22, BLUE), (s, "italic", 17, BLUE, 5)])
        if i != 1:
            f.box(330, cy - 15, 41, 30, "#FFE5D7", 4)
            f.text(350, cy, "+ Δ", 18, "math_bold", RED)
        else:
            frost(f, 350, cy, 10, BLUE)
        f.arrow(
            [(376, cy), (391, cy, 390, cy * 0.56 + y * 0.44, 405, cy * 0.56 + y * 0.44)], INK, 2, 8
        )
    for j in [2, 1, 0]:
        f.box(409 + j * 5, 124 - j * 5, 66, 68, WHITE, 2, HAIR, 1)
        matrix(f, 411 + j * 5, 126 - j * 5, 5, 5, 12.6, TEAL, mask=True, offset=j)
    f.text(447, 219, "Attention", 17, "bold", TEAL)
    f.arrow([(485, y), (498, y)], INK, 2, 8)
    f.box(497, y - 39, 34, 78, "#D8E6F5", 5)
    f.formula(514, y, [("W", "variable", 18, BLUE), ("O", "italic", 17, BLUE, 4)])
    f.line([(531, y), (538, y)], INK)
    f.arrow([(562, y), (597, y)], INK, 2, 8)
    skip(f, 577, y, 748, 73)
    node(f, 615, y, 32, 98, "Norm", BLUE, vertical=True)
    f.arrow([(631, y), (653, y)], INK, 2, 8)
    feed_forward(f, 689, y, 57, 86, BLUE)
    f.text(690, 223, "FFN", 18, "bold", BLUE)
    f.arrow([(723, y), (736, y)], INK, 2, 7)
    f.arrow([(760, y), (808, y)], INK, 2.2, 10)
    node(f, 827, y, 36, 123, "LM head", BLUE, solid=True, vertical=True)
    f.arrow([(845, y), (866, y)], INK, 2, 8)
    f.text(916, 63, "Next token", 19, "bold")
    for i, (w, v) in enumerate([("blue", 0.91), ("gray", 0.43), ("clear", 0.28)]):
        y1 = 112 + i * 40
        f.text(910, y1, w, 17, "bold" if not i else "medium", TEAL if not i else SLATE, "r")
        f.box(919, y1 - 8, 66 * v, 16, TEAL if not i else "#B6CBDC", 3)
    f.arrow([(920, 212), (920, 235)], INK, 2, 9)
    node(f, 920, 255, 126, 36, "Token loss", RED)


def _trainable_projection(f):
    # Leader lines identify a magnified projection, not another forward operation.
    f.path([(275, 230), (374, 230), (596, 316), (12, 316)], "#FDF1EA", close=True)
    for a, b in [(275, 12), (374, 596)]:
        f.line([(a, 230), (b, 316)], "#DC9676", 1.5, [5, 5])
    f.box(11, 315, 586, 252, "#FFF9F4", 12)
    f.text(31, 339, "Inside each Q or V projection", 21, "bold", INK, "l")
    f.text(568, 339, "Training", 18, "bold", RED, "r")
    for x, s, co in [(32, "x", BLUE), (547, "h", TEAL)]:
        matrix(f, x + 5, 417, 1, 8, 10, co, depth=4)
        f.text(x + 11, 394, s, 25, "variable")
    f.line([(51, 457), (76, 457)])
    for cy, c in [(400, BLUE), (511, VIOLET)]:
        f.arrow(
            [(76, 457), (110, 457, 88, cy, 131, cy), (251 if cy == 400 else 138, cy)], c, 2.8, 11
        )
    f.circle(76, 457, 4, INK)
    matrix(f, 263, 365, 8, 8, 9, BLUE, depth=4)
    frost(f, 161, 381, 10, BLUE)
    f.text(178, 381, "Frozen", 17, "bold", BLUE, "l")
    f.formula(
        408,
        378,
        [("W", "variable", 26, BLUE), ("0", "math", 17, BLUE, 7), (" x", "italic", 23, BLUE)],
    )
    f.arrow([(341, 400), (436, 400), (487, 400, 469, 457, 504, 457)], BLUE, 2.8, 10)
    adapter(f, 152, 511, False, VIOLET)
    adapter(f, 445, 511, True, "#E66137")
    f.text(196, 461, "A", 25, "variable", VIOLET)
    f.text(400, 461, "B", 25, "variable", RED)
    f.arrow([(269, 511), (288, 511)], VIOLET, 2.1, 9)
    matrix(f, 291, 496, 1, 2, 15, GOLD, depth=3)
    f.text(298, 470, "rank r", 18, "bold", "#965512")
    f.arrow([(310, 511), (328, 511)], RED, 2.1, 8)
    f.arrow([(456, 511), (495, 511, 478, 483, 508, 468)], RED, 2.8, 10)
    f.text(504, 522, "× α/r", 20, "math_bold", RED)
    f.plus(518, 457, 13)
    f.arrow([(531, 457), (550, 457)], INK, 2, 8)
    # Loss gradient goes only to trainable A and B. A solid line is a forward path.
    dashed = [6, 5]
    f.line([(920, 274), (920, 294), (619, 294), (619, 599), (202, 599)], RED, 2.1, dashed)
    for x in [202, 395]:
        f.arrow([(x, 599), (x, 556)], RED, 2.1, 9, dashed)
    f.text(219, 579, "Update A and B", 18, "bold", RED, "l")
    f.text(597, 581, "Gradients", 17, "medium", RED, "r")


def _inference(f):
    # Merge the scaled low-rank update before serving.
    f.text(815, 340, "Merge for inference", 22, "bold", TEAL)
    matrix(f, 664, 390, 8, 8, 9, BLUE, depth=4)
    f.text(760, 426, "+", 28, "math_bold")
    f.text(791, 426, "α/r", 23, "italic", RED)
    matrix(f, 823, 390, 2, 8, 9, "#E66137", depth=4)
    f.text(865, 426, "×", 23, "math")
    matrix(f, 887, 417, 8, 2, 9, VIOLET, depth=4)
    for x, y, s, c in [(700, 372, "W", BLUE), (833, 372, "B", RED), (923, 396, "A", VIOLET)]:
        if s == "W":
            f.formula(x, y, [(s, "variable", 22, c), ("0", "math", 17, c, 5)])
        else:
            f.text(x, y, s, 23, "variable", c)
    f.arrow([(700, 468), (700, 483), (814, 483), (814, 505)], TEAL, 2.1, 9)
    f.line([(833, 468), (833, 483), (814, 483)], TEAL)
    f.line([(923, 441), (923, 483), (833, 483)], TEAL)
    matrix(f, 776, 514, 8, 8, 10, TEAL, depth=5, offset=7)
    f.text(687, 554, "x", 27, "variable")
    f.arrow([(705, 554), (768, 554)], INK)
    f.arrow([(866, 554), (934, 554)], INK)
    f.text(952, 554, "h", 26, "variable")
    f.text(817, 612, "Single projection", 18, "bold", TEAL)
