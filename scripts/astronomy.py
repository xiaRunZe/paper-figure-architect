"""Vector illustrations for the two astronomy preference examples."""

from math import cos, pi, sin

from vector_figure import WHITE

NAVY = "#222D49"


def star(fig, x, y, r, co="#FFCA4E"):
    a = []
    for i in range(8):
        z = r if i % 2 == 0 else r * 0.31
        a.append((x + 0.83 * z * cos(pi * i / 4), y + z * sin(pi * i / 4)))
    fig.path(a, co, NAVY, 1.7, 1)


def telescope(fig, x, y):
    c = fig.canvas
    c.saveState()
    c.translate(x, y)
    fig.oval(0, 125, 90, 8, "#E2E6F3")
    fig.line([(-36, 75), (4, 85), (38, 75)], NAVY, 4)
    for dx in [0, -64, 64]:
        fig.line([(0, 0), (dx, 120 if dx else 104)], NAVY, 13)
        fig.line([(0, 0), (dx * 0.94, 111 if dx else 96)], "#E8A459" if dx else "#8079B9", 7)
        fig.line([(dx * 0.69, 78), (dx * 0.76, 85)], NAVY, 9)
    fig.box(-13, -43, 26, 49, "#445481", 6, NAVY, 3)
    fig.circle(0, 0, 15, "#7D87CA", NAVY, 3)
    fig.circle(0, 0, 5, "#FFF2C5", NAVY, 2)
    c.translate(0, -46)
    c.rotate(-25)
    fig.box(-101, -8, 38, 16, "#A9BCE9", 3, NAVY, 3)
    fig.box(-107, -12, 12, 24, NAVY, 3, NAVY, 2)
    fig.box(-76, -17, 54, 34, "#FFBF53", 3, NAVY, 3)
    fig.path([(-50, -22), (74, -37), (74, 37), (-50, 22)], "#778DE0", NAVY, 3.5, 1)
    fig.path([(-48, 10), (74, 21), (74, 35), (-48, 20)], "#5358A6", close=1)
    fig.line([(-37, -13), (55, -23)], "#CED7FF", 5)
    fig.line([(-36, -6), (12, -11)], "#AEB9FC", 2)
    fig.box(-54, -24, 13, 48, "#FBDB7C", 3, NAVY, 3)
    fig.box(56, -40, 19, 80, "#FCC860", 4, NAVY, 3)
    fig.oval(76, 0, 16, 40, "#F2F5FF", NAVY, 3)
    fig.oval(77, 0, 12, 33, "#6DC5E5", NAVY, 2.4)
    fig.line([(74, 19), (69, 4, 71, -15, 77, -24)], WHITE, 4)
    for j in range(4):
        fig.line([(-70 + j * 5, -14), (-70 + j * 5, 14)], NAVY, 1)
    c.restoreState()


def planet(fig, x, y, sat):
    c = fig.canvas
    c.saveState()
    c.translate(x, y)
    c.rotate(-18 if sat else 16)
    r = 56 if sat else 49
    if sat:
        fig.oval(0, 0, 91, 19, "#9480CF", NAVY, 3)
    fig.circle(0, 0, r, "#FFD370" if sat else "#F8865E")
    c.saveState()
    p = c.beginPath()
    p.circle(0, 0, r - 0.6)
    c.clipPath(p, stroke=0, fill=0)
    if sat:
        for yy, ww, cl in [
            (-49, 12, "#FFF1BF"),
            (-35, 6, "#E99547"),
            (-22, 10, "#FFAE58"),
            (-12, 3, "#FFF0B5"),
            (11, 11, "#FAA74C"),
            (27, 6, "#FFF2BD"),
            (37, 8, "#EC914D"),
            (43, 2, "#FFBE69"),
        ]:
            fig.line([(-61, yy), (-41, yy + 10, 43, yy + 8, 61, yy)], cl, ww)
    else:
        for u, v, rb in [
            (-36, -13, 9),
            (-12, -27, 5),
            (-10, 16, 11),
            (22, -17, 7),
            (23, 30, 6),
            (7, -9, 3),
            (-31, 4, 5),
            (-17, 33, 3),
            (12, 17, 2),
            (37, 0, 5),
        ]:
            fig.oval(u, v, rb * 0.97, rb, "#FFC38B")
            fig.oval(u - 0.7, v - 1.7, rb, rb, "#D25044")
            fig.oval(u + 1, v - 0.1, rb * 0.76, rb * 0.68, "#E56C4E")
        fig.line([(-48, -24), (-20, -34, -6, -60, 35, -44)], "#FFB088", 9)
    c.setFillAlpha(0.16)
    fig.path(
        [(-50, 39), (25, 47, 51, -6, 22, -60), (70, -55), (76, 79), (-39, 78)], "#6C2153", close=1
    )
    c.restoreState()
    fig.circle(0, 0, r, None, NAVY, 3.1)
    if sat:
        fig.path(
            [(-90, -2), (-92, 27, 93, 26, 90, -2), (84, 2), (52, 15, -57, 13, -84, 2)],
            "#AB95E1",
            NAVY,
            2.5,
            1,
        )
        fig.line([(-83, 5), (-56, 20, 61, 19, 82, 5)], "#F4DEFF", 2)
    fig.line(
        [(-r * 0.73, -r * 0.4), (-r * 0.64, -r * 0.59, -r * 0.5, -r * 0.72, -r * 0.31, -r * 0.77)],
        "#FFF6D7",
        4.4,
    )
    c.restoreState()
