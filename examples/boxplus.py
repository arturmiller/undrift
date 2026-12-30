"""Draw what box plus and box minus are good for, for tutorials/3-filter.md.

uv run examples/boxplus.py
"""

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

INK, MUTED = "#191919", "#666666"
FILTER, ROBOT, OPERATORS = "#d6e6fa", "#faeab8", "#cdeee3"
FILTERS = ["EKF", "UKF", "Particles"]
ROBOTS = {
    "Rover": "wheels, GPS",
    "Underwater vehicle": "DVL, depth, GPS",
    "Phone": "camera, compass, GPS",
}
ROWS = [2.0, 1.0, 0.0]
LEFT, MIDDLE, RIGHT = 0.0, 2.05, 4.1
WIDE, NARROW, HIGH = 1.75, 1.1, 0.62


def box(ax, x, y, width, height, color, text, below=""):
    corner = (x - width / 2, y - height / 2)
    style = "round,pad=0,rounding_size=0.08"
    ax.add_patch(FancyBboxPatch(corner, width, height, style, fc=color, ec=INK, lw=0.8, zorder=2))
    ax.text(x, y + (0.11 if below else 0), text, ha="center", va="center", zorder=3)
    if below:
        ax.text(x, y - 0.15, below, ha="center", va="center", color=MUTED, fontsize=8, zorder=3)


def draw(ax, title, result):
    for y, name in zip(ROWS, FILTERS, strict=True):
        box(ax, LEFT, y, NARROW, HIGH, FILTER, name)
    for y, (name, sensors) in zip(ROWS, ROBOTS.items(), strict=True):
        box(ax, RIGHT, y, WIDE, HIGH, ROBOT, name, sensors)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    ax.text(MIDDLE, -0.72, result, ha="center", va="center")
    ax.set(xlim=(-0.65, 5.05), ylim=(-0.95, 2.4), aspect="equal")
    ax.axis("off")


def line(ax, start, end):
    ax.plot(*zip(start, end, strict=True), color=MUTED, lw=1.2, zorder=1)


def main():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "mathtext.fontset": "dejavusans"})
    fig, (without, using) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    from_filter, to_robot = LEFT + NARROW / 2, RIGHT - WIDE / 2

    draw(
        without, r"Without $\boxplus$ and $\boxminus$", "3 filters × 3 robots = 9 versions to write"
    )
    for y in ROWS:
        for y_robot in ROWS:
            line(without, (from_filter, y), (to_robot, y_robot))

    draw(
        using, r"With $\boxplus$ and $\boxminus$", r"3 filters, and $\boxplus$ and $\boxminus$ once"
    )
    for y in ROWS:
        line(using, (from_filter, y), (MIDDLE, 1.0))
        line(using, (MIDDLE, 1.0), (to_robot, y))
    box(using, MIDDLE, 1.0, 1.0, 0.8, OPERATORS, "")
    using.text(
        MIDDLE, 1.0, r"$\boxplus$  $\boxminus$", ha="center", va="center", fontsize=17, zorder=3
    )

    fig.savefig("docs/boxplus.png", dpi=150, bbox_inches="tight")
    print("Saved docs/boxplus.png")


if __name__ == "__main__":
    main()
