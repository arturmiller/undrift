"""The pictures of tutorials/8-pig.md.

Run with: uv run examples/pig_figures.py
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc, Circle, Polygon
from pig import PIPE_RADIUS, measure, pig, wheel
from plotting import COLORS, GRID, INK, MUTED, TRUTH

from undrift import sim

BLUE, ORANGE = COLORS[:2]
WALL, TOOL = "#b5b5b5", "#dfe8f2"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})


def save(fig, name):
    fig.savefig(f"docs/{name}.png", dpi=150, facecolor="white")
    print(f"Saved docs/{name}.png")


def tool():
    """The pig from the side, from behind, and in a bend from above."""
    fig, (side, behind, bend) = plt.subplots(
        1, 3, figsize=(11, 3.4), width_ratios=[1.75, 0.95, 1.25], layout="constrained"
    )
    R = PIPE_RADIUS
    side.set_title("From the side (tilt drawn too large)", loc="left")
    for y in (-R, R):
        side.plot([-0.75, 0.8], [y, y], color=WALL, lw=5, solid_capstyle="butt")
    c, s = np.cos(np.radians(-5)), np.sin(np.radians(-5))

    def turned(points):
        return np.asarray(points) @ np.array([[c, s], [-s, c]])

    body = [(-0.42, -0.06), (0.42, -0.06), (0.5, 0), (0.42, 0.06), (-0.42, 0.06)]
    side.add_patch(Polygon(turned(body), fc=TOOL, ec=INK, lw=1.2))
    for x in (-0.38, 0.36):
        middle = turned([(x, 0)])[0]
        side.plot([middle[0]] * 2, [-R + 0.01, R - 0.01], color=INK, lw=6, solid_capstyle="round")
    for up in (1, -1):
        hinge = turned([(0.16, 0.06 * up)])[0]
        rim = np.array([0.0, up * (R - 0.035)])
        side.plot(*np.transpose([hinge, rim]), color=BLUE, lw=3)
        side.add_patch(Circle(rim, 0.03, fc="white", ec=BLUE, lw=2.5, zorder=3))
    side.plot([-0.7, 0.78], [0, 0], color=MUTED, lw=1, ls=(0, (6, 4)))
    side.annotate("", turned([(0.76, 0)])[0], turned([(0.5, 0)])[0],
                  arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2})  # fmt: skip
    side.text(0.78, -0.115, "nose", color=INK, ha="right", va="top")
    side.text(-0.73, 0.02, "middle of\nthe pipe", color=MUTED, va="bottom", fontsize=9)
    side.annotate("wheel on a rod", (0.07, 0.115), (0.02, 0.3), ha="center",
                  arrowprops={"arrowstyle": "-", "color": MUTED})  # fmt: skip
    side.annotate("cup", (-0.37, -0.2), (-0.37, -0.32), ha="center",
                  arrowprops={"arrowstyle": "-", "color": MUTED})  # fmt: skip
    side.set(xlim=(-0.78, 0.84), ylim=(-0.36, 0.36))

    behind.set_title("From behind", loc="left")
    behind.add_patch(Circle((0, 0), R, fc="white", ec=WALL, lw=5))
    behind.add_patch(Circle((0, 0), 0.06, fc=TOOL, ec=INK, lw=1.2))
    for i in range(3):
        _, left, up = wheel(120 * i) / R
        behind.plot([-0.06 * left, -0.165 * left], [0.06 * up, 0.165 * up], color=BLUE, lw=3)
        spot = (-0.17 * left, 0.17 * up)
        behind.add_patch(Circle(spot, 0.022, fc="white", ec=BLUE, lw=2.5, zorder=3))
        shift = (0.055, -0.05) if i == 0 else (0, 0.055)
        behind.text(spot[0] + shift[0], spot[1] + shift[1], str(i + 1), ha="center", va="center")
    behind.add_patch(Arc((0, 0), 0.54, 0.54, theta1=35, theta2=145, color=ORANGE, lw=2))
    tip = 0.27 * np.array([np.cos(np.radians(35)), np.sin(np.radians(35))])
    behind.annotate("", tip + (0.012, -0.02), tip + (-0.008, 0.012),
                    arrowprops={"arrowstyle": "-|>", "color": ORANGE, "lw": 2})  # fmt: skip
    behind.text(0, 0.3, "once around in 100 m", ha="center", va="bottom")
    behind.set(xlim=(-0.34, 0.34), ylim=(-0.36, 0.36))

    bend.set_title("A bend from above", loc="left")
    angles = np.linspace(0, np.pi / 2, 100)
    for r, color, width in ((0.6, WALL, 5), (1.0, WALL, 5), (0.63, BLUE, 2), (0.97, BLUE, 2)):
        x = np.r_[-0.35, r * np.sin(angles), r]
        y = np.r_[1.0 - r, 1.0 - r * np.cos(angles), 1.3]
        bend.plot(x, y, color=color, lw=width, ls="-" if color == WALL else (0, (4, 2)))
    bend.annotate("outer wheel:\nlonger way", (0.69, 0.33), (1.0, 0.02), ha="center", va="bottom",
                  arrowprops={"arrowstyle": "-", "color": MUTED})  # fmt: skip
    bend.annotate("inner wheel:\nshorter way", (0.45, 0.56), (0.12, 0.85), ha="center",
                  arrowprops={"arrowstyle": "-", "color": MUTED})  # fmt: skip
    bend.set(xlim=(-0.38, 1.3), ylim=(-0.06, 1.34))
    for ax in (side, behind, bend):
        ax.set_aspect("equal", anchor="N")
        ax.axis("off")
    save(fig, "pig_tool")


def run():
    """The way from above, and the error over the distance."""
    truth = sim.pipeline_run()
    messages, start = measure(truth)
    tracks = {"Filter only": pig().run(messages, start), "Smoother": pig().smooth(messages, start)}
    way = np.cumsum(np.linalg.norm(truth.velocity_w, axis=1)) / sim.RATE
    fig, (top, err) = plt.subplots(
        2, 1, figsize=(7.5, 6.3), height_ratios=[1.25, 1], layout="constrained"
    )
    top.plot(*truth.position_w.T[:2], color=TRUTH, lw=5, alpha=0.25, label="Pipeline")
    for (name, track), color in zip(tracks.items(), (ORANGE, BLUE), strict=True):
        error = sim.position_error(track, truth)
        top.plot(*track.position_w.T[:2], color=color, lw=1.8, label=name)
        err.plot(way[truth.index(track.t)], error, color=color, lw=2, label=name)
        print(f"{name}: RMS {np.sqrt(np.mean(error**2)):.2f} m, largest {error.max():.2f} m")
    ends = truth.position_w[[0, -1], :2]
    top.plot(*ends.T, "o", ms=9, color=INK, mec="white", mew=2, label="GPS")
    top.set(aspect="equal", xlabel="East (m)", ylabel="North (m)")
    top.set_title("1 km of pipeline from above (simulated)", loc="left", fontweight="bold")
    err.set(xlabel="Distance in the pipe (m)", ylabel="Position error (m)", xlim=(0, 1000))
    err.set_ylim(0, None)
    for ax in (top, err):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
        ax.legend(frameon=False)
    save(fig, "pig")


if __name__ == "__main__":
    tool()
    run()
