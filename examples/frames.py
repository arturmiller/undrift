"""Draw the coordinate systems of undrift, for docs/coordinate_systems.md.

    uv run examples/frames.py

The axes are turned with undrift's own functions, so the pictures show what the code does.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Polygon

from undrift import LocalFrame
from undrift.state import rotation_from_rpy

INK, MUTED = "#191919", "#666666"
BODY, WATER = "#f2c230", "#257de0"
AXES = ["#d0312d", "#00936f", "#257de0"]  # x, y, z
NAMES = "xyz"


class View:
    """Draws in 3D, seen from far away in the direction ``azimuth`` and ``elevation``."""

    def __init__(self, ax, azimuth, elevation):
        a, e = np.radians([azimuth, elevation])
        right = [-np.sin(a), np.cos(a), 0]
        up = [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)]
        self.ax, self.onto = ax, np.array([right, up])
        self.towards = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
        ax.set_aspect("equal", adjustable="datalim")
        ax.margins(0.08)
        ax.axis("off")

    def flat(self, points):
        return np.asarray(points, dtype=float) @ self.onto.T

    def line(self, points, **style):
        self.ax.plot(*self.flat(points).T, **{"color": MUTED, "lw": 1, **style})

    def text(self, point, text, move=(0, 0), **style):
        style = {"color": INK, "ha": "center", "va": "center", "fontsize": 10, **style}
        at = self.flat(point)
        self.ax.annotate(
            text, at, xytext=move, textcoords="offset points", annotation_clip=False, **style
        )
        self.ax.plot(*at, alpha=0)  # so that the limits include it

    def arrow(self, start, end, color=MUTED, lw=1.8, **style):
        start, end = self.flat([start, end])
        arrow = {"arrowstyle": "-|>", "color": color, "lw": lw, "shrinkA": 0, "shrinkB": 0}
        self.ax.annotate("", end, start, arrowprops={**arrow, **style})
        self.ax.plot(*np.array([start, end]).T, alpha=0)  # so that the limits include it

    def axes(self, origin, C, length, index="", names=NAMES, gap=0.16):
        """``C`` turns a vector from these axes into those of the picture."""
        for axis, name, color in zip(C.T, names, AXES, strict=True):
            end = origin + length * axis
            self.arrow(origin, end, color)
            label = f"${name}_{{{index}}}$" if index else name
            self.text(end + gap * axis, label, color=color, fontsize=11)
        self.ax.plot(*self.flat(origin), "o", color=INK, ms=4, zorder=5)

    def box(self, center, C, size, color=BODY):
        """A box, with only the sides that face the viewer."""
        for i in range(3):
            for sign in (-1, 1):
                if sign * C[:, i] @ self.towards <= 0:
                    continue
                j, k = (n for n in range(3) if n != i)
                corners = np.zeros((4, 3))
                corners[:, i] = sign
                corners[:, j], corners[:, k] = [-1, 1, 1, -1], [-1, -1, 1, 1]
                corners = center + (corners * np.array(size) / 2) @ C.T
                self.ax.add_patch(Polygon(self.flat(corners), fc=color, ec=INK, lw=0.7, alpha=0.45))


def turn(view, C, axis, radius=0.55, at=0.0, color=INK):
    """A round arrow around one axis, in the positive direction (right-hand rule)."""
    j, k = (axis + 1) % 3, (axis + 2) % 3
    angle = np.radians(np.linspace(20, 290, 60))
    points = np.zeros((60, 3))
    points[:, axis], points[:, j], points[:, k] = at, np.cos(angle), np.sin(angle)
    points[:, [j, k]] *= radius
    points = points @ C.T
    view.line(points[:-2], color=color, lw=1.6)
    view.arrow(points[-6], points[-1], color, lw=1.6)


def earth(ax):
    lat, lon = 40.0, 30.0
    view = View(ax, azimuth=15, elevation=18)
    ax.add_patch(plt.Circle((0, 0), 1, fc="#eef4fb", ec=MUTED, lw=1))
    for circle in ("equator", "meridian"):
        a = np.linspace(-np.pi, np.pi, 400)
        zero = np.zeros_like(a)
        points = {
            "equator": np.c_[np.cos(a), np.sin(a), zero],
            "meridian": np.c_[np.cos(a), zero, np.sin(a)],
        }[circle]
        if circle == "meridian":
            points = points[np.abs(a) <= np.pi / 2]
        points[points @ view.towards < 0] = np.nan
        view.line(points, lw=0.9, color="#9aa7b5")
    view.axes(np.zeros(3), np.eye(3), 1.45, "e", gap=0.12)
    frame = LocalFrame(lat, lon)
    point = frame._ecef / np.linalg.norm(frame._ecef)
    C_ew = frame._axes.T  # its columns are east, north and up
    east, north, _ = C_ew.T
    corners = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    tangent = [point + 0.3 * (a * east + b * north) for a, b in corners]
    ax.add_patch(Polygon(view.flat(tangent), fc="white", ec=MUTED, lw=0.8, alpha=0.8, zorder=2))
    view.axes(point, C_ew, 0.5, "w", gap=0.1)
    view.text(point, "zero point", move=(2, -16), color=MUTED, fontsize=9)
    ax.set_title("Earth and world", loc="left", fontweight="bold", fontsize=11)


def robot(ax):
    view = View(ax, azimuth=-62, elevation=22)
    C_wb = rotation_from_rpy(0, 0, np.radians(35))
    C_bs = rotation_from_rpy(np.pi, 0, 0)  # upside down
    p_w, r_b = np.array([3.0, 1.6, 1.5]), np.array([0.55, 0.0, -0.75])
    ground = [(-0.4, -0.7, 0), (5.2, -0.7, 0), (5.2, 3.4, 0), (-0.4, 3.4, 0)]
    ax.add_patch(Polygon(view.flat(ground), fc="#f4f4f4", ec="none", zorder=0))
    view.axes(np.zeros(3), np.eye(3), 1.1, "w")
    sensor = p_w + C_wb @ r_b
    view.box(p_w + C_wb @ [0, 0, -0.05], C_wb, (2.0, 0.9, 0.6))
    view.box(sensor, C_wb @ C_bs, (0.3, 0.3, 0.3), "#8fa3b8")
    view.arrow(np.zeros(3), p_w, lw=1.3, linestyle="--")
    view.text(p_w / 2, r"$\mathbf{p}_w$", move=(-4, 11))
    view.arrow(p_w, sensor, lw=1.3, linestyle="--")
    view.text((p_w + sensor) / 2, r"$\mathbf{r}_b$", move=(-9, -3))
    view.axes(p_w, C_wb, 1.75, "b")
    view.axes(sensor, C_wb @ C_bs, 0.95, "s")
    view.text(p_w, "base_link", move=(-34, 8), color=MUTED, fontsize=9)
    ax.set_title("World, robot and sensor", loc="left", fontweight="bold", fontsize=11)


def angle(ax, axis, title, text):
    view = View(ax, azimuth=-55, elevation=24)
    rpy = np.zeros(3)
    rpy[axis] = np.radians(20)
    view.box(np.zeros(3), np.eye(3), (2.0, 0.9, 0.5), "#dddddd")
    C = rotation_from_rpy(*rpy)
    view.box(np.zeros(3), C, (2.0, 0.9, 0.5))
    view.axes(np.zeros(3), C, 1.7, "b")
    turn(view, C, axis, radius=0.32, at=1.35)
    ax.set_title(title, loc="left", fontweight="bold", fontsize=11)
    ax.text(0.5, -0.02, text, transform=ax.transAxes, ha="center", va="top", color=MUTED)


def heading(ax, yaw_deg=30):
    """From above: yaw against the course on a compass."""
    view = View(ax, azimuth=-90, elevation=90)
    C = rotation_from_rpy(0, 0, np.radians(yaw_deg))
    view.arrow((0, 0, 0), (1.7, 0, 0), AXES[0])
    view.arrow((0, 0, 0), (0, 1.7, 0), AXES[1])
    view.text((1.7, 0, 0), "east, $x_w$", move=(0, -12), color=AXES[0])
    view.text((0, 1.7, 0), "north, $y_w$", move=(0, 9), color=AXES[1])
    view.arrow((0, 0, 0), C @ (1.75, 0, 0), INK)
    view.text(C @ (1.75, 0, 0), "forward, $x_b$", move=(0, 11))
    for start, end, radius in ((0, yaw_deg, 1.15), (90, yaw_deg, 0.75)):
        a = np.radians(np.linspace(start, end, 40))
        points = radius * np.c_[np.cos(a), np.sin(a), 0 * a]
        view.line(points[:-2], color=INK, lw=1.4)
        view.arrow(points[-5], points[-1], INK, lw=1.4)
    view.text((1.15, 0.3, 0), "yaw 30°", move=(28, 0), fontsize=9)
    view.text((0.38, 0.65, 0), "compass 60°", move=(22, 12), fontsize=9)
    ax.set_title("Yaw is not a compass course", loc="left", fontweight="bold", fontsize=11)


def main():
    plt.rcParams.update({"font.size": 10, "text.color": INK, "mathtext.fontset": "dejavusans"})
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 4.6), width_ratios=[1, 1.5], layout="constrained"
    )
    earth(left)
    robot(right)
    fig.savefig("docs/frames.png", dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(9, 7), layout="constrained")
    angle(axes[0, 0], 0, "Roll", "positive: leans to the right")
    angle(axes[0, 1], 1, "Pitch", "positive: nose down")
    angle(axes[1, 0], 2, "Yaw", "positive: turns to the left")
    heading(axes[1, 1])
    fig.savefig("docs/angles.png", dpi=150)
    print("Saved docs/frames.png and docs/angles.png")


if __name__ == "__main__":
    main()
