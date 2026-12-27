"""Draws docs/nclt.png. Run with: uv run examples/nclt/plot.py [day]"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nclt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from plotting import COLORS, GRID, INK, MUTED

day = sys.argv[1] if len(sys.argv) > 1 else "2012-09-28"
drive = nclt.load(nclt.download(day))
track = nclt.segway().run(drive.messages, drive.start)
fixes = [m for m in drive.messages if m.topic == "/fix"]
t, gps = np.array([m.t for m in fixes]), np.array([m.value for m in fixes])

plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
fig, (top, err) = plt.subplots(2, 1, figsize=(7, 6.8), height_ratios=[1.6, 1], layout="constrained")
title = f"Segway on the campus, {day}: position from above"
fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
top.plot(*gps.T[:2], "o", ms=2, color="#b5b5b5", mew=0, label="GPS readings")
top.plot(*drive.position_w.T[:2], color=INK, lw=4, alpha=0.25, label="Reference")
top.plot(*track.position_w.T[:2], color=COLORS[0], lw=1.2, label="undrift")
low, high = drive.position_w[:, :2].min(axis=0) - 40, drive.position_w[:, :2].max(axis=0) + 40
top.set(aspect="equal", xlabel="East (m)", ylabel="North (m)")
top.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
top.legend(frameon=False, loc="best", markerscale=3)

minutes = t / 60
err.plot(minutes, drive.error(t, gps), "o", ms=2, color="#b5b5b5", mew=0, label="GPS")
err.plot(
    track.t / 60, drive.error(track.t, track.position_w), color=COLORS[0], lw=1.2, label="undrift"
)
err.set(
    xlabel="Time (min)", ylabel="Horizontal error (m)", xlim=(0, track.t[-1] / 60), ylim=(0, 40)
)
for ax in (top, err):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=MUTED, length=0)
err.text(0.99, 0.97, f"GPS errors above 40 m not shown (largest {drive.error(t, gps).max():.0f} m)",
         transform=err.transAxes, ha="right", va="top", color=MUTED)  # fmt: skip
fig.savefig("docs/nclt.png", dpi=150)
