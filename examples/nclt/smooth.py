"""What smoothing brings on real drives.

Run with: uv run examples/nclt/smooth.py [day]    draws the error of one drive
          uv run examples/nclt/smooth.py table    all drives, 1.5 hours, 3 GB of memory
"""

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import nclt
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from plotting import COLORS, GRID, INK, MUTED, SHADE

DAYS = sorted([*nclt.LOOKED_AT, *nclt.UNTOUCHED, "2012-08-04", "2013-02-23"])


def row(day) -> str:
    drive, robot, cells = nclt.load(nclt.download(day)), nclt.segway(), [day]
    for run in (robot.run, robot.smooth):
        track = run(drive.messages, drive.start)
        error = drive.error(track.t, track.position_w)[track.t > 20]
        cells += [f"{nclt.rms(error):.1f} m", f"{nclt.consistency(track, drive):.1f}"]
    return "| " + " | ".join(cells) + " |"


def figure(day, path):
    drive, robot = nclt.load(nclt.download(day)), nclt.segway()
    t = np.array([m.t for m in drive.messages if m.topic == "/fix"])
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(figsize=(7, 3.4), layout="constrained")
    title = f"Segway on the campus, {day}: error of a real drive"
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
    for name, run, color in (
        ("Filter", robot.run, COLORS[1]),
        ("Smoothed", robot.smooth, COLORS[0]),
    ):
        track = run(drive.messages, drive.start)
        error = drive.error(track.t, track.position_w)
        label = f"{name} ({nclt.rms(error[track.t > 20]):.1f} m RMS)"
        axes.plot(track.t / 60, error, color=color, lw=1.4, label=label)
    for i in np.flatnonzero(np.diff(t) > 10):
        label = None if axes.patches else "No GPS"
        axes.axvspan(t[i] / 60, t[i + 1] / 60, color=SHADE, lw=0, zorder=0, label=label)
    axes.set(xlabel="Time (min)", ylabel="Horizontal error (m)", xlim=(0, track.t[-1] / 60))
    axes.set_ylim(0, None)
    axes.grid(color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.tick_params(colors=MUTED, length=0)
    fig.legend(frameon=False, loc="outside lower center", ncols=3)
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    logging.disable()
    if sys.argv[1:] == ["table"]:
        print("| Day | Filter | Consistency | Smoothed | Consistency |\n|---|---|---|---|---|")
        for day in DAYS:
            print(row(day), flush=True)
    else:
        figure(sys.argv[1] if len(sys.argv) > 1 else "2012-09-28", "docs/smooth.png")
