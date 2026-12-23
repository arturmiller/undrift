"""Shared figure: path from above and position error over time."""

import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
TRUTH, COLORS, SHADE = "#191919", ["#257de0", "#f47230", "#00b894"], "#f1f1f1"


def rms(track, truth, after=20.0):
    e = np.linalg.norm(track.position - truth.position, axis=1)[truth.t > after]
    return float(np.sqrt(np.mean(e**2)))


def figure(truth, tracks, fixes, no_gps, title, path, legend=(0.55, 0.5)):
    """``tracks`` maps labels to tracks, ``no_gps`` is the (start, end) without GPS."""
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
    fig, (top, err) = plt.subplots(
        2, 1, figsize=(7, 8.2), height_ratios=[2.1, 1], layout="constrained"
    )
    fig.suptitle(title, x=0.02, ha="left", fontsize=13, fontweight="bold")
    top.plot(*fixes.T[:2], "o", ms=3.5, color="#b5b5b5", mew=0, label="GPS readings")
    top.plot(*truth.position.T[:2], color=TRUTH, lw=4, alpha=0.25, label="True path")
    for (name, track), color in zip(tracks.items(), COLORS, strict=False):
        label = f"{name} ({rms(track, truth):.2f} m RMS)"
        top.plot(*track.position.T[:2], color=color, lw=1.8, label=label)
        e = np.linalg.norm(track.position - truth.position, axis=1)
        err.plot(truth.t, e, color=color, lw=1.8, label=name)
    top.set(aspect="equal", xlabel="East (m)", ylabel="North (m)")
    err.set(xlabel="Time (s)", ylabel="Position error (m)", xlim=(0, truth.t[-1]))
    err.set_ylim(0, None)
    err.axvspan(*no_gps, color=SHADE, zorder=0)
    err.text(np.mean(no_gps), 0.97, "no GPS", transform=err.get_xaxis_transform(),
             ha="center", va="top", color=MUTED)  # fmt: skip
    for ax in (top, err):
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=MUTED, length=0)
    top.legend(frameon=False, loc="center", bbox_to_anchor=legend)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}")
