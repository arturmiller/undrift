"""The example of the paper: a rover loses GPS, and a sensor of one's own helps.

Runs the code blocks of paper.md as they are printed there, on simulated drives, and draws
the figure. Reproduces every number about the example.

Run with: uv run papers/joss/example.py [number of drives]    takes 5 to 10 minutes
"""

import re
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from undrift import sim

HERE = Path(__file__).parent
OUTAGE = (70, 110)  # seconds without GPS
TIMES = np.arange(20.0, 179.0, 0.5)
RATES = {"/fix": 1, "/odom": 20, "/beacon": 1}
INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#2a78d6", "#eb6834"


def blocks() -> list[str]:
    """The Python code in the paper."""
    return re.findall(r"```python\n(.*?)```", (HERE / "paper.md").read_text(), re.S)


def drive(seed=0, duration=180.0):
    """The same drive without and with the beacon: truth, both tracks, and the robot."""
    truth = sim.rover_drive(duration)
    describe, extend = blocks()
    names = {}
    exec(describe, names)  # the robot
    exec(extend, names)  # its new sensor
    messages = sim.record(
        names["rover"],
        truth,
        RATES,
        seed,
        available={"/fix": lambda t, x: not OUTAGE[0] < t < OUTAGE[1]},
    )
    start, tracks = sim.uncertain_start(truth, seed), []
    names = {}
    for block in (describe, extend):
        exec(block, names)
        known = [m for m in messages if m.topic in {*names["rover"].imus, *names["rover"].sensors}]
        tracks.append(names["rover"].run(known, start))
    return truth, tracks, names["rover"]


def errors(seed) -> np.ndarray:
    """Position errors at the times in TIMES, without and with the beacon."""
    truth, tracks, _ = drive(seed)
    return np.array([np.interp(TIMES, t.t, sim.position_error(t, truth)) for t in tracks])


def figure(rms, path):
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": MUTED})
    fig, axes = plt.subplots(figsize=(6.2, 2.3), layout="constrained")
    names = ("IMU, GPS, wheels", "the same and the distance to a beacon")
    for error, color, label in zip(rms, (ORANGE, BLUE), names, strict=True):
        axes.plot(TIMES, error, color=color, lw=1.8, label=label)
    axes.axvspan(*OUTAGE, color="#f1f1f1", zorder=0)
    axes.text(np.mean(OUTAGE), 0.95, "no GPS", transform=axes.get_xaxis_transform(),
              ha="center", va="top", color=MUTED)  # fmt: skip
    axes.set(xlabel="Time (s)", ylabel="Error (m)", xlim=(TIMES[0], TIMES[-1]))
    axes.set_ylim(0, None)
    axes.grid(color=GRID, lw=0.8)
    axes.set_axisbelow(True)
    axes.spines[:].set_visible(False)
    axes.tick_params(colors=MUTED, length=0)
    fig.legend(frameon=False, loc="outside upper left", ncols=2)
    fig.savefig(path, dpi=300)


if __name__ == "__main__":
    drives = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    with Pool() as pool:
        rms = np.sqrt(np.mean(np.square(pool.map(errors, range(drives))), axis=0))
    figure(rms, HERE / "example.png")
    without, with_beacon = rms[:, TIMES == OUTAGE[1]].ravel()
    print(f"After 40 s without GPS, RMS over {drives} drives:")
    print(f"without the beacon {without:.2f} m, with it {with_beacon:.2f} m")
