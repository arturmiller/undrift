"""A rover that does not know where it is or which way it looks.

Compares the filters on many drives and draws how the particles find the place.

Run with: uv run examples/lost.py [number of drives]    takes about 10 minutes for 24
"""

import logging
import sys
from concurrent.futures import ProcessPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
from plotting import COLORS, GRID, INK, MUTED

from undrift import GPS, IMU, Depth, NoSideSlip, Robot, Sensor, Start, Wheels, sim

BEACONS_W = np.array([[20.0, 5.0, 1.0], [-30.0, 60.0, 2.0], [40.0, 80.0, 1.0]])
RATES = {"/fix": 1, "/odom": 20, "/height": 1, "/beacon0": 1, "/beacon1": 1, "/beacon2": 1}


class Beacon(Sensor):
    """How far away it is."""

    dim = 1
    noise = 0.3

    @staticmethod
    def h(x, place_w=(0.0, 0.0, 0.0)):
        return np.linalg.norm(x.position_w() - place_w)


def rover(*others):
    known = (IMU("/imu", at=(0.4, 0.0, 0.3)), Wheels("/odom", at=(0, 0, 0)))
    return Robot(*known, NoSideSlip(at=(0, 0, 0)), *others)


with_gps = rover(GPS("/fix", at=(0.6, 0.0, 0.8)))
beacons = (Beacon(f"/beacon{i}", place_w=place_w) for i, place_w in enumerate(BEACONS_W))
with_beacons = rover(Depth("/height", at=(0, 0, 0)), *beacons)


def lost(truth, seed, place):
    """A start with any heading, and with an error of ``place`` metres."""
    random = np.random.default_rng([seed, 1])
    position_w = truth.position_w[0] + random.normal(size=3) * [place, place, 1.0]
    heading = float(random.uniform(-180, 180))
    return Start(
        tuple(position_w), heading, position_std=place, yaw_std_deg=100.0, velocity_std=2.0
    )


CASES = {
    "start known, GPS": (with_gps, sim.uncertain_start),
    "heading unknown, GPS": (with_gps, lambda truth, seed: lost(truth, seed, 1.0)),
    "start known, 3 beacons": (with_beacons, sim.uncertain_start),
    "all unknown, 3 beacons": (with_beacons, lambda truth, seed: lost(truth, seed, 30.0)),
}


def one_run(case, filter, seed):
    """Position error from the 40th second on, and the consistency."""
    logging.disable()
    robot, begin = CASES[case]
    truth = sim.rover_drive(60.0)
    messages = sim.record(robot, truth, RATES, seed)
    track = robot.run(messages, begin(truth, seed), filter)
    return sim.rms(track, truth, after=40), sim.consistency(track, truth, np.arange(20, 59, 3))


def figure(path, seed=1000):
    """The particles right after each of the first measurements."""
    truth = sim.rover_drive(60.0)
    messages = sim.record(with_beacons, truth, RATES, seed)
    estimator = with_beacons.estimator(lost(truth, seed, 30.0), "particles")
    clouds, filter, seen = [], estimator.filter, []

    def expect(x, P_xx, sensor):
        seen.append(sensor.topic)
        return type(filter).expect(filter, x, P_xx, sensor)

    def correct(x, P_xx, *others):
        x, P_xx = type(filter).correct(filter, x, P_xx, *others)
        if "beacon" in seen[-1] and x.cloud:
            particles = x.cloud.x
            clouds.append((particles.position_w(), particles.C_wb[:, :, 0]))
        return x, P_xx

    filter.expect, filter.correct = expect, correct
    for message in messages:
        estimator.process(message)
        if len(clouds) >= 3:
            break
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED})
    fig, all_axes = plt.subplots(1, 3, figsize=(9, 4), layout="constrained", sharey=True)
    titles = ("First beacon", "Second beacon", "Third beacon")
    for k, (axes, (p, d)) in enumerate(zip(all_axes, clouds[:3], strict=True)):
        axes.quiver(*p.T[:2], *d.T[:2], color=COLORS[0], scale=18, width=0.006, label="Particles")
        axes.plot(*BEACONS_W[: k + 1].T[:2], "^", color=INK, ms=7, label="Beacons")
        axes.plot(*truth.position_w[0][:2], "x", color=COLORS[1], ms=10, mew=2.5, label="Robot")
        axes.set(aspect="equal", xlabel="East (m)", xlim=(-50, 65), ylim=(-40, 90))
        axes.set_title(titles[k], loc="left", fontsize=10)
        axes.grid(color=GRID, lw=0.8)
        axes.set_axisbelow(True)
        axes.spines[:].set_visible(False)
        axes.tick_params(colors=MUTED, length=0)
    all_axes[0].set_ylabel("North (m)")
    fig.legend(*all_axes[0].get_legend_handles_labels(), frameon=False, ncols=3,
               loc="outside lower center")  # fmt: skip
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    figure("docs/particles.png")
    print("| Start and sensors | Filter | Found | Median error | Median consistency |")
    print("|---|---|---|---|---|")
    with ProcessPoolExecutor() as pool:
        for case in CASES:
            for filter in ("ekf", "ukf", "particles"):
                jobs = [[a] * runs for a in (case, filter)] + [range(1000, 1000 + runs)]
                error, honest = np.array(list(pool.map(one_run, *jobs))).T
                cells = [case, filter, f"{np.sum(error < 1)} of {runs}"]
                cells += [f"{np.median(error):.2f} m", f"{np.median(honest):.1f}"]
                print(f"| {' | '.join(cells)} |", flush=True)
