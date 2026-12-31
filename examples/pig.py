"""A pig, a tool that inspects pipelines from inside, on its way through 1 km of pipe.

GPS works only at both ends. The tutorial is tutorials/8-pig.md.

Run with: uv run examples/pig.py [number of runs]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from undrift import GPS, IMU, Robot, Sensor, State, Vector, sim
from undrift.arrays import Array1, Array2, Array3

PIPE_RADIUS = 0.2  # metres, inside
RATES = {"/imu": 100, "/fix": 100, "/odometer1": 20, "/odometer2": 20, "/odometer3": 20}


class Odometer(Sensor):
    dim = 1
    noise = 0.02
    scale = Vector(1, start=0.005, drift=1e-6)

    @staticmethod
    def h(x: State, at: Array3, scale: Array1) -> Array1:
        return (1 + scale) * x.velocity_b(at)[0]


class InsidePipe(Sensor):
    dim = 2
    noise = 0.01
    every = 0.1
    sag = Vector(1, start=0.02)
    wobble = Vector(2, start=0.02)

    @staticmethod
    def h(x: State, sag: Array1, wobble: Array2) -> Array2:
        v_b, up_b = x.velocity_b(), x.C_wb[2]
        return v_b[1:] - v_b[0] * (sag * up_b[1:] + wobble)


def wheel(angle_deg: float, hinge: tuple = (0.16, 0.08), rod: float = 0.2) -> Array3:
    forward, outward = hinge
    back = np.sqrt(rod**2 - (PIPE_RADIUS - outward) ** 2)
    angle = np.radians(angle_deg)
    return np.array([forward - back, PIPE_RADIUS * np.sin(angle), PIPE_RADIUS * np.cos(angle)])


def pig(wheels: int = 3, inside: Sensor | None = None) -> Robot:
    return Robot(
        IMU("/imu", at=(0.3, 0.0, 0.0)),
        GPS("/fix", at=(0.0, 0.0, 0.0), noise=0.1),
        InsidePipe() if inside is None else inside,
        *[Odometer(f"/odometer{i + 1}", at=wheel(120 * i)) for i in range(wheels)],
        patience=None,
    )


def measure(truth, seed=0):
    at_the_ends = {"/fix": lambda t, x: t == 0 or t > truth.t[-1] - 0.01}
    messages = sim.record(pig(), truth, RATES, seed, available=at_the_ends)
    return messages, sim.uncertain_start(truth, seed, yaw_std_deg=2)


CASES = {
    "filter only": (Robot.run, pig()),
    "smoother": (Robot.smooth, pig()),
    "smoother, one wheel": (Robot.smooth, pig(wheels=1)),
    "smoother, tool thought to be straight": (
        Robot.smooth,
        pig(inside=InsidePipe(sag=0, wobble=0)),
    ),
}


def one_run(job):
    name, seed = job
    estimate, robot = CASES[name]
    truth = sim.pipeline_run()
    messages, start = measure(truth, seed)
    known = [m for m in messages if m.topic in robot.sensors or m.topic in robot.imus]
    track = estimate(robot, known, start)
    error = sim.position_error(track, truth)
    honest = sim.consistency(track, truth, np.arange(5, track.t[-1], 5))
    return np.mean(error**2), error.max(), honest


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print("pig                                    error (RMS)   largest   consistency")
    with ProcessPoolExecutor() as pool:
        for name in CASES:
            results = np.array(list(pool.map(one_run, [(name, seed) for seed in range(runs)])))
            square, largest, honest = results.mean(axis=0)
            print(f"{name:38} {np.sqrt(square):9.2f} m {largest:7.2f} m {honest:13.2f}", flush=True)
