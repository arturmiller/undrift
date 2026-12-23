"""Same robots, same data, two filters.

Run with: uv run examples/compare.py [number of runs]. The UKF makes this slow.
"""

import sys
import time
from concurrent.futures import ProcessPoolExecutor

import auv
import numpy as np
import rover

from undrift import sim

CASES = {
    "rover": (
        rover.rover,
        sim.rover_drive,
        {"/fix": 1, "/odom": 20},
        {"/fix": lambda t, x: not 70 < t < 110},
    ),
    "auv": (auv.auv, sim.auv_dive, auv.RATES, {"/fix": auv.at_surface}),
}


def one_run(job):
    name, filter, seed = job
    robot, drive, rates, available = CASES[name]
    truth = drive()
    messages = sim.record(robot, truth, rates, seed, available)
    begin = time.perf_counter()
    track = robot.run(messages, sim.uncertain_start(truth, seed), filter)
    seconds = time.perf_counter() - begin
    honest = sim.consistency(track, truth, np.arange(20, truth.t[-1], 10))
    return sim.rms(track, truth), honest, 1e3 * seconds / len(track.t)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    print("robot  filter  error (m RMS)  consistency  ms per IMU step")
    with ProcessPoolExecutor() as pool:
        for name in CASES:
            for filter in ("ekf", "ukf"):
                jobs = [(name, filter, seed) for seed in range(runs)]
                error, honest, ms = np.mean(list(pool.map(one_run, jobs)), axis=0)
                print(f"{name:6} {filter:7} {error:13.2f} {honest:12.2f} {ms:16.2f}", flush=True)
