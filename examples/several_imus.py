"""One IMU, two IMUs, and two IMUs of which one fails under water.

Run with: uv run examples/several_imus.py [number of runs]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import auv
import numpy as np

from undrift import DVL, GPS, IMU, Depth, Robot, sim

FRONT = IMU("/imu_front", at=(0.4, 0.1, 0.0))
REAR = IMU("/imu_rear", at=(-0.5, -0.1, 0.0), rpy_deg=(0, 0, 180))
LOST_AT = 120

CASES = {
    "one IMU": ([FRONT], False),
    "two IMUs": ([FRONT, REAR], False),
    "one of two fails": ([FRONT, REAR], True),
}


def one_run(job):
    name, seed = job
    imus, failure = CASES[name]
    robot = Robot(
        *imus,
        DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
        Depth("/depth", at=(-0.3, 0.0, 0.1)),
        GPS("/fix", at=(0.0, 0.0, 0.3)),
    )
    truth = sim.auv_dive()
    works = {"/fix": auv.at_surface}
    if failure:
        works["/imu_front"] = lambda t, x: t < LOST_AT
    messages = sim.record(robot, truth, auv.RATES, seed, works, delays={"/imu_rear": 0.0025})
    track = robot.run(messages, sim.uncertain_start(truth, seed))
    under = np.arange(LOST_AT + 5, 260, 5)
    end = sim.position_error(track, truth)[np.searchsorted(track.t, 265)]
    return end**2, sim.consistency(track, truth, under)


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print("AUV              error just before surfacing (m RMS)  consistency")
    with ProcessPoolExecutor() as pool:
        for name in CASES:
            jobs = [(name, seed) for seed in range(runs)]
            square, honest = np.mean(list(pool.map(one_run, jobs)), axis=0)
            print(f"{name:16} {np.sqrt(square):35.2f} {honest:12.2f}", flush=True)
