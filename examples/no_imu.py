"""The rover with and without an IMU, losing GPS for 40 seconds.

Run with: uv run examples/no_imu.py [number of runs]
"""

import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from undrift import GPS, IMU, FlatGround, NoSideSlip, Robot, Wheels, sim


def rover(*others, yaw_rate=False):
    return Robot(
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0), yaw_rate=yaw_rate),
        NoSideSlip(at=(0, 0, 0)),
        *others,
    )


OUTAGE = (70, 110)
RATES = {"/fix": 1, "/odom": 20}
CASES = {
    "IMU": rover(IMU("/imu", at=(0.4, 0.0, 0.3))),
    "no IMU, wheels give turn rate": rover(FlatGround(), yaw_rate=True),
    "no IMU, wheels give speed only": rover(FlatGround()),
}


def one_run(job):
    name, seed = job
    truth = sim.rover_drive()
    works = {"/fix": lambda t, x: not OUTAGE[0] < t < OUTAGE[1]}
    messages = sim.record(CASES[name], truth, RATES, seed, works)
    track = CASES[name].run(messages, sim.uncertain_start(truth, seed))
    error = sim.position_error(track, truth) ** 2
    gap = (track.t > OUTAGE[0]) & (track.t < OUTAGE[1])
    with_gps = (track.t > 20) & ~gap
    honest = sim.consistency(track, truth, np.arange(20, 179, 5))
    return np.mean(error[with_gps]), error[gap][-1], honest


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    print("rover                           with GPS   after 40 s without   consistency")
    with ProcessPoolExecutor() as pool:
        for name in CASES:
            jobs = [(name, seed) for seed in range(runs)]
            a, b, honest = np.mean(list(pool.map(one_run, jobs)), axis=0)
            print(f"{name:31} {np.sqrt(a):6.2f} m {np.sqrt(b):18.2f} m {honest:13.2f}", flush=True)
