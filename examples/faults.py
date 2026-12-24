"""What broken sensors do to the estimate.

Run with: uv run examples/faults.py [number of drives]
"""

import logging
import sys
from multiprocessing import Pool

import numpy as np
from auv import RATES as AUV_RATES
from auv import at_surface, auv
from rover import rover

from undrift import sim


def outliers(share, size):
    """Now and then a reading that is far off."""
    return lambda t, z, rng: z + (rng.random() < share) * rng.normal(size=np.shape(z)) * size


def between(begin, end, change):
    return lambda t, z, rng: change(z, rng) if begin < t < end else z


def stuck(begin, end):
    """The same value over and over."""
    kept = []

    def change(t, z, rng):
        if not begin < t < end:
            return z
        kept.append(z)
        return kept[0]

    return change


def fine(t, z, rng):
    return z


# (robot, name, topic, a function that returns the fault)
FAULTS = [
    ("Rover", "none", "/fix", lambda: fine),
    ("Rover", "GPS: 10 % outliers of 20 m", "/fix", lambda: outliers(0.1, 20)),
    ("Rover", "GPS: 15 m off for 20 s", "/fix",
     lambda: between(60, 80, lambda z, _: z + [15, 0, 0])),
    ("Rover", "GPS: stuck for 30 s", "/fix", lambda: stuck(60, 90)),
    ("Rover", "Wheels: 5 % outliers of 3 m/s", "/odom", lambda: outliers(0.05, 3)),
    ("Rover", "Wheels: slip 50 % for 5 s", "/odom", lambda: between(60, 65, lambda z, _: z * 1.5)),
    ("Rover", "Wheels: say 0 for 30 s", "/odom", lambda: between(60, 90, lambda z, _: z * 0)),
    ("Rover", "Wheels: stuck for 30 s", "/odom", lambda: stuck(60, 90)),
    ("Rover", "IMU: spikes every 10 s", "/imu", lambda: outliers(5e-4, np.repeat([2, 50], 3))),
    ("AUV", "none", "/dvl", lambda: fine),
    ("AUV", "GPS: 10 % outliers of 20 m", "/fix", lambda: outliers(0.1, 20)),
    ("AUV", "DVL: 5 % outliers of 3 m/s", "/dvl", lambda: outliers(0.05, 3)),
    ("AUV", "DVL: says 0 for 10 s", "/dvl", lambda: between(120, 130, lambda z, _: z * 0)),
    ("AUV", "DVL: noise for 20 s", "/dvl",
     lambda: between(120, 140, lambda z, rng: rng.normal(size=3) * 2)),
    ("AUV", "DVL: stuck for 30 s", "/dvl", lambda: stuck(120, 150)),
    ("AUV", "Depth: 5 % outliers of 5 m", "/depth", lambda: outliers(0.05, 5)),
    ("AUV", "IMU: spikes every 10 s", "/imu", lambda: outliers(5e-4, np.repeat([2, 50], 3))),
]  # fmt: skip


def drive(fault, seed, filter="ekf"):
    """One simulated drive: the track, the truth, and what the filter reported."""
    kind, _, topic, change = fault
    if kind == "Rover":
        robot, truth = rover, sim.rover_drive(150)
        messages = sim.record(robot, truth, {"/fix": 1, "/odom": 20}, seed)
    else:
        robot, truth = auv, sim.auv_dive()
        messages = sim.record(robot, truth, AUV_RATES, seed, available={"/fix": at_surface})
    messages = sim.with_fault(messages, topic, change(), seed)
    return robot.run(messages, sim.uncertain_start(truth, seed), filter), truth


def errors(job):
    logging.disable()
    number, seed = job
    track, truth = drive(FAULTS[number], seed)
    after = track.t > 20
    return sim.rms(track, truth), sim.position_error(track, truth)[after].max()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    with Pool() as pool:
        jobs = [(i, seed) for i in range(len(FAULTS)) for seed in range(n)]
        results = np.reshape(pool.map(errors, jobs, chunksize=1), (len(FAULTS), n, 2))
    print("| Robot | Fault | Position error (RMS) | Largest error |\n|---|---|---|---|")
    for (robot, name, *_), (rms, largest) in zip(FAULTS, results.mean(axis=1), strict=True):
        print(f"| {robot} | {name} | {rms:.2f} m | {largest:.2f} m |")
