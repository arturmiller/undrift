"""A real drive, but the filter does not know which way the robot looks at the start.

Run with: uv run examples/nclt/heading.py    takes about 20 minutes
"""

import dataclasses
import logging
from multiprocessing import Pool

import nclt
import numpy as np

DAY, DURATION = "2013-01-10", 300.0


def one_run(job):
    """Start error in degrees, and horizontal and heading error after the first two minutes."""
    logging.disable()
    filter, seed = job
    drive = nclt.load(nclt.download(DAY))
    random_heading = float(np.random.default_rng(seed).uniform(-180, 180))
    start = dataclasses.replace(drive.start, yaw_deg=random_heading, yaw_std_deg=100.0)
    track = nclt.segway().run([m for m in drive.messages if m.t < DURATION], start, filter)
    late = track.t > 120
    truth = np.interp(track.t, drive.t, np.unwrap(drive.yaw))
    turn = np.degrees(np.abs((track.yaw - truth + np.pi) % (2 * np.pi) - np.pi))
    return (
        (random_heading - drive.start.yaw_deg + 180) % 360 - 180,
        nclt.rms(drive.error(track.t, track.position_w)[late]),
        np.median(turn[late]),
    )


if __name__ == "__main__":
    with Pool() as pool:
        for filter in ("ekf", "ukf", "particles"):
            print(filter)
            for off, error, turn in pool.imap(one_run, [(filter, seed) for seed in range(1, 13)]):
                print(f"  start off by {off:4.0f} deg: {error:5.1f} m, heading {turn:3.0f} deg")
