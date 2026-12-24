"""Finds the noise of the sensors from one drive and tries it on other days.

Run with: uv run examples/nclt/tune.py [day ...]    takes about 15 minutes for the search
"""

import logging
import sys
from multiprocessing import get_context

import nclt
import numpy as np

RECORDING = "2013-01-10"
NEW = ("2012-08-04", "2013-02-23")  # not used while developing tune

robot = None


def row(day):
    logging.disable()
    drive = nclt.load(nclt.download(day))
    track = robot.run(drive.messages, drive.start)
    t = np.array([m.t for m in drive.messages if m.topic == "/fix" and m.t > 20])
    error = nclt.rms(np.interp(t, track.t, drive.error(track.t, track.position)))
    return f"{day}  error {error:.1f} m  consistency {nclt.consistency(track, drive):.1f}"


if __name__ == "__main__":
    drive = nclt.load(nclt.download(RECORDING))
    tuning = nclt.from_the_datasheet().tune(drive.messages, drive.start)
    print(tuning)
    robot = tuning.robot
    days = sys.argv[1:] or [*nclt.LOOKED_AT[1:], *nclt.UNTOUCHED, *NEW]
    with get_context("fork").Pool() as pool:
        for line in pool.imap(row, days):
            print(line, flush=True)
