"""A real robot: a Segway on the campus of the University of Michigan (NCLT dataset).

It drives for an hour or more, outdoors and through buildings, with a cheap GPS
that is several metres off and at times more than a hundred. The reference comes
from laser scans and an RTK GPS, neither of which the filter gets.

Run with: uv run examples/nclt/nclt.py [day ...]    downloads about 100 MB per day
"""

import logging
import sys
import tarfile
import urllib.request
from multiprocessing import Pool
from pathlib import Path
from typing import NamedTuple

import numpy as np

from undrift import GPS, IMU, Message, NoSideSlip, Robot, Start, Wheels

URL = "https://s3.us-east-2.amazonaws.com/nclt.perl.engin.umich.edu"
CACHE = Path.home() / ".cache/undrift/nclt"
LOOKED_AT = ("2013-01-10", "2012-01-08", "2012-06-15", "2012-11-17")  # while developing
UNTOUCHED = ("2012-04-29", "2012-09-28", "2013-04-05", "2012-08-04", "2013-02-23")

# The dataset has x forward, y right, z down, and north, east, down for the world.
FLU = np.array([1.0, -1.0, -1.0])
LAT, LON, ALT = np.radians(42.293227), np.radians(-83.709657), 270.0
MAGNETIC_DECLINATION = -7.2  # degrees, there and then
# The wheels show 5 to 8 percent too much, depending on the day. This is the mean of the days in
# LOOKED_AT, from the reference: calibrated once, then used for all days.
WHEELS_SHOW = 1.066


def segway():
    return Robot(
        # Its accelerations are smoothed inside the device and lag by about 0.1 s. The large
        # noise says so, otherwise the filter trusts them more than the wheels.
        IMU("/imu", at=(-0.11, 0.18, 0.71), gyro_noise=5e-4, accel_noise=1.0,
            gyro_bias=5e-3, accel_bias=0.2),
        # It is off by about 5 m, but for a minute in the same direction. One reading per second
        # with such errors is worth as little as one with 5 * sqrt(2 * 60) = 55 m of pure noise.
        GPS("/fix", at=(0.0, 0.25, 0.51), noise=(50, 50, 100)),
        Wheels("/odom", at=(0, 0, 0), noise=0.05),
        NoSideSlip(at=(0, 0, 0), noise=0.05),
    )  # fmt: skip


def from_the_datasheet():
    """The same robot with the defaults, which only know noise that averages out."""
    return Robot(
        IMU("/imu", at=(-0.11, 0.18, 0.71)),
        GPS("/fix", at=(0.0, 0.25, 0.51), noise=(3, 3, 6)),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )


class Drive(NamedTuple):
    messages: list
    start: Start
    t: np.ndarray  # of the reference
    position: np.ndarray
    yaw: np.ndarray

    def error(self, t, position) -> np.ndarray:
        """Horizontal distance to the reference."""
        true = [np.interp(t, self.t, self.position[:, i]) for i in (0, 1)]
        return np.hypot(position[:, 0] - true[0], position[:, 1] - true[1])


def download(day) -> Path:
    folder = CACHE / day
    if not (folder / "wheels.csv").exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {day}", file=sys.stderr)
        archive, _ = urllib.request.urlretrieve(f"{URL}/sensor_data/{day}_sen.tar.gz")
        with tarfile.open(archive) as tar:
            tar.extractall(CACHE, filter="data")
        Path(archive).unlink()
        reference = f"{URL}/ground_truth/groundtruth_{day}.csv"
        urllib.request.urlretrieve(reference, folder / "groundtruth.csv")
    return folder


def local(lat, lon, alt):
    """East, north, up as the dataset defines it, so that it fits to the reference."""
    equator, pole = 6378135.0, 6356750.0
    r = (equator * np.cos(LAT)) ** 2 + (pole * np.sin(LAT)) ** 2
    north = np.sin(lat - LAT) * (equator * pole) ** 2 / r**1.5
    east = np.sin(lon - LON) * equator**2 / np.sqrt(r) * np.cos(LAT)
    return np.column_stack([east, north, alt - ALT])


def load(folder) -> Drive:
    def read(name):
        table = np.loadtxt(folder / name, delimiter=",")
        return (table[:, 0] - begin) / 1e6, table[:, 1:]

    begin = 0.0
    reference = np.loadtxt(folder / "groundtruth.csv", delimiter=",")
    reference = reference[np.isfinite(reference).all(axis=1)]
    begin = reference[0, 0]
    t = (reference[:, 0] - begin) / 1e6
    position = reference[:, [2, 1, 3]] * [1, 1, -1]
    yaw = np.pi / 2 - reference[:, 6]

    messages = []
    times, imu = read("ms25.csv")
    imu = np.hstack([imu[:, 6:9] * FLU, imu[:, 3:6] * FLU])
    messages += [Message(s, "/imu", v) for s, v in zip(times, imu, strict=True)]
    times, wheels = read("wheels.csv")
    speed = wheels.mean(axis=1) / WHEELS_SHOW
    messages += [Message(s, "/odom", v) for s, v in zip(times, speed, strict=True)]
    times, gps = read("gps.csv")
    fixes = local(gps[:, 2], gps[:, 3], gps[:, 4])
    good = (gps[:, 0] == 3) & np.isfinite(fixes).all(axis=1)
    fixes = [Message(s, "/fix", v) for s, v in zip(times[good], fixes[good], strict=True)]
    messages = sorted([m for m in messages + fixes if 0 < m.t < t[-1]], key=lambda m: m.t)

    # The start as the robot knows it: the first fix, and the compass of the IMU
    first = next(m.value for m in messages if m.topic == "/fix")
    times, angles = read("ms25_euler.csv")
    heading = np.degrees(angles[np.searchsorted(times, 0.0), 2]) + MAGNETIC_DECLINATION
    start = Start(tuple(first), 90 - heading, position_std=5.0, yaw_std_deg=10.0)
    return Drive(messages, start, t, position, yaw)


def consistency(track, drive) -> float:
    """Squared horizontal error relative to the stated uncertainty. 1 is ideal."""
    values = []
    for e in track.estimates[200::200]:
        true = [np.interp(e.t, drive.t, drive.position[:, i]) for i in (0, 1)]
        d = e.x.position[:2] - true
        values.append(d @ np.linalg.solve(e.P[6:8, 6:8], d) / 2)
    return float(np.mean(values))


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def row(day) -> str:
    logging.disable()
    drive = load(download(day))
    after = [m for m in drive.messages if m.topic == "/fix" and m.t > 20]
    t, fixes = np.array([m.t for m in after]), np.array([m.value for m in after])
    cells = [day, f"{np.sum(np.hypot(*np.diff(drive.position[:, :2], axis=0).T)) / 1000:.1f} km",
             f"{rms(drive.error(t, fixes)):.1f} m"]  # fmt: skip
    for robot in (from_the_datasheet(), segway()):
        track = robot.run(drive.messages, drive.start)
        error = drive.error(track.t, track.position)
        cells += [f"{rms(np.interp(t, track.t, error)):.1f} m"]
        cells += [f"{consistency(track, drive):.1f}"]
    cells += [f"{rms(error[track.t > 20]):.1f} m"]
    return "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    days = sys.argv[1:] or [*LOOKED_AT, *UNTOUCHED]
    print(
        "| Day | Length | GPS alone | Defaults | Consistency | undrift | Consistency "
        "| undrift, whole drive |\n|---|---|---|---|---|---|---|---|",
        flush=True,
    )
    with Pool() as pool:
        for line in pool.imap(row, days):
            print(line, flush=True)
