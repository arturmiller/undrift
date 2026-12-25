"""How much the accelerations of the IMU lag behind the reference (Section 6.2).

Run with: uv run papers/withheld-tuning/imu_lag.py
"""

import numpy as np
from experiments import nclt

from undrift.state import rotation_from_rpy

STEP = 0.02  # seconds
DAY = "2013-01-10"


def smooth(values, n=15):
    return np.apply_along_axis(lambda c: np.convolve(c, np.ones(n) / n, "same"), 0, values)


def resample(at, t, values):
    return np.column_stack([np.interp(at, t, column) for column in values.T])


if __name__ == "__main__":
    folder = nclt.download(DAY)
    reference = np.loadtxt(folder / "groundtruth.csv", delimiter=",")
    reference = reference[np.isfinite(reference).all(axis=1)]
    imu = np.loadtxt(folder / "ms25.csv", delimiter=",")
    begin = reference[0, 0]
    at = np.arange(20, 1000, STEP)
    t = (reference[:, 0] - begin) / 1e6
    position = resample(at, t, reference[:, [2, 1, 3]] * [1, 1, -1])
    yaw = np.pi / 2 - np.unwrap(reference[:, 6])
    angles = resample(at, t, np.column_stack([reference[:, 4], -reference[:, 5], yaw]))
    rotation = np.array([rotation_from_rpy(*a) for a in angles])
    measured = resample(at, (imu[:, 0] - begin) / 1e6, imu[:, 4:7] * nclt.FLU)

    at_imu = position + rotation @ nclt.segway().imus["/imu"].at
    speed = np.gradient(smooth(at_imu), STEP, axis=0)
    acceleration = np.gradient(speed, STEP, axis=0) + [0, 0, 9.81]
    expected = smooth(np.einsum("nji,nj->ni", rotation, acceleration))[:, 0]
    measured = smooth(smooth(measured))[:, 0]
    inner = slice(100, -100)
    fits = {
        lag: np.corrcoef(expected[inner], np.roll(measured, -lag)[inner])[0, 1]
        for lag in range(-15, 16)
    }
    best = max(fits, key=fits.get)
    print(f"Forward acceleration lags by {best * STEP:.2f} s, correlation {fits[best]:.2f}")
