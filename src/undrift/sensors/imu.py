"""Turn rate and acceleration."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from ..state import so3_exp
from .base import InertialUnit


class IMU(InertialUnit):
    """Gyroscope and accelerometer. IMUs drive the prediction, see :mod:`undrift.motion`.

    Noise is per square root of hertz. The other options say how large an error may be, 0
    leaves it out. ``gyro_bias`` and ``accel_bias`` are there from the start. For cheap IMUs
    that nobody has calibrated, there is a wrong scale of each axis, ``gyro_scale`` and
    ``accel_scale``, 0.01 for 1 percent, and ``gyro_tilt``, by which the gyroscope is turned
    against the accelerometer, in radians. Only a robot that turns and tilts a lot shows them.

    How the whole IMU is mounted is not estimated: all other sensors refer to it.
    """

    gyro_noise = 2e-4
    accel_noise = 1.5e-3
    gyro_bias = Vector(3, start=2e-3, drift=1e-5)
    accel_bias = Vector(3, start=5e-2, drift=1e-4)
    gyro_scale = Vector(3, drift=1e-6)
    accel_scale = Vector(3, drift=1e-6)
    gyro_tilt = Vector(3, drift=1e-7)

    @staticmethod
    def without_errors(
        gyro_b: np.ndarray,
        accel_b: np.ndarray,
        gyro_bias: np.ndarray,
        accel_bias: np.ndarray,
        gyro_scale: np.ndarray,
        accel_scale: np.ndarray,
        gyro_tilt: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        turn_rate_b = so3_exp(gyro_tilt).T @ ((gyro_b - gyro_bias) / (1 + gyro_scale))
        return turn_rate_b, (accel_b - accel_bias) / (1 + accel_scale)
