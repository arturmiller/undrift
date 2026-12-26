"""Turn rate and acceleration."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .base import Mounted


class IMU(Mounted):
    """Gyroscope and accelerometer. IMUs drive the prediction, see :mod:`undrift.motion`.

    Noise densities are per square root of hertz. ``gyro_bias`` and
    ``accel_bias`` are how large the biases may be at the start, 0 leaves them out.
    """

    gyro_bias = Vector(3)
    accel_bias = Vector(3)

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        gyro_noise=2e-4,
        accel_noise=1.5e-3,
        gyro_bias=2e-3,
        accel_bias=5e-2,
        gyro_bias_walk=1e-5,
        accel_bias_walk=1e-4,
    ):
        super().__init__(topic, at, rpy_deg)
        # Gyro first, then accelerometer.
        self.noise = np.array([gyro_noise, accel_noise])
        self.gyro_bias = Vector(3, start=gyro_bias, drift=gyro_bias_walk)
        self.accel_bias = Vector(3, start=accel_bias, drift=accel_bias_walk)
