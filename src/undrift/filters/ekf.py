"""The extended Kalman filter, the default."""

from __future__ import annotations

import numpy as np

from ..motion import Motion
from ..sensors import Sensor
from ..state import State, flip
from .base import Expected, Filter


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(
        self, x: State, P_xx: np.ndarray, motion: Motion, Q: np.ndarray
    ) -> tuple[State, np.ndarray]:
        F = motion.jacobian(x)
        return motion(x), F @ P_xx @ flip(F) + Q

    def expect(self, x: State, P_xx: np.ndarray, sensor: Sensor) -> Expected:
        H = sensor.jacobian(x)
        P_xz = P_xx @ flip(H)
        return Expected(sensor(x), H @ P_xz, P_xz)
