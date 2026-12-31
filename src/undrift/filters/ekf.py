"""The extended Kalman filter, the default."""

from __future__ import annotations

from ..arrays import ArrayNxN
from ..motion import MotionStep
from ..sensors import Sensor
from ..state import State, flip
from .base import Expected, Filter


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(
        self, x: State, P_xx: ArrayNxN, motion: MotionStep, Q: ArrayNxN
    ) -> tuple[State, ArrayNxN]:
        F = motion.jacobian(x)
        return motion(x), F @ P_xx @ flip(F) + Q

    def expect(self, x: State, P_xx: ArrayNxN, sensor: Sensor) -> Expected:
        H = sensor.jacobian(x)
        P_xz = P_xx @ flip(H)
        return Expected(sensor(x), H @ P_xz, P_xz)
