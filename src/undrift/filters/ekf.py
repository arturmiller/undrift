"""The extended Kalman filter, the default."""

from __future__ import annotations

from ..state import flip
from .base import Expected, Filter


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ flip(F) + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        P_xz = P @ flip(H)
        return Expected(sensor(x), H @ P_xz, P_xz)
