"""The extended Kalman filter, the default."""

from __future__ import annotations

from .base import Expected, Filter, flip


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ flip(F) + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        cross = P @ flip(H)
        return Expected(sensor(x), H @ cross, cross)
