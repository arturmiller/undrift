"""Speed from wheel encoders."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .base import Sensor


class Wheels(Sensor):
    """Forward speed from wheel encoders, and with ``yaw_rate=True`` the turn rate too.

    The message is the speed in m/s, then the turn rate in rad/s, positive to the left.
    With ``scale`` the filter estimates a wrong scale of the speed, for example from
    a wrong wheel radius. 0.05 means that it may be off by 5 percent.
    """

    dim = 1
    noise = 0.03
    scale = Vector(1, drift=1e-4)

    @staticmethod
    def h(x, at, C_bs, scale, yaw_rate=False):
        speed = (1 + scale) * (C_bs.T @ x.velocity_b(at))[:1]
        if not yaw_rate:
            return speed
        return np.append(speed, C_bs[:, 2] @ x.angular_velocity_b)

    def __init__(self, topic, at=None, rpy_deg=None, noise=None, yaw_rate=False, scale=0.0):
        if yaw_rate:
            self.dim, self.noise = 2, (0.03, 0.02)
        super().__init__(topic, at, rpy_deg, noise, yaw_rate=yaw_rate, scale=scale)
