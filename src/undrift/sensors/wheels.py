"""Speed from wheel encoders."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .body_velocity import _BodyVelocity


class Wheels(_BodyVelocity):
    """Forward speed from wheel encoders, and with ``yaw_rate=True`` the turn rate too.

    The message is the speed in m/s, then the turn rate in rad/s, positive to the left.
    With ``scale`` the filter estimates a wrong scale of the speed, for example from
    a wrong wheel radius. 0.05 means that it may be off by 5 percent.
    """

    dim = 1
    axes = (0,)
    noise = 0.03

    def __init__(
        self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, yaw_rate=False, scale=0.0
    ):
        self.yaw_rate = yaw_rate
        if yaw_rate:
            self.dim, self.noise = 2, (0.03, 0.02)
        super().__init__(topic, at, rpy_deg, noise)
        self.scale = Vector(1, start=scale, drift=scale / 1000)

    def expected(self, x):
        speed = super().expected(x)
        if not self.yaw_rate:
            return speed
        return np.append(speed, self.R_mount[:, 2] @ x.angular_velocity)
