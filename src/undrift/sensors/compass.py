"""A finished heading."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .base import Sensor


class Compass(Sensor):
    """A device that gives a finished heading, in radians from east, positive to the left.

    With ``bias_deg`` the filter estimates a constant error of up to about that size. For
    that the robot needs another source for its heading at times, such as GPS while it moves.
    """

    dim = 2  # cosine and sine, so there is no jump at 180 degrees
    noise = 0.02
    needs_mount = False
    bias = Vector(1)

    def __init__(self, topic, noise=None, bias_deg=0.0, bias_walk=1e-5):
        super().__init__(topic, noise=noise)
        self.bias = Vector(1, start=np.radians(bias_deg), drift=bias_walk)

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        heading = float(np.ravel(value)[0])
        return super().read([np.cos(heading), np.sin(heading)], covariance)

    def message_value(self, z):
        return np.array([np.arctan2(z[1], z[0])])

    def expected(self, x):
        heading = x.yaw + x[self.bias][0]
        return np.array([np.cos(heading), np.sin(heading)])
