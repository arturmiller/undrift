"""A finished heading."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .base import sensor


@sensor(dim=2, noise=0.02, bias=Vector(1, drift=1e-5))
def heading(x, bias):
    angle = x.yaw + bias[0]
    return np.array([np.cos(angle), np.sin(angle)])  # so there is no jump at 180 degrees


class Compass(heading):
    """A device that gives a finished heading, in radians from east, positive to the left.

    With ``bias_deg`` the filter estimates a constant error of up to about that size. For
    that the robot needs another source for its heading at times, such as GPS while it moves.
    """

    def __init__(self, topic, noise=None, bias_deg=0.0, bias_walk=1e-5):
        bias = Vector(1, start=np.radians(bias_deg), drift=bias_walk)
        super().__init__(topic, noise=noise, bias=bias)

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        angle = float(np.ravel(value)[0])
        return super().read([np.cos(angle), np.sin(angle)], covariance)

    def message_value(self, z):
        return np.array([np.arctan2(z[1], z[0])])
