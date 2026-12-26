"""A finished heading."""

from __future__ import annotations

import numpy as np

from .base import Sensor


class Compass(Sensor):
    """A device that gives a finished heading, in radians from east, positive to the left."""

    dim = 2  # cosine and sine, so there is no jump at 180 degrees
    noise = 0.02
    needs_mount = False

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        heading = float(np.ravel(value)[0])
        return super().read([np.cos(heading), np.sin(heading)], covariance)

    def message_value(self, z):
        return np.array([np.arctan2(z[1], z[0])])

    def expected(self, x):
        return np.array([np.cos(x.yaw), np.sin(x.yaw)])
