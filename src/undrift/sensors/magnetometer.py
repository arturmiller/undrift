"""Heading from the earth's magnetic field."""

from __future__ import annotations

import numpy as np

from .base import Sensor


class Magnetometer(Sensor):
    """The magnetic field, from which the filter gets the heading.

    ``field`` is the earth's field at this place as east, north and up, in the
    unit of the messages (tesla in ROS). Online calculators give it for a
    latitude and longitude. The field of the robot itself has to be taken off the
    messages before, or covered by the noise. ``noise`` is a fraction of the earth's field.
    """

    dim = 3
    noise = 0.02

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, *, field):
        super().__init__(topic, at, rpy_deg, noise)
        self.strength = float(np.linalg.norm(field))
        self.field = np.asarray(field, dtype=float) / self.strength

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.strength**2
        return super().read(np.asarray(value, dtype=float) / self.strength, covariance)

    def message_value(self, z):
        return z * self.strength

    def expected(self, x):
        return self.R_mount.T @ x.rotation.T @ self.field
