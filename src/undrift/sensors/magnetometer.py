"""Heading from the earth's magnetic field."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from .base import Sensor


class Magnetometer(Sensor):
    """The magnetic field, from which the filter gets the heading.

    ``field`` is the earth's field at this place as east, north and up, in the
    unit of the messages (tesla in ROS). Online calculators give it for a
    latitude and longitude. With ``bias`` the filter estimates the field of
    the robot itself while it turns. 0.05 is a good start, unless the device is calibrated on
    the robot. ``noise``, ``bias`` and ``bias_walk`` are fractions of the earth's field.
    """

    dim = 3
    noise = 0.02
    bias = Vector(3)

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        noise=None,
        *,
        field,
        bias=0.0,
        bias_walk=1e-4,
    ):
        super().__init__(topic, at, rpy_deg, noise)
        self.strength = float(np.linalg.norm(field))
        self.field = np.asarray(field, dtype=float) / self.strength
        self.bias = Vector(3, start=bias, drift=bias_walk)

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.strength**2
        return super().read(np.asarray(value, dtype=float) / self.strength, covariance)

    def message_value(self, z):
        return z * self.strength

    def expected(self, x):
        return self.R_mount.T @ (x.rotation.T @ self.field + x[self.bias])
