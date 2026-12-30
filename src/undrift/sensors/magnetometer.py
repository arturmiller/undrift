"""Heading from the earth's magnetic field."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..arrays import Array3, Array3x3, ArrayM, ArrayMxM
from ..parts import Vector
from ..state import State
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
    bias = Vector(3, drift=1e-4)

    @staticmethod
    def h(
        x: State, C_bs: Array3x3, bias: Array3, field_w: ArrayLike = (0.0, 1.0, 0.0)
    ) -> Array3:
        return C_bs.T @ (x.C_wb.T @ field_w + bias)  # the bias turns with the robot, so it is in b

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        rpy_deg: ArrayLike = (0.0, 0.0, 0.0),
        noise: ArrayLike | None = None,
        *,
        field: ArrayLike,
        bias: ArrayLike = 0.0,
        bias_walk: ArrayLike = 1e-4,
    ) -> None:
        self.strength = float(np.linalg.norm(field))
        field_w = np.asarray(field, dtype=float) / self.strength
        bias = Vector(3, start=bias, drift=bias_walk)
        super().__init__(topic, at, rpy_deg, noise, bias=bias, field_w=field_w)

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.strength**2
        return super().read(np.asarray(value, dtype=float) / self.strength, covariance)

    def message_value(self, z: Array3) -> Array3:
        return z * self.strength
