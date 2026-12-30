"""A finished heading."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..arrays import Array1, Array2, ArrayM, ArrayMxM
from ..parts import Vector
from ..state import State
from .base import Sensor


class Compass(Sensor):
    """A device that gives a finished heading, in radians from east, positive to the left.

    With ``bias_deg`` the filter estimates a constant error of up to about that size. For
    that the robot needs another source for its heading at times, such as GPS while it moves.
    """

    dim = 2
    noise = 0.02
    bias = Vector(1, drift=1e-5)

    @staticmethod
    def h(x: State, bias: Array1) -> Array2:
        angle = x.yaw + bias[0]
        return np.array([np.cos(angle), np.sin(angle)])  # so there is no jump at 180 degrees

    def __init__(
        self,
        topic: str,
        noise: ArrayLike | None = None,
        bias_deg: float = 0.0,
        bias_walk: float = 1e-5,
    ) -> None:
        bias = Vector(1, start=np.radians(bias_deg), drift=bias_walk)
        super().__init__(topic, noise=noise, bias=bias)

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        angle = float(np.ravel(value)[0])
        return super().read([np.cos(angle), np.sin(angle)], covariance)

    def message_value(self, z: Array2) -> Array1:
        return np.array([np.arctan2(z[1], z[0])])
