"""Depth from the pressure of the water."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..arrays import Array1, ArrayM, ArrayMxM
from .depth import Depth


class Pressure(Depth):
    """Water pressure in pascal, which the filter converts to a height in metres.

    ``surface`` is the pressure at the surface.
    """

    noise = 500.0  # pascal, like the message, about 5 cm

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        surface: float = 101325.0,
        density: float = 1025.0,
    ) -> None:
        super().__init__(topic, at, noise=noise)
        self.surface, self.per_metre = surface, density * 9.80665
        self.R = self.R / self.per_metre**2

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.per_metre**2
        depth = (np.asarray(value, dtype=float) - self.surface) / self.per_metre
        return super().read(depth, covariance)

    def message_value(self, z: Array1) -> Array1:
        return z * self.per_metre + self.surface
