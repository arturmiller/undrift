"""Position from satellites."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from ..arrays import Array3, ArrayM, ArrayMxM
from ..geo import LocalFrame
from ..parts import Vector
from ..state import State
from .base import Sensor


class GPS(Sensor):
    """Position of the antenna, in metres in the local world frame.

    With a ``frame`` the message is latitude and longitude in degrees and the
    height in metres instead, see :class:`undrift.LocalFrame`.

    ``offset`` is how far all fixes may be off together, in metres, or as east, north and up.
    After ``offset_lasts`` seconds it is a different one.
    """

    dim = 3
    noise = (0.5, 0.5, 1.0)
    offset = Vector(3, lasts=60)

    @staticmethod
    def h(x: State, at: Array3, offset: Array3) -> Array3:
        return x.position_w(at) + offset

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        frame: LocalFrame | None = None,
        offset: ArrayLike = 0.0,
        offset_lasts: float = 60.0,
    ) -> None:
        size = (offset, offset, 2 * offset) if np.ndim(offset) == 0 else offset
        offset = Vector(3, start=size, lasts=offset_lasts)
        super().__init__(topic, at, noise=noise, offset=offset)
        self.frame = frame

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[ArrayM, ArrayMxM] | None:
        if self.frame is None or not np.all(np.isfinite(value)):
            return super().read(value, covariance)
        return super().read(self.frame.from_latlon(*value), covariance)

    def message_value(self, z: Array3) -> Array3:
        return z if self.frame is None else np.array(self.frame.to_latlon(z))
