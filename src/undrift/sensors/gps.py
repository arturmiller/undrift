"""Position from satellites."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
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
    def h(x, at, offset):
        return x.position_w(at) + offset

    def __init__(self, topic, at=None, noise=None, frame=None, offset=0.0, offset_lasts=60.0):
        size = (offset, offset, 2 * offset) if np.ndim(offset) == 0 else offset
        offset = Vector(3, start=size, lasts=offset_lasts)
        super().__init__(topic, at, noise=noise, offset=offset)
        self.frame = frame

    def read(self, value, covariance=None):
        if self.frame is None or not np.all(np.isfinite(value)):
            return super().read(value, covariance)
        return super().read(self.frame.from_latlon(*value), covariance)

    def message_value(self, z):
        return z if self.frame is None else np.array(self.frame.to_latlon(z))
