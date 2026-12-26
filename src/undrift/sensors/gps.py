"""Position from satellites."""

from __future__ import annotations

import numpy as np

from .base import Sensor, fading


class GPS(Sensor):
    """Position of the antenna, in metres in the local world frame.

    With a ``frame`` the message is latitude and longitude in degrees and the
    height in metres instead, see :class:`undrift.LocalFrame`.
    """

    dim = 3
    noise = (0.5, 0.5, 1.0)

    def __init__(self, topic, at=None, noise=None, frame=None, offset=0.0, offset_lasts=60.0):
        super().__init__(topic, at, noise=noise)
        self.frame = frame
        if np.any(offset):
            size = (offset, offset, 2 * offset) if np.ndim(offset) == 0 else tuple(offset)
            self.learns = {"offset": fading(size, offset_lasts)}

    def read(self, value, covariance=None):
        if self.frame is None or not np.all(np.isfinite(value)):
            return super().read(value, covariance)
        return super().read(self.frame.from_latlon(*value), covariance)

    def message_value(self, z):
        return z if self.frame is None else np.array(self.frame.to_latlon(z))

    def expected(self, x):
        position = x.position_at(self.at)
        return position + self.own(x, "offset") if self.learns else position
