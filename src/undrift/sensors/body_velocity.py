"""What wheels, a DVL and the lack of side slip have in common."""

from __future__ import annotations

from .base import Sensor


class _BodyVelocity(Sensor):
    """Velocity of the mounting point along some axes of the sensor frame."""

    axes = (0, 1, 2)

    def expected(self, x):
        return (self.R_mount.T @ x.velocity_at(self.at))[list(self.axes)]
