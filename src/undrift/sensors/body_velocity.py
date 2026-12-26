"""What wheels, a DVL and the lack of side slip have in common."""

from __future__ import annotations

from .base import Learned, Sensor


class _BodyVelocity(Sensor):
    """Velocity of the mounting point along some axes of the sensor frame."""

    axes = (0, 1, 2)

    def learn_scale(self, scale):
        """``scale`` is how wrong the scale may be, 0.05 for 5 percent."""
        if scale:
            self.learns = {"scale": Learned(scale, scale / 1000)}

    def expected(self, x):
        velocity = (self.R_mount.T @ x.velocity_at(self.at))[list(self.axes)]
        return velocity * (1 + self.own(x, "scale")) if self.learns else velocity
