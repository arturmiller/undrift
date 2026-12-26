"""Velocity over the sea floor."""

from __future__ import annotations

from ..parts import Vector
from .body_velocity import _BodyVelocity


class DVL(_BodyVelocity):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

    With ``scale`` the filter estimates a wrong scale, for example from a wrong speed
    of sound. 0.02 means that it may be off by 2 percent. With ``bias``, in m/s, it
    estimates an error that is added to every reading. For both it needs another sensor
    that tells the way, such as GPS.
    """

    dim = 3
    axes = (0, 1, 2)
    noise = 0.02
    bias = Vector(3)

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        noise=None,
        scale=0.0,
        bias=0.0,
        bias_walk=1e-4,
    ):
        super().__init__(topic, at, rpy_deg, noise)
        self.scale = Vector(1, start=scale, drift=scale / 1000)
        self.bias = Vector(3, start=bias, drift=bias_walk)

    def expected(self, x):
        return super().expected(x) + x[self.bias]
