"""Velocity over the sea floor."""

from __future__ import annotations

from .body_velocity import _BodyVelocity


class DVL(_BodyVelocity):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

    With ``scale`` the filter learns a wrong scale, for example from a wrong speed
    of sound. 0.02 means that it may be off by 2 percent.
    """

    dim = 3
    axes = (0, 1, 2)
    noise = 0.02

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, scale=0.0):
        super().__init__(topic, at, rpy_deg, noise)
        self.learn_scale(scale)
