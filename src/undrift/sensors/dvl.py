"""Velocity over the sea floor."""

from __future__ import annotations

from .body_velocity import _BodyVelocity


class DVL(_BodyVelocity):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log."""

    dim = 3
    axes = (0, 1, 2)
    noise = 0.02
