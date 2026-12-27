"""Velocity over the sea floor."""

from __future__ import annotations

from ..parts import Vector
from ..state import so3_exp
from .base import sensor


@sensor(
    dim=3,
    noise=0.02,
    tilt=Vector(3, drift=1e-6),
    scale=Vector(1, drift=2e-5),
    bias=Vector(3, drift=1e-4),
)
def DVL(x, at, mount, tilt, scale, bias):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

    The filter can estimate three errors of it. Each is given as how large it may be:
    ``tilt`` if it is not mounted exactly as ``rpy_deg`` says, in radians, ``scale`` for
    example for a wrong speed of sound, 0.02 for 2 percent, and ``bias`` in m/s. For all of
    them it needs another sensor that tells the way, such as GPS.
    """
    velocity = mount.T @ x.velocity_at(at)
    return (1 + scale) * (so3_exp(tilt) @ velocity) + bias
