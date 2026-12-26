"""Depth below the surface."""

from __future__ import annotations

from .base import sensor


@sensor(dim=1, noise=0.05)
def Depth(x, at):
    """Depth of the pressure sensor below the surface, in metres. Positive when under water."""
    return -x.position_at(at)[2:]
