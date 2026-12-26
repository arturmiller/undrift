"""Knowledge: wheels do not slip sideways."""

from __future__ import annotations

from .base import sensor


@sensor(dim=2, noise=0.03, every=0.1)
def NoSideSlip(x, at):
    """The robot moves neither sideways nor up at this point, usually the rear axle.

    This is knowledge rather than a device, so it is applied every ``every`` seconds.
    """
    return x.velocity_at(at)[1:]
