"""Knowledge: wheels do not slip sideways."""

from __future__ import annotations

import numpy as np

from .body_velocity import _BodyVelocity


class NoSideSlip(_BodyVelocity):
    """The robot moves neither sideways nor up at this point, usually the rear axle.

    This is knowledge rather than a device, so it is applied every ``every`` seconds.
    """

    dim = 2
    axes = (1, 2)
    noise = 0.03

    def __init__(self, at=None, noise=None, every=0.1):
        super().__init__("no_side_slip", at=at, noise=noise)
        self.every = every
        self.value = np.zeros(self.dim)
