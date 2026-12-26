"""Knowledge: the ground is level."""

from __future__ import annotations

import numpy as np

from .base import Sensor


class FlatGround(Sensor):
    """The ground is roughly level, so roll and pitch are about zero.

    ``noise`` is how much they really vary, in radians. Like :class:`NoSideSlip`
    this is knowledge and is applied every ``every`` seconds.
    """

    dim = 2
    noise = 0.04
    needs_mount = False
    gives_level = True

    def __init__(self, noise=None, every=0.5):
        super().__init__("flat_ground", noise=noise)
        self.every = every
        self.value = np.zeros(self.dim)

    def expected(self, x):
        return x.rotation[2, :2]  # the forward and left axes point neither up nor down
