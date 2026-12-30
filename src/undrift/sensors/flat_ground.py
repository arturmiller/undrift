"""Knowledge: the ground is level."""

from __future__ import annotations

from ..arrays import Array2
from ..state import State
from .base import Sensor


class FlatGround(Sensor):
    """The ground is roughly level, so roll and pitch are about zero.

    ``noise`` is how much they really vary, in radians. Like :class:`NoSideSlip`
    this is knowledge and is applied every ``every`` seconds.
    """

    dim = 2
    noise = 0.04
    every = 0.5
    gives_level = True

    @staticmethod
    def h(x: State) -> Array2:
        return x.C_wb[2, :2]  # the forward and left axes point neither up nor down
