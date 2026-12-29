"""Knowledge: wheels do not slip sideways."""

from __future__ import annotations

import numpy as np

from ..state import State
from .base import Sensor


class NoSideSlip(Sensor):
    """The robot moves neither sideways nor up at this point, usually the rear axle.

    This is knowledge rather than a device, so it is applied every ``every`` seconds.
    """

    dim = 2
    noise = 0.03
    every = 0.1

    @staticmethod
    def h(x: State, at: np.ndarray) -> np.ndarray:
        return x.velocity_b(at)[1:]
