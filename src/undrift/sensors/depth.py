"""Depth below the surface."""

from __future__ import annotations

import numpy as np

from ..state import State
from .base import Sensor


class Depth(Sensor):
    """Depth of the pressure sensor below the surface, in metres. Positive when under water."""

    dim = 1
    noise = 0.05

    @staticmethod
    def h(x: State, at: np.ndarray) -> np.ndarray:
        return -x.position_w(at)[2:]
