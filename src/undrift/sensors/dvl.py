"""Velocity over the sea floor."""

from __future__ import annotations

import numpy as np

from ..parts import Vector
from ..state import State, so3_exp
from .base import Sensor


class DVL(Sensor):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

    The filter can estimate three errors of it. Each is given as how large it may be:
    ``tilt`` if it is not mounted exactly as ``rpy_deg`` says, in radians, ``scale`` for
    example for a wrong speed of sound, 0.02 for 2 percent, and ``bias`` in m/s. For all of
    them it needs another sensor that tells the way, such as GPS.
    """

    dim = 3
    noise = 0.02
    tilt = Vector(3, drift=1e-6)
    scale = Vector(1, drift=2e-5)
    bias = Vector(3, drift=1e-4)

    @staticmethod
    def h(
        x: State,
        at: np.ndarray,
        C_bs: np.ndarray,
        tilt: np.ndarray,
        scale: np.ndarray,
        bias: np.ndarray,
    ) -> np.ndarray:
        v_s = C_bs.T @ x.velocity_b(at)
        return (1 + scale) * (so3_exp(tilt) @ v_s) + bias
