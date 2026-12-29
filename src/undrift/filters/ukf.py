"""The unscented Kalman filter."""

from __future__ import annotations

import numpy as np

from ..motion import Motion
from ..sensors import Sensor
from ..state import State
from .base import Expected, Filter, mean


class UKF(Filter):
    """Unscented Kalman filter: send sample states through the functions, no Jacobians."""

    @staticmethod
    def _deviations(P_xx: np.ndarray) -> tuple[np.ndarray, float]:
        n = len(P_xx)
        L = np.linalg.cholesky(n * P_xx)
        return np.concatenate([L.T, -L.T]), 1.0 / (2 * n)

    def predict(
        self, x: State, P_xx: np.ndarray, motion: Motion, Q: np.ndarray
    ) -> tuple[State, np.ndarray]:
        D, w = self._deviations(P_xx)
        Y = motion(x.plus(D))
        x, E = mean(Y, w, motion(x))
        return x, w * E.T @ E + Q

    def expect(self, x: State, P_xx: np.ndarray, sensor: Sensor) -> Expected:
        D, w = self._deviations(P_xx)
        Z = sensor(x.plus(D))
        z = Z.mean(axis=0)
        P_zz = w * (Z - z).T @ (Z - z)
        P_xz = w * D.T @ (Z - z)
        return Expected(z, P_zz, P_xz)

    def cross(self, x: State, P_xx: np.ndarray, motion: Motion, after: State) -> np.ndarray:
        D, w = self._deviations(P_xx)
        return w * D.T @ motion(x.plus(D)).minus(after)
