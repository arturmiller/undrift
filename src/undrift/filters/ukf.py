"""The unscented Kalman filter."""

from __future__ import annotations

import numpy as np

from .base import Expected, Filter, mean


class UKF(Filter):
    """Unscented Kalman filter: send sample states through the functions, no Jacobians."""

    @staticmethod
    def _deviations(P):
        n = len(P)
        L = np.linalg.cholesky(n * P).T
        return np.concatenate([L, -L]), 1.0 / (2 * n)

    def predict(self, x, P, motion, Q):
        D, w = self._deviations(P)
        x, E = mean(motion(x.plus(D)), w, motion(x))
        return x, w * E.T @ E + Q

    def expect(self, x, P, sensor):
        D, w = self._deviations(P)
        Z = sensor(x.plus(D))
        z = Z.mean(axis=0)
        return Expected(z, w * (Z - z).T @ (Z - z), w * D.T @ (Z - z))

    def cross(self, x, P, motion, after):
        D, w = self._deviations(P)
        return w * D.T @ motion(x.plus(D)).minus(after)
