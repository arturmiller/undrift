"""The unscented Kalman filter."""

from __future__ import annotations

import numpy as np

from .base import Expected, Filter, mean


class UKF(Filter):
    """Unscented Kalman filter: send sample states through the functions, no Jacobians."""

    @staticmethod
    def _deviations(P_xx):
        n = len(P_xx)
        L = np.linalg.cholesky(n * P_xx)
        return np.concatenate([L.T, -L.T]), 1.0 / (2 * n)

    def predict(self, x, P_xx, motion, Q):
        D, w = self._deviations(P_xx)
        Y = motion(x.plus(D))
        x, E = mean(Y, w, motion(x))
        return x, w * E.T @ E + Q

    def expect(self, x, P_xx, sensor):
        D, w = self._deviations(P_xx)
        Z = sensor(x.plus(D))
        z = Z.mean(axis=0)
        P_zz = w * (Z - z).T @ (Z - z)
        P_xz = w * D.T @ (Z - z)
        return Expected(z, P_zz, P_xz)

    def cross(self, x, P_xx, motion, after):
        D, w = self._deviations(P_xx)
        return w * D.T @ motion(x.plus(D)).minus(after)
