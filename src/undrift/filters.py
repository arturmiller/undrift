"""Interchangeable filters. They see plus, minus and functions, never a sensor type."""

from __future__ import annotations

import numpy as np


class EKF:
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ F.T + Q

    def update(self, x, P, sensor, z):
        H = sensor.jacobian(x)
        r = z - sensor.expected(x)
        S = H @ P @ H.T + sensor.R
        K = np.linalg.solve(S, H @ P).T
        x_new = x.plus(K @ r)
        P_new = P - K @ S @ K.T
        return x_new, 0.5 * (P_new + P_new.T)


class UKF:
    """Unscented Kalman filter: send sample states through the functions, no Jacobians."""

    mean_iterations = 3

    @staticmethod
    def _deviations(P):
        n = len(P)
        L = np.linalg.cholesky(n * P).T
        return np.concatenate([L, -L]), 1.0 / (2 * n)

    def predict(self, x, P, motion, Q):
        D, w = self._deviations(P)
        samples = [motion(x.plus(d)) for d in D]
        mean = motion(x)
        for _ in range(self.mean_iterations):
            E = np.array([s.minus(mean) for s in samples])
            mean = mean.plus(w * E.sum(axis=0))
        E = np.array([s.minus(mean) for s in samples])
        return mean, w * E.T @ E + Q

    def update(self, x, P, sensor, z):
        D, w = self._deviations(P)
        Z = np.array([sensor.expected(x.plus(d)) for d in D])
        z_mean = Z.mean(axis=0)
        E = Z - z_mean
        S = w * E.T @ E + sensor.R
        K = np.linalg.solve(S, w * E.T @ D).T
        x_new = x.plus(K @ (z - z_mean))
        P_new = P - K @ S @ K.T
        return x_new, 0.5 * (P_new + P_new.T)


FILTERS = {"ekf": EKF, "ukf": UKF}
