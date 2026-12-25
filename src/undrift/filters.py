"""Interchangeable filters. They see plus, minus and functions, never a sensor type."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np


class Expected(NamedTuple):
    """What a sensor should measure in the current state, and how sure that is."""

    z: np.ndarray
    spread: np.ndarray  # covariance of z, without the noise of the sensor
    cross: np.ndarray  # covariance between the state and z


class Filter:
    """Subclasses provide ``predict`` and ``expect``."""

    def cross(self, x, P, motion, after):
        """Covariance between the state before and after ``motion``, only for smoothing."""
        return P @ motion.jacobian(x).T

    def correct(self, x, P, expected, z, R):
        S = expected.spread + R
        K = np.linalg.solve(S, expected.cross.T).T
        P_new = P - K @ S @ K.T
        return x.plus(K @ (z - expected.z)), 0.5 * (P_new + P_new.T)


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ F.T + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        cross = P @ H.T
        return Expected(sensor.expected(x), H @ cross, cross)


class UKF(Filter):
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

    def cross(self, x, P, motion, after):
        D, w = self._deviations(P)
        return w * D.T @ np.array([motion(x.plus(d)).minus(after) for d in D])

    def expect(self, x, P, sensor):
        D, w = self._deviations(P)
        Z = np.array([sensor.expected(x.plus(d)) for d in D])
        z = Z.mean(axis=0)
        return Expected(z, w * (Z - z).T @ (Z - z), w * D.T @ (Z - z))


FILTERS = {"ekf": EKF, "ukf": UKF}
