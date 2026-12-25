"""Interchangeable filters. They see plus, minus and functions, never a sensor type.

A filter of your own needs two methods, see :class:`Filter`. :class:`EKF` shows how little
that can be. It gets four functions to work with, which take one state or many at once:

- ``motion(x)`` and ``motion.jacobian(x)``, the next state and its derivative,
- ``sensor(x)`` and ``sensor.jacobian(x)``, the measurement to expect and its derivative.

``x.plus(d)`` adds a small change, ``x.minus(y)`` is the difference. ``x.plus(D)`` with a matrix
gives many states, one for each row of D.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .state import rotate


class Expected(NamedTuple):
    """What a sensor should measure in the current state, and how sure that is."""

    z: np.ndarray
    spread: np.ndarray  # covariance of z, without the noise of the sensor
    cross: np.ndarray  # covariance between the state and z


def flip(M):
    """The transpose of a matrix, or of each of many."""
    return M.T if M.ndim == 2 else np.swapaxes(M, -1, -2)


class Filter:
    """Subclasses provide two methods.

    - ``predict(x, P, motion, Q)`` returns state and covariance after the motion.
    - ``expect(x, P, sensor)`` returns an :class:`Expected`.

    The rest follows from that. ``correct`` can be replaced as well. What else a filter
    wants to remember belongs in ``x.cloud`` and not in the filter itself, because
    late messages make the estimator go back to an earlier state.
    """

    smooths = True  # gives the same result if repeated, which the smoother needs

    def correct(self, x, P, expected, z, R):
        S = expected.spread + R
        K = flip(np.linalg.solve(S, flip(expected.cross)))
        P_new = P - K @ S @ flip(K)
        return x.plus(rotate(K, z - expected.z)), 0.5 * (P_new + flip(P_new))

    def cross(self, x, P, motion, after):
        """Covariance between the state before and after ``motion``, only for smoothing."""
        return P @ motion.jacobian(x).T


class EKF(Filter):
    """Extended Kalman filter: linearize with Jacobians."""

    def predict(self, x, P, motion, Q):
        F = motion.jacobian(x)
        return motion(x), F @ P @ flip(F) + Q

    def expect(self, x, P, sensor):
        H = sensor.jacobian(x)
        cross = P @ flip(H)
        return Expected(sensor(x), H @ cross, cross)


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


def mean(states, weights, guess):
    """The mean of many states, and how much each one differs from it."""
    D = states.minus(guess)
    weights = np.broadcast_to(weights, len(D))
    for _ in range(3):
        guess = guess.plus(weights @ D)
        D = states.minus(guess)
    return guess, D
