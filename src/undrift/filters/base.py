"""What all filters have in common."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..state import rotate


class Expected(NamedTuple):
    """What a sensor should measure in the current state, and how sure that is."""

    z: np.ndarray
    spread: np.ndarray  # covariance of z, without the noise of the sensor
    cross: np.ndarray  # covariance between the state and z


def flip(M):
    """The transpose of a matrix, or of each of many."""
    return M.T if M.ndim == 2 else np.swapaxes(M, -1, -2)


def mean(states, weights, guess):
    """The mean of many states, and how much each one differs from it."""
    D = states.minus(guess)
    weights = np.broadcast_to(weights, len(D))
    for _ in range(3):
        guess = guess.plus(weights @ D)
        D = states.minus(guess)
    return guess, D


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
