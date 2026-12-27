"""What all filters have in common."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..state import flip, times


class Expected(NamedTuple):
    """What a sensor should measure in the current state, and how sure that is."""

    z: np.ndarray
    P_zz: np.ndarray  # covariance of z, without the noise of the sensor
    P_xz: np.ndarray  # covariance between the state and z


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
        S = expected.P_zz + R
        K = flip(np.linalg.solve(S, flip(expected.P_xz)))
        P_new = P - K @ S @ flip(K)
        return x.plus(times(K, z - expected.z)), 0.5 * (P_new + flip(P_new))

    def cross(self, x, P, motion, after):
        """Covariance between the state before and after ``motion``, only for smoothing."""
        return P @ motion.jacobian(x).T
