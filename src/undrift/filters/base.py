"""What all filters have in common."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..motion import Motion
from ..state import State, flip, times


class Expected(NamedTuple):
    """What a sensor should measure in the current state, and how sure that is."""

    z: np.ndarray
    P_zz: np.ndarray  # covariance of z, without the noise of the sensor
    P_xz: np.ndarray  # covariance between the state and z


def mean(states: State, weights: np.ndarray | float, guess: State) -> tuple[State, np.ndarray]:
    """The mean of many states, and how much each one differs from it."""
    D = states.minus(guess)
    weights = np.broadcast_to(weights, len(D))
    for _ in range(3):
        guess = guess.plus(weights @ D)
        D = states.minus(guess)
    return guess, D


class Filter:
    """Subclasses provide two methods.

    - ``predict(x, P_xx, motion, Q)`` returns state and covariance after the motion.
    - ``expect(x, P_xx, sensor)`` returns an :class:`Expected`.

    The rest follows from that. ``correct`` can be replaced as well. What else a filter
    wants to remember belongs in ``x.cloud`` and not in the filter itself, because
    late messages make the estimator go back to an earlier state.
    """

    smooths = True  # gives the same result if repeated, which the smoother needs

    def correct(
        self, x: State, P_xx: np.ndarray, expected: Expected, z: np.ndarray, R: np.ndarray
    ) -> tuple[State, np.ndarray]:
        S = expected.P_zz + R
        K = flip(np.linalg.solve(S, flip(expected.P_xz)))
        P_xx_new = P_xx - K @ S @ flip(K)
        return x.plus(times(K, z - expected.z)), 0.5 * (P_xx_new + flip(P_xx_new))

    def cross(self, x: State, P_xx: np.ndarray, motion: Motion, after: State) -> np.ndarray:
        """Covariance between the state before and after ``motion``, only for smoothing."""
        return P_xx @ motion.jacobian(x).T
