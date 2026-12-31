"""A particle filter for robots that do not know where they are or which way they look.

A Kalman filter has one guess and how wrong it may be. That fails if the heading could be
anything, or if a distance fits to every point of a circle. Particles are many guesses at once.
Measurements decide which of them survive.

A guess at every value of the state would need more particles than any computer can
handle, because there are 15 values or more. So each particle is a small EKF itself. Particles
only differ where one EKF is not enough: in orientation and position, as long as these are
uncertain. As soon as the survivors agree, they are merged into one, and the filter goes on
as an ordinary EKF, at the same speed. If it gets lost later, particles appear again.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..arrays import ArrayK, ArrayKxNxN, ArrayM, ArrayMxM, ArrayNxM, ArrayNxN
from ..motion import MotionStep
from ..sensors import Sensor
from ..state import State, flip, times
from .base import Expected, mean
from .ekf import EKF


class Cloud(NamedTuple):
    """All particles. ``total`` is the covariance of all together, for which they stand."""

    weights: ArrayK
    x: State  # many
    P_xx: ArrayKxNxN  # one covariance for each
    total: ArrayNxN


class ExpectedByEach(NamedTuple):
    """Like :class:`Expected`, and what each particle expects."""

    z: ArrayM
    P_zz: ArrayMxM
    P_xz: ArrayNxM
    each: Expected
    cloud: Cloud


class Particles(EKF):
    """Many EKFs that compete, each with a different guess.

    ``n`` is the largest number of them. One EKF alone is trusted up to an uncertainty of
    ``angle_deg`` in orientation and, for sensors that are not straight, ``distance`` metres in
    position. If beacons are only a few metres away, ``distance`` has to be smaller.
    """

    smooths = False
    unlikely = 1e-6  # particles that are so much less likely than the best one are dropped

    def __init__(
        self, n: int = 1000, angle_deg: float = 30.0, distance: float = 5.0, seed: int = 0
    ) -> None:
        self.n = n
        self.limits = {"C_wb": np.radians(angle_deg), "position_w": distance}
        self.random = np.random.default_rng(seed)

    def predict(
        self, x: State, P_xx: ArrayNxN, motion: MotionStep, Q: ArrayNxN
    ) -> tuple[State, ArrayNxN]:
        cloud = self._cloud(x, P_xx)
        if len(cloud.weights) == 1 and not self._too_uncertain(cloud, "C_wb"):
            return super().predict(x, P_xx, motion, Q)
        w, states, covariances = self._split(cloud, "C_wb")
        states, covariances = super().predict(states, covariances, motion, Q)
        return self._together(w, states, covariances, motion(x))

    def expect(
        self, x: State, P_xx: ArrayNxN, sensor: Sensor
    ) -> Expected | ExpectedByEach:
        cloud = self._cloud(x, P_xx)
        if len(cloud.weights) == 1 and not any(self._too_uncertain(cloud, p) for p in self.limits):
            return super().expect(x, P_xx, sensor)
        # Before the first motion there is only one guess. A GPS beside the centre would turn it
        # by any angle, and its covariance would not turn along.
        cloud = Cloud(*self._split(cloud, "C_wb"), P_xx)
        if self._too_uncertain(cloud, "position_w"):
            bends = self._bends(cloud, sensor, "position_w")
            if np.any(bends**2 > np.diag(sensor.R)):  # not straight, so one EKF would go wrong
                cloud = Cloud(*self._split(cloud, "position_w"), P_xx)
        w, each = cloud.weights, super().expect(cloud.x, cloud.P_xx, sensor)

        # An EKF takes the circle around a beacon for a line, and is soon sure of a wrong
        # place. So what is not straight counts as additional uncertainty.
        bends = self._bends(cloud, sensor, "C_wb", "position_w")
        P_zz = each.P_zz + 2 * np.einsum("kni,knj->nij", bends, bends)
        each = Expected(each.z + bends.sum(axis=0), P_zz, each.P_xz)

        z = w @ each.z
        Z, D = each.z - z, cloud.x.minus(x)
        P_zz = np.tensordot(w, each.P_zz, 1) + (w * Z.T) @ Z
        P_xz = np.tensordot(w, each.P_xz, 1) + (w * D.T) @ Z
        return ExpectedByEach(z, P_zz, P_xz, each, cloud)

    def correct(
        self,
        x: State,
        P_xx: ArrayNxN,
        expected: Expected | ExpectedByEach,
        z: ArrayM,
        R: ArrayMxM,
    ) -> tuple[State, ArrayNxN]:
        if not isinstance(expected, ExpectedByEach):  # no particles, an ordinary EKF
            return super().correct(x, P_xx, expected, z, R)
        cloud, each = expected.cloud, expected.each
        states, covariances = super().correct(cloud.x, cloud.P_xx, each, z, R)

        # Those that expected something else lose weight
        S, error = each.P_zz + R, z - each.z
        d = np.sum(error * np.linalg.solve(S, error[..., None])[..., 0], axis=1)
        log = np.log(cloud.weights) - 0.5 * (d + np.linalg.slogdet(S)[1])
        weights = np.exp(log - log.max())
        alive = weights > self.unlikely
        weights = weights[alive] / weights[alive].sum()
        return self._together(weights, states.pick(alive), covariances[alive], x)

    def _cloud(self, x: State, P_xx: ArrayNxN) -> Cloud:
        """The particles, or a single one if there are none.

        Also if the estimator has changed the covariance, because the filter was wrong or
        an IMU has failed. Then the old particles are no longer valid.
        """
        if x.cloud is not None and x.cloud.total is P_xx:
            return x.cloud
        return Cloud(np.ones(1), x.plus(np.zeros((1, x.dim))), P_xx[None], P_xx)

    def _together(
        self, weights: ArrayK, states: State, covariances: ArrayKxNxN, guess: State
    ) -> tuple[State, ArrayNxN]:
        """The one estimate that goes on, with the particles attached unless they agree."""
        x, D = mean(states, weights, guess)
        apart = (weights * D.T) @ D
        P_xx = np.tensordot(weights, covariances, 1) + apart
        P_xx = 0.5 * (P_xx + flip(P_xx))
        if any(self._size(x, apart, part) > 0.25 for part in self.limits):
            x.cloud = Cloud(weights, states, covariances, P_xx)
        return x, P_xx

    def _size(self, x: State, P_xx: np.ndarray, part: str) -> float:
        """The largest variance in a part of the state, compared with its limit."""
        diagonal = np.einsum("...ii->...i", P_xx)[..., x.layout[part]]
        return np.max(diagonal) / self.limits[part] ** 2

    def _too_uncertain(self, cloud: Cloud, part: str) -> bool:
        return self._size(cloud.x, cloud.P_xx, part) > 1

    def _moves(self, cloud: Cloud, *parts: str) -> tuple[np.ndarray, np.ndarray]:
        """How each particle is uncertain in some parts of the state.

        Independent moves of the whole state, one standard deviation long, and their variances
        compared with the limits. What depends on these parts moves along. They are the columns
        of a matrix for each particle.
        """
        where = np.concatenate([np.r_[cloud.x.layout[part]] for part in parts])
        limits = np.repeat([self.limits[part] for part in parts], 3)
        inner = cloud.P_xx[:, where[:, None], where] / np.outer(limits, limits)
        size, axes = np.linalg.eigh(inner)
        size = np.maximum(size, 1e-12)
        moves = cloud.P_xx[..., where] @ (axes / limits[:, None]) / np.sqrt(size)[:, None, :]
        return moves, size

    def _bends(self, cloud: Cloud, sensor: Sensor, *parts: str) -> np.ndarray:
        """How far the measurement is from a straight line, by move, particle and value."""
        moves, _ = self._moves(cloud, *parts)
        middle = sensor(cloud.x)
        return np.array([
            0.5 * (sensor(cloud.x.plus(move)) + sensor(cloud.x.plus(-move))) - middle
            for move in np.moveaxis(moves, -1, 0)
        ])  # fmt: skip

    def _split(self, cloud: Cloud, part: str) -> tuple[ArrayK, State, ArrayKxNxN]:
        """Replace particles that are too uncertain by several more certain ones.

        The covariance becomes a sum: one part stays inside each particle, the other one says
        how far they are apart. Both together are exactly what it was, so nothing gets
        lost that is known already, such as the distance to a beacon.
        """
        if not self._too_uncertain(cloud, part):
            return cloud.weights, cloud.x, cloud.P_xx
        copies = max(1, self.n // len(cloud.weights))
        i = np.repeat(np.arange(len(cloud.weights)), copies)
        M, size = self._moves(cloud, part)
        M = M * np.sqrt(np.maximum(size - 0.5, 0.0) / size)[:, None, :]
        u = self.random.normal(size=(len(i), M.shape[-1]))
        x = cloud.x.pick(i).plus(times(M[i], u))
        return cloud.weights[i] / copies, x, (cloud.P_xx - M @ flip(M))[i]
