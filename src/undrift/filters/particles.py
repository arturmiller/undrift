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

from ..state import State
from .base import Expected, flip, mean
from .ekf import EKF


class Cloud(NamedTuple):
    """All particles. ``total`` is the covariance of all together, for which they stand."""

    weights: np.ndarray
    x: State  # many
    P: np.ndarray  # one covariance for each
    total: np.ndarray


class ExpectedByEach(NamedTuple):
    """Like :class:`Expected`, and what each particle expects."""

    z: np.ndarray
    spread: np.ndarray
    cross: np.ndarray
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

    def __init__(self, n=1000, angle_deg=30.0, distance=5.0, seed=0):
        self.n = n
        self.limits = {"rotation": np.radians(angle_deg), "position": distance}
        self.random = np.random.default_rng(seed)

    def predict(self, x, P, motion, Q):
        cloud = self._cloud(x, P)
        if len(cloud.weights) == 1 and not self._too_uncertain(cloud, "rotation"):
            return super().predict(x, P, motion, Q)
        w, states, covariances = self._split(cloud, "rotation")
        states, covariances = super().predict(states, covariances, motion, Q)
        return self._together(w, states, covariances, motion(x))

    def expect(self, x, P, sensor):
        cloud = self._cloud(x, P)
        if len(cloud.weights) == 1 and not any(self._too_uncertain(cloud, p) for p in self.limits):
            return super().expect(x, P, sensor)
        # Before the first motion there is only one guess. A GPS beside the centre would turn it
        # by any angle, and its covariance would not turn along.
        cloud = Cloud(*self._split(cloud, "rotation"), P)
        if self._too_uncertain(cloud, "position"):
            bends = self._bends(cloud, sensor, "position")
            if np.any(bends**2 > np.diag(sensor.R)):  # not straight, so one EKF would go wrong
                cloud = Cloud(*self._split(cloud, "position"), P)
        w, each = cloud.weights, super().expect(cloud.x, cloud.P, sensor)

        # An EKF takes the circle around a beacon for a line, and is soon sure of a wrong
        # place. So what is not straight counts as additional uncertainty.
        bends = self._bends(cloud, sensor, "rotation", "position")
        spread = each.spread + 2 * np.einsum("kni,knj->nij", bends, bends)
        each = Expected(each.z + bends.sum(axis=0), spread, each.cross)

        z = w @ each.z
        Z, D = each.z - z, cloud.x.minus(x)
        spread = np.tensordot(w, each.spread, 1) + (w * Z.T) @ Z
        cross = np.tensordot(w, each.cross, 1) + (w * D.T) @ Z
        return ExpectedByEach(z, spread, cross, each, cloud)

    def correct(self, x, P, expected, z, R):
        if isinstance(expected, Expected):
            return super().correct(x, P, expected, z, R)
        cloud, each = expected.cloud, expected.each
        states, covariances = super().correct(cloud.x, cloud.P, each, z, R)

        # Those that expected something else lose weight
        S, error = each.spread + R, z - each.z
        d = np.sum(error * np.linalg.solve(S, error[..., None])[..., 0], axis=1)
        log = np.log(cloud.weights) - 0.5 * (d + np.linalg.slogdet(S)[1])
        weights = np.exp(log - log.max())
        alive = weights > self.unlikely
        weights = weights[alive] / weights[alive].sum()
        return self._together(weights, states.pick(alive), covariances[alive], x)

    def _cloud(self, x, P) -> Cloud:
        """The particles, or a single one if there are none.

        Also if the estimator has changed the covariance, because the filter was wrong or
        an IMU has failed. Then the old particles are no longer valid.
        """
        if x.cloud is not None and x.cloud.total is P:
            return x.cloud
        return Cloud(np.ones(1), x.plus(np.zeros((1, x.dim))), P[None], P)

    def _together(self, weights, states, covariances, guess):
        """The one estimate that goes on, with the particles attached unless they agree."""
        x, D = mean(states, weights, guess)
        apart = (weights * D.T) @ D
        P = np.tensordot(weights, covariances, 1) + apart
        P = 0.5 * (P + flip(P))
        if any(self._size(x, apart, part) > 0.25 for part in self.limits):
            x.cloud = Cloud(weights, states, covariances, P)
        return x, P

    def _size(self, x, P, part) -> float:
        """The largest variance in a part of the state, compared with its limit."""
        diagonal = np.einsum("...ii->...i", P)[..., x.layout[part]]
        return np.max(diagonal) / self.limits[part] ** 2

    def _too_uncertain(self, cloud, part) -> bool:
        return self._size(cloud.x, cloud.P, part) > 1

    def _moves(self, cloud, *parts):
        """How each particle is uncertain in some parts of the state.

        Independent moves of the whole state, one standard deviation long, and their variances
        compared with the limits. What depends on these parts moves along.
        """
        where = np.concatenate([np.r_[cloud.x.layout[part]] for part in parts])
        limits = np.repeat([self.limits[part] for part in parts], 3)
        inner = cloud.P[:, where[:, None], where] / np.outer(limits, limits)
        size, axes = np.linalg.eigh(inner)
        size = np.maximum(size, 1e-12)
        moves = cloud.P[..., where] @ (axes / limits[:, None]) / np.sqrt(size)[:, None, :]
        return moves, size

    def _bends(self, cloud, sensor, *parts):
        """How far the measurement is from a straight line, for each move and particle."""
        moves, _ = self._moves(cloud, *parts)
        middle = sensor(cloud.x)
        return np.array([
            0.5 * (sensor(cloud.x.plus(move)) + sensor(cloud.x.plus(-move))) - middle
            for move in np.moveaxis(moves, -1, 0)
        ])  # fmt: skip

    def _split(self, cloud, part):
        """Replace particles that are too uncertain by several more certain ones.

        The covariance becomes a sum: one part stays inside each particle, the other one says
        how far they are apart. Both together are exactly what it was, so nothing gets
        lost that is known already, such as the distance to a beacon.
        """
        if not self._too_uncertain(cloud, part):
            return cloud.weights, cloud.x, cloud.P
        copies = max(1, self.n // len(cloud.weights))
        i = np.repeat(np.arange(len(cloud.weights)), copies)
        moves, size = self._moves(cloud, part)
        moves = moves * np.sqrt(np.maximum(size - 0.5, 0.0) / size)[:, None, :]
        dice = self.random.normal(size=(len(i), moves.shape[-1]))
        x = cloud.x.pick(i).plus(np.einsum("nij,nj->ni", moves[i], dice))
        return cloud.weights[i] / copies, x, (cloud.P - moves @ flip(moves))[i]
