"""Decides whether to believe a measurement.

A measurement that is far from what the filter expects is an outlier, a sensor
that fails, or a sign that the filter itself has gone wrong. One reading cannot
tell which, so it is left out at first. If the sensor goes on like that, it is

- ignored, if its readings do not fit each other, if it keeps repeating the same
  value, or if another sensor would have noticed were it right,
- followed otherwise, because then the filter was wrong. That happens after
  ``patience`` seconds. A sensor that jumped from one reading to the next has to
  insist longer, because filters drift away and sensors jump.

Without an IMU, that the robot carries on as before is no more than a guess. So three
readings in a row are enough to overrule it.
"""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from math import erfc, exp, gamma, sqrt
from typing import NamedTuple

import numpy as np

REPEATS = "it repeats the same value"
LIMIT = 4.5  # as rare as this many standard deviations of a single value
MIN_READINGS = 4  # before a sensor may overrule the filter
SCATTER = 9.0  # how much its readings may differ, relative to what the filter expects
BACK = 3  # readings in a row have to fit before the dispute is over
SUDDEN = 6  # times the patience for a sensor that jumped


@cache
def limit(n) -> float:
    """What the squared, normalized error of ``n`` values stays below (chi-squared)."""

    def tail(x):
        """Probability of more than x."""
        k, p = (1, erfc(sqrt(x / 2))) if n % 2 else (2, exp(-x / 2))
        while k < n:
            p += (x / 2) ** (k / 2) * exp(-x / 2) / gamma(k / 2 + 1)
            k += 2
        return p

    low, high = 0.0, 100.0 + 10 * n
    for _ in range(60):
        middle = 0.5 * (low + high)
        low, high = (middle, high) if tail(middle) > erfc(LIMIT / sqrt(2)) else (low, middle)
    return high


class Fit(NamedTuple):
    """A sensor that was last believed at time ``t``."""

    t: float
    z: np.ndarray
    since: float  # it has had this very value
    moved: float = -np.inf  # when the filter last gave in to another sensor


class Dispute(NamedTuple):
    """A sensor and the filter disagree since ``since``."""

    since: float
    last: float
    z: np.ndarray
    same_since: float
    sudden: bool
    fitted: float | None  # when it was last believed
    errors: tuple = ()  # normalized by what the filter expects
    verdict: str = ""  # why it is ignored, already reported
    fits: int = 0  # readings in a row that fit


def _sensitivity(P, expected):
    """The Jacobian of the sensor. Filters without one have it in their covariances."""
    return np.linalg.solve(P, expected.cross).T


def _explained(x, P, expected, error):
    """The change of the state that makes the sensor expect ``error`` more.

    Only of what the sensor is there for. Through lever arms and correlations a
    large error would otherwise turn into an absurd tilt or bias.
    """
    H = _sensitivity(P, expected)
    parts = [n for n, part in x.layout.items() if np.any(np.abs(H[:, part]) > 1e-6)]
    if "position" in parts:
        parts = ["position"]
    elif "velocity" in parts:
        parts = [n for n in parts if n in ("velocity", "angular_velocity")]
    D = np.zeros_like(P)
    for part in (x.layout[n] for n in parts):
        D[part, part] = P[part, part]
    cross = D @ H.T
    return cross @ np.linalg.pinv(H @ cross, rcond=1e-6) @ error


def distance(error, S) -> float:
    return float(error @ np.linalg.solve(S, error))


class Watch:
    """Keeps an eye on all corrections of one estimator.

    ``state`` is all it remembers. It is replaced, never changed, so that the
    estimator can go back in time with it.
    """

    KEEP = 50  # errors per dispute

    def __init__(self, sensors, patience, report):
        self.sensors, self.patience, self.report = sensors, patience, report
        self.state = {}  # topic -> Fit or Dispute

    def judge(self, t, sensor, x, P, z, R, expect):
        """Returns P, larger if the filter was wrong, and what to expect from the sensor.

        Returns None if the reading is to be left out.
        """
        expected = expect(x, P, sensor)
        if self.patience is None:
            return P, expected
        topic, error = sensor.topic, z - expected.z
        S = expected.spread + R
        d = distance(error, S)
        before = self.state.get(topic)
        known = hasattr(sensor, "every")  # always says the same
        same = before is not None and not known and np.array_equal(before.z, z)
        same_since = (before.since if isinstance(before, Fit) else before.same_since) if same else t
        if d <= limit(len(z)):
            fits = self._fits(t, topic, before, Fit(t, z, same_since))
            return (P, expected) if fits else None
        if isinstance(before, Dispute) and t - before.last <= self.patience:
            dispute = before
            if before.verdict == REPEATS and not same:  # no longer stuck, so a new start
                dispute = before._replace(since=t, errors=())
        else:
            sudden = isinstance(before, Fit) and before.moved < before.t >= t - self.patience
            fitted = before.t if isinstance(before, Fit) else None
            dispute = Dispute(t, t, z, same_since, sudden and d > 4 * limit(len(z)), fitted)
        errors = (*dispute.errors, np.linalg.solve(np.linalg.cholesky(S), error))[-self.KEEP :]
        dispute = dispute._replace(last=t, z=z, same_since=same_since, errors=errors, fits=0)
        if self._manoeuvre(x, P, expected, errors):
            shift = _explained(x, P, expected, error)
            P_new = P + np.outer(shift, shift)
            self._remember(topic, Fit(t, z, same_since))
            return P_new, expect(x, P_new, sensor)
        if t - dispute.since < self.patience or len(errors) < MIN_READINGS:
            self._remember(topic, dispute)
            return None
        if other := self._stuck(t, topic, dispute):
            seen = self.state[other]
            self.report(t, f"{other} is ignored, {REPEATS}")
            self._remember(other, Dispute(t, t, seen.z, seen.since, False, t, verdict=REPEATS))
            # It has misled the filter, so nothing is known any more about what it measures.
            wrong = expect(x, P, self.sensors[other])
            misled = _explained(x, P, wrong, np.eye(len(seen.z)))
            P = P + np.max(np.abs(seen.z)) ** 2 * misled @ misled.T
            shift = _explained(x, P, expect(x, P, sensor), error)
            verdict, P_new = "", self._unsure(t, x, P, shift, dispute, heading=False)
        else:
            verdict, P_new = self._decide(t, sensor, x, P, error, expected, dispute)
        if P_new is not None:
            # After that, others may disagree at once without having jumped.
            self.state = {
                k: v._replace(sudden=False) if isinstance(v, Dispute) else v._replace(moved=t)
                for k, v in self.state.items()
            }
            self.report(t, f"{topic} has disagreed for {t - dispute.since:.0f} s, following it now")
            self._remember(topic, Fit(t, z, same_since))
            return P_new, expect(x, P_new, sensor)
        if verdict and not dispute.verdict:
            self.report(t, f"{topic} is ignored, {verdict}")
        self._remember(topic, dispute._replace(verdict=verdict or dispute.verdict))
        return None

    def _fits(self, t, topic, before, fit) -> bool:
        """Whether to use a reading that fits. One alone may do so by chance."""
        if not isinstance(before, Dispute):
            self._remember(topic, fit)
            return True
        stuck = before.verdict == REPEATS and fit.since < before.last
        fits = 0 if stuck else before.fits + 1
        if fits < BACK:
            self._remember(topic, before._replace(fits=fits, last=t, z=fit.z, same_since=fit.since))
            return not before.verdict
        if before.verdict:
            self.report(t, f"{topic} fits again")
        self._remember(topic, fit)
        return True

    def _manoeuvre(self, x, P, expected, errors) -> bool:
        """Without an IMU: has the robot changed its speed or turn rate by itself?"""
        if "angular_velocity" not in x.layout or len(errors) < 3:
            return False
        H = _sensitivity(P, expected)
        if np.any(np.abs(H[:, x.layout["position"]]) > 1e-6):
            return False  # no robot jumps to another place
        return all(
            a @ b > 0.5 * np.linalg.norm(a) * np.linalg.norm(b) for a, b in pairwise(errors[-3:])
        )

    def _stuck(self, t, topic, dispute) -> str | None:
        """Another sensor that has repeated one value while the filter drifted away."""
        if dispute.sudden:
            return None
        for other, seen in self.state.items():
            if (
                other != topic
                and isinstance(seen, Fit)
                and t - seen.t <= self.patience
                and seen.t - seen.since >= self.patience
                and np.any(seen.z)  # zero is normal for a robot that stands still
            ):
                return other
        return None

    def _remember(self, topic, value):
        self.state = {**self.state, topic: value}

    def _decide(self, t, sensor, x, P, error, expected, dispute):
        """Why to ignore the sensor, or the covariance to follow it with, or neither yet."""
        if t - dispute.same_since >= self.patience:
            return REPEATS, None
        # They may grow steadily, as they do if the filter has a wrong velocity.
        recent = np.array(dispute.errors[-max(MIN_READINGS, len(dispute.errors) // 2) :])
        steps = np.vander(np.arange(len(recent)), 2)
        trend = steps @ np.linalg.lstsq(steps, recent, rcond=None)[0]
        if np.sum((recent - trend) ** 2) > SCATTER * (len(recent) - 2) * len(error):
            return "its readings do not fit each other", None
        shift = _explained(x, P, expected, error)
        moved = x.plus(shift)
        for topic, seen in self.state.items():
            if topic == sensor.topic or isinstance(seen, Dispute) or t - seen.t > self.patience:
                continue
            other = self.sensors[topic]
            change = other.expected(moved) - other.expected(x)
            if distance(change, other.R) > limit(len(change)):
                return f"{topic} contradicts it", None
        if dispute.sudden and t - dispute.since < SUDDEN * self.patience:
            return "it jumped", None
        return "", self._unsure(t, x, P, shift, dispute)

    def _unsure(self, t, x, P, shift, dispute, heading=True):
        """P, large enough for the filter to be wrong by ``shift``."""
        if dispute.fitted is not None and not dispute.sudden:
            # A position error that has built up comes from a wrong speed or heading.
            shift = shift.copy()
            missing = shift[x.layout["position"]] / (t - dispute.fitted)
            shift[x.layout["velocity"]] += missing
            if heading:
                turn = np.linalg.norm(missing) / max(np.linalg.norm(x["velocity"]), 0.1)
                shift[x.layout["rotation"]][2] += min(1.0, turn)
        P = P.copy()
        for name, part in x.layout.items():
            s = shift[part]
            # In any direction, but not for turns: a wrong heading says nothing about tilt.
            P[part, part] += np.outer(s, s) if name == "rotation" else s @ s * np.eye(len(s))
        return P
