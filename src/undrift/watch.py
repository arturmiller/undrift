"""Decides whether to believe a measurement.

A measurement that is far from what the filter expects is an outlier, a sensor
that fails, or a sign that the filter itself has gone wrong. One reading cannot
tell which, so it is left out at first. If the sensor goes on like that, it is

- ignored, if its readings do not fit each other, if it keeps repeating the same
  value, or if another sensor would have noticed were it right,
- followed otherwise, because then the filter was wrong. That happens after
  ``patience`` seconds, or after ``LONG`` times that if the sensor is the more
  likely culprit: it jumped from one reading to the next, or it gives another
  position although the IMU and a sensor of the velocity agree on the way so far.

Without an IMU, that the robot carries on as before is no more than a guess. So three
readings in a row are enough to overrule it.
"""

from __future__ import annotations

from functools import cache
from itertools import pairwise
from math import erfc, exp, gamma, sqrt
from typing import NamedTuple

import numpy as np

from .arrays import ArrayM

REPEATS = "it repeats the same value"
LIMIT = 4.5  # as rare as this many standard deviations of a single value
MIN_READINGS = 4  # before a sensor may overrule the filter
SCATTER = 9.0  # how much its readings may differ, relative to what the filter expects
BACK = 3  # readings in a row have to fit before the dispute is over
LONG = 12  # times the patience, a minute. Reflected GPS signals can last that long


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
    z: ArrayM
    since: float  # it has had this very value
    moved: float = -np.inf  # when the filter last gave in to another sensor


class Dispute(NamedTuple):
    """A sensor and the filter disagree since ``since``."""

    since: float
    last: float
    z: ArrayM
    same_since: float
    sudden: bool
    fitted: float | None  # when it was last believed
    first: ArrayM  # the first error
    errors: tuple = ()  # normalized by what the filter expects
    verdict: str = ""  # why it is ignored, already reported
    fits: int = 0  # readings in a row that fit
    moved: float = -np.inf  # when the filter last gave in


class Quality(NamedTuple):
    """How well a sensor fits to what the filter expects of it."""

    used: int = 0
    left_out: int = 0
    squares: float = 0.0  # sum of the squared, normalized errors per value
    products: float = 0.0  # the same for each error times the one before
    last: ArrayM | None = None

    @property
    def error(self) -> float:
        """Size of the errors compared with the stated uncertainty. 1 is ideal."""
        return sqrt(self.squares / self.used) if self.used else float("nan")

    @property
    def alike(self) -> float:
        """How much successive errors are alike: 0 for pure noise, 1 for an error that stays."""
        return self.products / self.squares if self.squares else float("nan")

    def add(self, error, S):
        e = np.linalg.solve(np.linalg.cholesky(S), error)
        product = 0.0 if self.last is None else float(e @ self.last)
        n = len(e)
        return Quality(
            self.used + 1,
            self.left_out,
            self.squares + float(e @ e) / n,
            self.products + product / n,
            e,
        )


def _sensitivity(P_xx, expected):
    """The Jacobian of the sensor. Filters without one have it in their covariances."""
    return np.linalg.solve(P_xx, expected.P_xz).T


def _seen_parts(x, H) -> list[str]:
    return [n for n, part in x.layout.items() if np.any(np.abs(H[:, part]) > 1e-6)]


def _explained(x, P_xx, expected, error):
    """The change of the state that makes the sensor expect ``error`` more.

    Only of what the sensor is there for. Through lever arms and correlations a
    large error would otherwise turn into an absurd tilt or bias.
    """
    H = _sensitivity(P_xx, expected)
    parts = _seen_parts(x, H)
    if "position_w" in parts:
        parts = ["position_w"]
    elif "velocity_w" in parts:
        parts = [n for n in parts if n in ("velocity_w", "angular_velocity_b")]
    D = np.zeros_like(P_xx)
    for part in (x.layout[n] for n in parts):
        D[part, part] = P_xx[part, part]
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
        self.quality = {}  # topic -> Quality
        self.moving = {}  # topic -> whether it measures the velocity

    def judge(self, t, sensor, x, P_xx, z, R, expect):
        """Like :meth:`_judge`, and keeps count of the errors."""
        judged = self._judge(t, sensor, x, P_xx, z, R, expect)
        quality = self.quality.get(sensor.topic, Quality())
        if judged is None:
            quality = quality._replace(left_out=quality.left_out + 1)
        else:
            quality = quality.add(z - judged[1].z, judged[1].P_zz + R)
        self.quality = {**self.quality, sensor.topic: quality}
        return judged

    def _judge(self, t, sensor, x, P_xx, z, R, expect):
        """Returns P_xx, larger if the filter was wrong, and what to expect from the sensor.

        Returns None if the reading is to be left out.
        """
        expected = expect(x, P_xx, sensor)
        if self.patience is None:
            return P_xx, expected
        topic, error = sensor.topic, z - expected.z
        S = expected.P_zz + R
        d = distance(error, S)
        before = self.state.get(topic)
        known = hasattr(sensor, "every")  # always says the same
        same = before is not None and not known and np.array_equal(before.z, z)
        same_since = (before.since if isinstance(before, Fit) else before.same_since) if same else t
        if d <= limit(len(z)):
            moved = before.moved if before is not None else -np.inf
            fits = self._fits(t, topic, before, Fit(t, z, same_since, moved))
            return (P_xx, expected) if fits else None
        if isinstance(before, Dispute) and t - before.last <= self.patience:
            dispute = before
            if before.verdict == REPEATS and not same:  # no longer stuck, so a new start
                dispute = before._replace(since=t, errors=())
        else:
            sudden = isinstance(before, Fit) and before.t >= t - self.patience
            sudden = sudden and t - before.moved > LONG * self.patience
            fitted = before.t if isinstance(before, Fit) else before.fitted if before else None
            sudden = sudden and d > 4 * limit(len(z))
            moved = before.moved if before is not None else -np.inf
            dispute = Dispute(t, t, z, same_since, sudden, fitted, error, moved=moved)
        errors = (*dispute.errors, np.linalg.solve(np.linalg.cholesky(S), error))[-self.KEEP :]
        dispute = dispute._replace(last=t, z=z, same_since=same_since, errors=errors, fits=0)
        if self._manoeuvre(x, P_xx, expected, errors):
            shift = _explained(x, P_xx, expected, error)
            P_xx_new = P_xx + np.outer(shift, shift)
            self._remember(topic, Fit(t, z, same_since))
            return P_xx_new, expect(x, P_xx_new, sensor)
        if t - dispute.since < self.patience or len(errors) < MIN_READINGS:
            self._remember(topic, dispute)
            return None
        if other := self._stuck(t, topic, dispute):
            seen = self.state[other]
            self.report(t, f"{other} is ignored, {REPEATS}")
            self._remember(
                other, Dispute(t, t, seen.z, seen.since, False, t, 0 * seen.z, verdict=REPEATS)
            )
            # It has misled the filter, so nothing is known any more about what it measures.
            wrong = expect(x, P_xx, self.sensors[other])
            misled = _explained(x, P_xx, wrong, np.eye(len(seen.z)))
            P_xx = P_xx + np.max(np.abs(seen.z)) ** 2 * misled @ misled.T
            shift = _explained(x, P_xx, expect(x, P_xx, sensor), error)
            verdict, P_xx_new = "", self._unsure(t, x, P_xx, shift, dispute, heading=False)
        else:
            verdict, P_xx_new = self._decide(t, sensor, x, P_xx, error, expected, dispute)
        if P_xx_new is not None:
            # After that, others may disagree at once without having jumped.
            self.state = {
                k: v._replace(sudden=False, moved=t)
                if isinstance(v, Dispute)
                else v._replace(moved=t)
                for k, v in self.state.items()
            }
            self.report(t, f"{topic} has disagreed for {t - dispute.since:.0f} s, following it now")
            self._remember(topic, Fit(t, z, same_since, moved=t))
            return P_xx_new, expect(x, P_xx_new, sensor)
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

    def _manoeuvre(self, x, P_xx, expected, errors) -> bool:
        """Without an IMU: has the robot changed its speed or turn rate by itself?"""
        if "angular_velocity_b" not in x.layout or len(errors) < 3:
            return False
        H = _sensitivity(P_xx, expected)
        if np.any(np.abs(H[:, x.layout["position_w"]]) > 1e-6):
            return False  # no robot jumps to another place
        return all(
            a @ b > 0.5 * np.linalg.norm(a) * np.linalg.norm(b) for a, b in pairwise(errors[-3:])
        )

    def _way_is_known(self, t, sensor, x, P_xx, error, expected, dispute) -> bool:
        """Whether the filter can judge a position by the way it has come."""
        sees = _seen_parts(x, _sensitivity(P_xx, expected))
        before = self.state.get(sensor.topic)
        if "position_w" not in sees or "angular_velocity_b" in x.layout or dispute.fitted is None:
            return False
        if isinstance(before, Dispute) and dispute.fitted - before.moved < LONG * self.patience:
            return False  # the filter has given in lately, so it may be wrong itself
        # An error that grows slowly may come from a wrong wheel radius or heading.
        growth = np.linalg.norm(error - dispute.first) / (t - dispute.since)
        soon = dispute.since - dispute.fitted <= self.patience
        if soon and growth < 0.3 * np.linalg.norm(x["velocity_w"]):
            return False
        return any(
            isinstance(seen, Fit)
            and t - seen.t <= self.patience
            and self._measures_velocity(topic, x)
            for topic, seen in self.state.items()
        )

    def _measures_velocity(self, topic, x) -> bool:
        if topic not in self.moving:
            H = self.sensors[topic].numeric_jacobian(x)
            seen = _seen_parts(x, H)
            self.moving[topic] = "velocity_w" in seen and "position_w" not in seen
        return self.moving[topic]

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

    def _decide(self, t, sensor, x, P_xx, error, expected, dispute):
        """Why to ignore the sensor, or the covariance to follow it with, or neither yet."""
        if t - dispute.same_since >= self.patience:
            return REPEATS, None
        # They may grow steadily, as they do if the filter has a wrong velocity.
        recent = np.array(dispute.errors[-max(MIN_READINGS, len(dispute.errors) // 2) :])
        steps = np.vander(np.arange(len(recent)), 2)
        trend = steps @ np.linalg.lstsq(steps, recent, rcond=None)[0]
        if np.sum((recent - trend) ** 2) > SCATTER * (len(recent) - 2) * len(error):
            return "its readings do not fit each other", None
        shift = _explained(x, P_xx, expected, error)
        moved = x.plus(shift)
        for topic, seen in self.state.items():
            if topic == sensor.topic or isinstance(seen, Dispute) or t - seen.t > self.patience:
                continue
            other = self.sensors[topic]
            change = other.expected(moved) - other.expected(x)
            if distance(change, other.R) > limit(len(change)):
                return f"{topic} contradicts it", None
        if t - dispute.since < LONG * self.patience:
            if dispute.sudden:
                return "it jumped", None
            if self._way_is_known(t, sensor, x, P_xx, error, expected, dispute):
                return "it does not fit to the way since the last good reading", None
        return "", self._unsure(t, x, P_xx, shift, dispute)

    def _unsure(self, t, x, P_xx, shift, dispute, heading=True):
        """P_xx, large enough for the filter to be wrong by ``shift``."""
        if dispute.fitted is not None and not dispute.sudden:
            # A position error that has built up comes from a wrong speed or heading.
            shift = shift.copy()
            missing = shift[x.layout["position_w"]] / (t - dispute.fitted)
            shift[x.layout["velocity_w"]] += missing
            if heading:
                turn = np.linalg.norm(missing) / max(np.linalg.norm(x["velocity_w"]), 0.1)
                shift[x.layout["C_wb"]][2] += min(1.0, turn)
        P_xx = P_xx.copy()
        for name, part in x.layout.items():
            s = shift[part]
            # In any direction, but not for turns: a wrong heading says nothing about tilt.
            P_xx[part, part] += np.outer(s, s) if name == "C_wb" else s @ s * np.eye(len(s))
        return P_xx


def diagnosis(quality) -> str:
    """What the errors say about the assumptions, as a table with hints."""
    lines = [f"{'Topic':24}{'Used':>8}{'Left out':>10}{'Error':>8}{'Alike':>8}"]
    hints, large, lasting = [], [], []
    for topic, q in quality.items():
        lines.append(f"{topic:24}{q.used:8}{q.left_out:10}{q.error:8.2f}{q.alike:8.2f}")
        if q.error > 1.5:
            large.append(topic)
        if q.alike > 0.5 and q.error > 0.5:
            lasting.append(topic)
        if q.left_out > 0.05 * (q.used + q.left_out):
            hints.append(f"{topic}: many readings are left out. Is the noise larger than stated?")
    if lasting:
        hints.append(
            f"{', '.join(lasting)}: the errors last longer than one reading, so they do not "
            "average out. Let the filter estimate them (offset, scale, bias), or raise the noise."
        )
    if large:
        hints.append(f"{', '.join(large)}: errors larger than stated. Raise the noise.")
    if len({*large, *lasting}) > 1:
        hints.append("Several sensors at once: the noise of the IMU may be too small.")
    lines += [
        "",
        "Error: 1 is as stated, larger is worse. Alike: 0 is pure noise, 1 is constant.",
    ]
    return "\n".join([*lines, *hints])
