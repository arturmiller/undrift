"""Goes back through a recording, so that every estimate also knows what came later.

A filter uses the measurements up to now. For a recording there is more: a GPS fix at
the end of a tunnel also tells where the robot was inside. The Rauch-Tung-Striebel
smoother runs the filter first and then takes its steps back, from the last to the first.
Each step passes on what was learned later::

    G = cross @ inv(P_xx_after)
    x_smooth = x + G @ (x_smooth_after - x_after)
    P_xx_smooth = P_xx + G @ (P_xx_smooth_after - P_xx_after) @ G.T

``cross`` is the covariance between the state before and after the step. Plus and
minus are those of the state, so this holds for orientations as well.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np

from .arrays import Array3, ArrayM, ArrayMxM, ArrayNxN
from .filters import Expected
from .watch import limit

TOLERANCE = 10.0  # times the largest plausible squared error


class Predicted(NamedTuple):
    t: float  # before the motion
    motion: Any
    noise: Callable  # state -> Q
    gyro_b: Array3 | None  # afterwards


class Corrected(NamedTuple):
    expected: Expected
    z: ArrayM
    R: ArrayMxM


class Replaced(NamedTuple):
    """The filter became less sure, or now describes another point of the robot."""

    t: float
    cross: ArrayNxN
    x: Any
    P_xx: ArrayNxN


class Recording:
    """What the filter did, so that it can be done again.

    Keeping two matrices for each step would take gigabytes for an hour. So only every
    ``every``-th state is kept, and the ones in between are computed again when needed.
    """

    def __init__(self, every=500):
        self.every = every
        self.records = []
        self.kept = []  # the state before every ``every``-th record

    def __len__(self):
        return len(self.records)

    def add(self, x, P_xx, record):
        if len(self.records) % self.every == 0:
            self.kept.append((x, P_xx))
        self.records.append(record)

    def cut(self, n):
        """Forget all but the first ``n`` records."""
        del self.records[n:]
        del self.kept[-(-n // self.every) :]

    def blocks(self, filter):
        """The steps of each block, from the last block to the first. Uses them up."""
        while self.kept:
            x, P_xx = self.kept.pop()
            begin, steps = len(self.kept) * self.every, []
            for record in self.records[begin:]:
                if isinstance(record, Corrected):
                    x, P_xx = filter.correct(x, P_xx, *record)
                    continue
                if isinstance(record, Predicted):
                    how = record.motion
                    after, P_xx_after = filter.predict(x, P_xx, how, record.noise(x))
                    if record.gyro_b is not None:
                        after = after.with_gyro(record.gyro_b)
                else:
                    how, after, P_xx_after = record.cross, record.x, record.P_xx
                steps.append(Step(record.t, x, P_xx, how, after, P_xx_after))
                x, P_xx = after, P_xx_after
            del self.records[begin:]
            yield steps


class Step(NamedTuple):
    """From one state to the next. Corrections are no steps, they are in the state before."""

    t: float  # before
    x: Any
    P_xx: ArrayNxN
    how: Any  # the motion, or directly the covariance between before and after
    x_after: Any
    P_xx_after: ArrayNxN


def _solve(P_xx, columns):
    """``inv(P_xx) @ columns``, also if something in the state is known exactly."""
    try:
        return np.linalg.solve(P_xx, columns)
    except np.linalg.LinAlgError:
        return np.linalg.pinv(P_xx, hermitian=True) @ columns


def smooth(filter, recording, t, x, P_xx, report=lambda t, text: None):
    """Yields time, state and covariance from the last one, which is given, to the first.

    What came later may contradict the state by far more
    than its uncertainty allows. Then the filter was lost in between, and passing this on
    would only spoil the time before. So the step counts as that much less certain.
    """
    yield t, x, P_xx
    reported = np.inf
    for step in (step for steps in recording.blocks(filter) for step in reversed(steps)):
        if isinstance(step.how, np.ndarray):
            cross = step.how
        else:
            cross = filter.cross(step.x, step.P_xx, step.how, step.x_after)
        change, P_xx_after = x.minus(step.x_after), step.P_xx_after
        solved = _solve(P_xx_after, np.column_stack([cross.T, change]))
        excess = change @ solved[:, -1] / (TOLERANCE * limit(len(change)))
        if excess > 1:
            solved, P_xx_after = solved / excess, P_xx_after * excess
            if reported - step.t > 10:
                report(step.t, "what came later does not fit the time before, so it counts less")
            reported = step.t
        G = solved[:, :-1].T
        x = step.x.plus(G @ change)
        P_xx = step.P_xx + G @ (P_xx - P_xx_after) @ G.T
        P_xx = 0.5 * (P_xx + P_xx.T)
        yield step.t, x, P_xx
