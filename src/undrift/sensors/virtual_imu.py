"""Several IMUs, combined into one virtual IMU.

Turned into the same frame and averaged, the readings of several IMUs are what
a single IMU at their weighted centre would measure: the lever-arm terms of the
accelerations are linear in the mounting position, so they cancel there. Their
errors are averaged as well. The filter only ever sees that one IMU, and its state
does not grow.

If an IMU stops, the centre and the common bias change. To know the new bias,
the offset between each IMU and the average is tracked all along.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Iterator
from typing import NamedTuple

import numpy as np

from ..parts import Vector, declared_in
from ..state import skew
from .base import InertialUnit

BIASES = ("gyro_bias", "accel_bias")  # what the offsets between the IMUs tell about


class Reading(NamedTuple):
    """Gyro (3) and accelerometer (3) of the virtual IMU, in the body frame."""

    t: float
    value: np.ndarray


class Change(NamedTuple):
    """The set of IMUs in use has changed, right after the last reading."""

    t: float
    value: np.ndarray  # the last reading again, from the new set
    steps: dict  # name of each error: how much it changes, and how uncertain that is
    setup: InertialUnit
    text: str


class _Stream:
    """The recent readings of one IMU, and its offset from the average."""

    AVERAGING_TIME = 30.0  # seconds, a trade between noise and a wandering bias

    def __init__(self, imu: InertialUnit) -> None:
        self.imu = imu
        self.samples = deque()
        self.offset = np.zeros(6)
        self.age = 0.0  # seconds that went into the offset

    @property
    def last(self) -> float:
        return self.samples[-1][0] if self.samples else -np.inf

    def covers(self, t: float) -> bool:
        return bool(self.samples) and self.samples[0][0] <= t <= self.last

    def at(self, t: float) -> np.ndarray:
        """The reading at time ``t``, interpolated."""
        after = self.samples[-1]
        for before in reversed(self.samples):
            if before[0] <= t:
                span = after[0] - before[0]
                part = (t - before[0]) / span if span > 0 else 0.0
                return before[1] + min(part, 1.0) * (after[1] - before[1])
            after = before
        return after[1]

    def forget_before(self, t: float) -> None:
        while len(self.samples) > 1 and self.samples[1][0] <= t:
            self.samples.popleft()

    def learn_offset(self, sample: np.ndarray, dt: float) -> None:
        self.age += dt
        self.offset += min(1.0, dt / min(self.age, self.AVERAGING_TIME)) * (sample - self.offset)

    def bias_difference(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Best guess of this IMU's bias minus the common bias, and its variance."""
        i, bias = BIASES.index(name), getattr(self.imu, name)
        prior = bias.start**2
        if self.age == 0.0:
            return np.zeros(3), prior
        time = min(self.age, self.AVERAGING_TIME)
        noise = self.imu.noise[i] ** 2 / time + bias.drift**2 * time
        offset = self.offset[3 * i : 3 * i + 3]
        return offset * prior / (prior + noise), prior * noise / (prior + noise)


class VirtualIMU:
    """Feed it the readings of all IMUs, get the readings of one.

    The first IMU in use sets the pace, the others are interpolated. An IMU that
    is silent for ``timeout`` seconds is dropped, so a failure delays the output
    by that long once. It is used again after ``settle`` seconds of readings.

    ``setup`` is what the virtual IMU is like with those in use, in the axes of the robot.
    """

    def __init__(
        self, imus: Iterable[InertialUnit], timeout: float = 0.1, settle: float = 2.0
    ) -> None:
        imus = list(imus)
        if len({type(imu) for imu in imus}) > 1:
            raise TypeError("Several IMUs are averaged, so they have to be of the same type.")
        self.kind = type(imus[0])
        self.timeout, self.settle = timeout, settle
        self.streams = {imu.topic: _Stream(imu) for imu in imus}
        self.t = None  # time of the last reading that was returned
        self._begin = None  # time of the first message
        self._previous = None
        self._use(list(self.streams.values()))

    def _use(self, streams: list[_Stream]) -> None:
        self.used = streams
        noise = np.array([s.imu.noise for s in streams])
        self.weights = 1.0 / noise**2 / np.sum(1.0 / noise**2, axis=0)  # (IMU, gyro/accel)
        center = self.weights[:, 1] @ np.array([s.imu.at for s in streams])

        def common(name: str, part: Vector) -> Vector:
            weights = self.weights[:, self.kind.concerns[name], None]
            own = [getattr(s.imu, name) for s in streams]
            start = np.linalg.norm(weights * [p.start for p in own], axis=0)
            drift = np.linalg.norm(weights * [p.drift for p in own], axis=0)
            return Vector(part.size, start, drift, own[0].lasts)

        gyro_noise, accel_noise = np.linalg.norm(self.weights * noise, axis=0)
        errors = {name: common(name, part) for name, part in declared_in(self.kind).items()}
        # There is only one, so its errors need no topic to tell them apart
        self.setup = self.kind("", center, (0, 0, 0), gyro_noise, accel_noise, **errors)

    @property
    def topics(self) -> list[str]:
        """The IMUs in use."""
        return [s.imu.topic for s in self.used]

    def push(self, t: float, topic: str, value: np.ndarray) -> bool:
        """Add one reading. Returns False if it is older than the previous one."""
        stream = self.streams[topic]
        if t <= stream.last:
            return False
        if t - stream.last > self.timeout:
            stream.age, stream.offset = 0.0, np.zeros(6)  # it may have been restarted
        C_bs = stream.imu.C_bs
        stream.samples.append((t, np.concatenate([C_bs @ value[:3], C_bs @ value[3:]])))
        return True

    def pull(self, now: float) -> Iterator[Reading | Change]:
        """Everything that is ready, in order. ``now`` is the latest time seen on any topic."""
        self._begin = now if self._begin is None else self._begin
        while True:
            item = self._join(now) or self._read() or self._drop(now)
            if item is None:
                return
            if item != "skipped":
                yield item

    def _average(self, t: float) -> np.ndarray:
        values = np.array([s.at(t) for s in self.used])
        return np.concatenate(
            [self.weights[:, 0] @ values[:, :3], self.weights[:, 1] @ values[:, 3:]]
        )

    def _read(self) -> Reading | str | None:
        pace, *others = self.used
        t = next((s[0] for s in pace.samples if self.t is None or s[0] > self.t), None)
        if t is None or any(s.last < t for s in others):
            return None
        if not all(s.covers(t) for s in others):  # an IMU that has only just started
            pace.samples.popleft()
            return "skipped"
        value = self._average(t)
        if self.t is not None:
            self._learn_offsets(t, value)
        self.t, self._previous = t, value
        for s in self.streams.values():
            s.forget_before(t)
        return Reading(t, value)

    def _learn_offsets(self, t: float, value: np.ndarray) -> None:
        dt = t - self.t
        W = skew(value[:3])
        lever_term = skew((value[:3] - self._previous[:3]) / dt) + W @ W
        for s in self.streams.values():
            if len(self.streams) > 1 and s.last >= t - self.timeout:
                sample = s.at(t) - value
                sample[3:] -= lever_term @ (s.imu.at - self.setup.at)
                s.learn_offset(sample, dt)

    def _join(self, now: float) -> Change | str | None:
        if self.t is None:
            return None
        ready = [
            s
            for s in self.streams.values()
            if s in self.used
            or (s.age >= self.settle and s.covers(self.t) and s.last >= now - self.timeout)
        ]
        if len(ready) == len(self.used):
            return None
        topics = [s.imu.topic for s in ready if s not in self.used]
        return self._change(ready, f"{', '.join(topics)} in use again")

    def _drop(self, now: float) -> Change | str | None:
        silent = [s for s in self.used if max(s.last, self._begin) < now - self.timeout]
        if not silent or len(silent) == len(self.used):
            return None
        topics = ", ".join(s.imu.topic for s in silent)
        return self._change([s for s in self.used if s not in silent], f"{topics} is silent")

    def _change(self, streams: list[_Stream], text: str) -> Change | str:
        self._use(streams)
        if self.t is None:
            return "skipped"
        weights = np.repeat(self.weights, 3, axis=1)
        # How other errors differ is unknown, so they become as uncertain as at the start
        steps = {name: (0.0, getattr(self.setup, name).start ** 2) for name in self.kind.concerns}
        for name in steps.keys() & set(BIASES):
            own = self.weights[:, self.kind.concerns[name], None]
            difference, variance = np.swapaxes([s.bias_difference(name) for s in streams], 0, 1)
            steps[name] = np.sum(own * difference, axis=0), np.sum(own**2 * variance, axis=0)
        shift = np.sum(weights * [s.offset for s in streams], axis=0)
        for s in self.streams.values():
            s.offset = s.offset - shift  # now relative to the new average
        self._previous = self._average(self.t)
        return Change(
            self.t,
            self._previous,
            steps,
            self.setup,
            text,
        )
