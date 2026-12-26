"""Several IMUs, combined into one virtual IMU.

Turned into the same frame and averaged, the readings of several IMUs are what
a single IMU at their weighted centre would measure: the lever-arm terms of the
accelerations are linear in the mounting position, so they cancel there. The
filter only ever sees that one IMU, and its state does not grow.

If an IMU stops, the centre and the common bias change. To know the new bias,
the offset between each IMU and the average is tracked all along.
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

import numpy as np

from ..parts import Vector
from ..state import skew


class Setup:
    """What the virtual IMU is like with the IMUs in use. It brings one common pair of biases."""

    topic = ""  # there is only one, so its biases need no topic to tell them apart
    gyro_bias = Vector(3)
    accel_bias = Vector(3)

    def __init__(self, center, noise, gyro_bias, accel_bias):
        self.center = center  # relative to base_link
        self.noise = noise  # gyro, accelerometer
        self.gyro_bias, self.accel_bias = gyro_bias, accel_bias


class Reading(NamedTuple):
    """Gyro (3) and accelerometer (3) of the virtual IMU, in the body frame."""

    t: float
    value: np.ndarray


class Change(NamedTuple):
    """The set of IMUs in use has changed, right after the last reading."""

    t: float
    value: np.ndarray  # the last reading again, from the new set
    bias_step: np.ndarray
    bias_variance: np.ndarray
    setup: Setup
    text: str


class _Stream:
    """The recent readings of one IMU, and its offset from the average."""

    AVERAGING_TIME = 30.0  # seconds, a trade between noise and a wandering bias

    def __init__(self, imu):
        self.imu = imu
        self.samples = deque()
        self.offset = np.zeros(6)
        self.age = 0.0  # seconds that went into the offset

    @property
    def last(self) -> float:
        return self.samples[-1][0] if self.samples else -np.inf

    def covers(self, t) -> bool:
        return bool(self.samples) and self.samples[0][0] <= t <= self.last

    def at(self, t) -> np.ndarray:
        """The reading at time ``t``, interpolated."""
        after = self.samples[-1]
        for before in reversed(self.samples):
            if before[0] <= t:
                span = after[0] - before[0]
                part = (t - before[0]) / span if span > 0 else 0.0
                return before[1] + min(part, 1.0) * (after[1] - before[1])
            after = before
        return after[1]

    def forget_before(self, t):
        while len(self.samples) > 1 and self.samples[1][0] <= t:
            self.samples.popleft()

    def learn_offset(self, sample, dt):
        self.age += dt
        self.offset += min(1.0, dt / min(self.age, self.AVERAGING_TIME)) * (sample - self.offset)

    def bias_difference(self):
        """Best guess of this IMU's bias minus the common bias, and its variance."""
        biases = self.imu.gyro_bias, self.imu.accel_bias
        prior = np.concatenate([b.start for b in biases]) ** 2
        if self.age == 0.0:
            return np.zeros(6), prior
        time = min(self.age, self.AVERAGING_TIME)
        drift = np.concatenate([b.drift for b in biases])
        noise = np.repeat(self.imu.noise**2, 3) / time + drift**2 * time
        return self.offset * prior / (prior + noise), prior * noise / (prior + noise)


class VirtualIMU:
    """Feed it the readings of all IMUs, get the readings of one.

    The first IMU in use sets the pace, the others are interpolated. An IMU that
    is silent for ``timeout`` seconds is dropped, so a failure delays the output
    by that long once. It is used again after ``settle`` seconds of readings.
    """

    def __init__(self, imus, timeout=0.1, settle=2.0):
        self.timeout, self.settle = timeout, settle
        self.streams = {imu.topic: _Stream(imu) for imu in imus}
        self.t = None  # time of the last reading that was returned
        self._begin = None  # time of the first message
        self._previous = None
        self._use(list(self.streams.values()))

    def _use(self, streams):
        self.used = streams
        noise = np.array([s.imu.noise for s in streams])
        self.weights = 1.0 / noise**2 / np.sum(1.0 / noise**2, axis=0)  # (IMU, gyro/accel)
        center = self.weights[:, 1] @ np.array([s.imu.at for s in streams])

        def bias(name, weights):
            own = [getattr(s.imu, name) for s in streams]
            start = np.linalg.norm([w * b.start for w, b in zip(weights, own, strict=True)], axis=0)
            drift = np.linalg.norm([w * b.drift for w, b in zip(weights, own, strict=True)], axis=0)
            return Vector(3, start, drift)

        self.setup = Setup(
            center,
            np.linalg.norm(self.weights * noise, axis=0),
            bias("gyro_bias", self.weights[:, 0]),
            bias("accel_bias", self.weights[:, 1]),
        )

    @property
    def topics(self) -> list[str]:
        """The IMUs in use."""
        return [s.imu.topic for s in self.used]

    def push(self, t, topic, value) -> bool:
        """Add one reading. Returns False if it is older than the previous one."""
        stream = self.streams[topic]
        if t <= stream.last:
            return False
        if t - stream.last > self.timeout:
            stream.age, stream.offset = 0.0, np.zeros(6)  # it may have been restarted
        R = stream.imu.R_mount
        stream.samples.append((t, np.concatenate([R @ value[:3], R @ value[3:]])))
        return True

    def pull(self, now):
        """Everything that is ready, in order. ``now`` is the latest time seen on any topic."""
        self._begin = now if self._begin is None else self._begin
        while True:
            item = self._join(now) or self._read() or self._drop(now)
            if item is None:
                return
            if item != "skipped":
                yield item

    def _average(self, t):
        values = np.array([s.at(t) for s in self.used])
        return np.concatenate(
            [self.weights[:, 0] @ values[:, :3], self.weights[:, 1] @ values[:, 3:]]
        )

    def _read(self):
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

    def _learn_offsets(self, t, value):
        dt = t - self.t
        W = skew(value[:3])
        lever_term = skew((value[:3] - self._previous[:3]) / dt) + W @ W
        for s in self.streams.values():
            if len(self.streams) > 1 and s.last >= t - self.timeout:
                sample = s.at(t) - value
                sample[3:] -= lever_term @ (s.imu.at - self.setup.center)
                s.learn_offset(sample, dt)

    def _join(self, now):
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

    def _drop(self, now):
        silent = [s for s in self.used if max(s.last, self._begin) < now - self.timeout]
        if not silent or len(silent) == len(self.used):
            return None
        topics = ", ".join(s.imu.topic for s in silent)
        return self._change([s for s in self.used if s not in silent], f"{topics} is silent")

    def _change(self, streams, text):
        self._use(streams)
        if self.t is None:
            return "skipped"
        weights = np.repeat(self.weights, 3, axis=1)
        difference, variance = np.array([s.bias_difference() for s in streams]).swapaxes(0, 1)
        shift = np.sum(weights * [s.offset for s in streams], axis=0)
        for s in self.streams.values():
            s.offset = s.offset - shift  # now relative to the new average
        self._previous = self._average(self.t)
        return Change(
            self.t,
            self._previous,
            np.sum(weights * difference, axis=0),
            np.sum(weights**2 * variance, axis=0),
            self.setup,
            text,
        )
