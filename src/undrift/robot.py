"""The robot description and the loop that feeds messages to a filter."""

from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass, field
from itertools import count
from typing import NamedTuple

import numpy as np

from .filters import FILTERS
from .imu import Change, VirtualIMU
from .sensors import IMU, Sensor
from .state import State, move_origin, rotation_from_rpy, skew, so3_exp

log = logging.getLogger("undrift")

GRAVITY = np.array([0.0, 0.0, -9.81])


class Message(NamedTuple):
    """One reading. For an IMU, ``value`` is gyro (3) followed by accelerometer (3)."""

    t: float
    topic: str
    value: np.ndarray


@dataclass
class Start:
    """Where ``base_link`` starts and how sure we are about it (standard deviations)."""

    position: tuple = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    velocity: tuple = (0.0, 0.0, 0.0)
    position_std: float = 1.0
    yaw_std_deg: float = 10.0
    tilt_std_deg: float = 2.0
    velocity_std: float = 0.5


class Estimate(NamedTuple):
    """The state at one time. ``P`` belongs to ``x.minus``, which refers to ``x.origin``."""

    t: float
    x: State
    P: np.ndarray


@dataclass
class Track:
    """The estimate after every IMU reading."""

    estimates: list[Estimate] = field(default_factory=list)
    late_messages: int = 0
    events: list = field(default_factory=list)  # (time, text), for example a silent IMU

    @property
    def t(self) -> np.ndarray:
        return np.array([e.t for e in self.estimates])

    @property
    def position(self) -> np.ndarray:
        return np.array([e.x.position for e in self.estimates])

    @property
    def yaw(self) -> np.ndarray:
        return np.array([e.x.yaw for e in self.estimates])


class Robot:
    """A robot is a list of its sensors. The filter state follows from them."""

    def __init__(self, *sensors):
        self.imus = {}
        self.sensors = {}
        for s in sensors:
            self.add(s)

    def add(self, sensor: Sensor | IMU) -> Robot:
        sensor.check()
        if sensor.topic in self.sensors or sensor.topic in self.imus:
            raise ValueError(f"Topic '{sensor.topic}' is used twice.")
        group = self.imus if isinstance(sensor, IMU) else self.sensors
        group[sensor.topic] = sensor
        return self

    def estimator(self, start: Start, filter="ekf") -> Estimator:
        return Estimator(self, start, filter)

    def run(self, messages, start: Start, filter="ekf") -> Track:
        """Process recorded messages and return the estimated track."""
        estimator = self.estimator(start, filter)
        track = Track()
        for m in messages:
            track.estimates += estimator.process(m)
        track.late_messages, track.events = estimator.late_messages, estimator.events
        return track


class _Motion:
    """Strapdown motion of the state's origin with constant IMU readings over ``dt``."""

    def __init__(self, reading, dt):
        self.gyro, self.accel, self.dt = reading[:3], reading[3:], dt

    def __call__(self, x):
        dt = self.dt
        acc = x.R @ (self.accel - x["accel_bias"]) + GRAVITY
        vector = x.vector.copy()
        vector[0:3] += acc * dt
        vector[3:6] += x["velocity"] * dt + 0.5 * acc * dt**2
        R = x.R @ so3_exp((self.gyro - x["gyro_bias"]) * dt)
        return State(R, vector, x.layout, self.gyro, x.origin)

    def jacobian(self, x):
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos = L["rotation"], L["velocity"], L["position"]
        acc = x.R @ (self.accel - x["accel_bias"])
        turn = (self.gyro - x["gyro_bias"]) * dt
        after = self(x)
        F = np.eye(x.dim)
        F[rot, L["gyro_bias"]] = -after.R @ (eye - 0.5 * skew(turn)) * dt
        F[vel, rot] = skew(GRAVITY) * dt
        F[vel, L["gyro_bias"]] = skew(after["velocity"]) @ F[rot, L["gyro_bias"]]
        F[vel, L["accel_bias"]] = -x.R * dt
        F[pos, rot] = -skew(x["velocity"]) * dt - 0.5 * skew(acc) * dt**2
        F[pos, vel] = eye * dt
        F[pos, L["accel_bias"]] = -0.5 * x.R * dt**2
        return F


def _covariance(x, variances):
    """Covariance for independent errors, as a covariance of ``x.plus``.

    A rotation error alone, with the velocity left as it is, counts as a turn
    of both plus a velocity error.
    """
    T = np.eye(x.dim)
    T[x.layout["velocity"], 0:3] = skew(x["velocity"])
    return T * variances @ T.T


class Estimator:
    """Feeds messages to a filter in time order.

    Corrections wait until the IMU readings around them have arrived, so
    messages may come slightly out of order.
    """

    LAYOUT = {
        "rotation": slice(0, 3),
        "velocity": slice(3, 6),
        "position": slice(6, 9),
        "gyro_bias": slice(9, 12),
        "accel_bias": slice(12, 15),
    }

    def __init__(self, robot, start, filter="ekf"):
        if not robot.imus:
            raise ValueError("A robot needs at least one IMU for now.")
        self.robot = robot
        self.filter = FILTERS[filter]() if isinstance(filter, str) else filter
        self.start = start
        self.t = None
        self.late_messages = 0
        self.events = []
        self.imu = VirtualIMU(robot.imus.values())
        self._reading = None  # last reading of the virtual IMU: time, value
        self._now = -np.inf
        self._silent = False
        self._waiting = []  # corrections, by time
        self._order = count()
        self._next = {s.topic: -np.inf for s in robot.sensors.values() if hasattr(s, "every")}
        self._begin(np.zeros(3))

    def _begin(self, gyro):
        s = self.start
        std = np.concatenate(
            [
                np.radians([s.tilt_std_deg, s.tilt_std_deg, s.yaw_std_deg]),
                np.repeat([s.velocity_std, s.position_std, *self.imu.bias], 3),
            ]
        )
        vector = np.concatenate([s.velocity, s.position, np.zeros(6)])
        R = rotation_from_rpy(0.0, 0.0, np.radians(s.yaw_deg))
        x = State(R, vector, self.LAYOUT, gyro)
        self.x, self.P = move_origin(x, _covariance(x, std**2), self.imu.center)

    def process(self, message) -> list[Estimate]:
        """Take one message. Returns the new estimates, usually one per IMU reading."""
        t, topic = message.t, message.topic
        value = np.atleast_1d(np.asarray(message.value, dtype=float))
        if topic in self.robot.imus:
            on_time = self.imu.push(t, topic, value)
        elif topic in self.robot.sensors:
            on_time = self.t is None or t > self.t - 1e-9
            if on_time:
                heapq.heappush(self._waiting, (t, next(self._order), topic, value))
        else:
            return []
        self.late_messages += not on_time
        self._now = max(self._now, t)

        estimates = []
        for item in self.imu.pull(self._now):
            if isinstance(item, Change):
                self._change_imus(item)
            else:
                self._step(item)
                estimates.append(Estimate(self.t, self.x, self.P))
        if self.t is not None:
            self._correct_until(self.t)
            silent = self._now - self.t > 2 * self.imu.timeout
            if silent and not self._silent:
                self._report(self._now, "no IMU readings, the estimate stands still")
            self._silent = silent
        return estimates

    def _report(self, t, text):
        self.events.append((t, text))
        log.warning("%.3f s: %s", t, text)

    def _step(self, reading):
        """Move to the next IMU reading, with the corrections on the way."""
        if self.t is None:
            self._begin(reading.value[:3])
            self.t = reading.t
            while self._waiting and self._waiting[0][0] < self.t - 1e-9:
                heapq.heappop(self._waiting)  # from before the first IMU reading
        self._previous, self._reading = self._reading or reading, reading
        self._correct_until(reading.t - 2e-9)  # those at the same time come after this step
        self._advance(reading.t)
        for topic, due in self._next.items():
            if self.t >= due - 1e-9:
                sensor = self.robot.sensors[topic]
                self._update(sensor, sensor.value)
                self._next[topic] = self.t + sensor.every

    def _correct_until(self, t):
        while self._waiting and self._waiting[0][0] <= t + 1e-9:
            at, _, topic, value = heapq.heappop(self._waiting)
            self._advance(at)
            self._update(self.robot.sensors[topic], value)

    def _imu_at(self, t):
        (t0, before), (t1, after) = self._previous, self._reading
        return after if t1 <= t0 else before + (t - t0) / (t1 - t0) * (after - before)

    def _advance(self, t):
        dt = t - self.t
        if dt > 0:
            q = np.zeros(self.x.dim)
            q[0:3], q[3:6] = self.imu.noise**2 * dt
            q[9:12], q[12:15] = self.imu.bias_walk**2 * dt
            motion = _Motion(self._imu_at(0.5 * (self.t + t)), dt)
            Q = _covariance(self.x, q)
            self.x, self.P = self.filter.predict(self.x, self.P, motion, Q)
            self.t = t
        x = self.x
        self.x = State(x.R, x.vector, x.layout, self._imu_at(t)[:3], x.origin)

    def _update(self, sensor, z):
        self.x, self.P = self.filter.update(self.x, self.P, sensor, z)

    def _change_imus(self, change):
        """Express the same estimate for the new set of IMUs."""
        x, P = move_origin(self.x, self.P, self.imu.center)
        vector = x.vector.copy()
        vector[6:12] += change.bias_step
        P[range(9, 15), range(9, 15)] += change.bias_variance
        self.x, self.P = State(x.R, vector, x.layout, change.value[:3], x.origin), P
        self._reading = (change.t, change.value)
        self._report(change.t, change.text)
