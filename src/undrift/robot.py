"""The robot description and the loop that feeds messages to a filter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .filters import FILTERS
from .sensors import IMU, Sensor
from .state import State, rotation_from_rpy, skew, so3_exp

GRAVITY = np.array([0.0, 0.0, -9.81])


class Message(NamedTuple):
    """One reading. For an IMU, ``value`` is gyro (3) followed by accelerometer (3)."""

    t: float
    topic: str
    value: np.ndarray


@dataclass
class Start:
    """Where the robot starts and how sure we are about it (standard deviations)."""

    position: tuple = (0.0, 0.0, 0.0)
    yaw_deg: float = 0.0
    velocity: tuple = (0.0, 0.0, 0.0)
    position_std: float = 1.0
    yaw_std_deg: float = 10.0
    tilt_std_deg: float = 2.0
    velocity_std: float = 0.5


@dataclass
class Track:
    """The estimate after every IMU reading."""

    t: list = field(default_factory=list)
    states: list = field(default_factory=list)
    covariances: list = field(default_factory=list)
    late_messages: int = 0

    @property
    def position(self) -> np.ndarray:
        return np.array([x.position for x in self.states])

    @property
    def yaw(self) -> np.ndarray:
        return np.array([x.yaw for x in self.states])


class Robot:
    """A robot is a list of its sensors. The filter state follows from them."""

    def __init__(self, *sensors):
        imus = [s for s in sensors if isinstance(s, IMU)]
        if len(imus) != 1:
            raise ValueError(f"A robot needs exactly one IMU for now, got {len(imus)}.")
        self.imu = imus[0]
        self.sensors = {}
        for s in sensors:
            if s is not self.imu:
                self.add(s)

    def add(self, sensor: Sensor) -> Robot:
        sensor.check()
        if sensor.topic in self.sensors or sensor.topic == self.imu.topic:
            raise ValueError(f"Topic '{sensor.topic}' is used twice.")
        self.sensors[sensor.topic] = sensor
        return self

    def estimator(self, start: Start, filter="ekf") -> Estimator:
        return Estimator(self, start, filter)

    def run(self, messages, start: Start, filter="ekf") -> Track:
        """Process recorded messages and return the estimated track."""
        estimator = self.estimator(start, filter)
        track = Track()
        for m in messages:
            estimator.process(m)
            if m.topic == self.imu.topic:
                track.t.append(m.t)
                track.states.append(estimator.x)
                track.covariances.append(estimator.P)
        track.late_messages = estimator.late_messages
        return track


class _Motion:
    """Strapdown motion over ``dt`` with constant gyro and accelerometer readings."""

    def __init__(self, gyro, accel, dt):
        self.gyro, self.accel, self.dt = gyro, accel, dt

    def __call__(self, x):
        dt, L = self.dt, x.layout
        acc = x.R @ (self.accel - x["accel_bias"]) + GRAVITY
        vector = x.vector.copy()
        vector[L["position"].start - 3 : L["position"].stop - 3] += (
            x.velocity * dt + 0.5 * acc * dt**2
        )
        vector[L["velocity"].start - 3 : L["velocity"].stop - 3] += acc * dt
        R = x.R @ so3_exp((self.gyro - x["gyro_bias"]) * dt)
        return State(R, vector, L, self.gyro)

    def jacobian(self, x):
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos = slice(0, 3), L["velocity"], L["position"]
        acc = x.R @ (self.accel - x["accel_bias"])
        turn = (self.gyro - x["gyro_bias"]) * dt
        after = self(x)
        F = np.eye(x.dim)
        F[rot, L["gyro_bias"]] = -after.R @ (eye - 0.5 * skew(turn)) * dt
        F[vel, rot] = skew(GRAVITY) * dt
        F[vel, L["gyro_bias"]] = skew(after.velocity) @ F[rot, L["gyro_bias"]]
        F[vel, L["accel_bias"]] = -x.R * dt
        F[pos, rot] = -skew(x.velocity) * dt - 0.5 * skew(acc) * dt**2
        F[pos, vel] = eye * dt
        F[pos, L["accel_bias"]] = -0.5 * x.R * dt**2
        return F


def _covariance(x, variances):
    """Covariance for independent errors, as a covariance of ``x.plus``.

    A rotation error alone, with the velocity left as it is, counts as a turn
    of both plus a velocity error.
    """
    T = np.eye(x.dim)
    T[x.layout["velocity"], 0:3] = skew(x.velocity)
    return T * variances @ T.T


class Estimator:
    """Feeds messages to a filter in time order."""

    def __init__(self, robot, start, filter="ekf"):
        self.robot = robot
        self.filter = FILTERS[filter]() if isinstance(filter, str) else filter
        self.t = None
        self.late_messages = 0
        self._imu = None  # last IMU reading
        self._next = {s.topic: None for s in robot.sensors.values() if hasattr(s, "every")}

        layout = {"rotation": slice(0, 3), "velocity": slice(3, 6), "position": slice(6, 9)}
        std = [np.radians([start.tilt_std_deg, start.tilt_std_deg, start.yaw_std_deg])]
        std += [np.full(3, start.velocity_std), np.full(3, start.position_std)]
        walk = np.zeros(9)
        for name, (sigma, rate) in robot.imu.states.items():
            n = 3 + 3 * len(layout)
            layout[name] = slice(n - 3, n)
            std.append(np.full(3, sigma))
            walk = np.concatenate([walk, np.full(3, rate)])
        self._walk = walk
        std = np.concatenate(std)
        vector = np.zeros(len(std) - 3)
        vector[0:3], vector[3:6] = start.velocity, start.position
        R = rotation_from_rpy(0.0, 0.0, np.radians(start.yaw_deg))
        self.x = State(R, vector, layout)
        self.P = _covariance(self.x, std**2)

    def process(self, message):
        if self.t is not None and message.t < self.t - 1e-9:
            self.late_messages += 1  # not used yet, see the roadmap
            return
        if message.topic == self.robot.imu.topic:
            value = np.asarray(message.value, dtype=float)
            if self._imu is not None:
                self._advance(message.t, 0.5 * (self._imu + value))
            self._imu = value
            self.t = message.t
            self.x = State(self.x.R, self.x.vector, self.x.layout, value[:3])
            self._apply_constraints()
            return
        sensor = self.robot.sensors.get(message.topic)
        if sensor is None or self._imu is None:
            return
        self._advance(message.t, self._imu)
        self._update(sensor, np.atleast_1d(np.asarray(message.value, dtype=float)))

    def _advance(self, t, imu):
        dt = t - self.t
        if dt <= 0:
            return
        n, p = self.robot.imu, self.x.layout
        q = self._walk**2 * dt
        q[p["rotation"]] = n.gyro_noise**2 * dt
        q[p["velocity"]] = n.accel_noise**2 * dt
        motion = _Motion(imu[:3], imu[3:], dt)
        self.x, self.P = self.filter.predict(self.x, self.P, motion, _covariance(self.x, q))
        self.t = t

    def _update(self, sensor, z):
        self.x, self.P = self.filter.update(self.x, self.P, sensor, z)

    def _apply_constraints(self):
        for topic, due in self._next.items():
            if due is None or self.t >= due - 1e-9:
                sensor = self.robot.sensors[topic]
                self._update(sensor, sensor.value)
                self._next[topic] = self.t + sensor.every
