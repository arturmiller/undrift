"""Feeds messages to a filter in time order, with and without an IMU."""

from __future__ import annotations

import heapq
import logging
from collections import deque
from functools import partial
from itertools import count
from typing import NamedTuple

import numpy as np

from .filters import EKF, UKF
from .imu import Change, VirtualIMU
from .motion import CoastingMotion, StrapdownMotion
from .particles import Particles
from .sensors import Learned
from .smoother import Corrected, Predicted, Replaced
from .state import State, move_origin, rotation_from_rpy, skew, so3_exp  # noqa: F401
from .watch import Watch

log = logging.getLogger("undrift")
SAME_TIME = 1e-9  # seconds
FILTERS = {"ekf": EKF, "ukf": UKF, "particles": Particles}


class Estimate(NamedTuple):
    """The state at one time. ``P`` belongs to ``x.minus``, which refers to ``x.origin``."""

    t: float
    x: State
    P: np.ndarray


class _Correction(NamedTuple):
    t: float
    order: int  # of arrival, decides between corrections at the same time
    topic: str
    z: np.ndarray
    R: np.ndarray


def _covariance(x, variances):
    """Covariance for independent errors, as a covariance of ``x.plus``.

    A rotation error alone, with the velocity left as it is, counts as a turn
    of both plus a velocity error.
    """
    T = np.eye(x.dim)
    T[x.layout["velocity"], 0:3] = skew(x["velocity"])
    return T * variances @ T.T


def add_learned(layout, n, robot):
    """Append what the sensors learn.

    Returns the new layout, the standard deviations, and for the whole state the
    random walks and the rates at which errors fade.
    """
    layout = dict(layout)
    learned, walks, fades = [np.zeros(0)], [np.zeros(n)], [np.zeros(n)]
    for sensor in robot.sensors.values():
        for name, values in sensor.learns.items():
            values = Learned(*values)
            sigma = np.atleast_1d(np.asarray(values.std, dtype=float))
            layout[f"{sensor.topic} {name}"] = slice(n, n + len(sigma))
            learned.append(sigma)
            walks.append(np.broadcast_to(np.asarray(values.walk, dtype=float), len(sigma)))
            fades.append(np.full(len(sigma), 1.0 / values.lasts))
            n += len(sigma)
    return layout, learned, np.concatenate(walks), np.concatenate(fades)


class _Estimator:
    """What estimators with and without an IMU have in common.

    Both keep the last ``max_delay`` seconds. If a correction arrives late, they
    go back to the state before it and repeat everything since then.
    """

    def __init__(self, robot, start, filter, max_delay):
        self.robot = robot
        self.filter = FILTERS[filter]() if isinstance(filter, str) else filter
        self.start = start
        self.max_delay = max_delay
        self.t = None
        self.late_messages = 0  # those that came too late to be used
        self.events = []
        self.recording = None  # a smoother.Recording if the track is to be smoothed later
        self._order = count()
        self._watch = Watch(robot.sensors, robot.patience, self.report)
        self._next = {s.topic: -np.inf for s in robot.sensors.values() if hasattr(s, "every")}

    def _start(self, layout, extra_std, gyro=None):
        """State and covariance at ``base_link`` for the start guess."""
        s = self.start
        layout, learned, self._walk, fades = add_learned(layout, 9 + 3 * len(extra_std), self.robot)
        n = max(part.stop for part in layout.values())
        self._fades = fades if np.any(fades) else None  # of the errors that the sensors learn
        std = np.concatenate(
            [
                np.radians([s.tilt_std_deg, s.tilt_std_deg, s.yaw_std_deg]),
                np.repeat([s.velocity_std, s.position_std, *extra_std], 3),
                *learned,
            ]
        )
        vector = np.concatenate([s.velocity, s.position, np.zeros(n - 9)])
        x = State(
            rotation_from_rpy(*np.radians([s.roll_deg, s.pitch_deg, s.yaw_deg])),
            vector,
            layout,
            gyro,
        )
        return x, _covariance(x, std**2)

    def _read(self, message) -> _Correction | None:
        """The message as a correction, or None if there is nothing in it."""
        sensor = self.robot.sensors.get(message.topic)
        reading = sensor and sensor.read(message.value, message.covariance)
        if reading is None:
            return None
        return _Correction(message.t, next(self._order), message.topic, *reading)

    def _correct(self, sensor, z, R):
        judged = self._watch.judge(self.t, sensor, self.x, self.P, z, R, self.filter.expect)
        if judged is not None:
            P, expected = judged
            if P is not self.P:  # less sure than before, but the same state
                self._record(Replaced(self.t, self.P, self.x, P))
            self.P = P
            self._record(Corrected(expected, z, R))
            self.x, self.P = self.filter.correct(self.x, P, expected, z, R)

    def _record(self, what):
        if self.recording is not None and self.t is not None:
            self.recording.add(self.x, self.P, what)

    def _predict(self, motion, noise, t, gyro=None):
        self._record(Predicted(self.t, motion, noise, gyro))
        self.x, self.P = self.filter.predict(self.x, self.P, motion, noise(self.x))
        self.t = t

    def _estimate(self) -> Estimate:
        x = self.x
        if x.cloud is not None:  # too large to keep for each estimate
            x = State(x.rotation, x.vector, x.layout, x.gyro, x.origin)
        return Estimate(self.t, x, self.P)

    def _apply_knowledge(self):
        """Things like no side slip, which come from no message."""
        for topic, due in self._next.items():
            if self.t >= due - 1e-9:
                sensor = self.robot.sensors[topic]
                self._correct(sensor, sensor.value, sensor.R)
                self._next[topic] = self.t + sensor.every

    @property
    def quality(self) -> dict:
        """For each topic, how well its readings fit, see :class:`undrift.watch.Quality`."""
        return self._watch.quality

    def _memory(self):
        """What has to be restored when going back in time, besides the estimate."""
        recorded = len(self.recording) if self.recording else 0
        return dict(self._next), self._watch.state, self._watch.quality, recorded

    def _recall(self, memory):
        next_, self._watch.state, self._watch.quality, recorded = memory
        if self.recording is not None:
            self.recording.cut(recorded)
        self._next = dict(next_)

    def report(self, t, text):
        if (t, text) in self.events[-20:]:
            return  # said already, before going back in time
        self.events.append((t, text))
        log.warning("%.3f s: %s", t, text)


class Estimator(_Estimator):
    """For robots with IMUs, which drive the prediction.

    Corrections wait until the IMU readings around them have arrived, or go back
    in time if they are late.
    """

    LAYOUT = {
        "rotation": slice(0, 3),
        "velocity": slice(3, 6),
        "position": slice(6, 9),
        "gyro_bias": slice(9, 12),
        "accel_bias": slice(12, 15),
    }

    def __init__(self, robot, start, filter="ekf", max_delay=1.0):
        super().__init__(robot, start, filter, max_delay)
        self.imus = VirtualIMU(robot.imus.values())
        self._reading = self._previous = None  # of the virtual IMU
        self._now = -np.inf
        self._silent = False
        self._waiting = []  # corrections, by time
        self._done = deque()  # corrections that may have to be repeated
        self._history = deque()  # (IMU item, what the state was before it)
        self._begin(np.zeros(3))

    def _begin(self, gyro):
        self._imu = self.imus.setup
        x, P = self._start(self.LAYOUT, self._imu.bias, gyro)
        self.x, self.P, _ = move_origin(x, P, self._imu.center)

    def process(self, message) -> list[Estimate]:
        """Take one message. Returns the new estimates, usually one per IMU reading."""
        t = message.t
        if message.topic in self.robot.imus:
            value = np.asarray(message.value, dtype=float)
            if np.all(np.isfinite(value)):  # otherwise it counts as silent
                self.late_messages += not self.imus.push(t, message.topic, value)
        else:
            correction = self._read(message)
            if correction is not None:
                self._queue(correction)
        self._now = max(self._now, t)

        estimates = []
        for item in self.imus.pull(self._now):
            self._take(item)
            if isinstance(item, Change):
                self.report(item.t, item.text)
            else:
                estimates.append(self._estimate())
        if self.t is not None:
            self._correct_until(self.t)
            silent = self._now - self.t > 2 * self.imus.timeout
            if silent and not self._silent:
                self.report(self._now, "no IMU readings, the estimate stands still")
            self._silent = silent
        return estimates

    def _queue(self, correction):
        if self.t is None or correction.t > self.t - SAME_TIME:
            heapq.heappush(self._waiting, correction)
        elif self._history and self._history[0][1][0] <= correction.t + SAME_TIME:
            self._go_back(correction)
        else:
            self.late_messages += 1

    def _go_back(self, correction):
        """Insert a correction that belongs before the current state."""
        heapq.heappush(self._waiting, correction)
        items = []
        while True:
            item, before = self._history.pop()
            items.append(item)
            if before[0] <= correction.t + SAME_TIME:
                break
        self.t, self.x, self.P, self._previous, self._reading, known, self._imu = before
        self._recall(known)
        while self._done and self._done[-1].t > self.t + SAME_TIME:
            heapq.heappush(self._waiting, self._done.pop())
        for item in reversed(items):
            self._take(item)

    def _take(self, item):
        """Process an IMU reading, or a change of the IMUs, and remember how to undo it."""
        if self.t is not None:
            self._correct_until(self.t)
            before = (self.t, self.x, self.P, self._previous, self._reading, self._memory())
            self._history.append((item, (*before, self._imu)))
            oldest = self.t - self.max_delay
            while len(self._history) > 1 and self._history[1][1][0] <= oldest:
                self._history.popleft()
            while self._done and self._done[0].t < self._history[0][1][0] - SAME_TIME:
                self._done.popleft()
        if isinstance(item, Change):
            self._change_imus(item)
        else:
            self._step(item)

    def _step(self, reading):
        """Move to the next IMU reading, with the corrections on the way."""
        if self.t is None:
            self._begin(reading.value[:3])
            self.t = reading.t
            while self._waiting and self._waiting[0].t < self.t - SAME_TIME:
                heapq.heappop(self._waiting)  # from before the first IMU reading
        self._previous, self._reading = self._reading or reading, reading
        self._correct_until(reading.t - 2 * SAME_TIME)  # those at the same time come later
        self._advance(reading.t)
        self._apply_knowledge()

    def _correct_until(self, t):
        while self._waiting and self._waiting[0].t <= t + SAME_TIME:
            correction = heapq.heappop(self._waiting)
            self._advance(correction.t)
            self._correct(self.robot.sensors[correction.topic], correction.z, correction.R)
            self._done.append(correction)

    def _imu_at(self, t):
        (t0, before), (t1, after) = self._previous, self._reading
        return after if t1 <= t0 else before + (t - t0) / (t1 - t0) * (after - before)

    def _shock(self):
        """Extra noise when the IMU jumps from one reading to the next, by a blow or a fault.

        What happened in between is unknown, up to the size of the jump.
        """
        (t0, before), (t1, after) = self._previous, self._reading
        dt = t1 - t0
        if dt <= 0:
            return np.zeros(2)
        jump = np.abs(after - before).reshape(2, 3).max(axis=1)
        usual = 6 * np.sqrt(2 / dt) * self._imu.noise
        return np.maximum(jump - usual, 0.0) ** 2 * dt

    def _advance(self, t):
        dt = t - self.t
        if dt > 0:
            q = self._walk**2 * dt
            q[0:3], q[3:6] = (self._imu.noise**2 + self._shock()) * dt
            q[9:12], q[12:15] = self._imu.bias_walk**2 * dt
            motion = StrapdownMotion(self._imu_at(0.5 * (self.t + t)), dt, self._fades)
            self._predict(motion, partial(_covariance, variances=q), t, self._imu_at(t)[:3])
        self.x = self.x.with_gyro(self._imu_at(t)[:3])

    def _change_imus(self, change):
        """Express the same estimate for the new set of IMUs."""
        self._imu = change.setup
        x, P, T = move_origin(self.x, self.P, self._imu.center)
        vector = x.vector.copy()
        vector[6:12] += change.bias_step
        P[range(9, 15), range(9, 15)] += change.bias_variance
        x = State(x.rotation, vector, x.layout, change.value[:3], x.origin)
        self._record(Replaced(self.t, self.P @ T.T, x, P))
        self.x, self.P = x, P
        self._reading = (change.t, change.value)


class CoastingEstimator(_Estimator):
    """For robots without an IMU: between messages the robot carries on as before."""

    LAYOUT = {
        "rotation": slice(0, 3),
        "velocity": slice(3, 6),
        "position": slice(6, 9),
        "angular_velocity": slice(9, 12),
    }

    def __init__(self, robot, start, filter="ekf", max_delay=1.0):
        super().__init__(robot, start, filter, max_delay)
        if not any(s.gives_level for s in robot.sensors.values()):
            raise ValueError(
                "Without an IMU nothing tells roll and pitch. Add an IMU, FlatGround(), "
                "or your own sensor with gives_level=True."
            )
        self.x, self.P = self._start(self.LAYOUT, [robot.coasting.turn_std])
        self._history = deque()  # (correction, what the state was before it)

    def process(self, message) -> list[Estimate]:
        """Take one message. Returns the new estimate."""
        correction = self._read(message)
        if correction is None:
            return []
        if self.t is None or correction.t > self.t - SAME_TIME:
            self._take(correction)
        elif self._history[0][0].t <= correction.t + SAME_TIME:
            repeat = [correction]
            while self._history[-1][0].t > correction.t + SAME_TIME:
                item, (self.t, self.x, self.P, known) = self._history.pop()
                self._recall(known)
                repeat.append(item)
            for c in sorted(repeat):
                self._take(c)
        else:
            self.late_messages += 1
            return []
        return [self._estimate()]

    def _take(self, correction):
        self._history.append((correction, (self.t, self.x, self.P, self._memory())))
        while self._history[0][0].t < correction.t - self.max_delay:
            self._history.popleft()
        if self.t is None:
            self.t = correction.t
        self._advance(correction.t)
        self._correct(self.robot.sensors[correction.topic], correction.z, correction.R)
        self._apply_knowledge()

    def _advance(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        motion = CoastingMotion(dt, self._fades)
        self._predict(motion, lambda x: self._noise(motion(x).rotation, dt), t)

    def _noise(self, R, dt):
        """Random changes of speed and turn rate, and what they do to position and rotation."""
        c, eye = self.robot.coasting, np.eye(3)
        rot, vel, pos, omega = (slice(i, i + 3) for i in (0, 3, 6, 9))
        Q = np.diag(self._walk**2 * dt)
        Q[vel, vel] = c.accel_noise**2 * dt * eye
        Q[pos, pos] = c.accel_noise**2 * dt**3 / 3 * eye
        Q[pos, vel] = Q[vel, pos] = c.accel_noise**2 * dt**2 / 2 * eye
        Q[omega, omega] = c.turn_noise**2 * dt * eye
        Q[rot, rot] = c.turn_noise**2 * dt**3 / 3 * eye
        Q[rot, omega] = c.turn_noise**2 * dt**2 / 2 * R
        Q[omega, rot] = Q[rot, omega].T
        return Q
