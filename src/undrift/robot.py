"""The robot description, and what goes in and comes out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .estimator import CoastingEstimator, Estimate, Estimator
from .explain import Explanation, explain
from .sensors import IMU, MissingMountError, Sensor
from .smoother import Recording, smooth
from .tune import Tuning, tune
from .watch import diagnosis


class Message(NamedTuple):
    """One reading, measured at time ``t``. It may arrive later than others.

    For an IMU, ``value`` is gyro (3) followed by accelerometer (3). The
    ``covariance`` is used unless the sensor was given a ``noise``.
    """

    t: float
    topic: str
    value: np.ndarray
    covariance: np.ndarray | None = None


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
    roll_deg: float = 0.0
    pitch_deg: float = 0.0


@dataclass
class Track:
    """The estimate after every IMU reading, or after every message if there is no IMU."""

    estimates: list[Estimate] = field(default_factory=list)
    late_messages: int = 0
    events: list = field(default_factory=list)  # (time, text), for example a silent IMU
    quality: dict = field(default_factory=dict)  # topic -> how well its readings fit

    @property
    def t(self) -> np.ndarray:
        return np.array([e.t for e in self.estimates])

    @property
    def position(self) -> np.ndarray:
        return np.array([e.x.position for e in self.estimates])

    def diagnosis(self) -> str:
        """Do the assumptions about the sensors hold? Needs no true position."""
        return diagnosis(self.quality)

    @property
    def yaw(self) -> np.ndarray:
        return np.array([e.x.yaw for e in self.estimates])


@dataclass
class Coasting:
    """How a robot without an IMU moves between messages: on as before, more or less.

    The two values say how fast its speed and turn rate may change, per square
    root of hertz. Too small and the estimate lags behind quick manoeuvres, too
    large and it follows the noise of the sensors. The defaults suit slow ground
    robots.
    """

    accel_noise: float = 0.5  # m/s^2
    turn_noise: float = 0.1  # rad/s^2
    turn_std: float = 0.5  # rad/s, at the start


class Robot:
    """A robot is a list of its sensors. The filter state follows from them.

    ``coasting`` matters only without an IMU. Corrections that arrive up to
    ``max_delay`` seconds late are still used. Measurements that do not fit are
    left out. After ``patience`` seconds the filter considers that it may be
    wrong itself, see :mod:`undrift.watch`. ``None`` turns this check off.
    """

    def __init__(self, *sensors, coasting=None, max_delay=1.0, patience=5.0):
        self.coasting = coasting or Coasting()
        self.max_delay = max_delay
        self.patience = patience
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
        waiting = [s.topic for s in [*self.imus.values(), *self.sensors.values()] if s.at_tf]
        if waiting:
            raise MissingMountError(f"Still waiting for TF: {', '.join(waiting)}")
        kind = Estimator if self.imus else CoastingEstimator
        return kind(self, start, filter, self.max_delay)

    def explain(self, start: Start | None = None) -> Explanation:
        """The equations of this robot, taken from the code.

        In a notebook they appear as formulas. Otherwise ``print`` it, or
        ``save`` it as Markdown, LaTeX or HTML.
        """
        return explain(self, start)

    def tune(self, messages, start: Start, filter="ekf", **options) -> Tuning:
        """Find the noise of the sensors from a recording, without a true position.

        ``print`` the result to see the settings, or go on with its ``robot``.
        This takes some minutes, see :mod:`undrift.tune`.
        """
        return tune(self, messages, start, filter, **options)

    def run(self, messages, start: Start, filter="ekf") -> Track:
        """Process recorded messages and return the estimated track."""
        return _run(self.estimator(start, filter), messages)

    def smooth(self, messages, start: Start, filter="ekf") -> Track:
        """Like :meth:`run`, but each estimate also uses the messages that came later.

        More accurate, above all where sensors were missing for a while, but only
        possible for recordings. Takes about twice as long as :meth:`run`.
        """
        estimator = self.estimator(start, filter)
        if not estimator.filter.smooths:
            raise ValueError("This filter cannot smooth. Use filter='ekf' or 'ukf'.")
        estimator.recording = Recording()
        track = _run(estimator, messages)
        times, track.estimates = [e.t for e in track.estimates], []
        if times:
            end = estimator.t, estimator.x, estimator.P
            for estimate in smooth(estimator.filter, estimator.recording, *end, estimator.report):
                if times and estimate[0] == times[-1]:
                    track.estimates.append(Estimate(*estimate))
                    times.pop()
            track.estimates.reverse()
            track.events.sort(key=lambda event: event[0])
        return track


def _run(estimator, messages) -> Track:
    """Feed all messages and collect the estimates."""
    track = Track()
    for m in messages:
        for estimate in estimator.process(m):
            if track.estimates and track.estimates[-1].t == estimate.t:
                track.estimates.pop()  # several messages at the same time
            track.estimates.append(estimate)
    track.late_messages, track.events = estimator.late_messages, estimator.events
    track.quality = estimator.quality
    return track
