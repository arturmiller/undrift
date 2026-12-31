"""The robot description, and what goes in and comes out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from .estimator import Estimate, Estimator, MotionEstimator
from .explain import Explanation, explain
from .motion import Coasting, Motion
from .sensors import InertialUnit, MissingMountError, Sensor
from .smoother import Recording, smooth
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
    """Where ``base_link`` starts and how sure we are about it (standard deviations).

    ``position`` and ``velocity`` are given in the world frame: east, north, up.
    """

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
    def position_w(self) -> np.ndarray:
        """Of ``base_link`` in the world frame, one row for each time."""
        return np.array([e.x.position_w() for e in self.estimates])

    def diagnosis(self) -> str:
        """Do the assumptions about the sensors hold? Needs no true position."""
        return diagnosis(self.quality)

    @property
    def yaw(self) -> np.ndarray:
        return np.array([e.x.yaw for e in self.estimates])


class Robot:
    """A robot is a list of its sensors. The filter state follows from them, see
    :mod:`undrift.parts`.

    ``motion`` says what a robot without an IMU does between messages, see
    :class:`~undrift.Motion`. If nothing is said, it is :class:`~undrift.Coasting`. With an IMU
    there is none, because then the IMU tells how the robot moves.

    Corrections that arrive up to ``max_delay`` seconds late are still used. Measurements that do
    not fit are left out. After ``patience`` seconds the filter considers that it may be wrong
    itself, see :mod:`undrift.watch`. ``None`` turns this check off.
    """

    def __init__(self, *sensors, motion=None, max_delay=1.0, patience=5.0):
        if motion is not None and not isinstance(motion, Motion):
            raise TypeError(f"motion has to be a Motion, such as Coasting(), not {motion!r}.")
        self.motion = motion or Coasting()
        self._own_motion = motion is not None
        self.max_delay = max_delay
        self.patience = patience
        self.imus = {}
        self.sensors = {}
        for s in sensors:
            self.add(s)

    def add(self, sensor: Sensor | InertialUnit) -> Robot:
        sensor.check()
        if isinstance(sensor, InertialUnit) and self._own_motion:
            raise ValueError(
                "An IMU already tells how the robot moves, so a robot has either an IMU or a "
                "motion=. To use both, write what one of them says as the h of a Sensor."
            )
        if any(sensor.topic in used for used in (self.sensors, self.imus, self.inputs)):
            raise ValueError(f"Topic '{sensor.topic}' is used twice.")
        group = self.imus if isinstance(sensor, InertialUnit) else self.sensors
        group[sensor.topic] = sensor
        return self

    @property
    def inputs(self) -> dict[str, Motion]:
        """The topic with the input of the motion, if it has one."""
        return {self.motion.input: self.motion} if self.motion.input else {}

    def estimator(self, start: Start, filter="ekf") -> Estimator:
        waiting = [s.topic for s in [*self.imus.values(), *self.sensors.values()] if s.at_tf]
        if waiting:
            raise MissingMountError(f"Still waiting for TF: {', '.join(waiting)}")
        kind = Estimator if self.imus else MotionEstimator
        return kind(self, start, filter, self.max_delay)

    def explain(self, start: Start | None = None) -> Explanation:
        """The equations of this robot, taken from the code.

        In a notebook they appear as formulas. Otherwise ``print`` it, or
        ``save`` it as Markdown, LaTeX or HTML.
        """
        return explain(self, start)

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
            end = estimator.t, estimator.x, estimator.P_xx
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
