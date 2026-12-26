"""What all sensors have in common, and :func:`sensor` to make one from a function."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .. import symbolic
from ..state import rotation_from_rpy


class MissingMountError(ValueError):
    """A sensor was used without saying where it is mounted."""


class Learned(NamedTuple):
    """An error of a sensor that the filter estimates along the way.

    ``std`` is its size at the start, ``walk`` its random walk per square root of
    second. ``lasts`` is for errors that come and go, in seconds.
    """

    std: float | tuple
    walk: float | tuple = 0.0
    lasts: float = np.inf


def fading(std, lasts) -> Learned:
    """An error that always is about as large as ``std`` but changes within ``lasts`` seconds."""
    return Learned(std, tuple(np.atleast_1d(std) * np.sqrt(2 / lasts)), lasts)


class Mounted:
    """Something fixed to the robot.

    ``at`` is the mounting position in metres and ``rpy_deg`` the mounting
    orientation in degrees, both relative to ``base_link``. With ``at="tf"``
    both are given later with :meth:`mount`, which the ROS node does from TF.
    """

    needs_mount = True

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0)):
        self.topic = topic
        self.at_tf = isinstance(at, str) and at == "tf"
        self.at = None if at is None or self.at_tf else np.asarray(at, dtype=float)
        self.R_mount = rotation_from_rpy(*np.radians(rpy_deg))

    def mount(self, at, rotation):
        """Set the mounting position and the rotation from sensor to body frame."""
        self.at_tf = False
        self.at, self.R_mount = np.asarray(at, dtype=float), np.asarray(rotation, dtype=float)

    def check(self):
        if self.at_tf and not hasattr(self, "every"):
            return  # knowledge like NoSideSlip has no messages, so no frame to look up
        if self.needs_mount and self.at is None:
            raise MissingMountError(
                f"{type(self).__name__} '{self.topic}' has no mounting position. "
                "Add at=(x, y, z) in metres, relative to base_link."
            )


class Sensor(Mounted):
    """Base class for corrections. Subclasses set ``dim`` and implement :meth:`expected`.

    ``learns`` names errors of the sensor that the filter estimates along the
    way, such as a bias. Each has a standard deviation at the start and a random
    walk per square root of second. A sequence of deviations makes it a vector.
    """

    dim = 0
    noise = 1.0
    gives_level = False  # does it tell roll and pitch? Needed if there is no IMU
    learns: dict = {}  # name: Learned, or a tuple of the same values

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None):
        super().__init__(topic, at, rpy_deg)
        self.fixed_noise = noise is not None
        std = self.noise if noise is None else noise
        self.R = np.diag(np.broadcast_to(np.asarray(std, dtype=float), self.dim) ** 2)

    def read(self, value, covariance=None):
        """Measurement and covariance from a message, or None if it holds no measurement."""
        z = np.atleast_1d(np.asarray(value, dtype=float))
        if not np.all(np.isfinite(z)):
            return None
        if covariance is None or self.fixed_noise:
            return z, self.R
        R = np.atleast_2d(np.asarray(covariance, dtype=float))
        return z, R if np.all(np.isfinite(R)) else self.R

    def message_noise(self) -> np.ndarray:
        """The covariance of the noise in the unit of the messages."""
        return self.R

    def message_value(self, z) -> np.ndarray:
        """What a message would hold for measurement ``z``. The simulator needs it."""
        return z

    def own(self, x, name) -> np.ndarray:
        """The current value of one of the errors in ``learns``."""
        key = f"{self.topic} {name}"
        if key in x.layout:
            return x[key]
        return np.zeros(np.size(self.learns[name][0]))

    def expected(self, x) -> np.ndarray:
        """The noise-free measurement in state ``x``."""
        raise NotImplementedError

    def __call__(self, x) -> np.ndarray:
        """The noise-free measurement in one state, or in many with a row for each."""
        return self.expected(x) if x.vector.ndim == 1 else symbolic.expected_many(self, x)

    def jacobian(self, x) -> np.ndarray:
        """Derivative of :meth:`expected`, or a derivative for each of many states.

        It is read from the code of :meth:`expected` where that is possible, see
        :mod:`undrift.symbolic`, and numeric otherwise. Override it if you must.
        """
        if x.vector.ndim > 1:
            return symbolic.jacobian_many(self, x)
        H = symbolic.jacobian(self, x)
        return self.numeric_jacobian(x) if H is None else H

    def numeric_jacobian(self, x) -> np.ndarray:
        step = 1e-6
        J = np.empty((self.dim, x.dim))
        d = np.zeros(x.dim)
        for i in range(x.dim):
            d[i] = step
            J[:, i] = (self.expected(x.plus(d)) - self.expected(x.plus(-d))) / (2 * step)
            d[i] = 0.0
        return J


def sensor(dim, noise, gives_level=False, learns=None):
    """Turn a function into a sensor type.

    The function gets the state and returns what the sensor should measure::

        @sensor(dim=1, noise=0.05)
        def depth(x):
            return -x.position[2]

        robot.add(depth("/my_depth"))

    ``gives_level`` says that it tells roll and pitch, which a robot without an IMU needs.

    ``learns`` names errors of the sensor to estimate along the way, with their
    standard deviation and random walk. The function gets them as arguments::

        @sensor(dim=1, noise=0.05, learns={"offset": (0.5, 0.0)})
        def depth(x, offset):
            return -x.position[2] + offset[0]
    """
    learns = learns or {}

    def wrap(function):
        def expected(self, x):
            return np.atleast_1d(function(x, **{k: self.own(x, k) for k in learns}))

        return type(
            function.__name__,
            (Sensor,),
            {
                "dim": dim,
                "noise": noise,
                "needs_mount": False,
                "gives_level": gives_level,
                "learns": learns,
                "expected": expected,
                "function": staticmethod(function),
                "__doc__": function.__doc__,
            },
        )

    return wrap
