"""What all sensors have in common, and :func:`sensor` to make one from a function."""

from __future__ import annotations

import inspect
import re

import numpy as np

from .. import symbolic
from ..parts import Vector
from ..state import rotation_from_rpy


class MissingMountError(ValueError):
    """A sensor was used without saying where it is mounted."""


class Mounted:
    """Something fixed to the robot.

    ``at`` is the mounting position in metres and ``rpy_deg`` the mounting
    orientation in degrees, both relative to ``base_link``. With ``at="tf"``
    both are given later with :meth:`mount`, which the ROS node does from TF.

    What it adds to the state, such as a bias, is a :class:`~undrift.Vector` in its class.
    ``bias=0.05`` switches it on, for one that may be about that large at the start. It can
    also be a ``Vector``, to change how it drifts.
    """

    dim = 0
    needs_mount = True
    readings = ()  # names of the attributes that change all the time

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), **brings):
        self.topic = topic
        for name, start in brings.items():
            declared = getattr(type(self), name, None)
            if not isinstance(declared, Vector):
                raise TypeError(f"{type(self).__name__} has no option '{name}'.")
            part = start if isinstance(start, Vector) else declared.starting_with(start)
            setattr(self, name, part)
        self.at_tf = isinstance(at, str) and at == "tf"
        self.at = None if at is None or self.at_tf else np.asarray(at, dtype=float)
        self.C_bs = rotation_from_rpy(*np.radians(rpy_deg))  # from the sensor to the body frame

    def mount(self, at, C_bs):
        """Set the mounting position and the rotation from sensor to body frame."""
        self.at_tf = False
        self.at, self.C_bs = np.asarray(at, dtype=float), np.asarray(C_bs, dtype=float)

    def check(self):
        if self.at_tf and not hasattr(self, "every"):
            return  # knowledge like NoSideSlip has no messages, so no frame to look up
        if self.needs_mount and self.at is None:
            raise MissingMountError(
                f"{type(self).__name__} '{self.topic}' has no mounting position. "
                "Add at=(x, y, z) in metres, relative to base_link."
            )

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
        H = np.empty((self.dim, x.dim))
        d = np.zeros(x.dim)
        for i in range(x.dim):
            d[i] = step
            H[:, i] = (self.expected(x.plus(d)) - self.expected(x.plus(-d))) / (2 * step)
            d[i] = 0.0
        return H


class Sensor(Mounted):
    """Base class for corrections. Subclasses set ``dim`` and implement :meth:`expected`."""

    noise = 1.0
    gives_level = False  # does it tell roll and pitch? Needed if there is no IMU

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, **brings):
        super().__init__(topic, at, rpy_deg, **brings)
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

    def message_value(self, z) -> np.ndarray:
        """What a message would hold for measurement ``z``. The simulator needs it."""
        return z


class _FunctionSensor(Sensor):
    """Base class of what :func:`sensor` makes."""

    uses = ()  # which of "at" and "C_bs" the function wants
    settings: dict = {}  # its other arguments with their defaults
    applied_every = None  # seconds, for knowledge

    def __init__(self, topic=None, at=None, rpy_deg=None, noise=None, **options):
        kind = type(self).__name__
        if self.applied_every is not None:  # no messages, so it needs no topic
            topic = topic or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", kind).lower()
            self.every = options.pop("every", self.applied_every)
            self.value = np.zeros(self.dim)
        if not isinstance(topic, str):
            raise TypeError(f"{kind} needs the topic of its messages, such as '/{kind.lower()}'.")
        if at is not None and not self.uses:
            raise TypeError(f"{kind} does not use where it is mounted, so 'at' has no effect.")
        if rpy_deg is not None and "C_bs" not in self.uses:
            raise TypeError(f"{kind} does not use how it is turned, so 'rpy_deg' has no effect.")
        for name, value in self.settings.items():
            setattr(self, name, _numbers(options.pop(name, value)))
        rpy_deg = (0.0, 0.0, 0.0) if rpy_deg is None else rpy_deg
        super().__init__(topic, at, rpy_deg, noise, **options)


class InertialUnit(Mounted):
    """Base class of what :func:`imu` makes: a gyroscope and an accelerometer.

    It drives the prediction, see :mod:`undrift.motion`. So :meth:`expected` goes the other way
    than that of a sensor: from what was measured to the true turn rate and acceleration.
    """

    dim = 6
    readings = ("gyro_b", "accel_b")
    usual_noise = (0.0, 0.0)
    concerns: dict = {}  # name of each error: 0 if the turn rate depends on it, otherwise 1

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        gyro_noise=None,
        accel_noise=None,
        **errors,
    ):
        super().__init__(topic, at, rpy_deg, **errors)
        noise = zip((gyro_noise, accel_noise), self.usual_noise, strict=True)
        self.noise = np.array([usual if own is None else own for own, usual in noise])
        self.gyro_b, self.accel_b = np.zeros(3), np.zeros(3)  # what is to be corrected

    def errors(self, x) -> dict:
        """The errors in state ``x``, by the names of the arguments."""
        return {name: x[getattr(self, name)] for name in self.concerns}

    def turn_rate_b(self, x):
        """That of the robot, from the last reading of the gyro in the state."""
        return self.correct(x.gyro_b, _UNKNOWN, self.errors(x))[0]

    def corrected(self, x, gyro_b, accel_b):
        """Turn rate and acceleration in one state, or in many with a row for each."""
        self.gyro_b[:], self.accel_b[:] = gyro_b, accel_b
        both = self(x)
        return both[..., :3], both[..., 3:]

    def derivative(self, x, gyro_b, accel_b) -> np.ndarray:
        """That of both by the state, one below the other."""
        self.gyro_b[:], self.accel_b[:] = gyro_b, accel_b
        return self.jacobian(x)


_UNKNOWN = np.full(3, np.nan)


def _numbers(value):
    """Lists of numbers as an array, to compute with. Everything else stays as it is."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.asarray(value).dtype.kind in "if":
        return np.asarray(value, dtype=float)
    return value


def _check_vectors(decorator, brings):
    for name, part in brings.items():
        if not isinstance(part, Vector):
            raise TypeError(f"'{name}' is neither an option of {decorator} nor a Vector(...).")


def _check_arguments(function, brings, inputs="the state x"):
    """Returns whether the function wants ``at`` and ``C_bs``, and its settings."""
    kind, n = function.__name__, 1 + inputs.count(" and ")
    arguments = list(inspect.signature(function).parameters.values())
    usual = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if len(arguments) < n or any(a.kind not in usual for a in arguments[n:]):
        raise TypeError(f"{kind}: the function needs {inputs}, and then arguments with names.")
    arguments = arguments[n:]
    names = [a.name for a in arguments]
    for name in brings:
        if name not in names:
            raise TypeError(f"{kind}: '{name}' is declared but not an argument of the function.")
    uses, settings = [], {}
    for a in arguments:
        given = a.default is not a.empty
        if isinstance(a.default, Vector) or (given and a.name in brings):
            raise TypeError(f"{kind}: write what '{a.name}' is into the decorator only.")
        if a.name in ("at", "C_bs"):
            uses.append(a.name)
        elif a.name in _TAKEN:
            raise TypeError(f"{kind}: '{a.name}' already means something else, take another name.")
        elif given:
            settings[a.name] = a.default
        elif a.name not in brings:
            raise TypeError(
                f"{kind}: what is '{a.name}'? If the filter is to estimate it, add "
                f"{a.name}=Vector(...) to the decorator. If it is a setting, give it a default."
            )
    return tuple(uses), settings


_TAKEN = {*dir(_FunctionSensor), "topic", "at_tf", "rpy_deg", "R", "C_bs", "fixed_noise"}
_TAKEN |= {*dir(InertialUnit), "every", "value", "gyro_b", "accel_b", "gyro_noise", "accel_noise"}


def sensor(dim, noise, gives_level=False, every=None, **brings: Vector):
    """Turn a function into a sensor type.

    The function gets the state and returns what the sensor should measure::

        @sensor(dim=1, noise=0.05)
        def depth(x):
            return -x.position_w()[2]

        robot.add(depth("/my_depth"))

    It can ask for more by the names of its arguments:

    - ``at`` is the mounting position and ``C_bs`` the rotation from the sensor to the robot.
      They come from ``at`` and ``rpy_deg`` when the sensor is made, or from TF.
    - Errors that the filter estimates are declared in the decorator, as a :class:`~undrift.Vector`.
      They are switched off until they get a size, there or when the sensor is made.
    - Everything else needs a default and is a setting, which can be changed as well::

        @sensor(dim=1, noise=0.05, offset=Vector(1, drift=1e-3))
        def depth(x, at, offset, surface=0.0):
            return surface - x.position_w(at)[2] + offset

        robot.add(depth("/my_depth", at=(0, 0, 0.1), offset=0.5, surface=12.0))

    ``gives_level`` says that it tells roll and pitch, which a robot without an IMU needs.
    With ``every`` it is not a device but knowledge: something that is always about zero, and
    is applied every so many seconds.

    The result is a class. If a message has to be converted, derive another one from it and
    override ``read``.
    """

    _check_vectors("@sensor", brings)

    def wrap(function):
        uses, settings = _check_arguments(function, brings)

        def expected(self, x):
            fixed = {name: getattr(self, name) for name in settings}
            if "at" in uses:
                fixed["at"] = self.at
            if "C_bs" in uses:
                fixed["C_bs"] = self.C_bs
            errors = {name: x[getattr(self, name)] for name in brings}
            return np.atleast_1d(function(x, **fixed, **errors))

        expected.function = function  # whose code symbolic.py looks at
        return type(
            function.__name__,
            (_FunctionSensor,),
            {
                **brings,
                "dim": dim,
                "noise": noise,
                "needs_mount": bool(uses),
                "gives_level": gives_level,
                "applied_every": every,
                "uses": uses,
                "settings": settings,
                "expected": expected,
                "__doc__": function.__doc__,
                "__module__": function.__module__,
                "__qualname__": function.__qualname__,
            },
        )

    return wrap


def imu(gyro_noise, accel_noise, **errors: Vector):
    """Turn a function into a type of IMU.

    The function gets the reading and the errors, and returns the true turn rate and
    acceleration::

        @imu(gyro_noise=2e-4, accel_noise=1.5e-3, gyro_bias=Vector(3, start=2e-3, drift=1e-5))
        def my_imu(gyro_b, accel_b, gyro_bias):
            return gyro_b - gyro_bias, accel_b

        robot.add(my_imu("/imu", at=(0, 0, 0)))

    The errors are declared as for :func:`sensor`. Noise is per square root of hertz.
    Everything is in the axes of the robot, because several IMUs are averaged first. They share
    one common set of errors, and have to be of the same type.
    """
    _check_vectors("@imu", errors)

    def wrap(function):
        uses, settings = _check_arguments(function, errors, "gyro and accel")
        if uses or settings:
            name = [*uses, *settings][0]
            raise TypeError(f"{function.__name__}: the function of an IMU cannot have '{name}'.")

        def correct(self, gyro_b, accel_b, errors):
            return function(gyro_b, accel_b, **errors)

        def expected(self, x):
            return np.concatenate(function(self.gyro_b, self.accel_b, **self.errors(x)))

        expected.function = function  # whose code symbolic.py looks at
        return type(
            function.__name__,
            (InertialUnit,),
            {
                **errors,
                "usual_noise": (gyro_noise, accel_noise),
                "concerns": _concerns(function, errors),
                "correct": correct,
                "expected": expected,
                "__doc__": function.__doc__,
                "__module__": function.__module__,
                "__qualname__": function.__qualname__,
            },
        )

    return wrap


def _concerns(function, errors) -> dict:
    """Try the function: which of its two results does each error change?"""
    gyro_b, accel_b = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 9.0])
    none = {name: np.zeros(part.size) for name, part in errors.items()}
    if not np.all(np.isfinite(function(gyro_b, _UNKNOWN, **none)[0])):
        raise TypeError(f"{function.__name__}: the turn rate must not depend on the acceleration.")
    results = function(gyro_b, accel_b, **none)
    if [np.shape(r) for r in results] != [(3,), (3,)]:
        raise TypeError(f"{function.__name__} has to return the turn rate and the acceleration.")
    concerns = {}
    for name, zero in none.items():
        changed = function(gyro_b, accel_b, **{**none, name: zero + 0.01})
        concerns[name] = int(np.allclose(changed[0], results[0], rtol=0, atol=1e-9))
    return concerns
