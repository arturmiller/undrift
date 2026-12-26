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

    What a sensor adds to the state, such as a bias, is a :class:`~undrift.Vector` in its class.
    ``bias=0.05`` switches it on, for one that may be about that large at the start. It can
    also be a ``Vector``, to change how it drifts.
    """

    dim = 0
    noise = 1.0
    gives_level = False  # does it tell roll and pitch? Needed if there is no IMU

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, **brings):
        super().__init__(topic, at, rpy_deg)
        for name, start in brings.items():
            declared = getattr(type(self), name, None)
            if not isinstance(declared, Vector):
                raise TypeError(f"{type(self).__name__} has no option '{name}'.")
            part = start if isinstance(start, Vector) else declared.starting_with(start)
            setattr(self, name, part)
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


class _FunctionSensor(Sensor):
    """Base class of what :func:`sensor` makes."""

    uses = ()  # which of "at" and "mount" the function wants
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
        if rpy_deg is not None and "mount" not in self.uses:
            raise TypeError(f"{kind} does not use how it is turned, so 'rpy_deg' has no effect.")
        for name, value in self.settings.items():
            setattr(self, name, _numbers(options.pop(name, value)))
        rpy_deg = (0.0, 0.0, 0.0) if rpy_deg is None else rpy_deg
        super().__init__(topic, at, rpy_deg, noise, **options)


def _numbers(value):
    """Lists of numbers as an array, to compute with. Everything else stays as it is."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.asarray(value).dtype.kind in "if":
        return np.asarray(value, dtype=float)
    return value


def _check_arguments(function, brings):
    """Returns whether the function wants ``at`` and ``mount``, and its settings."""
    kind = function.__name__
    first, *arguments = inspect.signature(function).parameters.values() or [None]
    usual = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if first is None or any(a.kind not in usual for a in arguments):
        raise TypeError(f"{kind}: the function needs the state x and then arguments with names.")
    names = [a.name for a in arguments]
    for name in brings:
        if name not in names:
            raise TypeError(f"{kind}: '{name}' is declared but not an argument of the function.")
    uses, settings = [], {}
    for a in arguments:
        given = a.default is not a.empty
        if isinstance(a.default, Vector) or (given and a.name in brings):
            raise TypeError(f"{kind}: write what '{a.name}' is into the decorator only.")
        if a.name in ("at", "mount"):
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


_TAKEN = {*dir(_FunctionSensor), "topic", "at_tf", "rpy_deg", "R", "R_mount", "fixed_noise"}
_TAKEN |= {"every", "value"}


def sensor(dim, noise, gives_level=False, every=None, **brings: Vector):
    """Turn a function into a sensor type.

    The function gets the state and returns what the sensor should measure::

        @sensor(dim=1, noise=0.05)
        def depth(x):
            return -x.position[2]

        robot.add(depth("/my_depth"))

    It can ask for more by the names of its arguments:

    - ``at`` is the mounting position and ``mount`` the rotation from the sensor to the robot.
      They come from ``at`` and ``rpy_deg`` when the sensor is made, or from TF.
    - Errors that the filter estimates are declared in the decorator, as a :class:`~undrift.Vector`.
      They are switched off until they get a size, there or when the sensor is made.
    - Everything else needs a default and is a setting, which can be changed as well::

        @sensor(dim=1, noise=0.05, offset=Vector(1, drift=1e-3))
        def depth(x, at, offset, surface=0.0):
            return surface - x.position_at(at)[2] + offset

        robot.add(depth("/my_depth", at=(0, 0, 0.1), offset=0.5, surface=12.0))

    ``gives_level`` says that it tells roll and pitch, which a robot without an IMU needs.
    With ``every`` it is not a device but knowledge: something that is always about zero, and
    is applied every so many seconds.

    The result is a class. If a message has to be converted, derive another one from it and
    override ``read``.
    """

    for name, part in brings.items():
        if not isinstance(part, Vector):
            raise TypeError(f"'{name}' is neither an option of @sensor nor a Vector(...).")

    def wrap(function):
        uses, settings = _check_arguments(function, brings)

        def expected(self, x):
            fixed = {name: getattr(self, name) for name in settings}
            if "at" in uses:
                fixed["at"] = self.at
            if "mount" in uses:
                fixed["mount"] = self.R_mount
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
