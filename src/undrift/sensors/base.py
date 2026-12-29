"""What all sensors have in common. Derive your own from :class:`Sensor`."""

from __future__ import annotations

import inspect
import re
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .. import symbolic
from ..parts import Vector, declared_in
from ..state import State, rotation_from_rpy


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

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        rpy_deg: ArrayLike = (0.0, 0.0, 0.0),
        **brings: ArrayLike | Vector,
    ) -> None:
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

    def mount(self, at: ArrayLike, C_bs: ArrayLike) -> None:
        """Set the mounting position and the rotation from sensor to body frame."""
        self.at_tf = False
        self.at, self.C_bs = np.asarray(at, dtype=float), np.asarray(C_bs, dtype=float)

    def check(self) -> None:
        if self.at_tf and not hasattr(self, "every"):
            return  # knowledge like NoSideSlip has no messages, so no frame to look up
        if self.needs_mount and self.at is None:
            raise MissingMountError(
                f"{type(self).__name__} '{self.topic}' has no mounting position. "
                "Add at=(x, y, z) in metres, relative to base_link."
            )

    def expected(self, x: State) -> np.ndarray:
        """The noise-free measurement in state ``x``."""
        raise NotImplementedError

    def __call__(self, x: State) -> np.ndarray:
        """The noise-free measurement in one state, or in many with a row for each."""
        return self.expected(x) if x.vector.ndim == 1 else symbolic.expected_many(self, x)

    def jacobian(self, x: State) -> np.ndarray:
        """Derivative of :meth:`expected`, or a derivative for each of many states.

        It is read from the code of :meth:`expected` where that is possible, see
        :mod:`undrift.symbolic`, and numeric otherwise. Override it if you must.
        """
        if x.vector.ndim > 1:
            return symbolic.jacobian_many(self, x)
        H = symbolic.jacobian(self, x)
        return self.numeric_jacobian(x) if H is None else H

    def numeric_jacobian(self, x: State) -> np.ndarray:
        step = 1e-6
        H = np.empty((self.dim, x.dim))
        d = np.zeros(x.dim)
        for i in range(x.dim):
            d[i] = step
            H[:, i] = (self.expected(x.plus(d)) - self.expected(x.plus(-d))) / (2 * step)
            d[i] = 0.0
        return H


class Sensor(Mounted):
    """Base class of all sensors that correct the state.

    A sensor is a class with a formula ``h``. It gets the state and returns what the sensor
    should measure::

        class MyDepth(Sensor):
            dim = 1  # number of values
            noise = 0.05  # standard deviation, one number or one for each value

            @staticmethod
            def h(x: State) -> float:
                return -x.position_w()[2]

        robot.add(MyDepth("/my_depth"))

    It can ask for more by the names of its arguments:

    - ``at`` is the mounting position and ``C_bs`` the rotation from the sensor to the robot.
      They come from ``at`` and ``rpy_deg`` when the sensor is made, or from TF.
    - Errors that the filter estimates are declared in the class, as a :class:`~undrift.Vector`.
      They are switched off until they get a size, there or when the sensor is made.
    - Everything else needs a default and is a setting, which can be changed as well::

        class MyDepth(Sensor):
            dim = 1
            noise = 0.05
            offset = Vector(1, drift=1e-3)

            @staticmethod
            def h(
                x: State, at: np.ndarray, offset: np.ndarray, surface: float = 0.0
            ) -> np.ndarray:
                return surface - x.position_w(at)[2] + offset

        robot.add(MyDepth("/my_depth", at=(0, 0, 0.1), offset=0.5, surface=12.0))

    ``gives_level = True`` says that it tells roll and pitch, which a robot without an IMU needs.
    With ``every = 0.5`` it is not a device but knowledge: something that is always about zero,
    and is applied every so many seconds.

    If a message has to be converted, override :meth:`read`. If the formula needs more than its
    arguments, override :meth:`expected` instead of writing ``h``.
    """

    noise = None
    gives_level = False  # does it tell roll and pitch? Needed if there is no IMU
    h = None  # the formula, a static method
    arguments: tuple = ()  # what it wants besides the state
    uses: tuple = ("at", "C_bs")  # which of these two are among them
    settings: dict = {}  # those with a default

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if cls.h is not None:
            cls.arguments, cls.uses, cls.settings = _arguments(cls, "h", "the state x")
            cls.needs_mount = bool(cls.uses)

    def __init__(
        self,
        topic: str | None = None,
        at: ArrayLike | None = None,
        rpy_deg: ArrayLike | None = None,
        noise: ArrayLike | None = None,
        **options: Any,
    ) -> None:
        kind = type(self).__name__
        if self.h is None and type(self).expected is Sensor.expected:
            raise TypeError(f"{kind} has no formula. Add a @staticmethod h(x) to the class.")
        if not self.dim:
            raise TypeError(f"{kind}: how many values does it measure? Add dim = ... to the class.")
        std = self.noise if noise is None else noise
        if std is None:
            raise TypeError(f"{kind}: how large is its noise? Add noise = ... to the class.")
        if hasattr(self, "every"):  # knowledge has no messages, so it needs no topic
            topic = topic or re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", kind).lower()
            self.every = options.pop("every", self.every)
            self.value = np.zeros(self.dim)
        if not isinstance(topic, str):
            raise TypeError(f"{kind} needs the topic of its messages, such as '/{kind.lower()}'.")
        if at is not None and not self.uses:
            raise TypeError(f"{kind} does not use where it is mounted, so 'at' has no effect.")
        if rpy_deg is not None and "C_bs" not in self.uses:
            raise TypeError(f"{kind} does not use how it is turned, so 'rpy_deg' has no effect.")
        for name, value in self.settings.items():
            setattr(self, name, _numbers(options.pop(name, value)))
        super().__init__(topic, at, (0.0, 0.0, 0.0) if rpy_deg is None else rpy_deg, **options)
        self.fixed_noise = noise is not None
        self.R = np.diag(np.broadcast_to(np.asarray(std, dtype=float), self.dim) ** 2)

    def expected(self, x: State) -> np.ndarray:
        """The noise-free measurement in state ``x``: calls ``h`` with all that it asks for."""
        given = {name: getattr(self, name) for name in self.arguments}
        errors = {name: x[part] for name, part in given.items() if isinstance(part, Vector)}
        return np.atleast_1d(self.h(x, **{**given, **errors}))

    def read(
        self, value: ArrayLike, covariance: ArrayLike | None = None
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Measurement and covariance from a message, or None if it holds no measurement."""
        z = np.atleast_1d(np.asarray(value, dtype=float))
        if not np.all(np.isfinite(z)):
            return None
        if covariance is None or self.fixed_noise:
            return z, self.R
        R = np.atleast_2d(np.asarray(covariance, dtype=float))
        return z, R if np.all(np.isfinite(R)) else self.R

    def message_value(self, z: np.ndarray) -> np.ndarray:
        """What a message would hold for measurement ``z``. The simulator needs it."""
        return z


class InertialUnit(Mounted):
    """Base class of all IMUs: a gyroscope and an accelerometer.

    They drive the prediction, see :mod:`undrift.motion`. So the formula goes the other way than
    ``h`` of a sensor. It gets the reading and the errors, and returns the true turn rate and
    acceleration::

        class MyIMU(InertialUnit):
            gyro_noise = 2e-4  # per square root of hertz
            accel_noise = 1.5e-3
            gyro_bias = Vector(3, start=2e-3, drift=1e-5)

            @staticmethod
            def without_errors(
                gyro_b: np.ndarray, accel_b: np.ndarray, gyro_bias: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray]:
                return gyro_b - gyro_bias, accel_b

        robot.add(MyIMU("/imu", at=(0, 0, 0)))

    The errors are declared as in a :class:`Sensor`. Everything is in the axes of the robot,
    because several IMUs are averaged first. They share one common set of errors, and have to be
    of the same type.
    """

    dim = 6
    readings = ("gyro_b", "accel_b")
    gyro_noise = accel_noise = None
    without_errors = None  # the formula, a static method
    concerns: dict = {}  # name of each error: 0 if the turn rate depends on it, otherwise 1

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if cls.without_errors is not None:
            _, uses, settings = _arguments(cls, "without_errors", "gyro and accel")
            for name in (*uses, *settings):
                raise TypeError(f"{cls.__name__}: without_errors cannot have '{name}'.")
            cls.concerns = _concerns(cls)

    def __init__(
        self,
        topic: str,
        at: ArrayLike | None = None,
        rpy_deg: ArrayLike = (0.0, 0.0, 0.0),
        gyro_noise: float | None = None,
        accel_noise: float | None = None,
        **errors: ArrayLike | Vector,
    ) -> None:
        kind = type(self).__name__
        if self.without_errors is None:
            raise TypeError(f"{kind} has no formula. Add a @staticmethod without_errors.")
        super().__init__(topic, at, rpy_deg, **errors)
        noise = [
            self.gyro_noise if gyro_noise is None else gyro_noise,
            self.accel_noise if accel_noise is None else accel_noise,
        ]
        if None in noise:
            raise TypeError(f"{kind} needs gyro_noise = ... and accel_noise = ... in the class.")
        self.noise = np.array(noise)
        self.gyro_b, self.accel_b = np.zeros(3), np.zeros(3)  # what is to be corrected

    def errors(self, x: State) -> dict[str, np.ndarray]:
        """The errors in state ``x``, by the names of the arguments."""
        return {name: x[getattr(self, name)] for name in self.concerns}

    def expected(self, x: State) -> np.ndarray:
        """The true turn rate and acceleration, for the last reading."""
        return np.concatenate(self.without_errors(self.gyro_b, self.accel_b, **self.errors(x)))

    def turn_rate_b(self, x: State) -> np.ndarray:
        """That of the robot, from the last reading of the gyro in the state."""
        return self.without_errors(x.gyro_b, _UNKNOWN, **self.errors(x))[0]

    def corrected(
        self, x: State, gyro_b: np.ndarray, accel_b: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Turn rate and acceleration in one state, or in many with a row for each."""
        self.gyro_b[:], self.accel_b[:] = gyro_b, accel_b
        both = self(x)
        return both[..., :3], both[..., 3:]

    def derivative(self, x: State, gyro_b: np.ndarray, accel_b: np.ndarray) -> np.ndarray:
        """That of both by the state, one below the other."""
        self.gyro_b[:], self.accel_b[:] = gyro_b, accel_b
        return self.jacobian(x)


_UNKNOWN = np.full(3, np.nan)


def _numbers(value: Any) -> Any:
    """Lists of numbers as an array, to compute with. Everything else stays as it is."""
    if isinstance(value, (list, tuple, np.ndarray)) and np.asarray(value).dtype.kind in "if":
        return np.asarray(value, dtype=float)
    return value


def _arguments(
    kind: type[Mounted], method: str, inputs: str
) -> tuple[tuple[str, ...], tuple[str, ...], dict[str, Any]]:
    """What the formula of a class wants besides its inputs: all names, which of ``at`` and
    ``C_bs`` are among them, and the settings with their defaults."""
    function, name, n = getattr(kind, method), kind.__name__, 1 + inputs.count(" and ")
    arguments = list(inspect.signature(function).parameters.values())
    static = isinstance(inspect.getattr_static(kind, method), staticmethod)
    if not static or (arguments and arguments[0].name == "self"):
        raise TypeError(
            f"{name}: {method} gets {inputs}, but not self. Write @staticmethod in the line "
            f"above it, and no self in its arguments."
        )
    usual = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    if len(arguments) < n or any(a.kind not in usual for a in arguments[n:]):
        raise TypeError(f"{name}: {method} needs {inputs}, and then arguments with names.")
    arguments, brings = arguments[n:], declared_in(kind)
    names = tuple(a.name for a in arguments)
    if kind.expected in (Sensor.expected, InertialUnit.expected):  # else it can be used there
        for error in brings:
            if error not in names:
                raise TypeError(f"{name}: '{error}' is declared but not an argument of {method}.")
    settings = {}
    for a in arguments:
        given = a.default is not a.empty
        if a.name in ("at", "C_bs"):
            continue
        if a.name in _TAKEN:
            raise TypeError(f"{name}: '{a.name}' already means something else, take another name.")
        if isinstance(a.default, Vector) or (given and hasattr(kind, a.name)):
            raise TypeError(
                f"{name}: say what '{a.name}' is only once. An error that the filter estimates "
                f"belongs into the class, a setting into the arguments of {method}."
            )
        if given:
            settings[a.name] = a.default
        elif a.name not in brings:
            raise TypeError(
                f"{name}: what is '{a.name}'? If the filter is to estimate it, add "
                f"{a.name} = Vector(...) to the class. If it is a setting, give it a default "
                f"in the arguments of {method}."
            )
    return names, tuple(n for n in names if n in ("at", "C_bs")), settings


_TAKEN = {*dir(Sensor), *dir(InertialUnit), "topic", "at_tf", "rpy_deg", "R"}
_TAKEN |= {"fixed_noise", "every", "value", "gyro_b", "accel_b"}


def _concerns(kind: type[InertialUnit]) -> dict[str, int]:
    """Try the formula of an IMU: which of its two results does each error change?"""
    function = kind.without_errors
    gyro_b, accel_b = np.array([0.1, 0.2, 0.3]), np.array([1.0, 2.0, 9.0])
    none = {name: np.zeros(part.size) for name, part in declared_in(kind).items()}
    if not np.all(np.isfinite(function(gyro_b, _UNKNOWN, **none)[0])):
        raise TypeError(f"{kind.__name__}: the turn rate must not depend on the acceleration.")
    results = function(gyro_b, accel_b, **none)
    if [np.shape(r) for r in results] != [(3,), (3,)]:
        raise TypeError(f"{kind.__name__} has to return the turn rate and the acceleration.")
    concerns = {}
    for name, zero in none.items():
        changed = function(gyro_b, accel_b, **{**none, name: zero + 0.01})
        concerns[name] = int(np.allclose(changed[0], results[0], rtol=0, atol=1e-9))
    return concerns
