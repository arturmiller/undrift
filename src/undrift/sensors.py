"""Sensors: each one says what it should measure in a given state."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from . import symbolic
from .state import rotation_from_rpy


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


class IMU(Mounted):
    """Gyroscope and accelerometer. IMUs drive the prediction, see :mod:`undrift.imu`.

    Noise densities are per square root of hertz. ``gyro_bias`` and
    ``accel_bias`` are how large the biases may be at the start.
    """

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        gyro_noise=2e-4,
        accel_noise=1.5e-3,
        gyro_bias=2e-3,
        accel_bias=5e-2,
        gyro_bias_walk=1e-5,
        accel_bias_walk=1e-4,
    ):
        super().__init__(topic, at, rpy_deg)
        # Gyro first, then accelerometer.
        self.noise = np.array([gyro_noise, accel_noise])
        self.bias = np.array([gyro_bias, accel_bias])
        self.bias_walk = np.array([gyro_bias_walk, accel_bias_walk])


class GPS(Sensor):
    """Position of the antenna, in metres in the local world frame.

    With a ``frame`` the message is latitude and longitude in degrees and the
    height in metres instead, see :class:`undrift.LocalFrame`.
    """

    dim = 3
    noise = (0.5, 0.5, 1.0)

    def __init__(self, topic, at=None, noise=None, frame=None, offset=0.0, offset_lasts=60.0):
        super().__init__(topic, at, noise=noise)
        self.frame = frame
        if np.any(offset):
            size = (offset, offset, 2 * offset) if np.ndim(offset) == 0 else tuple(offset)
            self.learns = {"offset": fading(size, offset_lasts)}

    def read(self, value, covariance=None):
        if self.frame is None or not np.all(np.isfinite(value)):
            return super().read(value, covariance)
        return super().read(self.frame.from_latlon(*value), covariance)

    def message_value(self, z):
        return z if self.frame is None else np.array(self.frame.to_latlon(z))

    def expected(self, x):
        position = x.position_at(self.at)
        return position + self.own(x, "offset") if self.learns else position


class _BodyVelocity(Sensor):
    """Velocity of the mounting point along some axes of the sensor frame."""

    axes = (0, 1, 2)

    def learn_scale(self, scale):
        """``scale`` is how wrong the scale may be, 0.05 for 5 percent."""
        if scale:
            self.learns = {"scale": Learned(scale, scale / 1000)}

    def expected(self, x):
        velocity = (self.R_mount.T @ x.velocity_at(self.at))[list(self.axes)]
        return velocity * (1 + self.own(x, "scale")) if self.learns else velocity


class Wheels(_BodyVelocity):
    """Forward speed from wheel encoders, and with ``yaw_rate=True`` the turn rate too.

    The message is the speed in m/s, then the turn rate in rad/s, positive to the left.
    With ``scale`` the filter learns a wrong scale of the speed, for example from
    a wrong wheel radius. 0.05 means that it may be off by 5 percent.
    """

    dim = 1
    axes = (0,)
    noise = 0.03

    def __init__(
        self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, yaw_rate=False, scale=0.0
    ):
        self.yaw_rate = yaw_rate
        if yaw_rate:
            self.dim, self.noise = 2, (0.03, 0.02)
        super().__init__(topic, at, rpy_deg, noise)
        self.learn_scale(scale)

    def expected(self, x):
        speed = super().expected(x)
        if not self.yaw_rate:
            return speed
        return np.append(speed, self.R_mount[:, 2] @ x.angular_velocity)


class NoSideSlip(_BodyVelocity):
    """The robot moves neither sideways nor up at this point, usually the rear axle.

    This is knowledge rather than a device, so it is applied every ``every`` seconds.
    """

    dim = 2
    axes = (1, 2)
    noise = 0.03

    def __init__(self, at=None, noise=None, every=0.1):
        super().__init__("no_side_slip", at=at, noise=noise)
        self.every = every
        self.value = np.zeros(self.dim)


class FlatGround(Sensor):
    """The ground is roughly level, so roll and pitch are about zero.

    ``noise`` is how much they really vary, in radians. Like :class:`NoSideSlip`
    this is knowledge and is applied every ``every`` seconds.
    """

    dim = 2
    noise = 0.04
    needs_mount = False
    gives_level = True

    def __init__(self, noise=None, every=0.5):
        super().__init__("flat_ground", noise=noise)
        self.every = every
        self.value = np.zeros(self.dim)

    def expected(self, x):
        return x.rotation[2, :2]  # the forward and left axes point neither up nor down


class DVL(_BodyVelocity):
    """Velocity over the sea floor in the sensor frame, from a Doppler velocity log.

    With ``scale`` the filter learns a wrong scale, for example from a wrong speed
    of sound. 0.02 means that it may be off by 2 percent.
    """

    dim = 3
    axes = (0, 1, 2)
    noise = 0.02

    def __init__(self, topic, at=None, rpy_deg=(0.0, 0.0, 0.0), noise=None, scale=0.0):
        super().__init__(topic, at, rpy_deg, noise)
        self.learn_scale(scale)


class Depth(Sensor):
    """Depth of the pressure sensor below the surface, in metres. Positive when under water."""

    dim = 1
    noise = 0.05

    def expected(self, x):
        return -x.position_at(self.at)[2:]


class Pressure(Depth):
    """Water pressure in pascal, which the filter converts to a height in metres.

    ``surface`` is the pressure at the surface.
    """

    noise = 500.0  # pascal, like the message, about 5 cm

    def __init__(self, topic, at=None, noise=None, surface=101325.0, density=1025.0):
        super().__init__(topic, at, noise=noise)
        self.surface, self.per_metre = surface, density * 9.80665
        self.R = self.R / self.per_metre**2

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.per_metre**2
        depth = (np.asarray(value, dtype=float) - self.surface) / self.per_metre
        return super().read(depth, covariance)

    def message_noise(self):
        return self.R * self.per_metre**2

    def message_value(self, z):
        return z * self.per_metre + self.surface


class Magnetometer(Sensor):
    """The magnetic field, from which the filter gets the heading.

    ``field`` is the earth's field at this place as east, north and up, in the
    unit of the messages (tesla in ROS). Online calculators give it for a
    latitude and longitude. The field of the robot itself is learned while it
    turns. ``noise``, ``bias`` and ``bias_walk`` are fractions of the earth's field.
    """

    dim = 3
    noise = 0.02

    def __init__(
        self,
        topic,
        at=None,
        rpy_deg=(0.0, 0.0, 0.0),
        noise=None,
        *,
        field,
        bias=0.05,
        bias_walk=1e-4,
    ):
        super().__init__(topic, at, rpy_deg, noise)
        self.strength = float(np.linalg.norm(field))
        self.field = np.asarray(field, dtype=float) / self.strength
        self.learns = {"bias": ((bias,) * 3, bias_walk)}

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.asarray(covariance, dtype=float) / self.strength**2
        return super().read(np.asarray(value, dtype=float) / self.strength, covariance)

    def message_value(self, z):
        return z * self.strength

    def expected(self, x):
        return self.R_mount.T @ (x.rotation.T @ self.field + self.own(x, "bias"))


class Compass(Sensor):
    """A device that gives a finished heading, in radians from east, positive to the left.

    A constant error of up to about ``bias_deg`` is learned. For that the robot
    needs another source for its heading at times, such as GPS while it moves.
    """

    dim = 2  # cosine and sine, so there is no jump at 180 degrees
    noise = 0.02
    needs_mount = False

    def __init__(self, topic, noise=None, bias_deg=3.0, bias_walk=1e-5):
        super().__init__(topic, noise=noise)
        self.learns = {"bias": (np.radians(bias_deg), bias_walk)}

    def read(self, value, covariance=None):
        if covariance is not None:
            covariance = np.eye(2) * float(np.ravel(covariance)[0])
        heading = float(np.ravel(value)[0])
        return super().read([np.cos(heading), np.sin(heading)], covariance)

    def message_value(self, z):
        return np.array([np.arctan2(z[1], z[0])])

    def expected(self, x):
        heading = x.yaw + self.own(x, "bias")[0]
        return np.array([np.cos(heading), np.sin(heading)])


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
