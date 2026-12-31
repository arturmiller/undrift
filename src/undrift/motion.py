"""How the state moves between corrections.

With IMUs this is :class:`StrapdownMotion`. Without, a :class:`Motion` says it, which is
:class:`Coasting` or one of your own.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from . import symbolic
from .arrays import Array6, ArrayM, ArrayN, ArrayNxN
from .parts import Vector, switch_on
from .sensors.base import arguments_of, as_numbers
from .state import State, eyes, skew, so3_exp, times

GRAVITY_W = np.array([0.0, 0.0, -9.81])


class Motion:
    """Base class of all motions: what a robot without an IMU does between messages.

    A motion is a class with a formula ``f``. It gets the state and returns the one after
    ``dt`` seconds::

        class Boat(Motion):
            dim = 6  # number of values in u
            noise = 0.05  # of each of them, per square root of hertz
            drag = Vector(1, start=0.2, drift=1e-3)

            @staticmethod
            def f(x: State, u: Array6, dt: float, drag: Array1) -> State:
                accel_b = u[:3] - drag * x.velocity_b()
                return x.accelerated(u[3:], accel_b, dt)

        Robot(GPS("/fix", at=(0, 0, 1)), FlatGround(), motion=Boat("/thrust"))

    ``x.accelerated`` and ``x.driven`` do the integration, ``x.replace`` sets any part of the state
    to what you computed yourself. ``f`` can ask for more by the names of its arguments:

    - ``dt`` is the time in seconds, never more than ``max_step``.
    - ``u`` is the input, such as the commands to the motors. It comes as a message, and counts
      until the next one. Before the first one it is zero. Without ``dim`` there is none.
    - What the filter estimates is declared in the class, as a :class:`~undrift.Vector`, and
      everything else needs a default and is a setting. Both as in a :class:`~undrift.Sensor`.

    The turn rate is always a part of the state, as ``x.angular_velocity_b``.

    What ``f`` does not know is noise. ``noise`` is that of ``u``. ``accel_noise`` and
    ``turn_noise`` say how fast speed and turn rate may change besides, per square root of hertz:
    one number, or one for forward, left and up. Too small and the estimate lags behind quick
    manoeuvres, too large and it follows the noise of the sensors. ``turn_std`` is how fast the
    robot may turn at the start.
    """

    topic = ""  # there is only one motion, so x["drag"] needs no topic to tell it apart
    dim = 0
    noise = None
    accel_noise = 0.5  # m/s^2
    turn_noise = 0.1  # rad/s^2
    turn_std = 0.5  # rad/s
    max_step = 0.1  # seconds, longer ones are divided
    angular_velocity_b = Vector(3)

    f = None  # the formula, a static method
    arguments: tuple = ()  # what it wants besides the state
    settings: dict = {}  # those with a default
    readings = ("u", "dt", "last")  # names of the attributes that change all the time
    origin_b = np.zeros(3)
    at_tf = False

    def __init_subclass__(cls, **options: Any) -> None:
        super().__init_subclass__(**options)
        if cls.f is not None:
            cls.arguments, known, cls.settings = arguments_of(
                cls, "f", "the state x", True, ("u", "dt"), _TAKEN
            )
            if ("u" in known) != bool(cls.dim):
                raise TypeError(
                    f"{cls.__name__}: an input needs both, u in the arguments of f and "
                    "dim = ... in the class, the number of its values."
                )

    def __init__(
        self,
        topic: str | None = None,
        noise: ArrayLike | None = None,
        accel_noise: ArrayLike | None = None,
        turn_noise: ArrayLike | None = None,
        turn_std: ArrayLike | None = None,
        **options: Any,
    ) -> None:
        kind = type(self).__name__
        if self.f is None:
            raise TypeError(f"{kind} has no formula. Add a @staticmethod f(x, dt) to the class.")
        if self.dim and not isinstance(topic, str):
            raise TypeError(f"{kind} needs the topic of its input, such as '/{kind.lower()}'.")
        if not self.dim and (topic is not None or noise is not None):
            raise TypeError(f"{kind} has no input u, so 'topic' and 'noise' have no effect.")
        noise = self.noise if noise is None else noise
        if self.dim and noise is None:
            raise TypeError(f"{kind}: how large is the noise of u? Add noise = ... to the class.")
        self.input = topic  # where u comes from
        self.noise = np.broadcast_to(np.asarray(noise if self.dim else 0.0, dtype=float), self.dim)
        self.accel_noise = self.accel_noise if accel_noise is None else accel_noise
        self.turn_noise = self.turn_noise if turn_noise is None else turn_noise
        self.turn_std = self.turn_std if turn_std is None else turn_std
        self.angular_velocity_b = Vector(3, start=self.turn_std, drift=self.turn_noise)
        for name, value in self.settings.items():
            setattr(self, name, as_numbers(options.pop(name, value)))
        switch_on(self, options)
        self.u, self.dt = np.zeros(self.dim), np.zeros(())  # those of the present step
        self.last = None  # the last step, with its state and derivative

    def read(self, value: ArrayLike, covariance: ArrayLike | None = None) -> ArrayM | None:
        """The input from a message, or None if it holds none."""
        u = np.atleast_1d(np.asarray(value, dtype=float))
        if u.shape != (self.dim,):
            raise ValueError(f"{self.input} has {u.size} values, not {self.dim}.")
        return u if np.all(np.isfinite(u)) else None

    def after(self, x: State) -> State:
        """The state after the present step: calls ``f`` with all that it asks for."""
        given = {name: getattr(self, name) for name in self.arguments}
        errors = {name: x[part] for name, part in given.items() if isinstance(part, Vector)}
        y = self.f(x, **{**given, **errors})
        if not isinstance(y, State):
            raise TypeError(
                f"{type(self).__name__}: f has to return a state, such as x.accelerated(...)."
            )
        return y

    def expected(self, x: State) -> np.ndarray:
        """All numbers of the state after the step, in the order of ``State.flat``."""
        return self.after(x).flat()

    def jacobian(self, x: State) -> np.ndarray:
        """Derivative of the step by the state, and in further columns by ``u``.

        It is read from the code of ``f`` where that is possible, see :mod:`undrift.symbolic`,
        and numeric otherwise.
        """
        if x.vector.ndim > 1:
            return symbolic.jacobian_many(self, x)
        J = symbolic.jacobian(self, x)
        return self.numeric_jacobian(x) if J is None else J

    def numeric_jacobian(self, x: State) -> np.ndarray:
        step, n = 1e-6, x.dim
        J = np.empty((n, n + self.dim))
        d = np.zeros(n + self.dim)
        u = self.u.copy()
        for i in range(n + self.dim):
            ends = []
            for d[i] in (step, -step):
                self.u[:] = u + d[n:]
                ends.append(self.after(x.plus(d[:n])))
            J[:, i] = ends[0].minus(ends[1]) / (2 * step)
            d[i] = 0.0
        self.u[:] = u
        return J


_TAKEN = {*dir(Motion), "input", "last", "x"}


class Coasting(Motion):
    """On as before, more or less: the same speed and turn rate, as seen from the robot.

    This is what a robot without an IMU does if nothing else is said. The defaults of the noise
    suit slow ground robots.
    """

    max_step = np.inf  # it is exact for any time

    @staticmethod
    def f(x: State, dt: float) -> State:
        return x.driven(x.angular_velocity_b, x.velocity_b(), dt)

    def __init__(
        self,
        accel_noise: ArrayLike = 0.5,
        turn_noise: ArrayLike = 0.1,
        turn_std: ArrayLike = 0.5,
    ) -> None:
        super().__init__(accel_noise=accel_noise, turn_noise=turn_noise, turn_std=turn_std)


class MotionStep:
    """A motion over a certain time, as a filter gets it. It only needs these two methods."""

    def __call__(self, x: State) -> State:
        """The state after the motion, for one state or many."""
        raise NotImplementedError

    def jacobian(self, x: State) -> np.ndarray:
        """Its derivative, as differences of states before and after the motion."""
        raise NotImplementedError

    def _fade(self, fades: ArrayN | None) -> None:
        """``fades`` are the rates per second at which parts of the state go to zero."""
        self.kept = None if fades is None else np.exp(-fades * self.dt)

    def _faded(self, vector: np.ndarray) -> np.ndarray:
        return vector if self.kept is None else vector * self.kept[3:]

    def _with_fading(self, F: np.ndarray) -> np.ndarray:
        return F if self.kept is None else F * self.kept[:, None]


class StrapdownMotion(MotionStep):
    """Strapdown motion of the state's origin with constant IMU readings over ``dt``."""

    def __init__(self, reading: Array6, dt: float, fades: ArrayN | None = None) -> None:
        self.gyro_b, self.accel_b, self.dt = reading[:3], reading[3:], dt
        self._fade(fades)

    def __call__(self, x: State) -> State:
        return self._move(x, *x.layout.imu.corrected(x, self.gyro_b, self.accel_b))

    def _move(self, x: State, turn_rate_b: np.ndarray, accel_b: np.ndarray) -> State:
        dt = self.dt
        halfway = x.C_wb @ so3_exp(0.5 * turn_rate_b * dt)
        a_w = times(halfway, accel_b) + GRAVITY_W
        vector = x.vector.copy()
        vector[..., 0:3] += a_w * dt
        vector[..., 3:6] += x["velocity_w"] * dt + 0.5 * a_w * dt**2
        C_wb = x.C_wb @ so3_exp(turn_rate_b * dt)
        return State(C_wb, self._faded(vector), x.layout, self.gyro_b, x.origin_b)

    def jacobian(self, x: State) -> np.ndarray:
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos = L["C_wb"], L["velocity_w"], L["position_w"]
        turn_rate_b, accel_b = x.layout.imu.corrected(x, self.gyro_b, self.accel_b)
        slope = x.layout.imu.derivative(x, self.gyro_b, self.accel_b)  # by the errors of the IMU
        turn_b = turn_rate_b * dt
        halfway = x.C_wb @ so3_exp(0.5 * turn_b)
        acc_w = times(halfway, accel_b)
        after = self._move(x, turn_rate_b, accel_b)
        turned = after.C_wb @ (eye - 0.5 * skew(turn_b)) * dt @ slope[..., :3, :]
        faster = halfway @ (slope[..., 3:, :] - 0.5 * dt * skew(accel_b) @ slope[..., :3, :])
        F = eyes(x)
        F[..., vel, rot] = skew(GRAVITY_W) * dt
        F[..., pos, rot] = -skew(x["velocity_w"]) * dt - 0.5 * skew(acc_w) * dt**2
        F[..., pos, vel] = eye * dt
        F[..., rot, :] += turned
        F[..., vel, :] += skew(after["velocity_w"]) @ turned + faster * dt
        F[..., pos, :] += 0.5 * faster * dt**2
        return self._with_fading(F)


class ModelStep(MotionStep):
    """One step of a :class:`Motion` over ``dt``, with constant input ``u``."""

    def __init__(
        self, model: Motion, dt: float, u: ArrayM | None = None, fades: ArrayN | None = None
    ) -> None:
        self.model, self.dt, self.u = model, dt, np.zeros(model.dim) if u is None else u
        self._fade(fades)

    def _prepared(self) -> Motion:
        self.model.u[:], self.model.dt[...] = self.u, self.dt
        return self.model

    def __call__(self, x: State) -> State:
        model = self._prepared()
        if x.vector.ndim == 1:
            y = model.after(x)
            C_wb, vector = y.C_wb, y.vector
        else:
            flat = symbolic.expected_many(model, x)
            C_wb, vector = flat[:, :9].reshape(-1, 3, 3), flat[:, 9:]
        return State(C_wb, self._faded(vector), x.layout, x.gyro_b, x.origin_b)

    def _derivative(self, x: State) -> np.ndarray:
        """By the state and by ``u``. The last one is kept, as filter and noise both need it."""
        model = self._prepared()
        if model.last is None or model.last[0] is not self or model.last[1] is not x:
            model.last = self, x, self._with_fading(model.jacobian(x))
        return model.last[2]

    def jacobian(self, x: State) -> np.ndarray:
        return self._derivative(x)[..., : x.dim]

    def noise(self, x: State, drift: ArrayN) -> ArrayNxN:
        """The covariance ``Q`` of what ``f`` does not know, for one state.

        That is the drift of all that is estimated, random changes of speed and turn rate with
        what they do to position and rotation, and the noise of ``u``.
        """
        dt, L, C_wb = self.dt, x.layout, self(x).C_wb
        rot, vel, pos = L["C_wb"], L["velocity_w"], L["position_w"]
        omega = L["angular_velocity_b"]
        turn_b = np.broadcast_to(self.model.turn_noise, 3) ** 2
        accel_w = C_wb * np.broadcast_to(self.model.accel_noise, 3) ** 2 @ C_wb.T
        Q = np.diag(drift**2 * dt)
        Q[vel, vel] = accel_w * dt
        Q[pos, pos] = accel_w * dt**3 / 3
        Q[pos, vel] = Q[vel, pos] = accel_w * dt**2 / 2
        Q[rot, rot] = C_wb * turn_b @ C_wb.T * dt**3 / 3
        Q[rot, omega] = C_wb * turn_b * dt**2 / 2
        Q[omega, rot] = Q[rot, omega].T
        if self.model.dim:
            G = self._derivative(x)[:, x.dim :]
            Q += G * (self.model.noise**2 / dt) @ G.T
        return Q
