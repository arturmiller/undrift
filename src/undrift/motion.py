"""How the state moves between corrections."""

from __future__ import annotations

import numpy as np

from .arrays import Array6, ArrayN
from .parts import Vector
from .state import State, eyes, flip, skew, so3_exp, times

GRAVITY_W = np.array([0.0, 0.0, -9.81])


class Coasting:
    """How a robot without an IMU moves between messages: on as before, more or less.

    The first two values say how fast its speed and turn rate may change, per square
    root of hertz. Too small and the estimate lags behind quick manoeuvres, too
    large and it follows the noise of the sensors. The defaults suit slow ground
    robots. ``turn_std`` is how fast it may turn at the start.
    """

    topic = ""
    angular_velocity_b = Vector(3)

    def __init__(
        self, accel_noise: float = 0.5, turn_noise: float = 0.1, turn_std: float = 0.5
    ) -> None:
        self.accel_noise = accel_noise  # m/s^2
        self.turn_noise = turn_noise  # rad/s^2
        self.angular_velocity_b = Vector(3, start=turn_std, drift=turn_noise)  # rad/s


class Motion:
    """What all motions have in common. A filter only needs the first two methods."""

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


class StrapdownMotion(Motion):
    """Strapdown motion of the state's origin with constant IMU readings over ``dt``."""

    def __init__(self, reading: Array6, dt: float, fades: ArrayN | None = None) -> None:
        self.gyro_b, self.accel_b, self.dt = reading[:3], reading[3:], dt
        self._fade(fades)

    def __call__(self, x: State) -> State:
        return self._move(x, *x.layout.imu.corrected(x, self.gyro_b, self.accel_b))

    def _move(self, x: State, turn_rate_b: np.ndarray, accel_b: np.ndarray) -> State:
        dt = self.dt
        a_w = times(x.C_wb, accel_b) + GRAVITY_W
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
        acc_w, turn_b = times(x.C_wb, accel_b), turn_rate_b * dt
        after = self._move(x, turn_rate_b, accel_b)
        turned = after.C_wb @ (eye - 0.5 * skew(turn_b)) * dt @ slope[..., :3, :]
        faster = x.C_wb @ slope[..., 3:, :]
        F = eyes(x)
        F[..., vel, rot] = skew(GRAVITY_W) * dt
        F[..., pos, rot] = -skew(x["velocity_w"]) * dt - 0.5 * skew(acc_w) * dt**2
        F[..., pos, vel] = eye * dt
        F[..., rot, :] += turned
        F[..., vel, :] += skew(after["velocity_w"]) @ turned + faster * dt
        F[..., pos, :] += 0.5 * faster * dt**2
        return self._with_fading(F)


class CoastingMotion(Motion):
    """Constant speed and turn rate, both as seen from the robot, over ``dt``."""

    def __init__(self, dt: float, fades: ArrayN | None = None) -> None:
        self.dt = dt
        self._fade(fades)

    def __call__(self, x: State) -> State:
        C_wb = x.C_wb @ so3_exp(x[Coasting.angular_velocity_b] * self.dt)
        vector = x.vector.copy()
        E = C_wb @ flip(x.C_wb)
        vector[..., 0:3] = times(E, x["velocity_w"])
        vector[..., 3:6] += 0.5 * (x["velocity_w"] + vector[..., 0:3]) * self.dt
        return State(C_wb, self._faded(vector), x.layout, x.gyro_b, x.origin_b)

    def jacobian(self, x: State) -> np.ndarray:
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos = L["C_wb"], L["velocity_w"], L["position_w"]
        omega = L[Coasting.angular_velocity_b.key]
        turn_b = x[Coasting.angular_velocity_b] * dt
        after = self(x)
        E = after.C_wb @ flip(x.C_wb)
        F = eyes(x)
        F[..., rot, omega] = after.C_wb @ (eye - 0.5 * skew(turn_b)) * dt
        F[..., vel, vel] = E
        F[..., pos, rot] = -0.5 * dt * skew(x["velocity_w"] + after["velocity_w"])
        F[..., pos, vel] = 0.5 * dt * (eye + E)
        F[..., pos, omega] = -0.5 * dt * skew(after["velocity_w"]) @ F[..., rot, omega]
        return self._with_fading(F)
