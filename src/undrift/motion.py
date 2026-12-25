"""How the state moves between corrections."""

from __future__ import annotations

import numpy as np

from .state import State, eyes, rotate, skew, so3_exp

GRAVITY = np.array([0.0, 0.0, -9.81])


class _Motion:
    def _fade(self, fades):
        """``fades`` are the rates per second at which parts of the state go to zero."""
        self.kept = None if fades is None else np.exp(-fades * self.dt)

    def _faded(self, vector):
        return vector if self.kept is None else vector * self.kept[3:]

    def _with_fading(self, F):
        return F if self.kept is None else F * self.kept[:, None]


class StrapdownMotion(_Motion):
    """Strapdown motion of the state's origin with constant IMU readings over ``dt``."""

    def __init__(self, reading, dt, fades=None):
        self.gyro, self.accel, self.dt = reading[:3], reading[3:], dt
        self._fade(fades)

    def __call__(self, x):
        dt = self.dt
        acc = rotate(x.rotation, self.accel - x["accel_bias"]) + GRAVITY
        vector = x.vector.copy()
        vector[..., 0:3] += acc * dt
        vector[..., 3:6] += x["velocity"] * dt + 0.5 * acc * dt**2
        R = x.rotation @ so3_exp((self.gyro - x["gyro_bias"]) * dt)
        return State(R, self._faded(vector), x.layout, self.gyro, x.origin)

    def jacobian(self, x):
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos = L["rotation"], L["velocity"], L["position"]
        acc = rotate(x.rotation, self.accel - x["accel_bias"])
        turn = (self.gyro - x["gyro_bias"]) * dt
        after = self(x)
        F = eyes(x)
        F[..., rot, L["gyro_bias"]] = -after.rotation @ (eye - 0.5 * skew(turn)) * dt
        F[..., vel, rot] = skew(GRAVITY) * dt
        F[..., vel, L["gyro_bias"]] = skew(after["velocity"]) @ F[..., rot, L["gyro_bias"]]
        F[..., vel, L["accel_bias"]] = -x.rotation * dt
        F[..., pos, rot] = -skew(x["velocity"]) * dt - 0.5 * skew(acc) * dt**2
        F[..., pos, vel] = eye * dt
        F[..., pos, L["accel_bias"]] = -0.5 * x.rotation * dt**2
        return self._with_fading(F)


class CoastingMotion(_Motion):
    """Constant speed and turn rate, both as seen from the robot, over ``dt``."""

    def __init__(self, dt, fades=None):
        self.dt = dt
        self._fade(fades)

    def __call__(self, x):
        R = x.rotation @ so3_exp(x["angular_velocity"] * self.dt)
        vector = x.vector.copy()
        turn = R @ np.swapaxes(x.rotation, -1, -2)
        vector[..., 0:3] = rotate(turn, x["velocity"])
        vector[..., 3:6] += 0.5 * (x["velocity"] + vector[..., 0:3]) * self.dt
        return State(R, self._faded(vector), x.layout, x.gyro, x.origin)

    def jacobian(self, x):
        dt, L, eye = self.dt, x.layout, np.eye(3)
        rot, vel, pos, omega = (
            L[k] for k in ("rotation", "velocity", "position", "angular_velocity")
        )
        after = self(x)
        turn = after.rotation @ np.swapaxes(x.rotation, -1, -2)
        F = eyes(x)
        F[..., rot, omega] = after.rotation @ (eye - 0.5 * skew(x["angular_velocity"] * dt)) * dt
        F[..., vel, vel] = turn
        F[..., pos, rot] = -0.5 * dt * skew(x["velocity"] + after["velocity"])
        F[..., pos, vel] = 0.5 * dt * (eye + turn)
        F[..., pos, omega] = -0.5 * dt * skew(after["velocity"]) @ F[..., rot, omega]
        return self._with_fading(F)
