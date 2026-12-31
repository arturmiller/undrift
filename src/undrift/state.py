"""The robot state and its two operators, plus and minus.

An orientation is not a vector, so adding to it or averaging it like one breaks
near singularities. The filters therefore only use ``plus`` (state + small
vector) and ``minus`` (difference of two states as a small vector). See
Hertzberg et al., https://arxiv.org/abs/1107.1119.

The end of a name says in which axes a vector is given:

- ``_w``, world: x east, y north, z up.
- ``_b``, body, which is the robot: x forward, y left, z up, zero point at ``base_link``.
- ``_s``, sensor: the axes of the device itself.

A rotation has two of them. ``C_wb`` turns a vector from b to w, so equal letters meet:
``v_w = C_wb @ v_b``. Its transpose goes the other way: ``v_b = C_wb.T @ v_w``. The same holds for
``C_bs``, how a sensor is mounted. Positions such as ``at`` are those of a point on the robot, in b.

Units: metres, seconds, radians.
"""

from __future__ import annotations

from collections.abc import Iterable
from math import atan2, cos, sin, sqrt

import numpy as np
from numpy.typing import ArrayLike

from .arrays import Array3, Array3x3, ArrayMxN, ArrayNxN
from .parts import Vector


def skew(w: np.ndarray) -> np.ndarray:
    """Matrix K such that ``K @ r == cross(w, r)``."""
    if hasattr(w, "skew"):  # a symbol instead of numbers, see symbolic.py
        return w.skew()
    if np.ndim(w) > 1:
        return _skew_many(w)
    x, y, z = w
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def times(M: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``M @ v``, also for many matrices, many vectors, or both."""
    return M @ v if v.ndim == 1 else (M @ v[..., None])[..., 0]


def flip(M: np.ndarray) -> np.ndarray:
    """The transpose of a matrix, or of each of many."""
    return M.T if M.ndim == 2 else np.swapaxes(M, -1, -2)


def _vector(v: ArrayLike) -> np.ndarray:
    """Three values to compute with. Symbols stay as they are, see symbolic.py."""
    return v if hasattr(v, "skew") else np.asarray(v)


def _skew_many(w: np.ndarray) -> np.ndarray:
    K = np.zeros((*w.shape, 3))
    K[..., 2, 1], K[..., 0, 2], K[..., 1, 0] = w[..., 0], w[..., 1], w[..., 2]
    return K - np.swapaxes(K, -1, -2)


def _exp_many(w: np.ndarray) -> np.ndarray:
    angle = np.sqrt(np.sum(w * w, axis=-1))[..., None, None]
    K = _skew_many(w)
    # sinc(a / pi) is sin(a) / a, without the trouble at zero
    return np.eye(3) + np.sinc(angle / np.pi) * K + 0.5 * np.sinc(angle / 2 / np.pi) ** 2 * K @ K


def _log_many(R: np.ndarray) -> np.ndarray:
    c = 0.5 * (np.trace(R, axis1=-2, axis2=-1) - 1.0)
    v = 0.5 * (R[:, [2, 0, 1], [1, 2, 0]] - R[:, [1, 2, 0], [2, 0, 1]])
    s = np.sqrt(np.sum(v * v, axis=-1))
    angle = np.arctan2(s, c)
    w = np.where(angle < 1e-6, 1.0, angle / np.maximum(s, 1e-12))[:, None] * v
    for i in np.flatnonzero(np.pi - angle < 1e-3):
        w[i] = so3_log(R[i])
    return w


def so3_exp(w: np.ndarray) -> np.ndarray:
    """Rotation matrix for a rotation vector, a turn around it by its length in radians."""
    if hasattr(w, "turn"):  # a symbol instead of numbers, see symbolic.py
        return w.turn()
    if w.ndim > 1:
        return _exp_many(w)
    angle = sqrt(float(w @ w))
    if angle == 0.0:
        return np.eye(3)
    K = skew(w)
    if angle < 1e-6:
        return np.eye(3) + K + 0.5 * K @ K
    return np.eye(3) + sin(angle) / angle * K + (1.0 - cos(angle)) / angle**2 * (K @ K)


def turn_jacobian(w: np.ndarray) -> np.ndarray:
    """J such that ``so3_exp(w + d)`` is about ``so3_exp(J @ d) @ so3_exp(w)``."""
    angle = np.sqrt(np.sum(w * w, axis=-1))[..., None, None]
    K, small = skew(w), angle < 1e-3
    second = (1 - np.sinc(angle / np.pi)) / np.where(small, 1.0, angle) ** 2
    second = np.where(small, 1 / 6, second)
    return np.eye(3) + 0.5 * np.sinc(angle / 2 / np.pi) ** 2 * K + second * K @ K


def so3_log(R: np.ndarray) -> np.ndarray:
    """Rotation vector for a rotation matrix, inverse of :func:`so3_exp`."""
    if R.ndim > 2:
        return _log_many(R)
    c = 0.5 * (R[0, 0] + R[1, 1] + R[2, 2] - 1.0)
    v = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    s = sqrt(float(v @ v))
    angle = atan2(s, c)
    if angle < 1e-6:
        return v
    if np.pi - angle < 1e-3:  # v vanishes, so read the axis from the symmetric part
        B = 0.5 * (R + R.T) - c * np.eye(3)
        axis = B[:, np.argmax(np.diag(B))]
        axis = axis / np.linalg.norm(axis)
        return angle * (axis if axis @ v >= 0 else -axis)
    return angle / s * v


def rotation_from_rpy(roll: float, pitch: float, yaw: float) -> Array3x3:
    """Body-to-world rotation from roll, pitch and yaw in radians."""
    cr, sr, cp, sp, cy, sy = cos(roll), sin(roll), cos(pitch), sin(pitch), cos(yaw), sin(yaw)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


class BaseState:
    """What is estimated, and nothing else: the x of the formulas, with its two operators.

    ``vector`` holds everything except the orientation: velocity, position, then what else
    there is, such as biases.

    The error vector used by ``plus`` and ``minus`` is ordered: rotation, velocity,
    position, all three in the world frame, then the rest of ``vector``.

    Turning the state also turns its velocity. A velocity sensor on the robot
    cannot see that joint turn, so its Jacobian for the rotation is exactly zero
    and the filter does not gain confidence in a yaw it never measured. With
    separate errors an EKF does, and ends up far too sure of itself.

    The velocity error is added before the turn, not after it. For small errors that is the
    same. But only so does a correction that turns the robot by a lot, as after a wrong start,
    still lead to the very velocity that the sensor has measured.

    A state can also hold many at once, one per row of ``vector``. ``x.plus(D)`` with a matrix
    makes them, one per row of D, and ``minus`` of them gives such a matrix. Filters
    that work with samples need this, because one by one would be slow.
    """

    __slots__ = ("C_wb", "vector")

    def __init__(self, C_wb: np.ndarray, vector: np.ndarray) -> None:
        self.C_wb = C_wb  # from the body to the world frame
        self.vector = vector  # everything except the rotation

    @property
    def dim(self) -> int:
        return 3 + self.vector.shape[-1]

    def plus(self, d: np.ndarray) -> BaseState:
        E = so3_exp(d[..., :3])
        vector = self.vector + d[..., 3:]
        vector[..., 0:3] = times(E, self.vector[..., 0:3] + d[..., 3:6])
        return BaseState(E @ self.C_wb, vector)

    def minus(self, other: BaseState) -> np.ndarray:
        E = self.C_wb @ flip(other.C_wb)
        d = np.concatenate([so3_log(E), self.vector - other.vector], axis=-1)
        d[..., 3:6] = times(flip(E), self.vector[..., 0:3]) - other.vector[..., 0:3]
        return d


class State(BaseState):
    """What sensors and users see as ``x``: a ``BaseState`` and what is known besides it.

    None of the following is estimated, so ``plus`` only passes it on:

    - ``layout`` maps names to slices of the error vector, see :mod:`undrift.parts`.
    - ``gyro_b`` is the last raw gyro reading.
    - ``origin_b`` is the point fixed to the body whose velocity and position are in ``vector``.
      It is one that suits the filter (with IMUs: their weighted centre). From the outside,
      position and velocity are those of ``base_link``.
    """

    __slots__ = ("layout", "gyro_b", "origin_b", "cloud")

    def __init__(
        self,
        C_wb: np.ndarray,
        vector: np.ndarray,
        layout: dict[str, slice],
        gyro_b: Array3 | None = None,
        origin_b: Array3 | None = None,
    ) -> None:
        super().__init__(C_wb, vector)
        self.layout = layout
        self.gyro_b = np.zeros(3) if gyro_b is None else gyro_b
        self.origin_b = np.zeros(3) if origin_b is None else origin_b
        self.cloud = None  # what a filter wants to keep besides x and P_xx

    def with_gyro(self, gyro_b: Array3) -> State:
        x = State(self.C_wb, self.vector, self.layout, gyro_b, self.origin_b)
        x.cloud = self.cloud
        return x

    def pick(self, i: int | np.ndarray) -> State:
        """One of many states, or several of them."""
        return State(self.C_wb[i], self.vector[i], self.layout, self.gyro_b, self.origin_b)

    def __getitem__(self, part: str | Vector) -> np.ndarray:
        """A part of the state, by its name or as the ``Vector`` that a sensor brings.

        The latter is zero if it is switched off or its sensor is not on this robot.
        """
        name = getattr(part, "key", part)
        if name is not part and name not in self.layout:
            return np.zeros(part.size)
        s = self.layout[name]
        return self.vector[..., s.start - 3 : s.stop - 3]

    @property
    def yaw(self) -> float:
        return float(np.arctan2(self.C_wb[1, 0], self.C_wb[0, 0]))

    @property
    def angular_velocity_b(self) -> Array3:
        """Angular velocity in the body frame, estimated or from the gyro without its errors."""
        if "angular_velocity_b" in self.layout:
            return self["angular_velocity_b"]
        imu = getattr(self.layout, "imu", None)
        return self.gyro_b if imu is None else imu.turn_rate_b(self)

    def angular_velocity_b_jacobian(self) -> ArrayMxN:
        J = np.zeros((3, self.dim))
        imu = getattr(self.layout, "imu", None)
        if "angular_velocity_b" in self.layout:
            J[:, self.layout["angular_velocity_b"]] = np.eye(3)
        elif imu is not None:
            J = imu.derivative(self, self.gyro_b, np.zeros(3))[:3]
        return J

    def position_w(self, at: ArrayLike = (0.0, 0.0, 0.0)) -> Array3:
        """Position in the world frame of a point fixed to the body, or of ``base_link``.

        ``at`` is the point in the body frame, relative to ``base_link``.
        """
        return self["position_w"] + self.C_wb @ (at - self.origin_b)

    def velocity_w(self, at: ArrayLike = (0.0, 0.0, 0.0)) -> Array3:
        """Velocity in the world frame of a point fixed to the body, or of ``base_link``."""
        return self.C_wb @ self.velocity_b(at)

    def velocity_b(self, at: ArrayLike = (0.0, 0.0, 0.0)) -> Array3:
        """Velocity in the body frame of a point fixed to the body, or of ``base_link``."""
        lever_b = at - self.origin_b
        return self.C_wb.T @ self["velocity_w"] + skew(self.angular_velocity_b) @ lever_b

    def plus(self, d: np.ndarray) -> State:
        x = super().plus(d)
        return State(x.C_wb, x.vector, self.layout, self.gyro_b, self.origin_b)

    def accelerated(self, turn_rate_b: ArrayLike, accel_b: ArrayLike, dt: float) -> State:
        """The state after ``dt`` seconds with this turn rate and acceleration.

        ``accel_b`` is how the velocity really changes, in the axes of the robot. So it is zero
        at rest, unlike the reading of an accelerometer.
        """
        turn_rate_b = _vector(turn_rate_b)
        v_w, a_w = self["velocity_w"], self.C_wb @ _vector(accel_b)
        return self.replace(
            C_wb=self.C_wb @ so3_exp(turn_rate_b * dt),
            velocity_w=v_w + a_w * dt,
            position_w=self["position_w"] + v_w * dt + 0.5 * a_w * dt**2,
            angular_velocity_b=turn_rate_b,
        )

    def driven(self, turn_rate_b: ArrayLike, velocity_b: ArrayLike, dt: float) -> State:
        """The state after ``dt`` seconds with this turn rate and velocity, whatever it was before.

        Both are constant as seen from the robot, so it drives an arc.
        """
        turn_rate_b, velocity_b = _vector(turn_rate_b), _vector(velocity_b)
        C_wb = self.C_wb @ so3_exp(turn_rate_b * dt)
        before, after = self.C_wb @ velocity_b, C_wb @ velocity_b
        return self.replace(
            C_wb=C_wb,
            velocity_w=after,
            position_w=self["position_w"] + 0.5 * (before + after) * dt,
            angular_velocity_b=turn_rate_b,
        )

    def replace(self, **parts: ArrayLike) -> State:
        """The same state with other values for some of its parts, given by their names.

        What is switched off stays off.
        """
        C_wb = parts.pop("C_wb", self.C_wb)
        vector = self.vector.copy()
        for name in self._estimated(parts):
            s = self.layout[name]
            vector[..., s.start - 3 : s.stop - 3] = parts[name]
        return State(C_wb, vector, self.layout, self.gyro_b, self.origin_b)

    def _estimated(self, names: Iterable[str]) -> list[str]:
        """Those that are in the state. The others have to be switched off, not misspelled."""
        for name in names:
            if name not in self.layout and name not in getattr(self.layout, "off", ()):
                raise KeyError(f"'{name}' is no part of the state. There are {[*self.layout]}.")
        return [name for name in names if name in self.layout]

    def flat(self) -> np.ndarray:
        """All numbers of the state in one row, first those of ``C_wb``."""
        return np.concatenate([np.ravel(self.C_wb), self.vector])


def eyes(x: BaseState) -> np.ndarray:
    """An identity matrix as large as the state, or one for each of many states."""
    if x.vector.ndim == 1:
        return np.eye(x.dim)
    return np.tile(np.eye(x.dim), (len(x.vector), 1, 1))


def move_origin(
    x: State, P_xx: ArrayNxN, origin_b: ArrayLike
) -> tuple[State, ArrayNxN, ArrayNxN]:
    """The same estimate for another point of the body, and the Jacobian of this change."""
    origin_b = np.asarray(origin_b, dtype=float)
    offset_b = origin_b - x.origin_b
    vector = x.vector.copy()
    vector[0:3] = x.C_wb @ x.velocity_b(origin_b)
    vector[3:6] = x.position_w(origin_b)
    T = np.eye(x.dim)
    T[3:6] -= x.C_wb @ skew(offset_b) @ x.angular_velocity_b_jacobian()
    T[6:9, 0:3] = -skew(x.C_wb @ offset_b)
    return State(x.C_wb, vector, x.layout, x.gyro_b, origin_b), T @ P_xx @ T.T, T
