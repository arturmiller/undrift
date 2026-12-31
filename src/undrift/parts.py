"""What the state consists of: a fixed core, and what sensors and motion bring along.

The core is orientation, velocity and position. Everything else is a :class:`Vector` that
belongs to somebody: the bias of a sensor to that sensor, the turn rate to the motion of a
robot without an IMU. Without the sensor it is not in the state.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .arrays import ArrayN

CORE = {"C_wb": slice(0, 3), "velocity_w": slice(3, 6), "position_w": slice(6, 9)}


class Vector:
    """Values that a sensor adds to the state, so that the filter estimates them along the way.

    Declare it in the class, and the formula gets it as an argument::

        class MyDVL(Sensor):
            dim = 3
            noise = 0.02
            bias = Vector(3, drift=1e-4)

            @staticmethod
            def h(x: State, at: Array3, bias: Array3) -> Array3:
                return x.velocity_b(at) + bias

        MyDVL("/dvl", at=(0, 0, -0.2), bias=0.05)

    ``start`` is how large the values may be at the start, as a standard deviation. With 0
    they are switched off: they are zero and not part of the state. It can be given when a
    sensor is made, as above. ``drift`` is their random walk per square root of second. With
    ``lasts`` they are always about as large as ``start``, but different ones after that many
    seconds. ``start`` and ``drift`` are one number, or one for each value.

    Other methods of the sensor read it with ``x[self.bias]``.
    """

    def __init__(
        self,
        size: int,
        start: ArrayLike = 0.0,
        drift: ArrayLike | None = None,
        lasts: float = np.inf,
    ) -> None:
        self.size, self.lasts = size, float(lasts)
        self.start = np.broadcast_to(np.asarray(start, dtype=float), size)
        self.walk = drift  # as it was given
        if drift is None:
            drift = self.start * np.sqrt(2 / self.lasts)  # keeps the size as it is
        self.drift = np.broadcast_to(np.asarray(drift, dtype=float), size) * self.on
        self.key = None  # its name in the state

    @property
    def on(self) -> bool:
        return bool(np.any(self.start))

    def starting_with(self, start: ArrayLike) -> Vector:
        """The same with another size at the start."""
        return Vector(self.size, start, self.walk, self.lasts)

    def __set_name__(self, owner: type, name: str) -> None:
        self.key = name

    def __get__(self, owner: Any, kind: type | None = None) -> Vector:
        """That of one sensor. Its key begins with the topic, as in ``x["/dvl bias"]``."""
        if owner is None:
            return self
        own = Vector.__new__(Vector)
        own.__dict__.update(vars(vars(owner).get(self.key, self)))
        own.key = f"{owner.topic} {self.key}" if owner.topic else self.key
        return own

    def __set__(self, owner: Any, value: Vector) -> None:
        if not isinstance(value, Vector):
            raise TypeError(f"'{self.key}' is part of the state. Set it to a Vector(...).")
        if value.size != self.size:
            raise ValueError(f"'{self.key}' has {self.size} values, not {value.size}.")
        vars(owner)[self.key] = value


def switch_on(owner: Any, brings: dict[str, ArrayLike | Vector]) -> None:
    """Give some of what a type declares a size, for one sensor or motion."""
    for name, start in brings.items():
        declared = getattr(type(owner), name, None)
        if not isinstance(declared, Vector):
            raise TypeError(f"{type(owner).__name__} has no option '{name}'.")
        part = start if isinstance(start, Vector) else declared.starting_with(start)
        setattr(owner, name, part)


def declared_in(kind: type) -> dict[str, Vector]:
    """What a type of sensor or motion can add to the state: name -> Vector."""
    found = {n: v for k in reversed(kind.__mro__) for n, v in vars(k).items()}
    return {n: v for n, v in found.items() if isinstance(v, Vector)}


def brought_by(owner: Any) -> list[Vector]:
    """All that one sensor or motion can add to the state, also what is switched off."""
    names = declared_in(type(owner))
    for name, value in vars(owner).items():
        if isinstance(value, Vector) and name not in names:
            raise TypeError(f"Declare '{name}' in the class too: {name} = Vector({value.size})")
    return [getattr(owner, name) for name in names]


class Layout(dict):
    """The name of each part of the state, and the slice of the error vector where it is.

    ``imu`` is the one that knows how to get the true turn rate from the reading of the gyro.
    ``off`` are the names of what could be in the state, but is not on this robot.
    """

    imu = None
    off = frozenset()

    def __eq__(self, other: object) -> bool:
        return super().__eq__(other) and self.imu is getattr(other, "imu", None)


def layout_of(owners: Iterable[Any]) -> Layout:
    """Where each part is in the error vector: the core first, then what the owners bring."""
    owners = list(owners)
    layout, n = Layout(CORE), 9
    brought = [p for owner in owners for p in brought_by(owner)]
    layout.imu = next((o for o in owners if hasattr(o, "turn_rate_b")), None)
    for part in (p for p in brought if p.on):
        layout[part.key] = slice(n, n + part.size)
        n += part.size
    layout.off = frozenset({p.key for p in brought} | {"angular_velocity_b"}) - layout.keys()
    return layout


def values_of(
    layout: Layout, owners: Iterable[Any]
) -> tuple[ArrayN, ArrayN, ArrayN]:
    """For the whole state: standard deviation at the start, drift, and rate of fading.

    They are zero for the core.
    """
    start, drift, fades = np.zeros((3, max(s.stop for s in layout.values())))
    for part in (p for owner in owners for p in brought_by(owner) if p.key in layout):
        where = layout[part.key]
        start[where], drift[where], fades[where] = part.start, part.drift, 1.0 / part.lasts
    return start, drift, fades
