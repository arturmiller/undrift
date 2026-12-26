"""What the state consists of: a fixed core, and what sensors and motion bring along.

The core is orientation, velocity and position. Everything else is a :class:`Vector` that
belongs to somebody: the bias of a sensor to that sensor, the turn rate to the motion of a
robot without an IMU. Without the sensor it is not in the state.
"""

from __future__ import annotations

import numpy as np

CORE = {"rotation": slice(0, 3), "velocity": slice(3, 6), "position": slice(6, 9)}


class Vector:
    """Values that a sensor adds to the state, so that the filter estimates them along the way.

    Declare it in the class of the sensor and use it in ``expected``::

        class DVL(Sensor):
            dim = 3
            bias = Vector(3, start=0.05, drift=1e-4)

            def expected(self, x):
                return x.velocity_at(self.at) + x[self.bias]

    ``start`` is how large the values may be at the start, as a standard deviation. With 0
    they are switched off: they are zero and not part of the state. ``drift`` is their random
    walk per square root of second. With ``lasts`` they are always about as large as ``start``,
    but different ones after that many seconds. ``start`` and ``drift`` are one number, or
    one for each value.

    A sensor can set its own in ``__init__``, such as ``self.bias = Vector(3, start=bias)``.
    """

    def __init__(self, size, start=0.0, drift=None, lasts=np.inf):
        self.size, self.lasts = size, float(lasts)
        self.start = np.broadcast_to(np.asarray(start, dtype=float), size)
        if drift is None:
            drift = self.start * np.sqrt(2 / self.lasts)  # keeps the size as it is
        self.drift = np.broadcast_to(np.asarray(drift, dtype=float), size) * self.on
        self.key = None  # its name in the state

    @property
    def on(self) -> bool:
        return bool(np.any(self.start))

    def __set_name__(self, owner, name):
        self.key = name

    def __get__(self, owner, kind=None) -> Vector:
        """That of one sensor. Its key begins with the topic, as in ``x["/dvl bias"]``."""
        if owner is None:
            return self
        own = Vector.__new__(Vector)
        own.__dict__.update(vars(vars(owner).get(self.key, self)))
        own.key = f"{owner.topic} {self.key}" if owner.topic else self.key
        return own

    def __set__(self, owner, value):
        if not isinstance(value, Vector):
            raise TypeError(f"'{self.key}' is part of the state. Set it to a Vector(...).")
        vars(owner)[self.key] = value


def brought_by(owner) -> list[Vector]:
    """All that a sensor or a motion adds to the state, also what is switched off."""
    kinds = reversed(type(owner).__mro__)
    names = dict.fromkeys(n for k in kinds for n, v in vars(k).items() if isinstance(v, Vector))
    for name, value in vars(owner).items():
        if isinstance(value, Vector) and name not in names:
            raise TypeError(f"Declare '{name}' in the class too: {name} = Vector({value.size})")
    return [p for p in (getattr(owner, name) for name in names) if isinstance(p, Vector)]


def layout_of(owners) -> dict:
    """Where each part is in the error vector: the core first, then what the owners bring."""
    layout, n = dict(CORE), 9
    for part in (p for owner in owners for p in brought_by(owner) if p.on):
        layout[part.key] = slice(n, n + part.size)
        n += part.size
    return layout


def values_of(layout, owners):
    """For the whole state: standard deviation at the start, drift, and rate of fading.

    They are zero for the core.
    """
    start, drift, fades = np.zeros((3, max(s.stop for s in layout.values())))
    for part in (p for owner in owners for p in brought_by(owner) if p.key in layout):
        where = layout[part.key]
        start[where], drift[where], fades[where] = part.start, part.drift, 1.0 / part.lasts
    return start, drift, fades
