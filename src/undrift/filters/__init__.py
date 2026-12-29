"""Interchangeable filters. They see plus, minus and functions, never which sensor it is.

There is one file for each, and ``base`` holds what they share.

A filter of your own needs two methods, see :class:`Filter`. :class:`EKF` shows how little
that can be. It gets four functions to work with, which take one state or many at once:

- ``motion(x)`` and ``motion.jacobian(x)``, the next state and its derivative,
- ``sensor(x)`` and ``sensor.jacobian(x)``, the measurement to expect and its derivative.

``x.plus(d)`` adds a small change, ``x.minus(y)`` is the difference. ``x.plus(D)`` with a matrix
gives many states, one for each row of D.
"""

from .base import Expected, Filter
from .ekf import EKF
from .particles import Particles
from .ukf import UKF

__all__ = ["EKF", "UKF", "Expected", "Filter", "Particles"]
