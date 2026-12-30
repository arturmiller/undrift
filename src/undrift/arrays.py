"""Names for the types of arrays, which say what shape they have.

``Array3`` has three values, and ``Array3x3`` three rows and three columns. If a number is not
the same for all robots or sensors, there is a letter in its place, as in the formulas:

- ``N``, the values of a small change of the state, so 9 and what the sensors bring,
- ``M``, the values of a measurement,
- ``K``, states at once, one per row.

So the covariance of the state is an ``ArrayNxN``, and the Jacobian of a sensor an ``ArrayMxN``.
Where it says ``np.ndarray``, the shape is open. Mostly because a function takes one state or many,
and with many there is one more axis in front.

To Python they are all just arrays, and nothing is checked when the code runs. Tools such as
mypy tell a vector from a matrix, but not three values from four.
"""

from __future__ import annotations

import numpy as np

_Float = np.dtype[np.float64]
_Vector = np.ndarray[tuple[int], _Float]
_Matrix = np.ndarray[tuple[int, int], _Float]

Array1 = Array2 = Array3 = Array6 = _Vector
ArrayK = ArrayM = ArrayN = _Vector
Array3x3 = ArrayKxN = ArrayMxM = ArrayMxN = ArrayNxM = ArrayNxN = _Matrix
ArrayKxNxN = np.ndarray[tuple[int, int, int], _Float]
