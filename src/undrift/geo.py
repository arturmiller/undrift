"""Latitude and longitude to local metres, on the WGS84 ellipsoid."""

from __future__ import annotations

from math import atan2, cos, degrees, hypot, radians, sin, sqrt

import numpy as np

A = 6378137.0  # semi-major axis in metres
E2 = 6.69437999014e-3  # eccentricity squared


def _to_ecef(lat, lon, height):
    lat, lon = radians(lat), radians(lon)
    n = A / sqrt(1 - E2 * sin(lat) ** 2)
    return np.array(
        [
            (n + height) * cos(lat) * cos(lon),
            (n + height) * cos(lat) * sin(lon),
            (n * (1 - E2) + height) * sin(lat),
        ]
    )


class LocalFrame:
    """East, north and up in metres around a point on the earth.

    Without a point, the first position that is converted becomes the zero point.
    Give the same frame to all GPS receivers of a robot.
    """

    def __init__(self, lat=None, lon=None, height=0.0):
        self.zero = None
        if lat is not None:
            self._set_zero(lat, lon, height)

    def _set_zero(self, lat, lon, height):
        self.zero = (lat, lon, height)
        self._ecef = _to_ecef(lat, lon, height)
        b, c = radians(lat), radians(lon)
        self._axes = np.array(  # rows: east, north, up
            [
                [-sin(c), cos(c), 0.0],
                [-sin(b) * cos(c), -sin(b) * sin(c), cos(b)],
                [cos(b) * cos(c), cos(b) * sin(c), sin(b)],
            ]
        )

    def from_latlon(self, lat, lon, height=0.0) -> np.ndarray:
        if self.zero is None:
            self._set_zero(lat, lon, height)
        return self._axes @ (_to_ecef(lat, lon, height) - self._ecef)

    def to_latlon(self, position_w) -> tuple[float, float, float]:
        if self.zero is None:
            raise ValueError("The frame has no zero point yet.")
        x, y, z = self._ecef + self._axes.T @ position_w
        p, lat = hypot(x, y), atan2(z, hypot(x, y) * (1 - E2))
        for _ in range(5):
            n = A / sqrt(1 - E2 * sin(lat) ** 2)
            height = p * cos(lat) + z * sin(lat) - A * A / n
            lat = atan2(z, p * (1 - E2 * n / (n + height)))
        return degrees(lat), degrees(atan2(y, x)), height
