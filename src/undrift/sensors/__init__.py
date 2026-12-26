"""Sensors: each one says what it should measure in a given state.

There is one file for each. ``base`` holds what they share. Several IMUs are combined in
``virtual_imu``.
"""

from .base import Learned, MissingMountError, Mounted, Sensor, fading, sensor
from .compass import Compass
from .depth import Depth
from .dvl import DVL
from .flat_ground import FlatGround
from .gps import GPS
from .imu import IMU
from .magnetometer import Magnetometer
from .no_side_slip import NoSideSlip
from .pressure import Pressure
from .wheels import Wheels

__all__ = [
    "DVL",
    "GPS",
    "IMU",
    "Compass",
    "Depth",
    "FlatGround",
    "Learned",
    "Magnetometer",
    "MissingMountError",
    "Mounted",
    "NoSideSlip",
    "Pressure",
    "Sensor",
    "Wheels",
    "fading",
    "sensor",
]
