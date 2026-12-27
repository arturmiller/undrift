"""Describe a robot by its sensors and get a localization filter."""

from .estimator import Estimate, Estimator
from .filters import EKF, UKF, Expected, Filter, Particles
from .geo import LocalFrame
from .parts import Vector
from .robot import Coasting, Message, Robot, Start, Track
from .sensors import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    FlatGround,
    Magnetometer,
    MissingMountError,
    NoSideSlip,
    Pressure,
    Sensor,
    Wheels,
    sensor,
)
from .sensors.base import imu
from .state import State, so3_exp

__version__ = "0.0.1"

__all__ = [
    "DVL",
    "EKF",
    "GPS",
    "IMU",
    "UKF",
    "Coasting",
    "Compass",
    "Depth",
    "Estimate",
    "Estimator",
    "Expected",
    "Filter",
    "FlatGround",
    "LocalFrame",
    "Magnetometer",
    "Message",
    "MissingMountError",
    "NoSideSlip",
    "Particles",
    "Pressure",
    "Robot",
    "Sensor",
    "Start",
    "State",
    "Track",
    "Vector",
    "Wheels",
    "imu",
    "sensor",
    "so3_exp",
]
