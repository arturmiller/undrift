"""Describe a robot by its sensors and get a localization filter."""

from .filters import EKF, UKF
from .robot import Coasting, Estimator, Message, Robot, Start, Track
from .sensors import (
    DVL,
    GPS,
    IMU,
    Depth,
    FlatGround,
    MissingMountError,
    NoSideSlip,
    Sensor,
    Wheels,
    sensor,
)
from .state import State

__version__ = "0.0.1"

__all__ = [
    "DVL",
    "EKF",
    "GPS",
    "IMU",
    "UKF",
    "Coasting",
    "Depth",
    "Estimator",
    "FlatGround",
    "Message",
    "MissingMountError",
    "NoSideSlip",
    "Robot",
    "Sensor",
    "Start",
    "State",
    "Track",
    "Wheels",
    "sensor",
]
