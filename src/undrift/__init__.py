"""Describe a robot by its sensors and get a localization filter."""

from .estimator import Estimate, Estimator
from .filters import EKF, UKF
from .geo import LocalFrame
from .robot import Coasting, Message, Robot, Start, Track
from .sensors import (
    DVL,
    GPS,
    IMU,
    Depth,
    FlatGround,
    MissingMountError,
    NoSideSlip,
    Pressure,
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
    "Estimate",
    "Estimator",
    "FlatGround",
    "LocalFrame",
    "Message",
    "MissingMountError",
    "NoSideSlip",
    "Pressure",
    "Robot",
    "Sensor",
    "Start",
    "State",
    "Track",
    "Wheels",
    "sensor",
]
