"""Describe a robot by its sensors and get a localization filter."""

from .estimator import Estimate, Estimator
from .filters import EKF, UKF, Expected, Filter
from .geo import LocalFrame
from .particles import Particles
from .robot import Coasting, Message, Robot, Start, Track
from .sensors import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    FlatGround,
    Learned,
    Magnetometer,
    MissingMountError,
    NoSideSlip,
    Pressure,
    Sensor,
    Wheels,
    fading,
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
    "Compass",
    "Depth",
    "Estimate",
    "Estimator",
    "Expected",
    "Filter",
    "FlatGround",
    "Learned",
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
    "Wheels",
    "fading",
    "sensor",
]
