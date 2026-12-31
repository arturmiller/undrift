"""Describe a robot by its sensors and get a localization filter."""

from .estimator import Estimate, Estimator
from .filters import EKF, UKF, Expected, Filter, Particles
from .geo import LocalFrame
from .motion import Coasting, Motion
from .parts import Vector
from .robot import Message, Robot, Start, Track
from .sensors import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    FlatGround,
    InertialUnit,
    Magnetometer,
    MissingMountError,
    NoSideSlip,
    Pressure,
    Sensor,
    Wheels,
)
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
    "InertialUnit",
    "LocalFrame",
    "Magnetometer",
    "Message",
    "MissingMountError",
    "Motion",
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
    "so3_exp",
]
