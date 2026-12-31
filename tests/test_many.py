"""Many states at once give the same as one after the other."""

import numpy as np
import pytest

from undrift import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    FlatGround,
    Magnetometer,
    NoSideSlip,
    Robot,
    Sensor,
    Wheels,
    sim,
)  # fmt: skip
from undrift.motion import Coasting, ModelStep, StrapdownMotion

BEACON = np.array([20.0, 5.0, 1.0])


class Distance(Sensor):
    dim = 1
    noise = 0.1

    @staticmethod
    def h(x):
        return np.linalg.norm(x.position_w() - BEACON)


class Bearing(Sensor):
    dim = 2
    noise = 0.1

    @staticmethod
    def h(x):
        d = x.C_wb.T @ (BEACON - x.position_w())
        return np.array([np.arctan2(d[1], d[0]), 3 * d[2] * x.velocity_w()[0] + 1])


class CannotBeRecorded(Sensor):
    dim = 1
    noise = 0.1

    @staticmethod
    def h(x):
        return x.position_w()[2] if x.position_w()[0] > 0 else 0.0


ROBOT = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),
    GPS("/fix", at=(0.6, 0.0, 0.8), offset=3.0),
    Wheels("/odom", at=(0, 0, 0), scale=0.1),
    NoSideSlip(at=(0, 0, 0)),
    Compass("/compass", bias_deg=3),
    Magnetometer("/mag", at=(0, 0, 1), field=(0.2e-6, 18e-6, -46e-6), bias=0.05),
    Depth("/depth", at=(0, 0, 1)),
    DVL("/dvl", at=(0, 0.1, 0.2), rpy_deg=(180, 3, 0), tilt=0.1, scale=0.05),
    Distance("/distance"),
    Bearing("/bearing"),
    CannotBeRecorded("/branch"),
)
CART = Robot(GPS("/fix", at=(0.6, 0.0, 0.8)), FlatGround())


def states(robot):
    e = robot.estimator(sim.uncertain_start(sim.rover_drive(2.0)))
    x = e.x.with_gyro(np.array([0.1, 0.2, 0.3]))
    D = np.random.default_rng(0).normal(size=(40, x.dim)) * np.sqrt(np.diag(e.P_xx))
    D[0], D[1, :3] = 0.0, (0, 0, np.pi - 1e-5)
    return x, D, x.plus(D), [x.plus(d) for d in D]


def test_plus_and_minus():
    x, D, many, one_by_one = states(ROBOT)
    for i, one in enumerate(one_by_one):
        np.testing.assert_allclose(many.pick(i).minus(one), 0, atol=1e-12)
    np.testing.assert_allclose(many.minus(x), [one.minus(x) for one in one_by_one], atol=1e-9)


@pytest.mark.parametrize("name", list(ROBOT.sensors))
def test_sensors(name):
    _, _, many, one_by_one = states(ROBOT)
    s = ROBOT.sensors[name]
    expected = [np.atleast_1d(s.expected(x)) for x in one_by_one]
    np.testing.assert_allclose(s(many), expected, atol=1e-9)
    np.testing.assert_allclose(s.jacobian(many), [s.jacobian(x) for x in one_by_one], atol=1e-8)


@pytest.mark.parametrize("robot", [ROBOT, CART])
def test_motion(robot):
    _, _, many, one_by_one = states(robot)
    reading = np.array([0.1, -0.2, 0.3, 1.0, 2.0, 9.0])
    motion = StrapdownMotion(reading, 0.01) if robot is ROBOT else ModelStep(Coasting(), 0.05)
    moved = motion(many)
    for i, one in enumerate(one_by_one):
        np.testing.assert_allclose(moved.pick(i).minus(motion(one)), 0, atol=1e-12)
    F = [motion.jacobian(x) for x in one_by_one]
    np.testing.assert_allclose(motion.jacobian(many), F, atol=1e-12)
