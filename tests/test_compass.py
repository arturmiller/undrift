"""Heading sensors, and errors that are estimated along the way."""

import numpy as np
import pytest
from test_no_imu import rover as rover_without_imu
from test_robots import AUV_RATES, FRONT, SURFACE_ONLY, auv, drive

from undrift import IMU, Compass, Magnetometer, Robot, Sensor, Start, Vector, sim
from undrift.parts import CORE
from undrift.state import State, rotation_from_rpy

FIELD = (0.2e-6, 18.0e-6, -46.0e-6)  # tesla, about right for Helgoland


def magnetometer(**options):
    options = {"field": FIELD, "bias": 0.05, **options}
    return Magnetometer("/mag", at=(0, 0, 0), rpy_deg=(10, 20, -120), **options)


@pytest.mark.parametrize("make", [magnetometer, lambda: Compass("/compass", bias_deg=3)])
def test_jacobian_matches_numeric(make):
    s = make()
    x = Robot(IMU(FRONT, at=(0, 0, 0)), s).estimator(Start()).x
    x = x.plus(np.random.default_rng(1).normal(size=x.dim) * 0.3)
    assert x.dim == 15 + (3 if s.topic == "/mag" else 1)
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-6)


def test_magnetometer_points_north():
    s = Magnetometer("/mag", at=(0, 0, 0), field=FIELD)
    facing_north = State(rotation_from_rpy(0, 0, np.pi / 2), np.zeros(6), CORE)
    x, y, z = s.expected(facing_north)
    assert x > 0.3 and abs(y) < 0.01 and z < -0.9  # ahead, not to the side, and down
    np.testing.assert_allclose(s.read(FIELD)[0], s.field_w)


def test_compass_does_not_jump_at_180_degrees():
    s = Compass("/compass")
    near = State(rotation_from_rpy(0, 0, np.pi - 0.01), np.zeros(6), CORE)
    np.testing.assert_allclose(s.read(-np.pi + 0.01)[0], s.expected(near), atol=0.021)


@pytest.mark.parametrize("filter,duration", [("ekf", 200), ("ukf", 90)])
def test_magnetometer_keeps_the_heading_under_water(filter, duration):
    truth = sim.auv_dive(duration)
    robot = auv().add(magnetometer())
    rates = {**AUV_RATES, "/mag": 10}
    # Between these times it is under water.
    track = drive(robot, truth, rates, 0, filter=filter, available=SURFACE_ONLY)
    true = np.array([truth.state(t).yaw for t in track.t[::200]])
    error = np.degrees(np.angle(np.exp(1j * (track.yaw[::200] - true))))
    assert np.abs(error[60:]).max() < 1.5
    assert np.degrees(np.sqrt(track.estimates[-1].P_xx[2, 2])) < 1.0


def test_magnetometer_is_honest():
    truth = sim.auv_dive(125)
    rates = {**AUV_RATES, "/mag": 10}
    values = []
    for seed in range(8):
        robot = auv().add(magnetometer())
        track = drive(robot, truth, rates, seed, available=SURFACE_ONLY)
        values.append(sim.consistency(track, truth, [40, 80, 120]))
    assert 0.6 < np.mean(values) < 1.6


def test_compass_on_a_robot_without_imu():
    truth = sim.rover_drive(60)
    robot = rover_without_imu(yaw_rate=False).add(Compass("/compass", bias_deg=3))
    track = drive(robot, truth, {"/fix": 1, "/odom": 20, "/compass": 10}, seed=0)
    assert track.estimates[0].x.dim == 13
    assert sim.rms(track, truth) < 0.5


def test_own_sensor_brings_an_offset():
    class Depth(Sensor):
        dim = 1
        noise = 0.05
        offset = Vector(1, start=1.0)

        @staticmethod
        def h(x, offset):
            return -x.position_w()[2] + offset[0]

    truth = sim.auv_dive(60)
    robot = auv().add(Depth("/second_depth"))
    messages = sim.record(robot, truth, AUV_RATES, available=SURFACE_ONLY)
    for i in range(0, 600):
        t = i / 10
        z = truth.state(t).position_w()[2]
        messages.append(type(messages[0])(t, "/second_depth", [-z + 0.7]))
    messages.sort(key=lambda m: m.t)
    x = robot.run(messages, sim.uncertain_start(truth)).estimates[-1].x
    assert x["/second_depth offset"][0] == pytest.approx(0.7, abs=0.05)
