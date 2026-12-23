"""Whole drives: is the estimate accurate, and is its uncertainty honest?"""

import numpy as np
import pytest

from undrift import DVL, GPS, IMU, Depth, Message, NoSideSlip, Robot, Start, State, Wheels, sim
from undrift.robot import _Motion

AXLE = (-0.4, 0.0, -0.3)


def rover():
    return Robot(
        IMU("/imu"),
        GPS("/fix", at=(0.2, 0.0, 0.5)),
        Wheels("/odom", at=AXLE),
        NoSideSlip(at=AXLE),
    )


def auv():
    return Robot(
        IMU("/imu"),
        DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
        Depth("/depth", at=(-0.3, 0.0, 0.1)),
        GPS("/fix", at=(0.0, 0.0, 0.3)),
    )


AUV_RATES = {"/fix": 1, "/dvl": 5, "/depth": 10}
SURFACE_ONLY = {"/fix": lambda t, x: x.position[2] > -0.5}


def nees(track, truth, i):
    """Squared error relative to the stated uncertainty. Averages 9 if honest."""
    x = truth.state(i)
    estimate = State(track.states[i].R, track.states[i].vector[:6], x.layout)
    d = estimate.minus(x)
    return d @ np.linalg.solve(track.covariances[i][:9, :9], d)


def drive(robot, truth, rates, seed, filter="ekf", available=None):
    messages = sim.record(robot, truth, rates, seed, available)
    return robot.run(messages, sim.uncertain_start(truth, seed), filter)


def test_motion_jacobian_matches_numeric():
    x = rover().estimator(Start(velocity=(1, 2, 3), yaw_deg=40)).x
    x = x.plus(np.random.default_rng(0).normal(size=x.dim) * 0.3)
    motion = _Motion(np.array([0.3, -0.2, 0.9]), np.array([0.5, 1.0, 9.5]), 0.01)
    numeric = np.empty((x.dim, x.dim))
    for i, d in enumerate(np.eye(x.dim) * 1e-5):
        numeric[:, i] = motion(x.plus(d)).minus(motion(x.plus(-d))) / 2e-5
    np.testing.assert_allclose(motion.jacobian(x), numeric, atol=1e-5)


@pytest.mark.parametrize("filter,duration", [("ekf", 60), ("ukf", 15)])
def test_rover_is_accurate(filter, duration):
    truth = sim.rover_drive(duration)
    track = drive(rover(), truth, {"/fix": 1, "/odom": 20}, seed=0, filter=filter)
    error = np.linalg.norm(track.position - truth.position, axis=1)
    assert np.sqrt(np.mean(error[len(error) // 2 :] ** 2)) < 0.6  # GPS noise alone is 1.2 m


def test_rover_uncertainty_is_honest():
    truth = sim.rover_drive(30)
    values = []
    for seed in range(12):
        track = drive(rover(), truth, {"/fix": 1, "/odom": 20}, seed)
        values += [nees(track, truth, i) for i in (3000, len(truth.t) - 1)]
    assert 0.6 < np.mean(values) / 9 < 1.5


def test_late_messages_are_counted_not_used():
    robot = rover()
    imu = np.array([0, 0, 0, 0, 0, 9.81])
    messages = [Message(0.0, "/imu", imu), Message(0.1, "/imu", imu)]
    messages.append(Message(0.05, "/fix", np.zeros(3)))
    assert robot.run(messages, Start()).late_messages == 1


def test_auv_under_water():
    truth = sim.auv_dive(200)
    track = drive(auv(), truth, AUV_RATES, seed=0, available=SURFACE_ONLY)
    error = track.position - truth.position
    assert truth.position[:, 2].min() < -8
    assert np.abs(error[4000:, 2]).max() < 0.2  # depth is measured
    assert np.linalg.norm(error[4000:, :2], axis=1).max() < 3.0  # this can only drift


def test_auv_uncertainty_is_honest():
    truth = sim.auv_dive(200)
    values = []
    for seed in range(8):
        track = drive(auv(), truth, AUV_RATES, seed, available=SURFACE_ONLY)
        values += [nees(track, truth, i) for i in (8000, 24000)]
    assert 0.6 < np.mean(values) / 9 < 1.6
