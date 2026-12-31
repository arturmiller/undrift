"""Robots without an IMU coast between messages."""

import numpy as np
import pytest
from test_robots import drive

from undrift import (
    GPS,
    FlatGround,
    Message,
    NoSideSlip,
    Robot,
    Sensor,
    Start,
    Wheels,
    sim,
)
from undrift.motion import Coasting, ModelStep

RATES = {"/fix": 1, "/odom": 20}


def rover(yaw_rate=True):
    return Robot(
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0), yaw_rate=yaw_rate),
        NoSideSlip(at=(0, 0, 0)),
        FlatGround(),
    )


def test_coasting_jacobian_matches_numeric():
    x = rover().estimator(Start(velocity=(1, 2, 3), yaw_deg=40)).x
    x = x.plus(np.random.default_rng(0).normal(size=x.dim) * 0.5)
    motion = ModelStep(Coasting(), 0.01)
    numeric = np.empty((12, 12))
    for i, d in enumerate(np.eye(12) * 1e-5):
        numeric[:, i] = motion(x.plus(d)).minus(motion(x.plus(-d))) / 2e-5
    np.testing.assert_allclose(motion.jacobian(x), numeric, atol=1e-5)


def test_coasting_keeps_a_circle():
    x = rover().estimator(Start(velocity=(1, 0, 0))).x
    x.vector[6:9] = (0, 0, 0.5)  # radius 2 m
    for _ in range(round(2 * np.pi / 0.5 / 0.01)):
        x = ModelStep(Coasting(), 0.01)(x)
    np.testing.assert_allclose(x.position_w(), 0, atol=0.01)


@pytest.mark.parametrize("filter,duration", [("ekf", 180), ("ukf", 60)])
def test_rover_without_imu_is_accurate(filter, duration):
    truth = sim.rover_drive(duration)
    track = drive(rover(), truth, RATES, seed=0, filter=filter)
    assert track.estimates[0].x.dim == 12
    assert sim.rms(track, truth) < 0.8


@pytest.mark.parametrize("yaw_rate", [True, False])
def test_rover_without_imu_is_honest(yaw_rate):
    truth = sim.rover_drive(60)
    tracks = [drive(rover(yaw_rate), truth, RATES, seed) for seed in range(16)]
    assert 0.5 < np.mean([sim.consistency(t, truth, [20, 30, 40, 55]) for t in tracks]) < 1.5


def test_something_has_to_tell_roll_and_pitch():
    robot = Robot(GPS("/fix", at=(0, 0, 0)), Wheels("/odom", at=(0, 0, 0)))
    with pytest.raises(ValueError, match="FlatGround"):
        robot.run([], Start())

    class Up(Sensor):
        dim = 3
        noise = 0.01
        gives_level = True

        @staticmethod
        def h(x):
            return x.C_wb[2]

    assert robot.add(Up("/level")).run([], Start()).estimates == []


def test_late_messages_are_counted_not_used():
    messages = [Message(1.0, "/fix", np.zeros(3)), Message(0.5, "/fix", np.ones(3))]
    track = rover().run(messages, Start())
    assert track.late_messages == 1 and len(track.estimates) == 1
