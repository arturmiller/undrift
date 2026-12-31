"""Robots that do not know where they are or which way they look."""

import numpy as np
import pytest

from undrift import (
    GPS,
    IMU,
    Depth,
    NoSideSlip,
    Particles,
    Robot,
    Sensor,
    Start,
    Wheels,
    sim,
)  # fmt: skip
from undrift.filters.particles import Cloud

BEACONS = np.array([[20.0, 5.0, 1.0], [-30.0, 60.0, 2.0], [40.0, 80.0, 1.0]])
RATES = {"/fix": 1, "/odom": 10, "/height": 1, "/beacon0": 1, "/beacon1": 1, "/beacon2": 1}


def beacon(i):
    place = BEACONS[i]

    class Distance(Sensor):
        dim = 1
        noise = 0.3

        @staticmethod
        def h(x):
            return np.linalg.norm(x.position_w() - place)

    return Distance(f"/beacon{i}")


def rover(*others):
    known = (IMU("/imu", at=(0.4, 0.0, 0.3)), Wheels("/odom", at=(0, 0, 0)))
    return Robot(*known, NoSideSlip(at=(0, 0, 0)), *others)


with_gps = rover(GPS("/fix", at=(0.6, 0.0, 0.8)))
with_beacons = rover(Depth("/height", at=(0, 0, 0)), *(beacon(i) for i in range(3)))


def drive(robot, seed=0, duration=25.0):
    truth = sim.rover_drive(duration)
    return truth, sim.record(robot, truth, RATES, seed)


def test_same_as_the_ekf_if_the_start_is_known():
    truth, messages = drive(with_gps)
    start = sim.uncertain_start(truth)
    ekf, particles = (with_gps.run(messages, start, f) for f in ("ekf", "particles"))
    np.testing.assert_array_equal(ekf.position_w, particles.position_w)


@pytest.mark.parametrize("heading", [90, 180, -90])
def test_unknown_heading(heading):
    truth, messages = drive(with_gps)
    start = Start(tuple(truth.position_w[0]), heading, yaw_std_deg=100.0, velocity_std=2.0)
    track = with_gps.run(messages, start, "particles")
    assert sim.rms(track, truth, after=15) < 1.0
    assert sim.consistency(track, truth, np.arange(10, 25)) < 3


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_nothing_known_but_distances(seed):
    truth, messages = drive(with_beacons, seed)
    start = Start((30.0, -20.0, 0.0), 120.0, position_std=30.0, yaw_std_deg=100.0, velocity_std=2.0)
    track = with_beacons.run(messages, start, "particles")
    assert sim.rms(track, truth, after=15) < 0.5
    assert track.estimates[0].x.cloud is None  # would need too much memory


def test_late_messages():
    truth, messages = drive(with_gps, duration=15.0)
    messages.sort(key=lambda m: m.t + 0.2 * (m.topic == "/fix"))
    start = Start(tuple(truth.position_w[0]), 150.0, yaw_std_deg=100.0, velocity_std=2.0)
    track = with_gps.run(messages, start, "particles")
    assert track.late_messages == 0
    assert sim.rms(track, truth, after=12) < 1.5


@pytest.mark.parametrize("part", ["C_wb", "position_w"])
def test_a_split_loses_nothing(part):
    x = with_gps.estimator(Start()).x
    size = np.r_[np.full(3, 0.3), np.full(3, 1.0), np.full(3, 9.0), np.full(6, 0.01)]
    A = np.random.default_rng(0).normal(size=(15, 15)) * size[:, None]
    P_xx = A @ A.T
    cloud = Cloud(np.ones(1), x.plus(np.zeros((1, 15))), P_xx[None], P_xx)
    filter = Particles(200_000)
    weights, many, inside = filter._split(cloud, part)
    assert np.sum(weights) == pytest.approx(1)
    assert np.linalg.eigvalsh(inside[0]).min() > 0
    assert filter._size(x, inside[0], part) <= 0.5 + 1e-9
    apart = many.vector[:, 3:]  # without orientation and velocity, which do not just add up
    total = np.cov(apart.T) + inside[0][6:, 6:]
    scale = np.sqrt(np.outer(np.diag(P_xx), np.diag(P_xx)))[6:, 6:]
    np.testing.assert_allclose(total / scale, P_xx[6:, 6:] / scale, atol=0.02)


def test_smoothing_needs_a_kalman_filter():
    truth, messages = drive(with_gps, duration=1.0)
    with pytest.raises(ValueError, match="cannot smooth"):
        with_gps.smooth(messages, sim.uncertain_start(truth), "particles")


@pytest.mark.parametrize("heading", [0, 180])
def test_gps_as_the_very_first_message(heading):
    # The antenna is beside the centre, so a fix to the side would turn a single guess.
    robot = Robot(
        IMU("/imu", at=(0.4, 0.0, 0.3)),
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )
    truth = sim.rover_drive(30)
    messages = sim.record(robot, truth, {"/imu": 100, "/fix": 1, "/odom": 20})
    start = Start((0, -1.5, 0), heading, yaw_std_deg=100, velocity_std=2)
    assert sim.rms(robot.run(messages, start, "particles"), truth) < 1
