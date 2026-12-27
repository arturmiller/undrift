"""Several IMUs act as one, also when they come and go."""

import numpy as np
import pytest
from test_robots import (
    AUV_RATES,
    FRONT,
    IMU_FRONT,
    IMU_REAR,
    REAR,
    ROVER_RATES,
    SURFACE_ONLY,
    auv,
    drive,
    rover,
)

from undrift import IMU, Robot, Start, sim
from undrift.sensors.virtual_imu import Reading, VirtualIMU
from undrift.state import move_origin


def test_average_is_an_imu_at_the_weighted_centre():
    truth = sim.auv_dive(30)
    imus = [
        IMU("/a", at=(2.0, 0.5, 0.0), rpy_deg=(10, 20, 30)),
        IMU("/b", at=(-1.0, 0.0, 0.7), rpy_deg=(180, 0, 90), accel_noise=5e-3),
        IMU("/c", at=(0.0, -1.0, -0.4), accel_noise=1e-3, gyro_noise=1e-3),
    ]
    virtual = VirtualIMU(imus)
    clean = [truth.imu(imu.at, imu.C_bs) for imu in imus]
    expected = truth.imu(virtual.setup.at, np.eye(3))
    checked = 0
    for i in range(100, len(truth.t) - 100, 10):
        for imu, z in zip(imus, clean, strict=True):
            virtual.push(truth.t[i], imu.topic, z[i])
        for reading in virtual.pull(truth.t[i]):
            np.testing.assert_allclose(reading.value, expected[i], atol=1e-6)
            checked += 1
    assert checked > 5000


def test_different_rates_and_offsets():
    truth = sim.rover_drive(5)
    robot = Robot(IMU_FRONT, IMU_REAR)
    messages = sim.record(robot, truth, {REAR: 125}, delays={REAR: 0.0015})
    virtual = VirtualIMU(robot.imus.values())
    readings = []
    for m in messages:
        virtual.push(*m[:3])
        readings += virtual.pull(m.t)
    assert all(isinstance(r, Reading) for r in readings)
    np.testing.assert_allclose(np.diff([r.t for r in readings]), 0.005)
    gyro = np.array([r.value[:3] for r in readings])
    true = truth.gyro_b[truth.index([r.t for r in readings])]
    assert np.abs(np.mean(gyro - true, axis=0)).max() < 5e-3  # only the bias is left


def test_move_origin_there_and_back():
    x = rover().estimator(Start(velocity=(1, 2, 3))).x
    x = x.plus(np.random.default_rng(0).normal(size=15) * 0.3)
    x.gyro_b = np.array([0.2, -0.4, 0.6])
    point = np.array([1.0, -2.0, 0.5])
    y, *_ = move_origin(x, np.eye(15), point)
    np.testing.assert_allclose(y.position_w(), x.position_w())
    np.testing.assert_allclose(y.velocity_w(), x.velocity_w())
    # The covariance follows the same map as the state.
    T = np.empty((15, 15))
    for i, d in enumerate(np.eye(15) * 1e-5):
        plus, minus = (move_origin(x.plus(s * d), np.eye(15), point)[0] for s in (1, -1))
        T[:, i] = plus.minus(minus) / 2e-5
    np.testing.assert_allclose(move_origin(x, np.eye(15), point)[1], T @ T.T, atol=1e-8)


def test_two_imus_uncertainty_is_honest():
    truth = sim.rover_drive(30)
    robot = rover(IMU_FRONT, IMU_REAR)
    tracks = [drive(robot, truth, ROVER_RATES, s, delays={REAR: 0.0025}) for s in range(8)]
    assert tracks[0].estimates[0].x.dim == 15
    assert 0.6 < np.mean([sim.consistency(t, truth, [15, 29]) for t in tracks]) < 1.5


@pytest.mark.parametrize("lost", [FRONT, REAR])
def test_auv_survives_the_loss_of_an_imu(lost):
    truth = sim.auv_dive(200)
    robot = auv(IMU_FRONT, IMU_REAR)
    works = {**SURFACE_ONLY, lost: lambda t, x: t < 100}  # under water
    values = []
    for seed in range(4):
        track = drive(robot, truth, AUV_RATES, seed, available=works)
        assert [text for _, text in track.events] == [f"{lost} is silent"]
        assert track.t[-1] > 199.9
        assert sim.position_error(track, truth)[4000:].max() < 4.0
        values.append(sim.consistency(track, truth, [90, 101, 130, 190]))
    assert 0.5 < np.mean(values) < 1.7


def test_imu_comes_back():
    truth = sim.rover_drive(40)
    robot = rover(IMU_FRONT, IMU_REAR)
    works = {FRONT: lambda t, x: not 15 < t < 20}
    track = drive(robot, truth, ROVER_RATES, 0, available=works)
    assert [text for _, text in track.events] == [f"{FRONT} is silent", f"{FRONT} in use again"]
    assert 21.9 < track.events[1][0] < 22.2  # two seconds of readings first
    assert sim.rms(track, truth, after=20) < 0.8
    assert np.all(np.diff(track.t) > 0)


def test_imu_that_never_starts():
    truth = sim.rover_drive(10)
    robot = rover(IMU_FRONT, IMU_REAR)
    track = drive(robot, truth, ROVER_RATES, 0, available={FRONT: lambda t, x: False})
    np.testing.assert_allclose(track.estimates[-1].x.origin_b, IMU_REAR.at)
    assert track.t[0] < 0.2
