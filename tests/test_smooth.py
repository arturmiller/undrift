"""Estimates that also know what came later."""

import numpy as np
import pytest

from undrift import GPS, IMU, FlatGround, NoSideSlip, Robot, Wheels, sim
from undrift.filters import EKF, UKF
from undrift.smoother import Corrected, Predicted, Recording, smooth

GAP = (30, 60)  # seconds without GPS
RATES = {"/fix": 1, "/odom": 20}


class Vector(np.ndarray):
    """A state without orientation, for which the exact solution is known."""

    def plus(self, d):
        return (self + d).view(Vector)

    def minus(self, other):
        return np.asarray(self - other)


class Linear:
    def __init__(self, F):
        self.F = F

    def __call__(self, x):
        return (x @ self.F.T).view(Vector)

    def jacobian(self, x):
        return self.F


class Position:
    def __call__(self, x):
        return np.asarray(x)[..., :1]

    def jacobian(self, x):
        return np.array([[1.0, 0.0]])


@pytest.mark.parametrize("filter", [EKF(), UKF()])
def test_equals_least_squares(filter):
    """For a linear problem the smoother gives the solution of one large least squares fit."""
    n, F, Q, R = 12, np.array([[1.0, 0.5], [0.0, 1.0]]), np.diag([0.01, 0.2]), np.array([[0.3]])
    z = np.random.default_rng(0).normal(size=(n, 1)).cumsum(axis=0)
    x, P_xx, recording = np.zeros(2).view(Vector), np.diag([4.0, 9.0]), Recording(every=5)
    A, b = np.zeros((2 * n, 2 * n)), np.zeros(2 * n)
    A[:2, :2] = np.linalg.inv(P_xx)
    for k in range(n):
        if k:
            recording.add(x, P_xx, Predicted(k - 1, Linear(F), lambda x: Q, None))
            x, P_xx = filter.predict(x, P_xx, Linear(F), Q)
            J = np.hstack([-F, np.eye(2)])
            A[2 * k - 2 : 2 * k + 2, 2 * k - 2 : 2 * k + 2] += J.T @ np.linalg.inv(Q) @ J
        correction = Corrected(filter.expect(x, P_xx, Position()), z[k], R)
        recording.add(x, P_xx, correction)
        x, P_xx = filter.correct(x, P_xx, *correction)
        A[2 * k, 2 * k] += 1 / R[0, 0]
        b[2 * k] += z[k, 0] / R[0, 0]
    exact, covariance = np.linalg.solve(A, b).reshape(n, 2), np.linalg.inv(A)
    for t, mean, spread in smooth(filter, recording, n - 1, x, P_xx):
        part = slice(2 * t, 2 * t + 2)
        np.testing.assert_allclose(mean, exact[t], atol=1e-9)
        np.testing.assert_allclose(spread, covariance[part, part], atol=1e-9)
    assert t == 0


def rover(*imus, **options):
    return Robot(
        *imus,
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0), yaw_rate=not imus),
        NoSideSlip(at=(0, 0, 0)),
        **options,
    )


FRONT, BACK = IMU("/imu", at=(0.4, 0.0, 0.3)), IMU("/imu2", at=(-0.4, 0.0, 0.3))


def drive(robot, seed=0, duration=70.0, **options):
    truth = sim.rover_drive(duration)
    available = {"/fix": lambda t, x: not GAP[0] < t < GAP[1], **options}
    messages = sim.record(robot, truth, RATES, seed, available=available)
    return truth, messages, sim.uncertain_start(truth, seed)


def in_gap(track, truth):
    return sim.position_error(track, truth)[(track.t > GAP[0]) & (track.t < GAP[1])]


@pytest.mark.parametrize("imus, filter", [((FRONT,), "ekf"), ((), "ekf"), ((), "ukf")])
def test_gap_without_gps(imus, filter):
    robot = rover(*imus) if imus else rover().add(FlatGround())
    before, after, honest = [], [], []
    for seed in range(3):
        truth, messages, start = drive(robot, seed)
        track, smoothed = (f(messages, start, filter) for f in (robot.run, robot.smooth))
        np.testing.assert_array_equal(track.t, smoothed.t)
        np.testing.assert_allclose(track.position_w[-1], smoothed.position_w[-1], atol=1e-9)
        before.append(sim.rms(track, truth, after=0))
        after.append(sim.rms(smoothed, truth, after=0))
        honest.append(sim.consistency(smoothed, truth, np.arange(5, 70, 5)))
        assert in_gap(smoothed, truth).max() < in_gap(track, truth).max()
    assert np.mean(after) < 0.75 * np.mean(before)
    assert 0.4 < np.mean(honest) < 1.8


def test_late_messages_change_nothing():
    robot = rover(FRONT)
    truth, messages, start = drive(robot, duration=30.0)
    late = sorted(messages, key=lambda m: m.t + 0.3 * (m.topic == "/fix"))
    assert late != messages
    end = messages[-1].t - 1
    expected, track = robot.smooth(messages, start), robot.smooth(late, start)
    same = track.t < end
    np.testing.assert_allclose(track.position_w[same], expected.position_w[same], atol=0.02)


def test_an_imu_fails():
    robot = rover(FRONT, BACK)
    truth, messages, start = drive(robot, **{"/imu2": lambda t, x: t < 45})
    track, smoothed = robot.run(messages, start), robot.smooth(messages, start)
    assert any("/imu2" in text for _, text in track.events)
    assert in_gap(smoothed, truth).max() < in_gap(track, truth).max()
    assert sim.rms(smoothed, truth, after=0) < 0.3


def test_a_lost_filter_does_not_spoil_the_time_before():
    """Without any turn rate the filter is lost after half a minute without GPS."""
    robot = Robot(
        FlatGround(),
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )
    for seed in (1, 2, 5):  # otherwise the error before is 40 to 60 m
        truth = sim.rover_drive(100.0)
        available = {"/fix": lambda t, x: not 40 < t < 80}
        messages = sim.record(robot, truth, RATES, seed, available=available)
        track = robot.smooth(messages, sim.uncertain_start(truth, seed))
        assert np.sqrt(np.mean(sim.position_error(track, truth)[track.t < 35] ** 2)) < 1.0
        assert sum("came later" in text for _, text in track.events) < 4
        assert any("came later" in text for _, text in track.events)


def test_no_messages():
    assert rover(FRONT).smooth([], sim.uncertain_start(sim.rover_drive(1.0))).estimates == []


def test_forgetting_the_last_records():
    recording = Recording(every=3)
    for i in range(8):
        recording.add(i, None, "record")
    recording.cut(6)
    assert [x for x, _ in recording.kept] == [0, 3]
    recording.add(6, None, "record")
    assert [x for x, _ in recording.kept] == [0, 3, 6]
    recording.cut(4)
    assert (len(recording), len(recording.kept)) == (4, 2)
