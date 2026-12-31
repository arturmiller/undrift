"""The first minutes of a real drive, see tests/data/NCLT.md."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from undrift import GPS, Message, Robot, Start, Vector, Wheels, sim
from undrift.motion import Coasting, ModelStep, StrapdownMotion

sys.path.insert(0, str(Path(__file__).parent.parent / "examples/nclt"))
import nclt


@pytest.fixture(scope="module")
def drive():
    data = np.load(Path(__file__).parent / "data/nclt_2013-01-10.npz")
    messages = [
        Message(t, topic, value.astype(float))
        for topic, key in (("/imu", "imu"), ("/fix", "gps"), ("/odom", "wheels"))
        for t, value in zip(data[f"{key}_t"], data[key], strict=True)
    ]
    position, yaw_deg = data["start"][:3], float(data["start"][3])
    start = Start(tuple(position), yaw_deg, position_std=5.0, yaw_std_deg=10.0)
    messages.sort(key=lambda m: m.t)
    return nclt.Drive(messages, start, data["t"], data["position"], data["yaw"])


def test_better_than_gps_and_honest(drive):
    track = nclt.segway().run(drive.messages, drive.start)
    error = drive.error(track.t, track.position_w)
    fixes = [m for m in drive.messages if m.topic == "/fix" and m.t > 20]
    gps = nclt.rms(drive.error(np.array([m.t for m in fixes]), np.array([m.value for m in fixes])))
    assert nclt.rms(error[track.t > 20]) < 0.85 * gps
    assert 0.2 < nclt.consistency(track, drive) < 2
    assert track.events == []
    scale = track.estimates[-1].x["/odom scale"][0]
    assert abs(scale - 0.08) < 0.04  # from the reference


def test_particles_find_the_heading(drive):
    """Started almost the wrong way round, the EKF needs minutes."""
    messages = [m for m in drive.messages if m.t < 60]
    start = dataclasses.replace(drive.start, yaw_deg=drive.start.yaw_deg + 172, yaw_std_deg=100.0)
    off = {}
    for filter in ("ekf", "particles"):
        track = nclt.segway().run(messages, start, filter)
        truth = np.interp(track.t, drive.t, np.unwrap(drive.yaw))
        turn = np.abs((track.yaw - truth + np.pi) % (2 * np.pi) - np.pi)
        off[filter] = np.degrees(np.median(turn[track.t > 45]))
    assert off["particles"] < 10
    assert off["ekf"] > 30


def test_the_diagnosis_finds_wrong_assumptions(drive):
    track = nclt.from_the_datasheet().run(drive.messages, drive.start)
    assert nclt.consistency(track, drive) > 20  # far too sure of itself
    assert track.quality["/fix"].alike > 0.9
    text = track.diagnosis()
    assert "/fix" in text and "last longer than one reading" in text


def test_the_diagnosis_is_content_with_right_assumptions():
    truth = sim.rover_drive(40)
    robot = Robot(*(s for s in rover_sensors()))
    messages = sim.record(robot, truth, {"/fix": 5, "/odom": 20})
    track = robot.run(messages, sim.uncertain_start(truth))
    for topic in ("/fix", "/odom"):
        quality = track.quality[topic]
        assert 0.8 < quality.error < 1.2
        assert abs(quality.alike) < 0.3
    assert len(track.diagnosis().splitlines()) == 1 + len(robot.sensors) + 2  # no hints


def rover_sensors(**gps):
    from test_robots import IMU_FRONT

    from undrift import NoSideSlip

    return (
        IMU_FRONT,
        GPS("/fix", at=(0.6, 0.0, 0.8), **gps),
        Wheels("/odom", at=(0, 0, 0), scale=0.1),
        NoSideSlip(at=(0, 0, 0)),
    )


def test_offset_and_scale_are_estimated_honestly():
    truth = sim.rover_drive(60)
    robot = Robot(*rover_sensors(offset=3.0, offset_lasts=30.0))
    values, scales = [], []
    for seed in range(6):
        messages = sim.record(robot, truth, {"/fix": 1, "/odom": 20}, seed)
        track = robot.run(messages, sim.uncertain_start(truth, seed, velocity_std=0.05))
        values.append(sim.consistency(track, truth, [25, 58]))
        scales.append(np.sqrt(track.estimates[-1].P_xx[-1, -1]))
    assert 0.5 < np.mean(values) < 1.7
    assert max(scales) < 0.05  # known better than the 0.1 at the start


@pytest.mark.parametrize("motion", [StrapdownMotion, ModelStep])
def test_fading_jacobian_matches_numeric(motion):
    robot = Robot(*rover_sensors(offset=3.0)) if motion is StrapdownMotion else None
    if robot is None:
        from test_no_imu import rover

        robot = rover()
        robot.sensors["/fix"].offset = Vector(3, start=(3.0, 3.0, 6.0), lasts=60.0)
    estimator = robot.estimator(Start(velocity=(1, 2, 3), yaw_deg=40))
    x = estimator.x.plus(np.random.default_rng(0).normal(size=estimator.x.dim) * 0.3)
    reading = np.array([0.3, -0.2, 0.9, 0.5, 1.0, 9.5])
    how = reading if motion is StrapdownMotion else Coasting()
    move = motion(how, 0.01, fades=estimator._fades)
    numeric = np.empty((x.dim, x.dim))
    for i, d in enumerate(np.eye(x.dim) * 1e-5):
        numeric[:, i] = move(x.plus(d)).minus(move(x.plus(-d))) / 2e-5
    np.testing.assert_allclose(move.jacobian(x), numeric, atol=1e-5)


def test_gps_that_wanders_off_is_not_followed_while_the_wheels_agree():
    # Reflected signals: 3 m/s away for 20 s, then back again
    truth = sim.rover_drive(90)
    robot = Robot(*rover_sensors())

    def reflected(t, z, rng):
        return z + np.array([3.0, 0, 0]) * np.clip(min(t - 30, 70 - t), 0, 20)

    messages = sim.with_fault(sim.record(robot, truth, {"/fix": 1, "/odom": 20}), "/fix", reflected)
    track = robot.run(messages, sim.uncertain_start(truth))
    assert sim.position_error(track, truth)[4000:].max() < 3.0
    assert "fits again" in track.events[-1][1]
