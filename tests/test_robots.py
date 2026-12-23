"""Whole drives: is the estimate accurate, and is its uncertainty honest?"""

import numpy as np
import pytest

from undrift import DVL, GPS, IMU, Depth, Message, NoSideSlip, Robot, Start, Wheels, sim
from undrift.robot import _Motion

FRONT, REAR = "/imu_front", "/imu_rear"
IMU_FRONT = IMU(FRONT, at=(0.4, 0.1, 0.3))
IMU_REAR = IMU(REAR, at=(-0.5, -0.1, 0.2), rpy_deg=(0, 0, 180))


def rover(*imus):
    return Robot(
        *(imus or [IMU_FRONT]),
        GPS("/fix", at=(0.6, 0.0, 0.8)),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )


def auv(*imus):
    return Robot(
        *(imus or [IMU_FRONT]),
        DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
        Depth("/depth", at=(-0.3, 0.0, 0.1)),
        GPS("/fix", at=(0.0, 0.0, 0.3)),
    )


ROVER_RATES = {"/fix": 1, "/odom": 20}
AUV_RATES = {"/fix": 1, "/dvl": 5, "/depth": 10}
SURFACE_ONLY = {"/fix": lambda t, x: x.position[2] > -0.5}


def drive(robot, truth, rates, seed, filter="ekf", **options):
    messages = sim.record(robot, truth, rates, seed, **options)
    return robot.run(messages, sim.uncertain_start(truth, seed), filter)


def test_motion_jacobian_matches_numeric():
    x = rover().estimator(Start(velocity=(1, 2, 3), yaw_deg=40)).x
    x = x.plus(np.random.default_rng(0).normal(size=x.dim) * 0.3)
    motion = _Motion(np.array([0.3, -0.2, 0.9, 0.5, 1.0, 9.5]), 0.01)
    numeric = np.empty((x.dim, x.dim))
    for i, d in enumerate(np.eye(x.dim) * 1e-5):
        numeric[:, i] = motion(x.plus(d)).minus(motion(x.plus(-d))) / 2e-5
    np.testing.assert_allclose(motion.jacobian(x), numeric, atol=1e-5)


@pytest.mark.parametrize("filter,duration", [("ekf", 60), ("ukf", 15)])
def test_rover_is_accurate(filter, duration):
    truth = sim.rover_drive(duration)
    track = drive(rover(), truth, ROVER_RATES, seed=0, filter=filter)
    assert sim.rms(track, truth, after=duration / 2) < 0.6  # GPS noise alone is 1.2 m


def test_rover_uncertainty_is_honest():
    truth = sim.rover_drive(30)
    tracks = [drive(rover(), truth, ROVER_RATES, seed) for seed in range(12)]
    assert 0.6 < np.mean([sim.consistency(t, truth, [15, 29]) for t in tracks]) < 1.5


def test_auv_under_water():
    truth = sim.auv_dive(200)
    track = drive(auv(), truth, AUV_RATES, seed=0, available=SURFACE_ONLY)
    error = track.position - truth.position[truth.index(track.t)]
    assert truth.position[:, 2].min() < -8
    assert np.abs(error[4000:, 2]).max() < 0.2  # depth is measured
    assert np.linalg.norm(error[4000:, :2], axis=1).max() < 3.0  # this can only drift


def test_auv_uncertainty_is_honest():
    truth = sim.auv_dive(200)
    tracks = [drive(auv(), truth, AUV_RATES, seed, available=SURFACE_ONLY) for seed in range(8)]
    assert 0.6 < np.mean([sim.consistency(t, truth, [40, 120]) for t in tracks]) < 1.6


def test_needs_an_imu():
    with pytest.raises(ValueError, match="at least one IMU"):
        Robot(GPS("/fix", at=(0, 0, 0))).run([], Start())


STILL = np.array([0, 0, 0, 0, 0, 9.81])


def test_correction_may_arrive_before_its_imu_reading():
    truth = sim.rover_drive(10)
    messages = sim.record(rover(), truth, ROVER_RATES)
    start = sim.uncertain_start(truth)
    shuffled = sorted(messages, key=lambda m: m.t - 0.02 * (m.topic != FRONT))
    a, b = rover().run(messages, start), rover().run(shuffled, start)
    assert b.late_messages == 0
    np.testing.assert_allclose(a.position[-1], b.position[-1], atol=1e-9)


def test_late_messages_are_counted_not_used():
    messages = [Message(0.0, FRONT, STILL), Message(0.1, FRONT, STILL)]
    messages.append(Message(0.05, "/fix", np.zeros(3)))
    assert rover().run(messages, Start()).late_messages == 1


def test_all_imus_silent_is_reported():
    messages = [Message(0.0, FRONT, STILL)]
    messages += [Message(t, "/fix", np.zeros(3)) for t in (0.1, 0.5, 1.0)]
    track = rover().run(messages, Start())
    assert [text for _, text in track.events] == ["no IMU readings, the estimate stands still"]
