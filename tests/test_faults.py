"""Broken sensors must not break the estimate, and the filter must not lock itself out."""

import sys
from pathlib import Path

import numpy as np
import pytest
from test_no_imu import rover as rover_without_imu
from test_robots import AUV_RATES, FRONT, IMU_FRONT, ROVER_RATES, SURFACE_ONLY, auv, rover

from undrift import GPS, Message, Robot, Start, sim
from undrift.watch import limit

sys.path.insert(0, str(Path(__file__).parent.parent / "examples"))
from faults import between, outliers, stuck

TRUTH = sim.rover_drive(60)


def run(robot, topic, change, truth=TRUTH, rates=ROVER_RATES, start=None, filter="ekf", **options):
    messages = sim.with_fault(sim.record(robot, truth, rates, **options), topic, change)
    return robot.run(messages, start or sim.uncertain_start(truth), filter)


def said(track):
    return [text for _, text in track.events]


def test_limit_is_the_tail_of_the_chi_squared_distribution():
    # Exact values for a probability of 6.8e-6, that of 4.5 standard deviations
    for n, exact in ((1, 20.25), (2, 23.80)):
        assert abs(limit(n) - exact) < 0.01
    d = np.sum(np.random.default_rng(0).normal(size=(200_000, 6)) ** 2, axis=1)
    assert np.count_nonzero(d > limit(6)) <= 6  # 1.4 expected


@pytest.mark.parametrize(
    "topic,change",
    [
        ("/fix", lambda: outliers(0.2, 20)),
        ("/odom", lambda: outliers(0.05, 3)),
        (FRONT, lambda: outliers(1e-3, np.repeat([2, 50], 3))),
        ("/fix", lambda: between(30, 45, lambda z, _: z + [15, 0, 0])),
        ("/fix", lambda: stuck(30, 50)),
        ("/odom", lambda: between(30, 50, lambda z, _: 0 * z)),
        ("/odom", lambda: between(30, 40, lambda z, _: 1.5 * z)),
    ],
    ids=["gps outliers", "wheel outliers", "imu spikes", "gps off", "gps stuck", "wheels say 0",
         "wheels slip"],
)  # fmt: skip
def test_rover_with_a_fault_is_nearly_as_good_as_without(topic, change):
    assert sim.rms(run(rover(), topic, change()), TRUTH) < 0.5  # 0.3 without a fault


@pytest.mark.parametrize(
    "topic,change", [("/fix", outliers(0.2, 20)), ("/odom", outliers(0.05, 3))]
)
def test_outliers_without_imu(topic, change):
    assert sim.rms(run(rover_without_imu(), topic, change), TRUTH) < 0.6


def test_heading_recovers_after_wheels_turned_it():
    # Without an IMU nothing contradicts wheels that report a turn, only GPS later on.
    turn = between(20, 21, lambda z, _: z + [0, 1])
    track = run(rover_without_imu(), "/odom", turn)
    assert sim.position_error(track, TRUTH).max() > 2
    assert sim.position_error(track, TRUTH)[-1] < 1.0


def test_outliers_with_the_ukf():
    truth = sim.rover_drive(15)
    track = run(rover(), "/fix", outliers(0.3, 20), truth, filter="ukf")
    assert sim.rms(track, truth, after=8) < 0.8


def test_dvl_that_loses_the_ground():
    truth = sim.auv_dive(150)
    noise = between(100, 120, lambda z, rng: 2 * rng.normal(size=3))
    track = run(auv(), "/dvl", noise, truth, AUV_RATES, available=SURFACE_ONLY)
    assert said(track) == [
        "/dvl is ignored, its readings do not fit each other",
        "/dvl fits again",
    ]
    assert sim.position_error(track, truth)[4000:].max() < 3.0


def test_healthy_sensors_raise_no_alarm():
    assert said(run(rover(), "/fix", lambda t, z, rng: z)) == []


def test_stuck_wheels_are_found_when_gps_disagrees():
    track = run(rover(), "/odom", stuck(25, 50))
    assert said(track)[0] == "/odom is ignored, it repeats the same value"
    assert sim.position_error(track, TRUTH)[-1] < 1.0


@pytest.mark.parametrize("filter,seconds", [("ekf", 30), ("ukf", 20)])
def test_wrong_start_position_is_corrected(filter, seconds):
    truth = sim.rover_drive(seconds)
    start = Start(position=(30, 0, 0), position_std=1)
    track = run(rover(), "/fix", lambda t, z, rng: z, truth, start=start, filter=filter)
    assert said(track) == ["/fix has disagreed for 5 s, following it now"]
    assert sim.position_error(track, truth)[-1] < 1.0


def test_only_gps_and_a_wrong_start_velocity():
    # Nothing else tells the velocity, so GPS must not be ignored for long.
    robot = Robot(IMU_FRONT, GPS("/fix", at=(0.6, 0.0, 0.8)))
    track = run(robot, "/fix", lambda t, z, rng: z, start=Start(velocity=(-3, 0, 0)))
    assert sim.rms(track, TRUTH, after=30) < 1.5


def test_gps_that_stays_elsewhere_is_followed_in_the_end():
    offset = np.array([15, 0, 0])
    robot = rover()
    robot.patience = 2.0
    track = run(robot, "/fix", lambda t, z, rng: z + offset * (t > 15))
    assert said(track) == [
        "/fix is ignored, it jumped",
        "/fix has disagreed for 24 s, following it now",
    ]
    assert np.linalg.norm(track.position_w[-1] - TRUTH.position_w[-1] - offset) < 1.5


def test_hard_manoeuvres_without_imu_are_no_faults():
    t = np.arange(0, 40, 1 / sim.RATE)
    speed = 2 + 2 * np.tanh(8 * np.sin(2 * np.pi * t / 8))  # brakes with 12 m/s^2
    yaw = np.cumsum(1.5 * np.tanh(10 * np.sin(2 * np.pi * t / 11))) / sim.RATE
    truth = sim.truth_from_motion(
        t, np.column_stack([0 * t, 0 * t, yaw]), np.column_stack([speed, 0 * t, 0 * t])
    )
    track = run(rover_without_imu(), "/fix", lambda t, z, rng: z, truth)
    assert said(track) == []
    assert sim.rms(track, truth, after=10) < 0.8


def test_the_check_can_be_turned_off():
    robot = rover()
    robot.patience = None
    assert sim.rms(run(robot, "/fix", outliers(0.2, 20)), TRUTH) > 1.0


def test_going_back_in_time_gives_the_same_verdicts():
    robot, latency = rover(), {"/fix": 0.4, "/odom": 0.07}
    truth = sim.rover_drive(40)
    change = between(15, 25, lambda z, _: z + [15, 0, 0])
    messages = sim.with_fault(
        sim.record(robot, truth, ROVER_RATES, latency=latency), "/fix", change
    )
    messages = [m for m in messages if m.t < 39]
    in_order = sorted(messages, key=lambda m: (m.t, m.topic not in robot.imus))
    on_time, late = (robot.estimator(sim.uncertain_start(truth)) for _ in range(2))
    for a, b in zip(in_order, messages, strict=True):
        on_time.process(a)
        late.process(b)
    assert late.events == on_time.events
    assert len(late.events) == 2
    np.testing.assert_allclose(late.x.position_w(), on_time.x.position_w(), atol=1e-7)


def test_values_that_are_no_numbers_are_skipped():
    def broken(t, z, rng):
        return z * np.nan if rng.random() < 0.01 else z

    truth = sim.rover_drive(20)
    messages = sim.record(rover(), truth, ROVER_RATES)
    for topic in (FRONT, "/fix", "/odom"):
        messages = sim.with_fault(messages, topic, broken)
    messages.insert(500, Message(messages[500].t, "/fix", np.zeros(3), np.full((3, 3), np.nan)))
    track = rover().run(messages, sim.uncertain_start(truth))
    assert np.all(np.isfinite(track.estimates[-1].P_xx))
