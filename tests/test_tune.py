"""Finding the noise from a recording."""

import numpy as np
import pytest

from undrift import DVL, GPS, IMU, Learned, NoSideSlip, Pressure, Robot, Wheels, sensor, sim
from undrift.tune import Knob, Tuning, _learning, _Parallel, _search, knobs, settings, surprise

TRUTH = sim.rover_drive(110)
BEACON = np.array([20.0, 40.0, 2.0])


@sensor(dim=1, noise=0.2)
def beacon_range(x):
    return np.linalg.norm(x.position - BEACON)


def rover(gps_noise=0.5, accel_noise=1.5e-3, **gps):
    return Robot(
        IMU("/imu", at=(0.4, 0.0, 0.3), accel_noise=accel_noise),
        GPS("/fix", at=(0.6, 0.0, 0.8), noise=gps_noise, **gps),
        Wheels("/odom", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )


@pytest.fixture(scope="module")
def recording():
    robot = rover(offset=4.0, offset_lasts=60)
    robot.add(beacon_range("/range"))
    rates = {"/fix": 1, "/odom": 10, "/range": 1}
    return sim.record(robot, TRUTH, rates), sim.uncertain_start(TRUTH)


def test_the_true_settings_predict_best(recording):
    messages, start = recording
    messages = [m for m in messages if m.topic != "/range"]
    good = surprise(rover(offset=4.0), messages, start)
    for wrong in (
        rover(),  # takes the offset for noise
        rover(gps_noise=5.0, offset=4.0),
        rover(offset=40.0),
    ):
        assert surprise(wrong, messages, start) > good + 0.1


def test_evaluation_in_processes_gives_the_same(recording):
    import undrift.tune as tune

    messages, start = recording
    messages = [m for m in messages if m.t < 75]
    robots = [rover(offset=4.0), rover(offset=1.0)]
    for r in robots:
        r.add(beacon_range("/range"))  # cannot be pickled
    tune._job = messages, start, "ekf"
    try:
        parallel = _Parallel(2)(robots)
    finally:
        tune._job = None
    np.testing.assert_allclose(parallel, [surprise(r, messages, start) for r in robots])


def test_too_short_a_recording_is_an_error(recording):
    messages, start = recording
    with pytest.raises(ValueError, match="too short"):
        surprise(rover(), [m for m in messages if m.t < 10], start)


def test_every_knob_turns_only_its_own_setting():
    robot = rover(offset=4.0)
    before = {t: settings(s) for t, s in {**robot.imus, **robot.sensors}.items()}
    assert [k.name for k in knobs(robot)] == [
        "accel_noise", "gyro_noise", "noise", "offset", "noise", "noise"]  # fmt: skip
    for knob in knobs(robot):
        turned = knob.turn(robot, 10)
        for topic, part in {**turned.imus, **turned.sensors}.items():
            for name, value in settings(part).items():
                changed = (topic, name) == (knob.topic, knob.name)
                assert (value != before[topic][name]) == changed
    assert before == {t: settings(s) for t, s in {**robot.imus, **robot.sensors}.items()}


def test_errors_to_learn_are_added_where_there_are_none():
    robot = Robot(IMU("/imu", at=(0, 0, 0)), GPS("/fix", at=(0, 0, 0), noise=3.0),
                  DVL("/dvl", at=(0, 0, 0)), Pressure("/pressure", at=(0, 0, 0)))  # fmt: skip
    learning = _learning(robot)
    assert set(learning.sensors["/fix"].learns) == {"offset"}
    assert Learned(*learning.sensors["/fix"].learns["offset"]).std == pytest.approx((3, 3, 3))
    assert set(learning.sensors["/dvl"].learns) == {"scale"}
    assert robot.sensors["/fix"].learns == {}
    assert _learning(learning) is learning
    # In the unit of the messages, not in the metres the filter works with
    assert settings(robot.sensors["/pressure"])["noise"] == "500"


def test_search_finds_the_minimum_and_prefers_large_noise():
    def score(robot):
        """Best at an accelerometer noise of 0.5 and a wheel noise from 0.1 on."""
        accel = np.log(robot.imus["/imu"].noise[1] / 0.5)
        wheels = np.log(np.sqrt(robot.sensors["/odom"].R[0, 0]) / 0.1)
        learned = 0 if robot.sensors["/fix"].learns else 1
        return 3 + accel**2 + (min(wheels, 0) + 0.1 * max(wheels - 1, 0)) ** 2 + learned

    said = []
    result = _search(rover(gps_noise=3.0), lambda robots: [score(r) for r in robots], said.append)
    assert isinstance(result, Tuning) and said
    assert 0.3 < result.robot.imus["/imu"].noise[1] < 1.0
    assert np.sqrt(result.robot.sensors["/odom"].R[0, 0]) > 0.09
    assert result.scores[1] < result.scores[0]
    text = str(result)
    assert "accel_noise was 0.0015" in text and "offset was not set" in text


def test_fixed_settings_win_over_covariances_in_messages():
    turned = Knob("/fix", "noise").turn(rover(), 2.0).sensors["/fix"]
    _, R = turned.read(np.zeros(3), np.eye(3) * 99)
    np.testing.assert_allclose(R, np.eye(3))
