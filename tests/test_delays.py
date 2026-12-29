"""Late messages end up where they belong."""

import numpy as np
import pytest
from test_no_imu import rover as rover_without_imu
from test_robots import FRONT, IMU_FRONT, IMU_REAR, REAR, ROVER_RATES, STILL, rover

from undrift import Message, Start, sim


@pytest.mark.parametrize("imus", [(IMU_FRONT,), (IMU_FRONT, IMU_REAR), ()])
def test_late_corrections_give_the_same_result(imus):
    truth = sim.rover_drive(20)
    robot = rover(*imus) if imus else rover_without_imu()
    options = {"available": {FRONT: lambda t, x: t < 9.9}} if len(imus) == 2 else {}
    latency = {"/fix": 0.33, "/odom": 0.07}
    messages = sim.record(robot, truth, ROVER_RATES, latency=latency, **options)
    messages = [m for m in messages if m.t < 19]
    in_order = sorted(messages, key=lambda m: (m.t, m.topic not in robot.imus))
    assert [m.topic for m in messages] != [m.topic for m in in_order]
    on_time, late = (robot.estimator(sim.uncertain_start(truth)) for _ in range(2))
    for a, b in zip(in_order, messages, strict=True):
        on_time.process(a)
        late.process(b)
    assert late.late_messages == 0
    assert late.events == on_time.events
    assert late.t == on_time.t
    np.testing.assert_allclose(late.x.position_w(), on_time.x.position_w(), atol=1e-7)
    np.testing.assert_allclose(late.P_xx, on_time.P_xx, atol=1e-7)


def test_delay_matters_in_motion():
    # Without going back, a fix that is 0.5 s old would pull the rover 0.8 m back.
    truth = sim.rover_drive(60)
    messages = sim.record(rover(), truth, ROVER_RATES, latency={"/fix": 0.5})
    track = rover().run(messages, sim.uncertain_start(truth))
    assert sim.rms(track, truth) < 0.5


def test_too_late_is_counted_not_used():
    messages = [Message(0.01 * i, FRONT, STILL) for i in range(300)]
    late = [Message(t, "/fix", np.zeros(3)) for t in (2.5, 0.5)]
    track = rover().run(messages + late, Start())
    assert track.late_messages == 1
    assert rover_without_imu().run(late[::-1] + late[1:], Start()).late_messages == 1


def test_late_correction_across_an_imu_failure():
    truth = sim.rover_drive(10)
    robot = rover(IMU_FRONT, IMU_REAR)
    works = {REAR: lambda t, x: t < 5}
    messages = sim.record(robot, truth, ROVER_RATES, available=works, latency={"/fix": 0.6})
    estimator = robot.estimator(sim.uncertain_start(truth))
    for m in messages:
        estimator.process(m)
    assert estimator.late_messages == 0
    np.testing.assert_allclose(estimator.x.origin_b, IMU_FRONT.at)
    assert [text for _, text in estimator.events] == [f"{REAR} is silent"]
