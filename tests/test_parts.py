"""What sensors and motion bring into the state."""

import copy

import numpy as np
import pytest
from test_robots import AUV_RATES, FRONT

from undrift import (  # fmt: skip
    DVL,
    GPS,
    IMU,
    Coasting,
    Compass,
    FlatGround,
    Magnetometer,
    Message,
    Robot,
    Sensor,
    Start,
    Vector,
    Wheels,
    sensor,
    sim,
)
from undrift.motion import StrapdownMotion
from undrift.parts import CORE, layout_of

ORIGIN = (0, 0, 0)


def state(*sensors):
    return Robot(*sensors).estimator(Start()).x


def without_biases(topic=FRONT, at=(0.4, 0.0, 0.3)):
    return IMU(topic, at=at, gyro_bias=0, accel_bias=0)


def test_only_an_imu_brings_a_bias_unasked():
    others = GPS("/fix", at=ORIGIN), DVL("/dvl", at=ORIGIN), Wheels("/odom", at=ORIGIN)
    heading = Compass("/compass"), Magnetometer("/mag", at=ORIGIN, field=(0, 2e-5, -4e-5))
    x = state(IMU(FRONT, at=ORIGIN), *others, *heading)
    assert list(x.layout) == [*CORE, "gyro_bias", "accel_bias"]


def test_without_an_imu_the_motion_brings_the_turn_rate():
    robot = Robot(GPS("/fix", at=ORIGIN), FlatGround(), coasting=Coasting(turn_std=0.2))
    estimate = robot.estimator(Start())
    assert list(estimate.x.layout) == [*CORE, "angular_velocity_b"]
    np.testing.assert_allclose(np.diag(estimate.P)[9:], 0.2**2)


def test_each_sensor_has_its_own():
    left, right = (DVL(t, at=ORIGIN, bias=b) for t, b in (("/left", 0.1), ("/right", 0.2)))
    x = state(IMU(FRONT, at=ORIGIN), left, right)
    assert x.dim == 21
    d = np.zeros(x.dim)
    d[x.layout["/right bias"]] = 1, 2, 3
    moved = x.plus(d)
    np.testing.assert_array_equal(moved[right.bias], [1, 2, 3])
    np.testing.assert_array_equal(moved[left.bias], [0, 0, 0])
    np.testing.assert_allclose(right.expected(moved) - left.expected(moved), [1, 2, 3])
    renamed = copy.copy(right)
    renamed.topic = "/other"
    assert renamed.bias.key == "/other bias" and right.bias.key == "/right bias"


def test_a_typo_is_not_taken_for_zero():
    with pytest.raises(KeyError):
        state(IMU(FRONT, at=ORIGIN))["gyro_bais"]


def test_the_bias_of_a_dvl_is_found():
    truth, bias = sim.auv_dive(60), np.array([0.06, -0.04, 0.03])

    def robot(**options):
        return Robot(
            IMU(FRONT, at=(0.4, 0.0, 0.0)),
            GPS("/fix", at=(0, 0, 0.3)),
            DVL("/dvl", at=(0, 0, -0.2), rpy_deg=(180, 0, 0), **options),
        )

    rates = {k: AUV_RATES[k] for k in ("/fix", "/dvl")}
    messages = sim.with_fault(sim.record(robot(), truth, rates), "/dvl", lambda t, z, _: z + bias)
    start = sim.uncertain_start(truth)
    last = robot(bias=0.05).run(messages, start).estimates[-1]
    error, std = last.x["/dvl bias"] - bias, np.sqrt(np.diag(last.P)[last.x.layout["/dvl bias"]])
    assert np.all(np.abs(error) < 3 * std) and np.all(std < 0.02)


@pytest.mark.parametrize("filter", ["ekf", "ukf"])
def test_an_imu_without_biases(filter):
    robot = Robot(without_biases(), GPS("/fix", at=(0.6, 0.0, 0.8)))
    truth = sim.rover_drive(15)
    start = sim.uncertain_start(truth)
    x = robot.estimator(start).x
    assert list(x.layout) == list(CORE)
    x = x.plus(np.random.default_rng(0).normal(size=x.dim) * 0.3)
    motion = StrapdownMotion(np.array([0.3, -0.2, 0.9, 0.5, 1.0, 9.5]), 0.01)
    numeric = [motion(x.plus(d)).minus(motion(x.plus(-d))) / 2e-5 for d in np.eye(x.dim) * 1e-5]
    np.testing.assert_allclose(motion.jacobian(x), np.transpose(numeric), atol=1e-5)
    track = robot.run(sim.record(robot, truth, {"/fix": 5}), start, filter)
    assert sim.rms(track, truth, after=5) < 1.0
    assert "b_ω" not in str(robot.explain())


@pytest.mark.parametrize("silent", [FRONT, "/other"])
def test_the_state_stays_the_same_if_the_imu_with_the_biases_fails(silent):
    robot = Robot(
        IMU(FRONT, at=(0.4, 0, 0)), without_biases("/other", ORIGIN), GPS("/fix", at=ORIGIN)
    )
    truth = sim.rover_drive(20)
    works = {silent: lambda t, x: not 5 < t < 10}
    messages = sim.record(robot, truth, {"/fix": 5}, available=works, latency={"/fix": 0.2})
    track = robot.run(messages, sim.uncertain_start(truth))
    assert len(track.events) == 2
    assert {e.x.dim for e in track.estimates} == {15}
    assert np.all(np.linalg.eigvalsh(track.estimates[-1].P) > 0)
    assert sim.rms(track, truth, after=5) < 1.0


def test_a_class_with_its_own_state():
    class Tide(Sensor):
        dim = 1
        level = Vector(1, start=1.0, lasts=3600)

        def __init__(self, topic, at, level):
            super().__init__(topic, at)
            self.level = Vector(1, start=level, lasts=3600)

        def expected(self, x):
            return x.position_w(self.at)[2:] + x[self.level]

    tide = Tide("/tide", ORIGIN, 2.0)
    robot = Robot(IMU(FRONT, at=ORIGIN), tide)
    estimator = robot.estimator(Start())
    where = estimator.layout["/tide level"]
    assert estimator.P[where, where] == pytest.approx(4.0)
    H = tide.jacobian(estimator.x)
    np.testing.assert_allclose(H, tide.numeric_jacobian(estimator.x), atol=1e-6)
    assert H[0, where] == 1.0
    for i in range(200):
        estimator.process(Message(i / 100, FRONT, [0, 0, 0, 0, 0, 9.81]))
    assert estimator.P[where, where] == pytest.approx(4.0)  # fades and drifts, so it stays


def test_mistakes_are_explained():
    class Undeclared(Sensor):
        dim = 1

        def __init__(self, topic):
            super().__init__(topic, at=ORIGIN)
            self.bias = Vector(1, start=1.0)

    with pytest.raises(TypeError, match=r"Declare 'bias' in the class too: bias = Vector\(1\)"):
        layout_of([Undeclared("/x")])
    with pytest.raises(TypeError, match="part of the state"):
        DVL("/dvl", at=ORIGIN).bias = 0.1
    with pytest.raises(TypeError, match="neither an option of @sensor nor a Vector"):
        sensor(dim=1, noise=1.0, learns={"offset": (1.0, 0.0)})
