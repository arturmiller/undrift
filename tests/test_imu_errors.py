"""An IMU that brings more errors than its two biases, and own ones."""

import numpy as np
import pytest
from test_robots import FRONT, REAR

from undrift import (  # fmt: skip
    GPS,
    IMU,
    InertialUnit,
    Magnetometer,
    Robot,
    Start,
    Vector,
    sim,
    so3_exp,
)
from undrift.motion import StrapdownMotion
from undrift.parts import layout_of
from undrift.sensors.base import Mounted
from undrift.state import State

ORIGIN = (0, 0, 0)
ALL = dict(gyro_scale=0.02, accel_scale=0.02, gyro_tilt=0.03)


class Bent(InertialUnit):
    """A gyro that feels accelerations would not be allowed, but the other way round is."""

    gyro_noise = 2e-4
    accel_noise = 1.5e-3
    bias = Vector(3, start=2e-3)
    lever = Vector(1, start=1e-3)

    @staticmethod
    def without_errors(gyro, accel, bias, lever):
        return gyro - bias, accel + lever * gyro


def state(device, rng):
    layout = layout_of([device])
    size = max(s.stop for s in layout.values()) - 3
    vector = rng.normal(size=size)
    vector[6:] *= 0.05
    return State(so3_exp(rng.normal(size=3)), vector, layout, rng.normal(size=3))


@pytest.mark.parametrize("device", [IMU("", at=ORIGIN, **ALL), Bent("", at=ORIGIN)])
def test_the_motion_and_its_derivative(device):
    rng, dt, step = np.random.default_rng(0), 1e-3, 1e-6
    x = state(device, rng)
    motion = StrapdownMotion(rng.normal(size=6), dt)
    F, after = motion.jacobian(x), motion(x)
    D = step * np.eye(x.dim)
    numeric = [motion(x.plus(d)).minus(motion(x.plus(-d))) / (2 * step) for d in D]
    np.testing.assert_allclose(F, np.transpose(numeric), atol=5e-6)  # F leaves out dt^2 and so on

    many = x.plus(0.01 * rng.normal(size=(5, x.dim)))
    for i, (moved, F) in enumerate(zip(motion(many).vector, motion.jacobian(many), strict=True)):
        np.testing.assert_allclose(moved, motion(many.pick(i)).vector, atol=1e-12)
        np.testing.assert_allclose(F, motion.jacobian(many.pick(i)), atol=1e-12)
    assert after.layout is x.layout


def test_what_is_switched_on():
    small, large = Robot(IMU(FRONT, at=ORIGIN)), Robot(IMU(FRONT, at=ORIGIN, **ALL))
    assert small.estimator(Start()).x.dim == 15
    e = large.estimator(Start())
    assert e.x.dim == 24
    s = e.x.layout["gyro_tilt"]
    np.testing.assert_allclose(np.sqrt(np.diag(e.P_xx)[s]), 0.03)


def test_the_first_reading_is_not_taken_for_a_constant(monkeypatch):
    """An IMU at rest may show zeros. The derivative must not be made for those only."""
    monkeypatch.setattr(Mounted, "numeric_jacobian", None)
    x = state(IMU("", at=ORIGIN, **ALL), np.random.default_rng(0))
    x.layout.imu.derivative(x, np.zeros(3), np.zeros(3))
    for scale in (0.0, 1.0):
        slope = x.layout.imu.derivative(x, np.full(3, scale), np.full(3, scale))
        assert np.any(slope[:3, x.layout["gyro_scale"]])


def precise(**errors):
    field = (0.2e-6, 18e-6, -46e-6)
    return Robot(
        IMU(FRONT, at=(0.4, 0.0, 0.0), **errors),
        GPS("/fix", at=ORIGIN, noise=0.05),
        Magnetometer("/mag", at=ORIGIN, field=field, noise=0.01),
    )


@pytest.mark.parametrize("filter", ["ekf", "ukf"])
def test_errors_of_the_imu_are_found(filter):
    truth = sim.rover_drive(60)
    gyro_scale, accel_scale = np.array([0.02, -0.015, 0.03]), np.array([0.01, -0.02, 0.015])
    tilt = np.array([0.03, -0.04, 0.02])

    def bend(t, z, _):
        return np.concatenate(
            [(1 + gyro_scale) * (so3_exp(tilt) @ z[:3]), (1 + accel_scale) * z[3:]]
        )

    messages = sim.record(precise(), truth, {FRONT: 100, "/fix": 5, "/mag": 10})
    messages = sim.with_fault(messages, FRONT, bend)
    messages = [m for m in messages if m.topic != "/fix" or m.t < 50]  # alone at the end
    start, off_by = sim.uncertain_start(truth), []
    for robot in (precise(), precise(**ALL)):
        last = robot.run(messages, start, filter).estimates[-1]
        off_by.append(np.linalg.norm(last.x.position_w() - truth.state(-1).position_w()))
    assert off_by[1] < 4.0 < 12.0 < off_by[0]

    s = slice(last.x.layout["gyro_scale"].start, None)
    error = last.x.vector[s.start - 3 :] - np.concatenate([gyro_scale, accel_scale, tilt])
    assert error @ np.linalg.solve(last.P_xx[s, s], error) < 21.7  # 99 percent
    assert np.abs(last.x["gyro_tilt"] - tilt).max() < 0.01


def test_the_simulated_imu_has_the_errors_that_are_switched_on():
    truth, rates = sim.rover_drive(5), {FRONT: 100}

    def shown(**errors):
        quiet = dict(gyro_noise=0, accel_noise=0, gyro_bias=0, accel_bias=0)
        robot = Robot(IMU(FRONT, at=ORIGIN, **quiet | errors))
        return np.array([m.value for m in sim.record(robot, truth, rates)])

    plain, scaled = shown(), shown(accel_scale=Vector(3, start=0.1))
    np.testing.assert_allclose(scaled[:, :3], plain[:, :3], atol=1e-12)
    factor = scaled[:, 5] / plain[:, 5]
    np.testing.assert_allclose(factor, factor[0], rtol=1e-9)
    assert abs(factor[0] - 1) > 1e-3
    tilted = shown(gyro_tilt=Vector(3, start=0.1))
    np.testing.assert_allclose(tilted[:, 3:], plain[:, 3:], atol=1e-12)
    lengths = (np.linalg.norm(z[:, :3], axis=1) for z in (tilted, plain))
    np.testing.assert_allclose(*lengths, atol=1e-9)


def test_several_imus_share_their_errors():
    def robot():
        return Robot(
            IMU(FRONT, at=(0.4, 0, 0), **ALL),
            IMU(REAR, at=(-0.4, 0, 0), rpy_deg=(0, 0, 180), **ALL),
            GPS("/fix", at=ORIGIN, noise=0.1),
        )

    truth, rates = sim.rover_drive(15), {FRONT: 100, REAR: 100, "/fix": 5}
    messages = sim.record(robot(), truth, rates, available={REAR: lambda t, x: t < 10})
    track = robot().run(messages, sim.uncertain_start(truth))
    assert track.estimates[-1].x.dim == 24
    assert [text for _, text in track.events] == [f"{REAR} is silent"]
    before, after = (next(e for e in track.estimates if e.t > t) for t in (9.9, 10.5))
    s = after.x.layout["gyro_scale"]
    assert np.all(np.diag(after.P_xx)[s] > np.diag(before.P_xx)[s])  # it may be another scale now
    assert sim.rms(track, truth, 5) < 0.5


def test_own_imu():
    robot = Robot(Bent(FRONT, at=ORIGIN, lever=0.1), GPS("/fix", at=ORIGIN))
    x = robot.estimator(Start()).x
    assert list(x.layout)[3:] == ["bias", "lever"]
    text = str(robot.explain())
    assert "bias of the IMU" in text and "lever of the IMU" in text
    truth = sim.rover_drive(5)
    track = robot.run(sim.record(robot, truth, {FRONT: 100, "/fix": 1}), Start())
    assert np.all(np.isfinite(track.estimates[-1].P_xx))
    assert "gyro that feels" in Bent.__doc__


def imu_with(function):
    attributes = dict(gyro_noise=1e-3, accel_noise=1e-3, bias=Vector(3))
    return type("Own", (InertialUnit,), {**attributes, "without_errors": function})


def bias_of_accel(gyro, accel, bias):
    return gyro + 0 * accel, accel - bias


def one_result(gyro, accel, bias):
    return gyro - bias


def with_place(gyro, accel, bias, at):
    return gyro - bias, accel


def with_setting(gyro, accel, bias, gain=1.0):
    return gyro - bias, gain * accel


@pytest.mark.parametrize(
    "function, message",
    [
        (bias_of_accel, "turn rate must not depend on the acceleration"),
        (one_result, "return the turn rate and the acceleration"),
        (with_place, "cannot have 'at'"),
        (with_setting, "cannot have 'gain'"),
        (lambda gyro: gyro, "needs gyro and accel"),
        (lambda gyro, accel: (gyro, accel), "'bias' is declared but not an argument"),
    ],
)
def test_mistakes_when_an_imu_is_defined(function, message):
    with pytest.raises(TypeError, match=message):
        imu_with(staticmethod(function))


def test_an_imu_without_staticmethod():
    with pytest.raises(TypeError, match="Own: without_errors gets gyro and accel, but not self"):

        class Own(InertialUnit):
            def without_errors(self, gyro, accel):
                return gyro, accel


def test_mistakes_when_an_imu_is_made():
    with pytest.raises(TypeError, match="InertialUnit has no formula"):
        InertialUnit(FRONT, at=ORIGIN)
    without_noise = type("Own", (Bent,), {"accel_noise": None})
    with pytest.raises(TypeError, match="Own needs gyro_noise"):
        without_noise(FRONT, at=ORIGIN)
    with pytest.raises(TypeError, match="no option 'tilt'"):
        IMU(FRONT, at=ORIGIN, tilt=0.1)
    robot = Robot(IMU(FRONT, at=ORIGIN), Bent(REAR, at=ORIGIN), GPS("/fix", at=ORIGIN))
    with pytest.raises(TypeError, match="same type"):
        robot.estimator(Start())
