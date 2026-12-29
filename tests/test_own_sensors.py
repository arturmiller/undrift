"""What the formula of a sensor gets, and which mistakes are noticed."""

import pickle

import numpy as np
import pytest
from test_parts import state
from test_robots import FRONT
from test_sensors import sensor_with

from undrift import (  # fmt: skip
    DVL,
    GPS,
    IMU,
    Depth,
    FlatGround,
    MissingMountError,
    NoSideSlip,
    Robot,
    Sensor,
    Start,
    Vector,
    sim,
    so3_exp,
    symbolic,
)

ORIGIN = (0, 0, 0)


class Distance(Sensor):
    """Distance to a beacon."""

    dim = 1
    noise = 0.1
    offset = Vector(1, drift=1e-3)
    wind = Vector(1, lasts=60)

    @staticmethod
    def h(x, at, offset, wind, place=ORIGIN, sound=1.0):
        return sound * np.linalg.norm(x.position_w(at) - place) + offset + wind


def test_position_orientation_and_settings():
    class Ahead(Sensor):
        dim = 3
        noise = 0.1

        @staticmethod
        def h(x, C_bs, at, gain=2.0):
            return gain * (C_bs.T @ x.C_wb.T @ (x.position_w(at) - 1.0))

    s = Ahead("/ahead", at=(1, 2, 3), rpy_deg=(0, 0, 90), gain=3.0)
    x = state(IMU(FRONT, at=ORIGIN))
    np.testing.assert_allclose(s.expected(x), 3 * np.array([1, -0, 2]), atol=1e-12)
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-6)
    s.mount((0, 0, 0), np.eye(3))  # as from TF
    np.testing.assert_allclose(s.expected(x), [-3, -3, -3], atol=1e-12)


def test_one_class_for_several_places():
    robot = Robot(IMU(FRONT, at=ORIGIN))
    for topic, place in (("/a", (3, 4, 0)), ("/b", [0, 0, 7])):
        robot.add(Distance(topic, at=ORIGIN, place=place))
    x = robot.estimator(Start()).x
    assert [float(s.expected(x)[0]) for s in robot.sensors.values()] == [5, 7]
    assert "place" in str(robot.explain())


def test_errors_are_switched_on_when_the_sensor_is_made():
    s = Distance("/a", at=ORIGIN, offset=0.5)
    robot = Robot(IMU(FRONT, at=ORIGIN), s)
    estimator = robot.estimator(Start())
    assert "/a offset" in estimator.layout and "/a wind" not in estimator.layout
    assert s.offset.drift == pytest.approx(1e-3)  # as declared
    s = Distance("/a", at=ORIGIN, wind=2.0)
    assert s.wind.lasts == 60 and s.wind.drift == pytest.approx(2 * np.sqrt(2 / 60))
    s = Distance("/a", at=ORIGIN, offset=Vector(1, start=0.5, drift=0.1))
    assert s.offset.drift == 0.1
    with pytest.raises(ValueError, match="has 1 values, not 3"):
        Distance("/a", at=ORIGIN, offset=Vector(3, start=0.5))


def test_the_tilt_of_a_dvl_is_found():
    truth, tilt = sim.auv_dive(90), np.array([0.0, 0.04, -0.06])

    def robot(**options):
        return Robot(
            IMU(FRONT, at=(0.4, 0.0, 0.0)),
            GPS("/fix", at=(0, 0, 0.3), noise=0.1),
            DVL("/dvl", at=(0, 0, -0.2), rpy_deg=(180, 0, 0), **options),
        )

    messages = sim.with_fault(
        sim.record(robot(), truth, {"/fix": 1, "/dvl": 5}),
        "/dvl",
        lambda t, z, _: so3_exp(tilt) @ z,
    )
    start = sim.uncertain_start(truth)
    last = robot(tilt=0.05).run(messages, start).estimates[-1]
    error = last.x["/dvl tilt"] - tilt
    # Around the way forward it is hard to see, but the filter knows that
    P_xx = last.P_xx[last.x.layout["/dvl tilt"], last.x.layout["/dvl tilt"]]
    assert error @ np.linalg.solve(P_xx, error) < 11.3  # 99 percent
    assert np.abs(error[1:]).max() < 0.025


def test_knowledge_needs_no_topic():
    class StaysLow(Sensor):
        dim = 1
        noise = 0.1
        every = 0.2

        @staticmethod
        def h(x):
            return x.position_w()[2:]

    s = StaysLow()
    assert (s.topic, s.every, list(s.value)) == ("stays_low", 0.2, [0])
    assert StaysLow(every=1.0, noise=2.0).every == 1.0
    assert NoSideSlip(at=ORIGIN).topic == "no_side_slip" and FlatGround().topic == "flat_ground"
    x = Robot(IMU(FRONT, at=ORIGIN), s)
    messages = sim.record(x, sim.rover_drive(2), {})
    end = x.run(messages, Start()).estimates[-1]
    assert np.sqrt(end.P_xx[8, 8]) < 0.1  # the height is known although no message told it


def test_built_in_ones_are_ordinary_classes():
    for s in (DVL("/dvl", at=(1, 2, 3)), Depth("/depth", at=(1, 2, 3))):
        np.testing.assert_array_equal(pickle.loads(pickle.dumps(s)).at, s.at)
    assert "sea floor" in DVL.__doc__


def test_mistakes_when_a_sensor_is_made():
    with pytest.raises(TypeError, match="DVL has no option 'tlit'"):
        DVL("/dvl", at=ORIGIN, tlit=0.1)
    with pytest.raises(TypeError, match="needs the topic"):
        DVL(at=ORIGIN)
    with pytest.raises(TypeError, match="'rpy_deg' has no effect"):
        Depth("/depth", at=ORIGIN, rpy_deg=(180, 0, 0))
    with pytest.raises(TypeError, match="'at' has no effect"):
        FlatGround(at=ORIGIN)
    with pytest.raises(MissingMountError):
        Robot(Distance("/a"))


def bad_name(x, offst):
    return x.position_w()[:1] + offst


def no_vector(x, offset):
    return x.position_w()[:1] + offset


def in_the_header(x, offset=Vector(1, start=1.0)):  # noqa: B008
    return x.position_w()[:1] + offset


def twice(x, offset=1.0):
    return x.position_w()[:1] + offset


def taken(x, noise=1.0):
    return x.position_w()[:1] + noise


def any_name(x, **offset):
    return x.position_w()[:1]


OFFSET = {"offset": Vector(1, start=1.0)}


@pytest.mark.parametrize(
    "function, errors, message",
    [
        (bad_name, OFFSET, "bad_name: 'offset' is declared but not an argument of h"),
        (no_vector, {}, r"what is 'offset'\?.*add offset = Vector"),
        (in_the_header, {}, "say what 'offset' is only once"),
        (twice, OFFSET, "say what 'offset' is only once"),
        (twice, {"offset": 2.0}, "say what 'offset' is only once"),
        (taken, {}, "'noise' already means something else"),
        (any_name, {}, "arguments with names"),
    ],
)
def test_mistakes_when_a_sensor_is_defined(function, errors, message):
    with pytest.raises(TypeError, match=message):
        sensor_with(function, **errors)


def test_a_missing_staticmethod_is_noticed():
    message = "Height: h gets the state x, but not self. Write @staticmethod"
    with pytest.raises(TypeError, match=message):

        class Height(Sensor):
            def h(self, x):
                return x.position_w()[2]

    with pytest.raises(TypeError, match=message):

        class Height(Sensor):  # noqa: F811
            def h(x):
                return x.position_w()[2]

    with pytest.raises(TypeError, match=message):

        class Height(Sensor):  # noqa: F811
            @staticmethod
            def h(self, x):
                return x.position_w()[2]


def test_what_a_class_has_to_say():
    class Height(Sensor):
        """Only a name."""

    with pytest.raises(TypeError, match=r"Height has no formula. Add a @staticmethod h\(x\)"):
        Height("/height")
    with pytest.raises(TypeError, match="how many values"):
        sensor_with(no_offset, dim=0)("/height")
    without_noise = sensor_with(no_offset, noise=None)
    with pytest.raises(TypeError, match="how large is its noise"):
        without_noise("/height")
    assert without_noise("/height", noise=0.5).R == 0.25


def no_offset(x):
    return x.position_w()[2]


def test_the_formula_works_without_a_sensor():
    x = state(IMU(FRONT, at=ORIGIN))
    np.testing.assert_array_equal(GPS.h(x, np.array([1, 2, 3]), 0.5), [1.5, 2.5, 3.5])


def test_a_sensor_can_be_derived_from_another():
    class CurrentDVL(DVL):
        """Its own error, and the errors that it inherits."""

        current = Vector(3, lasts=600)

        @staticmethod
        def h(x, at, C_bs, tilt, scale, bias, current):
            return DVL.h(x, at, C_bs, tilt, scale, bias) - C_bs.T @ x.C_wb.T @ current

    class BiasedDepth(Depth):
        """The same formula, and something added to its result."""

        bias = Vector(1, start=1.0)

        def expected(self, x):
            return super().expected(x) + x[self.bias]

    own, depth = (
        CurrentDVL("/dvl", at=(1, 2, 3), scale=0.1, current=0.3),
        BiasedDepth("/d", at=ORIGIN),
    )
    x = state(IMU(FRONT, at=ORIGIN), own, depth)
    assert list(x.layout)[-3:] == ["/dvl scale", "/dvl current", "/d bias"]
    x = x.plus(np.random.default_rng(0).normal(size=x.dim))
    for s in (own, depth):
        assert symbolic.jacobian(s, x) is not None
        np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)
