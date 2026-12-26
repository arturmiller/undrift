"""Formulas and derivatives read from the code of sensors."""

import numpy as np
import pytest
from test_sensors import SENSORS, busy_state

from undrift import DVL, Compass, FlatGround, Magnetometer, Vector, sensor, symbolic

BEACON = np.array([20.0, 40.0, -15.0])
ALL = [
    *SENSORS,
    Magnetometer("/mag", at=(0, 0, 0), rpy_deg=(10, 20, 30), field=(1, 18, -46), bias=0.05),
    Compass("/compass", bias_deg=3),
]


def distance(x):
    return np.linalg.norm(x.position_at((0, 0, 0.3)) - BEACON)


def distance_by_hand(x):
    d = x.position - BEACON
    return np.sqrt(d[0] ** 2 + d[1] ** 2 + d @ d - d[0] * d[0] - d[1] * d[1])


def bearing(x):
    d = x.rotation.T @ (BEACON - x.position)
    return np.arctan2(d[1], d[0])


def speed_through_water(x):
    current = np.array([0.1, -0.2, 0.0])
    return (x.rotation.T @ (x.velocity - current))[:2]


def several(x):
    a, b, c = x.position
    return np.array([np.sin(a) * np.exp(-0.1 * b), c / (2 + b**2), np.cos(x.yaw)])


def turning(x):
    return np.cross(x.angular_velocity, [0.3, 0.1, 0.2]) * 2 - x.velocity_at((1, 2, 3)) / 4


def pieces(x):
    return np.concatenate([x.position[:2], x.velocity_at((0, 0, 0))[[2]], [x.rotation[0, 1]]])


FUNCTIONS = {distance: 1, distance_by_hand: 1, bearing: 1, speed_through_water: 2, several: 3,
             turning: 3, pieces: 4}  # fmt: skip


@pytest.mark.parametrize("without_imu", [False, True])
@pytest.mark.parametrize("s", ALL, ids=lambda s: f"{type(s).__name__}{s.topic}")
def test_built_in_sensors(s, without_imu):
    others = [] if isinstance(s, FlatGround) else [FlatGround()]
    x = busy_state(*others, s) if without_imu else busy_state()
    H = symbolic.jacobian(s, x)
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda f: f.__name__)
def test_own_functions(function):
    s = sensor(dim=FUNCTIONS[function], noise=1.0)(function)("/own")
    x = busy_state()
    H = symbolic.jacobian(s, x)
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


def test_errors_in_the_state():
    @sensor(dim=1, noise=1.0, scale=Vector(1, start=0.1), offset=Vector(1, start=1.0))
    def depth(x, scale, offset):
        return -x.position[2] * (1 + scale[0]) + offset[0]

    s = depth("/depth")
    x = busy_state(FlatGround(), s)
    H = symbolic.jacobian(s, x)
    assert np.count_nonzero(H) > 2
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


def test_dvl_does_not_see_a_turn():
    # Numeric derivatives leave about 1e-10 here, which is not the same as zero.
    H = symbolic.jacobian(DVL("/dvl", at=(1, 2, 3), rpy_deg=(10, 20, 30)), busy_state())
    assert np.all(H[:, 0:3] == 0)


def decides(x):
    return x.position[2] if x.position[2] > 0 else 0.0


def other_library(x):
    import math

    return math.sqrt(x.position[0] ** 2 + 1)


def loops(x):
    total = np.zeros(3)
    for i in range(3):
        total[i] = x.position[i]
    return total[0]


def rounds(x):
    return np.abs(x.position[0])


@pytest.mark.parametrize("function", [decides, other_library, loops, rounds])
def test_what_cannot_be_recorded_still_works(function):
    s = sensor(dim=1, noise=1.0)(function)("/own")
    x = busy_state()
    assert symbolic.jacobian(s, x) is None
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x))


def test_new_mounting_position_is_noticed():
    s = DVL("/dvl", at=(0, 0, 0))
    x = busy_state()
    x.vector[:] = 0  # it stands still, so the measurement itself does not tell
    x.gyro = np.zeros(3)
    before = s.jacobian(x)
    s.mount((1, 0, 0), np.diag([1.0, -1.0, -1.0]))
    assert not np.allclose(before, s.jacobian(x))
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)


def test_moving_target_is_noticed():
    target = np.array([1.0, 2.0, 3.0])

    @sensor(dim=1, noise=1.0)
    def to_target(x):
        return np.linalg.norm(x.position - target)

    s, x = to_target("/target"), busy_state()
    s.jacobian(x)
    target = np.array([-5.0, 0.0, 1.0])
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)
    target[0] = 9.0  # and changed in place
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)


def test_hidden_change_is_not_used():
    # The function reads something the record cannot know about.
    hidden = {"offset": 0.0}

    @sensor(dim=1, noise=1.0)
    def tricky(x):
        return x.position[0] * (1.0 + hidden["offset"])

    s, x = tricky("/tricky"), busy_state()
    assert symbolic.jacobian(s, x) is not None
    hidden["offset"] = 1.0
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)
