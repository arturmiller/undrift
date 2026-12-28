"""Formulas and derivatives read from the code of sensors."""

import numpy as np
import pytest
from test_sensors import SENSORS, busy_state, sensor_with

from undrift import DVL, Compass, FlatGround, Magnetometer, Sensor, Vector, symbolic

BEACON = np.array([20.0, 40.0, -15.0])
ALL = [
    *SENSORS,
    Magnetometer("/mag", at=(0, 0, 0), rpy_deg=(10, 20, 30), field=(1, 18, -46), bias=0.05),
    Compass("/compass", bias_deg=3),
]


def distance(x):
    return np.linalg.norm(x.position_w((0, 0, 0.3)) - BEACON)


def distance_by_hand(x):
    d = x.position_w() - BEACON
    return np.sqrt(d[0] ** 2 + d[1] ** 2 + d @ d - d[0] * d[0] - d[1] * d[1])


def bearing(x):
    d = x.C_wb.T @ (BEACON - x.position_w())
    return np.arctan2(d[1], d[0])


def speed_through_water(x):
    current = np.array([0.1, -0.2, 0.0])
    return (x.C_wb.T @ (x.velocity_w() - current))[:2]


def several(x):
    a, b, c = x.position_w()
    return np.array([np.sin(a) * np.exp(-0.1 * b), c / (2 + b**2), np.cos(x.yaw)])


def turning(x):
    return np.cross(x.angular_velocity_b, [0.3, 0.1, 0.2]) * 2 - x.velocity_b((1, 2, 3)) / 4


def pieces(x):
    return np.concatenate([x.position_w()[:2], x.velocity_b((0, 0, 0))[[2]], [x.C_wb[0, 1]]])


def bends(x):
    p, v = x.position_w(), x.velocity_w()
    a, b, c = p
    return np.concatenate([
        np.clip(p, -0.2, 0.3), np.clip(v, None, 0.1), np.maximum(v, a), np.minimum(b, v),
        np.where(p > 0, v, 1.0), np.where(a > b, v, c), np.abs(v - 1),
        [abs(b), np.tanh(3 * a), np.mean(p), np.mean(v[:2]), np.sum((p > 0) * v)],
    ])  # fmt: skip


def chosen(x):
    a, b, c = x.position_w()
    inside = (a > -1) & (b < 3) | ~(c >= 0.5)
    return np.array([np.where(inside, a * b, c), np.where(a > 9, np.sqrt(a - 9), b), inside * c])


FUNCTIONS = {distance: 1, distance_by_hand: 1, bearing: 1, speed_through_water: 2, several: 3,
             turning: 3, pieces: 4, bends: 26, chosen: 3}  # fmt: skip


@pytest.mark.parametrize("without_imu", [False, True])
@pytest.mark.parametrize("s", ALL, ids=lambda s: f"{type(s).__name__}{s.topic}")
def test_built_in_sensors(s, without_imu):
    others = [] if isinstance(s, FlatGround) else [FlatGround()]
    x = busy_state(*others, s) if without_imu else busy_state()
    H = symbolic.jacobian(s, x)
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


@pytest.mark.parametrize("function", FUNCTIONS, ids=lambda f: f.__name__)
def test_own_functions(function):
    s = sensor_with(function, dim=FUNCTIONS[function])("/own")
    x = busy_state()
    H = symbolic.jacobian(s, x)
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


def test_errors_in_the_state():
    class Depth(Sensor):
        dim = 1
        noise = 1.0
        scale = Vector(1, start=0.1)
        offset = Vector(1, start=1.0)

        @staticmethod
        def h(x, scale, offset):
            return -x.position_w()[2] * (1 + scale[0]) + offset[0]

    s = Depth("/depth")
    x = busy_state(FlatGround(), s)
    H = symbolic.jacobian(s, x)
    assert np.count_nonzero(H) > 2
    np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=1e-7)


def test_dvl_does_not_see_a_turn():
    # Numeric derivatives leave about 1e-10 here, which is not the same as zero.
    H = symbolic.jacobian(DVL("/dvl", at=(1, 2, 3), rpy_deg=(10, 20, 30)), busy_state())
    assert np.all(H[:, 0:3] == 0)


def two_sides(x):
    z = x.position_w()[2]
    return np.exp(0.1 * z) if z < 0 else 1 + 0.2 * z + x.velocity_w()[0]


def several_conditions(x):
    a, b, c = x.position_w()
    if a > 0 and b < 0 or not c >= 0.3:
        return a * b
    elif 0.1 < a < 0.5:
        return max(a, c)
    return min(abs(b), c)


def root(x):
    """Newton's method. The number of rounds depends on the state."""
    square = 1 + x.position_w() @ x.position_w()
    y = square
    while abs(y * y - square) > 1e-9:
        y = (y + square / y) / 2
    return y


def stops_early(x):
    """Kepler's equation."""
    E = x.position_w()[0]
    for _ in range(30):
        d = (E - 0.3 * np.sin(E) - x.position_w()[0]) / (1 - 0.3 * np.cos(E))
        E = E - d
        if abs(d) < 1e-10:
            break
    return E


def states(n):
    rng, x = np.random.default_rng(5), busy_state()
    return x.plus(rng.normal(size=(n, x.dim)) * 0.5)


@pytest.mark.parametrize("function", [two_sides, several_conditions, root, stops_early])
def test_decisions(function):
    s, many = sensor_with(function)("/own"), states(60)
    H = [symbolic.jacobian(s, many.pick(i)) for i in range(60)]  # exact, so none is None
    numeric = [s.numeric_jacobian(many.pick(i)) for i in range(60)]
    np.testing.assert_allclose(H, numeric, atol=1e-6)
    assert len(symbolic._records[s].programs) > 1


@pytest.mark.parametrize("function", [two_sides, several_conditions, root, stops_early])
def test_decisions_in_many_states_at_once(function, monkeypatch):
    s, many = sensor_with(function)("/own"), states(60)
    Z = [s.expected(many.pick(i)) for i in range(60)]
    numeric = [s.numeric_jacobian(many.pick(i)) for i in range(60)]
    s(many)
    calls, expected = [], type(s).expected
    monkeypatch.setattr(type(s), "expected", lambda self, x: calls.append(1) or expected(self, x))
    np.testing.assert_allclose(s(many), Z, atol=1e-9)
    assert len(calls) <= len(symbolic._records[s].programs)  # one for each group
    np.testing.assert_allclose(s.jacobian(many), numeric, atol=1e-6)


def halves(x):
    """Here each way returns a constant, so what is recorded has no derivative."""
    square = 1 + x.position_w() @ x.position_w()
    low, high = 0.0, 10.0
    while high - low > 1e-10:
        middle = (low + high) / 2
        if middle * middle > square:
            high = middle
        else:
            low = middle
    return low


def test_steps_do_not_hide_the_derivative():
    s, many = sensor_with(halves)("/own"), states(20)
    for i in range(20):
        x = many.pick(i)
        exact = x.position_w() / np.sqrt(1 + x.position_w() @ x.position_w())
        np.testing.assert_allclose(s.jacobian(x)[0, x.layout["position_w"]], exact, atol=1e-3)


def test_too_many_ways_are_left_to_the_numeric_derivative():
    def steps(x):
        total, n = 0.0, 0
        while n < x.position_w()[0]:
            total, n = total + x.position_w()[1], n + 1
        return total

    s, x = sensor_with(steps)("/own"), busy_state()
    seen = []
    for n in range(20):
        x.vector[x.layout["position_w"].start - 3] = n + 0.5
        seen.append(symbolic.jacobian(s, x) is not None)
        np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-6)
    assert seen == [True] * 16 + [False] * 4
    x.vector[x.layout["position_w"].start - 3] = 0.5  # what was recorded is still used
    assert symbolic.jacobian(s, x) is not None


def test_only_one_of_the_ways_cannot_be_recorded():
    import math

    class Half(Sensor):
        dim = 1
        noise = 1.0

        @staticmethod
        def h(x):
            return math.sqrt(x.position_w()[0]) if x.position_w()[0] > 0 else x.position_w()[1]

    s, many = Half("/half"), states(60)
    right = [many.pick(i).position_w()[0] > 0 for i in range(60)]
    assert any(right) and not all(right)
    exact = [symbolic.jacobian(s, many.pick(i)) is not None for i in range(60)]
    assert exact == [not r for r in right]
    numeric = [s.numeric_jacobian(many.pick(i)) for i in range(60)]
    np.testing.assert_allclose(s.jacobian(many), numeric, atol=1e-6)


def test_a_threshold_that_moves_is_noticed():
    level = np.array([0.0])

    class Above(Sensor):
        dim = 1
        noise = 1.0

        @staticmethod
        def h(x):
            return x.position_w()[2] if x.position_w()[2] > level[0] else 2 * x.position_w()[2]

    s, x = Above("/above"), busy_state()
    before = s.jacobian(x)
    level[0] = 1000.0 if x.position_w()[2] > 0 else -1000.0
    assert not np.allclose(s.jacobian(x), before)
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)


def other_library(x):
    import math

    return math.sqrt(x.position_w()[0] ** 2 + 1)


def loops(x):
    total = np.zeros(3)
    for i in range(3):
        total[i] = x.position_w()[i]
    return total[0]


def rounds(x):
    return np.round(x.position_w()[0], 3) + x.position_w()[1]


def counts(x):
    return sum(x.position_w()[0] for _ in range(int(abs(x.position_w()[2]) * 5) + 1))


@pytest.mark.parametrize("function", [other_library, loops, rounds, counts])
def test_what_cannot_be_recorded_still_works(function):
    s = sensor_with(function)("/own")
    x = busy_state()
    assert symbolic.jacobian(s, x) is None
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x))


def test_new_mounting_position_is_noticed():
    s = DVL("/dvl", at=(0, 0, 0))
    x = busy_state()
    x.vector[:] = 0  # it stands still, so the measurement itself does not tell
    x.gyro_b = np.zeros(3)
    before = s.jacobian(x)
    s.mount((1, 0, 0), np.diag([1.0, -1.0, -1.0]))
    assert not np.allclose(before, s.jacobian(x))
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)


def test_moving_target_is_noticed():
    target = np.array([1.0, 2.0, 3.0])

    class ToTarget(Sensor):
        dim = 1
        noise = 1.0

        @staticmethod
        def h(x):
            return np.linalg.norm(x.position_w() - target)

    s, x = ToTarget("/target"), busy_state()
    s.jacobian(x)
    target = np.array([-5.0, 0.0, 1.0])
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)
    target[0] = 9.0  # and changed in place
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)


def test_hidden_change_is_not_used():
    # The function reads something the record cannot know about.
    hidden = {"offset": 0.0}

    class Tricky(Sensor):
        dim = 1
        noise = 1.0

        @staticmethod
        def h(x):
            return x.position_w()[0] * (1.0 + hidden["offset"])

    s, x = Tricky("/tricky"), busy_state()
    assert symbolic.jacobian(s, x) is not None
    hidden["offset"] = 1.0
    np.testing.assert_allclose(s.jacobian(x), s.numeric_jacobian(x), atol=1e-7)
