import numpy as np
import pytest

from undrift.state import State, rotation_from_rpy, so3_exp, so3_log, turn_jacobian

LAYOUT = {"C_wb": slice(0, 3), "velocity_w": slice(3, 6), "position_w": slice(6, 9)}


def random_state(rng):
    return State(so3_exp(rng.normal(size=3)), rng.normal(size=6), LAYOUT)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 1e-7, 1e-3, 1.0, 3.0, np.pi - 1e-6])
def test_log_inverts_exp(angle):
    rng = np.random.default_rng(0)
    for _ in range(20):
        axis = rng.normal(size=3)
        w = angle * axis / np.linalg.norm(axis)
        np.testing.assert_allclose(so3_log(so3_exp(w)), w, atol=1e-8)


@pytest.mark.parametrize("angle", [0.0, 1e-9, 9.9e-4, 1.1e-3, 1.0, 3.0])
def test_turn_jacobian_matches_numeric(angle):
    axis = np.random.default_rng(0).normal(size=(5, 3))
    w = angle * axis / np.linalg.norm(axis, axis=1)[:, None]
    for one, J in zip(w, turn_jacobian(w), strict=True):
        steps = 1e-5 * np.eye(3)
        turns = [so3_log(so3_exp(one + d) @ so3_exp(one - d).T) / 2e-5 for d in steps]
        np.testing.assert_allclose(J, np.transpose(turns), atol=1e-8)
        np.testing.assert_allclose(turn_jacobian(one), J, atol=1e-14)


def test_plus_and_minus_are_inverse():
    rng = np.random.default_rng(1)
    for _ in range(50):
        x, y, d = random_state(rng), random_state(rng), rng.normal(size=9) * 0.5
        np.testing.assert_allclose(x.plus(d).minus(x), d, atol=1e-10)
        back = x.plus(y.minus(x))
        np.testing.assert_allclose(back.C_wb, y.C_wb, atol=1e-10)
        np.testing.assert_allclose(back.vector, y.vector, atol=1e-10)


def test_a_velocity_seen_from_the_robot_changes_exactly_as_asked_for():
    # However far the robot is turned. Otherwise a DVL reading would not lead to the velocity it
    # has measured, and the next one would look like an outlier.
    rng = np.random.default_rng(2)
    for _ in range(50):
        x, d = random_state(rng), rng.normal(size=9)
        y = x.plus(d)
        wanted = x.C_wb.T @ (x["velocity_w"] + d[3:6])
        np.testing.assert_allclose(y.C_wb.T @ y["velocity_w"], wanted, atol=1e-10)


def test_rpy_axes():
    # Yaw 90 degrees turns forward into north, positive pitch points the nose down.
    np.testing.assert_allclose(rotation_from_rpy(0, 0, np.pi / 2)[:, 0], [0, 1, 0], atol=1e-12)
    assert rotation_from_rpy(0, 0.1, 0)[2, 0] < 0
