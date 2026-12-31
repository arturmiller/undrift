"""The inspection tool of tutorial 8 in its pipeline."""

import sys
from pathlib import Path

import numpy as np
import pytest

from undrift import Message, sim

sys.path.append(str(Path(__file__).parent.parent / "examples"))
from pig import PIPE_RADIUS, InsidePipe, measure, pig, wheel  # noqa: E402

STEP = 20  # samples of the truth, so 100 per second


@pytest.fixture(scope="module")
def truth():
    return sim.pipeline_run(300)


def rolled(truth, angle_deg, hinge=(0.16, 0.08), rod=0.2):
    """The way of a wheel on the wall, from the shape of the pipe and not from its formula.

    The rod swings out until the wheel touches. How far that is depends on the bend and on
    how the tool hangs in the pipe.
    """
    middle = truth.position_w[::STEP]  # of the pipe, where base_link was
    C_wb = truth.C_wb[::STEP]
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(middle, axis=0), axis=1))]
    along = np.gradient(middle, way, axis=0)

    def at(values, s):
        return np.column_stack([np.interp(s, way, v) for v in values.T])

    angle = np.radians(angle_deg)
    outwards = np.array([0, np.sin(angle), np.cos(angle)])
    low, high = np.zeros(len(way)), np.full(len(way), np.pi / 2)
    for _ in range(40):
        lean = (low + high) / 2
        wheel_b = np.array([hinge[0], 0, 0]) - rod * np.outer(np.cos(lean), [1, 0, 0])
        wheel_b = wheel_b + np.outer(hinge[1] + rod * np.sin(lean), outwards)
        wheel_w = middle + np.einsum("nij,nj->ni", C_wb, wheel_b)
        s = way.copy()
        for _ in range(4):  # the nearest place on the middle line
            s += np.sum((wheel_w - at(middle, s)) * at(along, s), axis=1)
        inside = np.linalg.norm(wheel_w - at(middle, s), axis=1) < PIPE_RADIUS
        low, high = np.where(inside, lean, low), np.where(inside, high, lean)
    steps = np.sum(np.diff(wheel_w, axis=0) * (along[1:] + along[:-1]) / 2, axis=1)
    return truth.t[::STEP], np.r_[0, np.cumsum(steps)]


def test_the_run(truth):
    whole = sim.pipeline_run()
    speed = np.linalg.norm(whole.velocity_w, axis=1)
    assert 1.0 <= speed.min() < 1.1 and 4.9 < speed.max() <= 5.0
    assert np.sum(speed) / sim.RATE == pytest.approx(1000, abs=0.1)
    along = whole.velocity_w / speed[:, None]
    nose = whole.C_wb[:, :, 0]
    below = np.degrees(along[:, 2] - nose[:, 2])
    level = np.abs(along[:, 2]) < 1e-3
    assert 0.45 < below[level].min() < 0.55 and 1.45 < below[level].max() < 1.55
    # once around every 100 m
    k = np.searchsorted(np.cumsum(speed) / sim.RATE, [20, 45, 70, 120])
    np.testing.assert_allclose(
        whole.C_wb[k[0]].T @ along[k[0]], whole.C_wb[k[3]].T @ along[k[3]], atol=1e-3
    )
    assert whole.C_wb[k[1], 2, 2] == pytest.approx(np.cos(2 * np.pi * 0.45), abs=0.01)


def test_the_outer_wheel_goes_a_longer_way():
    """In a bend by an angle, it is longer by this angle times the radius of the pipe."""
    bend = ((10, 90, 0, 2.0),)
    truth = sim.pipeline_run(20, turn_every=np.inf, sag_deg=0, wobble_deg=0, bends=bend)
    for angle in (0, 90, -90):  # up, left which is inside, right which is outside
        t, way = rolled(truth, angle)
        extra = -np.sin(np.radians(angle)) * np.pi / 2 * PIPE_RADIUS
        assert way[-1] == pytest.approx(20 + extra, abs=0.03)


def test_formula_of_the_wheels(truth):
    for angle in (0, 120, 240):
        t, way = rolled(truth, angle)
        speeds = [truth.state(s).velocity_b(wheel(angle))[0] for s in t]
        expected = np.r_[0, np.cumsum(np.add(speeds[1:], speeds[:-1]) / 2 * np.diff(t))]
        assert np.abs(way - expected).max() < 0.1


@pytest.mark.parametrize("real_wheels", [False, True])
def test_smoother(truth, real_wheels):
    messages, start = measure(truth)
    if real_wheels:
        messages = [m for m in messages if "odometer" not in m.topic]
        rng = np.random.default_rng(0)
        for i in range(3):
            t, way = rolled(truth, 120 * i)
            ticks = np.floor(way * (1 + rng.normal() * 0.005) / 0.002) * 0.002  # every 2 mm
            messages += [
                Message(
                    (t[k] + t[k + 5]) / 2, f"/odometer{i + 1}", [(ticks[k + 5] - ticks[k]) / 0.05]
                )
                for k in range(0, len(t) - 5, 5)
            ]
        messages.sort(key=lambda m: m.t)
    track = pig().smooth(messages, start)
    error = sim.position_error(track, truth)
    assert error.max() < 0.4
    assert sim.consistency(track, truth, np.arange(5, 95, 5)) < 1.5
    x = track.estimates[0].x
    np.testing.assert_allclose(np.degrees(x["inside_pipe sag"]), 1.0, atol=0.1)
    np.testing.assert_allclose(np.degrees(x["inside_pipe wobble"]), [0, 0.5], atol=0.1)


def test_derivatives(truth):
    x = pig().estimator(measure(truth)[1]).x
    x = x.plus(np.random.default_rng(0).normal(size=x.dim) * 0.1)
    for sensor in pig().sensors.values():
        np.testing.assert_allclose(sensor.jacobian(x), sensor.numeric_jacobian(x), atol=1e-6)
    assert isinstance(pig().sensors["inside_pipe"], InsidePipe)
