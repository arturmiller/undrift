"""A dive recorded in POSIM, a simulator that shares no code with undrift."""

import sys
from pathlib import Path

import numpy as np
import pytest

from undrift import sim

sys.path.insert(0, str(Path(__file__).parent.parent / "examples/rexrov"))
import dive
import rexrov


@pytest.fixture(scope="module")
def track_and_truth():
    messages, truth = dive.load()
    return rexrov.rexrov.run(messages, rexrov.start), truth


def error(track, truth, begin, end):
    k = (track.t > begin) & (track.t < end)
    return track.position[k] - truth.position[truth.index(track.t[k])]


def test_with_gps(track_and_truth):
    assert np.linalg.norm(error(*track_and_truth, 25, 50), axis=1).max() < 0.5


def test_under_water(track_and_truth):
    e = error(*track_and_truth, 60, 225)
    assert np.abs(e[:, 2]).max() < 0.1  # depth is measured
    assert np.linalg.norm(e[:, :2], axis=1).max() < 7  # a wrong heading, and no compass


def test_uncertainty_is_honest(track_and_truth):
    track, truth = track_and_truth
    for t in range(30, 250, 10):
        e = track.estimates[np.searchsorted(track.t, t)]
        d = e.x.position - truth.position[truth.index(e.t)]
        P = sim.move_origin(e.x, e.P, np.zeros(3))[1][6:8, 6:8]
        assert d[:2] @ np.linalg.solve(P, d[:2]) < 16  # beyond that once in 3000 cases


def test_gps_after_surfacing(track_and_truth):
    assert np.linalg.norm(error(*track_and_truth, 235, 250), axis=1).max() < 0.5
