"""A dive recorded in POSIM, a simulator that shares no code with undrift."""

import sys
from pathlib import Path

import numpy as np
import pytest

from undrift import sim

sys.path.insert(0, str(Path(__file__).parent.parent / "examples/rexrov"))
import dive
import rexrov


@pytest.fixture(scope="module", params=[True, False], ids=["magnetometer", "no compass"])
def dive_result(request):
    messages, truth = dive.load()
    return rexrov.rexrov(request.param).run(messages, rexrov.start), truth, request.param


def error(track, truth, begin, end):
    k = (track.t > begin) & (track.t < end)
    return track.position_w[k] - truth.position_w[truth.index(track.t[k])]


def test_with_gps(dive_result):
    track, truth, _ = dive_result
    assert np.linalg.norm(error(track, truth, 25, 50), axis=1).max() < 0.6


def test_under_water(dive_result):
    track, truth, magnetometer = dive_result
    e = error(track, truth, 60, 225)
    assert np.abs(e[:, 2]).max() < 0.1  # depth is measured
    limit = 1.5 if magnetometer else 7
    assert np.linalg.norm(e[:, :2], axis=1).max() < limit


def test_uncertainty_is_honest(dive_result):
    track, truth, _ = dive_result
    for t in range(30, 250, 10):
        e = track.estimates[np.searchsorted(track.t, t)]
        d = e.x.position_w() - truth.position_w[truth.index(e.t)]
        P_xx = sim.move_origin(e.x, e.P_xx, np.zeros(3))[1][6:8, 6:8]
        assert d[:2] @ np.linalg.solve(P_xx, d[:2]) < 16  # beyond that once in 3000 cases


def test_gps_after_surfacing(dive_result):
    track, truth, _ = dive_result
    assert np.linalg.norm(error(track, truth, 235, 250), axis=1).max() < 0.5


def test_equations_in_the_docs_are_up_to_date():
    path = Path(__file__).parent.parent / "docs/rexrov_equations.md"
    shown = rexrov.rexrov().explain(rexrov.start).markdown()
    assert path.read_text(encoding="utf-8") == shown, "save them again with explain(...).save(...)"
