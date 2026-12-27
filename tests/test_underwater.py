"""The vehicle of tutorial 4, and the page that steers it."""

import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "examples/underwater"))
import cockpit
import play


def dive(off=lambda t: (), seconds=60):
    """Errors in metres after each second."""
    vehicle, estimator = play.Vehicle(play.auv, seed=0), play.auv.estimator(play.start)
    errors, wanted = [], dict.fromkeys(play.FASTEST, 0)
    for k in range(round(seconds / play.STEP)):
        t = k * play.STEP
        wanted.update(forward=1, turn=int(6 < t < 9), up=-int(t > 9))
        for message in vehicle.step(wanted, off(t)):
            estimator.process(message)
        if k % 100 == 99:
            errors.append(np.linalg.norm(estimator.x.position_w() - vehicle.true.position_w()))
    assert vehicle.position_w[2] > play.SEABED
    return np.array(errors)


def test_the_estimate_finds_the_vehicle():
    assert dive()[10:].max() < 1.0


def test_without_the_dvl_it_drifts_and_recovers():
    errors = dive(lambda t: ("/dvl",) if 18 < t < 45 else ())
    assert errors[44] > 2.0
    assert errors[55] < 0.5 * errors[44]


def test_the_page():
    pilot = cockpit.Cockpit(port=8765)
    pilot.show(t=np.float64(1.5), gps=np.True_, true=cockpit.pose(np.zeros(3), np.eye(3)))

    def ask(keys, off=()):
        body = json.dumps({"keys": keys, "off": off}).encode()
        with urllib.request.urlopen(pilot.address, body, timeout=5) as answer:
            return json.load(answer)

    with urllib.request.urlopen(pilot.address, timeout=5) as page:
        assert b"undrift" in page.read()
    assert ask(["w", "arrowdown", "x"], ["DVL"])["true"]["position"] == [0, 0, 0]
    assert pilot.wanted() == {"forward": 1, "left": 0, "up": -1, "turn": 0}
    assert pilot.off() == {"DVL"}
    pilot._heard -= 1  # the page was closed
    assert not any(pilot.wanted().values())
    pilot.server.shutdown()
