"""The phone demo of tutorial 5, with a pretended phone."""

import json
import ssl
import sys
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

from undrift import IMU, Robot, Start

sys.path.insert(0, str(Path(__file__).parent.parent / "examples/phone"))
import pretend
import serve
from phone import Phone


def follow(pretended, phone, seconds):
    """Errors of the position in metres and of the orientation in degrees, ten times a second."""
    errors = []
    for t in np.arange(0, seconds, 0.1):
        phone.take(pretended.news(t, t + 0.1))
        state = phone.state()
        if "estimate" in state:
            i = np.searchsorted(pretended.t, state["t"])
            change = state["estimate"]["rotation"].T @ pretended.rotation[i]
            angle = np.arccos(np.clip((np.trace(change) - 1) / 2, -1, 1))
            position = state["estimate"]["position"] - pretended.position[i]
            errors.append([np.linalg.norm(position), np.degrees(angle)])
    return np.array(errors).T


@pytest.mark.parametrize("iphone", [False, True])
@pytest.mark.parametrize("alpha_is_z", [False, True])
def test_on_a_table_with_every_kind_of_browser(iphone, alpha_is_z):
    phone = Phone()
    pretended = pretend.Pretended(pretend.table, 30.0, iphone=iphone, alpha_is_z=alpha_is_z)
    position, angle = follow(pretended, phone, 30.0)
    assert phone.sign == (-1 if iphone else 1)
    assert phone.axes == ("alpha is z" if alpha_is_z else "standard")
    assert position.max() < 0.4 and position[-1] < 0.1
    assert angle[80:].max() < 5


def test_a_walk_with_gps():
    phone = Phone()
    pretended = pretend.Pretended(pretend.walk, 80.0, gps=True, seed=1)
    position, angle = follow(pretended, phone, 80.0)
    # Not better than GPS, but it does not run away
    assert np.linalg.norm(pretended.position[-1]) > 40
    assert position.max() < 12
    assert np.median(angle) < 10


def on_stage(change=lambda picture: picture, off=(), size=0.15, seconds=26):
    """Errors in metres after each tenth of a second. The heading at the start is anything."""
    pretended = pretend.Pretended(pretend.stage, seconds + 1, iphone=True, seed=5)
    phone, times, errors, turn = Phone(), [], [], None
    phone.resize(size)  # it is 0.155 m wide
    for t in np.arange(0, seconds, 0.1):
        phone.take(pretended.news(t, t + 0.1), off)
        for taken, picture in pretended.pictures(t, t + 0.1):
            phone.look(taken, change(picture), off)
        state = phone.state()
        if "estimate" not in state:
            continue
        i = np.searchsorted(pretended.t, state["t"])
        if turn is None:
            D = state["estimate"]["rotation"] @ pretended.rotation[i].T
            a = np.arctan2(D[1, 0], D[0, 0])
            turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        error = state["estimate"]["position"] - turn @ pretended.position[i]
        times.append(state["t"])
        errors.append(np.linalg.norm(error))
    return np.array(times), np.array(errors), state


def sideways(picture):
    image = cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_GRAYSCALE)
    return cv2.imencode(".jpg", cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE))[1].tobytes()


@pytest.mark.parametrize("change", [lambda picture: picture, sideways])
def test_the_marker_keeps_the_position(change):
    t, errors, state = on_stage(change)
    looking = errors[(t > 5) & (t < 13)]
    assert np.median(looking) < 0.06 and looking.max() < 0.25
    assert errors[(t > 17) & (t < 19)].max() > 0.3  # looks away
    assert errors[t > 21].max() < 0.1  # sees it again
    assert state["marker"]["seen"]


def test_the_marker_can_be_switched_off():
    t, errors, state = on_stage(off=("Marker",), seconds=14)
    assert errors.max() > 0.3
    assert state["marker"]


def test_pictures_without_a_marker():
    phone, pretended = Phone(), pretend.Pretended(pretend.table, 3.0)
    phone.take(pretended.news(0, 2))
    grey = cv2.imencode(".jpg", np.full((90, 120), 90, np.uint8))[1].tobytes()
    for picture in (grey, b"not a picture"):
        for size in (None, 0.1):
            phone.resize(size)
            phone.look(1.5, picture)
    assert phone.state()["marker"] is None


def test_coarse_fixes_are_not_used():
    phone, pretended = Phone(), pretend.Pretended(pretend.table, 6.0)
    news = pretended.news(0, 3) | {"gps": [[2.0, 48.1, 11.5, 500.0, 35.0, 20.0, None, None]]}
    phone.take(news)
    assert phone.state()["coarse"] and phone.state()["fix"] is None


def test_it_starts_again_after_a_sleep_and_for_another_phone():
    phone, pretended = Phone(), pretend.Pretended(pretend.table, 30.0)
    follow(pretended, phone, 10.0)
    assert phone.state()["estimate"]["position"][0] > 0.2
    phone.take(pretended.news(14, 15))
    assert np.linalg.norm(phone.state()["estimate"]["position"]) < 0.05
    phone.take(pretended.news(0, 1) | {"session": "another"})
    assert phone.state()["t"] < 1


def test_the_pages():
    demo = serve.Demo()
    link, viewer = serve.start(demo, address="127.0.0.1", port=8543, viewer_port=8865)
    trusting = ssl._create_unverified_context()

    def ask(url, message=None, **headers):
        plain = message is None or isinstance(message, bytes)
        body = message if plain else json.dumps(message).encode()
        tls = trusting if url.startswith("https") else None
        request = urllib.request.Request(url, body, headers)
        with urllib.request.urlopen(request, timeout=5, context=tls) as answer:
            return answer.read()

    assert b"devicemotion" in ask(link) and link.encode() in ask(viewer)
    assert b"drawn" in ask(viewer + "/scene.js")
    pretended = pretend.Pretended(pretend.table, 5.0)
    ask(link, pretended.news(0, 2))
    state = json.loads(ask(viewer, {"off": ["GPS"]}))
    assert state["still"] and np.shape(state["estimate"]["rotation"]) == (3, 3)
    assert demo.off == ("GPS",)
    assert "estimate" not in json.loads(ask(viewer, {"off": [], "again": True}))
    assert b"<path" in ask(viewer + "/marker")
    ask(viewer + "/marker", {"size": 0.12})
    ask(link + "/camera", b"no picture", **{"X-Time": "1.5", "X-Session": "pretended"})
    assert json.loads(ask(viewer, {"off": []}))["shown"]
    for wrong in (link[:-1], link.rsplit("/", 1)[0] + "/"):
        with pytest.raises(urllib.error.HTTPError):
            ask(wrong, {})


def test_a_start_that_is_not_level():
    start = Start(roll_deg=20, pitch_deg=-30, yaw_deg=40)
    x = Robot(IMU("/imu", at=(0, 0, 0))).estimator(start).x
    pitch = np.degrees(-np.arcsin(x.rotation[2, 0]))
    roll = np.degrees(np.arctan2(x.rotation[2, 1], x.rotation[2, 2]))
    np.testing.assert_allclose([roll, pitch, np.degrees(x.yaw)], [20, -30, 40])
