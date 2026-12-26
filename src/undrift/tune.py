"""Finds the noise of the sensors from a recording. Needs no true position.

The usual way is to look at how well each reading is predicted from the one just
before. That judges the wrong thing: errors that build up slowly do not show, and
the filter ends up far too sure of itself. So here one sensor after the other is
withheld for a while, and the filter has to predict what it would have measured.
Good settings predict well and know how far they may be off.
"""

from __future__ import annotations

import copy
import logging
import multiprocessing
import os
from typing import NamedTuple

import numpy as np

from .sensors import GPS, Learned, NoSideSlip, fading
from .sensors.body_velocity import _BodyVelocity
from .watch import _seen_parts

WITHHELD, SHOWN = 30.0, 15.0  # seconds, in turn
SETTLE = 20.0  # seconds at the start that do not count
GAP = 5.0  # weight of a reading after a gap, which cannot be repeated
OTHERS = 0.1  # weight of the sensors that do not tell the position
TAIL = 10.0  # degrees of freedom, small if large errors are common
ENOUGH = 0.03  # improvement that is worth a change


def surprise(robot, messages, start, filter="ekf") -> float:
    """How badly the filter predicts sensors that it does not get. Smaller is better.

    It is the negative log-likelihood per value, without the constant.
    """
    estimator = robot.estimator(start, filter)
    topics = [t for t, s in robot.sensors.items() if not hasattr(s, "every")]
    position = [t for t in topics if _tells_position(robot.sensors[t], estimator.x)]
    others = [t for t in topics if t not in position]
    turns = position * 3 + others
    begin = messages[0].t + SETTLE
    scores = {t: [] for t in topics}  # (value, weight)
    judged, seen = {}, {}
    for m in messages:
        if m.topic in scores and estimator.t is not None:
            block, t = divmod(m.t - begin, WITHHELD + SHOWN)
            withheld = block >= 0 and t > SHOWN and turns[int(block) % len(turns)] == m.topic
            # The first reading after a natural gap is as good a test.
            after_gap = block >= 0 and m.t - seen.get(m.topic, np.inf) > 10
            if (withheld or after_gap) and m.t - judged.get(m.topic, -np.inf) >= 1:
                value = _surprise(estimator, robot.sensors[m.topic], m)
                if value is not None:
                    judged[m.topic] = m.t
                    scores[m.topic].append((value, GAP if after_gap else 1.0))
            seen[m.topic] = m.t
            if withheld:
                continue
        estimator.process(m)
    means = {t: _mean(s) for t, s in scores.items() if s}
    parts = [[means[t] for t in group if t in means] for group in (position, others)]
    if not any(parts):
        raise ValueError("The recording is too short to judge the settings.")
    if not all(parts):
        return float(np.mean(parts[0] or parts[1]))
    return float(np.mean(parts[0]) + OTHERS * np.mean(parts[1]))


def _mean(scores):
    values, weights = np.transpose(scores)
    return np.average(values, weights=weights)


def _tells_position(sensor, x) -> bool:
    return "position" in _seen_parts(x, sensor.numeric_jacobian(x))


def _surprise(estimator, sensor, message):
    reading = sensor.read(message.value, message.covariance)
    if reading is None:
        return None
    z, R = reading
    expected = estimator.filter.expect(estimator.x, estimator.P, sensor)
    S, error = expected.spread + R, z - expected.z
    d, n = float(error @ np.linalg.solve(S, error)), len(z)
    # A Student distribution: large errors happen, and a single one must not decide.
    return ((TAIL + n) * np.log1p(d / TAIL) + np.linalg.slogdet(S)[1]) / n


class Knob(NamedTuple):
    """One setting that can be turned, by a factor."""

    topic: str
    name: str

    def turn(self, robot, factor):
        """A robot with this setting multiplied by ``factor``."""
        robot, part = _copy(robot, self.topic)
        if self.name in ("gyro_noise", "accel_noise"):
            part.noise = part.noise * ([factor, 1] if self.name == "gyro_noise" else [1, factor])
        elif self.name == "noise":
            part.R = part.R * factor**2
            part.fixed_noise = True
        else:
            old = Learned(*part.learns[self.name])
            new = fading(tuple(np.atleast_1d(old.std) * factor), old.lasts)
            part.learns = {**part.learns, self.name: new}
        return robot


def _copy(robot, topic):
    """The robot with its own copy of one sensor."""
    robot = copy.copy(robot)
    robot.imus, robot.sensors = dict(robot.imus), dict(robot.sensors)
    group = robot.imus if topic in robot.imus else robot.sensors
    group[topic] = copy.copy(group[topic])
    return robot, group[topic]


def knobs(robot) -> list[Knob]:
    """All that is searched. How long errors last is not: predictions over half a minute
    cannot tell, and too long a time makes the filter follow GPS that wanders off."""
    found = [Knob(t, n) for t in robot.imus for n in ("accel_noise", "gyro_noise")]
    for topic, sensor in robot.sensors.items():
        found.append(Knob(topic, "noise"))
        for what, values in sensor.learns.items():
            if np.isfinite(Learned(*values).lasts):
                found.append(Knob(topic, what))
    return found


def _learning(robot):
    """The robot with errors to learn wherever it has none: GPS offset, scale of velocities."""
    for topic, sensor in list(robot.sensors.items()):
        if sensor.learns or isinstance(sensor, NoSideSlip):
            continue
        if isinstance(sensor, GPS):
            robot, own = _copy(robot, topic)
            # What was taken for noise is mostly an error that stays for a while.
            noise = np.sqrt(np.diag(own.R))
            own.learns = {"offset": fading(tuple(np.maximum(noise, 1.0)), 60.0)}
            own.R, own.fixed_noise = own.R * 0.2**2, True
        elif isinstance(sensor, _BodyVelocity):
            robot, own = _copy(robot, topic)
            own.learn_scale(0.1)
    return robot


class Tuning:
    """The result: ``robot`` has the new settings, ``print`` shows them."""

    def __init__(self, before, robot, scores):
        self.before, self.robot, self.scores = before, robot, scores

    def __str__(self) -> str:
        lines = [f"Surprise {self.scores[0]:.2f} before, {self.scores[1]:.2f} now. Settings:"]
        parts = [*self.robot.imus.items(), *self.robot.sensors.items()]
        old = {**self.before.imus, **self.before.sensors}
        for topic, part in parts:
            now, then = settings(part), settings(old[topic])
            text = ", ".join(f"{k}={v}" for k, v in now.items())
            changed = [f"{k} was {then.get(k, 'not set')}" for k in now if now[k] != then.get(k)]
            lines.append(f"  {type(part).__name__}: {topic}")
            lines.append(f"    {text}" + (f"    # {', '.join(changed)}" if changed else ""))
        return "\n".join(lines)

    __repr__ = __str__


def _short(values) -> str:
    values = [float(f"{v:.2g}") for v in np.atleast_1d(values)]
    return f"{values[0]:g}" if len(set(values)) == 1 else f"({', '.join(f'{v:g}' for v in values)})"


def settings(part) -> dict:
    """The noise of a sensor as arguments."""
    if hasattr(part, "bias_walk"):  # an IMU
        return {"gyro_noise": _short(part.noise[0]), "accel_noise": _short(part.noise[1])}
    found = {"noise": _short(np.sqrt(np.diag(part.message_noise())))}
    for what, values in part.learns.items():
        values = Learned(*values)
        found[what] = _short(values.std)
        if np.isfinite(values.lasts):
            found[f"{what}_lasts"] = _short(values.lasts)
    return found


_job = None  # what the worker processes work on: messages, start, filter


def _evaluate(robot):
    return surprise(robot, *_job)


def tune(robot, messages, start, filter="ekf", workers=None, progress=print) -> Tuning:
    """Search for the settings with which the robot predicts its own sensors best."""
    global _job
    messages = sorted(messages, key=lambda m: m.t)
    _job = messages, start, filter
    log = logging.getLogger("undrift")
    was_disabled, log.disabled = log.disabled, True  # bad candidates have a lot to report
    workers = workers or os.cpu_count() or 1
    try:
        if workers > 1 and "fork" in multiprocessing.get_all_start_methods():
            return _search(robot, _Parallel(workers), progress)
        return _search(robot, lambda robots: [_evaluate(r) for r in robots], progress)
    finally:
        _job, log.disabled = None, was_disabled


class _Parallel:
    """Evaluates robots in processes of their own.

    They are forked anew each time and so know the robots already. Sensors made
    from functions could not be sent to them.
    """

    def __init__(self, workers):
        self.workers = workers

    def __call__(self, robots):
        global _robots
        _robots = robots
        with multiprocessing.get_context("fork").Pool(min(self.workers, len(robots))) as pool:
            return pool.map(_evaluate_number, range(len(robots)), chunksize=1)


_robots = []


def _evaluate_number(i):
    return _evaluate(_robots[i])


def _search(robot, evaluate, progress) -> Tuning:
    before = robot
    # Wrong assumptions about the IMU hide everything else, so they come first.
    candidates = [robot]
    learning = _learning(robot)
    for base in [robot] if learning is robot else [robot, learning]:
        for factor in (1, 10, 100, 1000) if robot.imus else (1,):
            candidate = base
            for topic in robot.imus:
                candidate = Knob(topic, "accel_noise").turn(candidate, factor)
            candidates.append(candidate)
    candidates = candidates[1:]  # the first is there twice
    scores = evaluate(candidates)
    first, best = scores[0], int(np.argmin(scores))
    robot, score = candidates[best], scores[best]
    progress(f"Surprise {first:.2f}, with other assumptions {score:.2f}")
    for factor in (3.0, 1.7):
        idle, turning = 0, knobs(robot)
        while idle < len(turning):
            knob = turning.pop(0)
            turning.append(knob)
            pair = [knob.turn(robot, factor), knob.turn(robot, 1 / factor)]
            new = evaluate(pair)
            i = int(np.argmin(new))
            if new[i] < score - ENOUGH:
                robot, score, idle = pair[i], new[i], 0
                turning.insert(0, turning.pop())  # further in the same direction
                value = settings({**robot.imus, **robot.sensors}[knob.topic])
                progress(f"Surprise {score:.2f}: {knob.topic} {value}")
            else:
                idle += 1
    robot, score = _with_caution(robot, score, evaluate, progress)
    return Tuning(before, robot, (first, score))


def _with_caution(robot, score, evaluate, progress):
    """Larger noise where it hardly matters.

    Too much noise costs a little accuracy. Too little makes the filter ignore
    the truth, and just below the best value that often happens at once.
    """
    allowed = score + 2 * ENOUGH
    for knob in knobs(robot):
        if knob.name == "gyro_noise":
            continue
        larger = [knob.turn(robot, f) for f in (1.7, 3.0)]
        new = evaluate(larger)
        good = [i for i in (0, 1) if new[i] <= allowed]
        if good and (good[-1] == 0 or 0 in good):
            robot, score = larger[good[-1]], new[good[-1]]
            value = settings({**robot.imus, **robot.sensors}[knob.topic])
            progress(f"Surprise {score:.2f}, just as good and safer: {knob.topic} {value}")
    return robot, score
