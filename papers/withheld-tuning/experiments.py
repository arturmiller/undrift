"""Tunes the filter with each criterion and tries the result on all drives.

Everything but the criterion stays the same: filter, search, start and recording.

Run with: uv run papers/withheld-tuning/experiments.py [name ...] [--results FOLDER]

Without names it computes whatever is missing in the folder. On two cores each
criterion takes about 15 minutes for the search and 8 minutes for the drives.
"""

import argparse
import json
import logging
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent.parent / "examples/nclt"))
import nclt  # noqa: E402

import undrift.tune as tuning  # noqa: E402

DAYS = [
    "2012-01-08",
    "2012-04-29",
    "2012-06-15",
    "2012-08-04",
    "2012-09-28",
    "2012-11-17",
    "2013-01-10",
    "2013-02-23",
    "2013-04-05",
]
RECORDING = 1020.0  # seconds of a drive that are used for tuning

withheld = tuning.surprise  # the criterion of undrift


def compare_with_next(robot, messages, start, filter, spacing):
    """Each reading against the prediction just before it is used.

    Returns rows of (squared normalized error, log det S, dimension) per topic,
    and which topics tell the position.
    """
    estimator = robot.estimator(start, filter)
    rows = {t: [] for t, s in robot.sensors.items() if not hasattr(s, "every")}
    begin, judged = messages[0].t + tuning.SETTLE, {}
    for m in messages:
        due = m.t > begin and m.t - judged.get(m.topic, -np.inf) >= spacing
        if m.topic in rows and estimator.t is not None and due:
            sensor = robot.sensors[m.topic]
            reading = sensor.read(m.value, m.covariance)
            if reading is not None:
                z, R = reading
                expected = estimator.filter.expect(estimator.x, estimator.P, sensor)
                S, error = expected.spread + R, z - expected.z
                d = float(error @ np.linalg.solve(S, error))
                rows[m.topic].append((d, float(np.linalg.slogdet(S)[1]), len(z)))
                judged[m.topic] = m.t
        estimator.process(m)
    position = {t: tuning._tells_position(robot.sensors[t], estimator.x) for t in rows}
    return rows, position


def next_measurement(robot, messages, start, filter="ekf") -> float:
    """The same score, weights and spacing as ``withheld``, but nothing is withheld."""
    rows, position = compare_with_next(robot, messages, start, filter, spacing=1.0)
    tail = tuning.TAIL
    means = {
        t: np.mean([((tail + n) * np.log1p(d / tail) + logdet) / n for d, logdet, n in r])
        for t, r in rows.items()
        if r
    }
    first = np.mean([v for t, v in means.items() if position[t]])
    others = np.mean([v for t, v in means.items() if not position[t]])
    return float(first + tuning.OTHERS * others)


def likelihood(robot, messages, start, filter="ekf") -> float:
    """The textbook: Gaussian likelihood of the innovations of all readings, per value."""
    rows, _ = compare_with_next(robot, messages, start, filter, spacing=-1.0)
    d, logdet, n = np.array([row for r in rows.values() for row in r]).T
    return float((d + logdet).sum() / n.sum())


def nis(robot, messages, start, filter="ekf") -> float:
    """How far the mean normalized innovation squared is from 1, mean over the sensors."""
    rows, _ = compare_with_next(robot, messages, start, filter, spacing=-1.0)
    means = [np.mean([d / n for d, _, n in r]) for r in rows.values() if r]
    return float(np.mean(np.abs(np.log(means))))


EXPERIMENTS = {  # name: (criterion, seconds withheld, recording)
    "withheld30": (withheld, 30.0, "2013-01-10"),
    "next": (next_measurement, None, "2013-01-10"),
    "likelihood": (likelihood, None, "2013-01-10"),
    "nis": (nis, None, "2013-01-10"),
    "withheld10": (withheld, 10.0, "2013-01-10"),
    "withheld60": (withheld, 60.0, "2013-01-10"),
    "withheld30_2012-04-29": (withheld, 30.0, "2012-04-29"),
    "withheld30_2012-11-17": (withheld, 30.0, "2012-11-17"),
    "next_2012-04-29": (next_measurement, None, "2012-04-29"),
    "next_2012-11-17": (next_measurement, None, "2012-11-17"),
}
FIXED = {"defaults": nclt.from_the_datasheet, "hand": nclt.segway}

robot = None  # what the worker processes evaluate


def evaluate(day):
    logging.disable()
    drive = nclt.load(nclt.download(day))
    track = robot.run(drive.messages, drive.start)
    fixes = [m for m in drive.messages if m.topic == "/fix" and m.t > 20]
    t = np.array([m.t for m in fixes])
    error = drive.error(track.t, track.position)
    at_fixes = np.interp(t, track.t, error)
    return day, {
        "rms_fix": nclt.rms(at_fixes),
        "p50": float(np.median(at_fixes)),
        "p95": float(np.percentile(at_fixes, 95)),
        "rms_all": nclt.rms(error[track.t > 20]),
        "nees": nclt.consistency(track, drive),
        "gps": nclt.rms(drive.error(t, np.array([m.value for m in fixes]))),
        "events": len(track.events),
    }


def tune(name):
    """The robot that the criterion finds, and how it was found."""
    criterion, seconds, recording = EXPERIMENTS[name]
    tuning.surprise = criterion
    tuning.WITHHELD = seconds or 30.0
    drive = nclt.load(nclt.download(recording))
    messages = [m for m in drive.messages if m.t < RECORDING]
    log, begin = [], time.time()
    found = nclt.from_the_datasheet().tune(messages, drive.start, progress=log.append)
    parts = {**found.robot.imus, **found.robot.sensors}
    return found.robot, {
        "seconds": time.time() - begin,
        "scores": found.scores,
        "log": log,
        "settings": {topic: tuning.settings(part) for topic, part in parts.items()},
    }


def main(names, folder):
    global robot
    folder.mkdir(parents=True, exist_ok=True)
    for name in names or [*FIXED, *EXPERIMENTS]:
        path = folder / f"{name}.json"
        if path.exists():
            continue
        robot, info = (FIXED[name](), {}) if name in FIXED else tune(name)
        print(name, info.get("settings", ""), flush=True)
        with get_context("fork").Pool() as pool:
            days = dict(pool.imap(evaluate, DAYS))
        path.write_text(json.dumps({**info, "days": days}, indent=1))
        errors = {day: (round(v["rms_fix"], 1), round(v["nees"], 1)) for day, v in days.items()}
        print(name, errors, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("names", nargs="*", metavar="name", help=", ".join([*FIXED, *EXPERIMENTS]))
    parser.add_argument("--results", type=Path, default=HERE / "results")
    options = parser.parse_args()
    main(options.names, options.results)
