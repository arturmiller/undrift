"""The names of types such as ``Array3x3`` have to be true, as nothing else checks them."""

import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import undrift
from undrift import arrays, sim

NAME = re.compile(r"\bArray((?:\d|[KMN])(?:x(?:\d|[KMN]))*)\b")
CLASSES = [
    *(getattr(undrift.sensors, n) for n in undrift.sensors.__all__ if n != "MissingMountError"),
    *(getattr(undrift.filters, n) for n in undrift.filters.__all__ if n != "Expected"),
    undrift.State,
]


def fits(value, annotation, sizes):
    """Does an array have the shape that its type says? ``sizes`` are those of the letters."""
    if isinstance(value, tuple) and annotation.startswith("tuple["):
        each = annotation[6:].partition("]")[0].split(", ")
        return all(fits(v, a, sizes) for v, a in zip(value, each, strict=True))
    found = NAME.search(annotation)
    if not found or not isinstance(value, np.ndarray):
        return True
    shape = [int(s) if s.isdigit() else s for s in found[1].split("x")]
    many = value.ndim == len(shape) + 1 and sizes["many"]
    actual = value.shape[1:] if many else value.shape
    return len(actual) == len(shape) and all(
        a == (sizes.setdefault(s, a) if isinstance(s, str) else s)
        for a, s in zip(actual, shape, strict=True)
    )


def checked(function, seen):
    signature = inspect.signature(function)

    def call(*args, **kwargs):
        given = signature.bind(*args, **kwargs).arguments
        x = given.get("x")
        sizes = {"many": x is not None and x.vector is not None and x.vector.ndim > 1}
        if x is not None and x.vector is not None:
            sizes["N"] = x.dim
        result = function(*args, **kwargs)
        for name, value in [*given.items(), ("return", result)]:
            p = signature.parameters.get(name)
            annotation = signature.return_annotation if p is None else p.annotation
            if isinstance(annotation, str) and NAME.search(annotation):
                where = f"{function.__qualname__}: {name}: {annotation}"
                assert fits(value, annotation, sizes), f"{where} is {np.shape(value)}"
                seen.add(function.__qualname__)
        return result

    return call


@pytest.fixture
def seen(monkeypatch):
    """Checks all methods of sensors, filters and state, and collects which ones were called."""
    seen = set()
    bases = {base for c in CLASSES for base in c.__mro__}
    for c in (b for b in bases if b.__module__.startswith("undrift")):
        for name, f in list(vars(c).items()):
            if isinstance(f, staticmethod):
                monkeypatch.setattr(c, name, staticmethod(checked(f.__func__, seen)))
            elif inspect.isfunction(f) and not name.startswith("__"):
                monkeypatch.setattr(c, name, checked(f, seen))
    return seen


def test_shapes_are_what_the_types_say(seen):
    def robot(*more):
        return undrift.Robot(
            undrift.GPS("/fix", at=(0.6, 0, 0.8), offset=2.0),
            undrift.Wheels("/odom", at=(0, 0, 0), yaw_rate=True, scale=0.05),
            undrift.NoSideSlip(at=(0, 0, 0)),
            undrift.FlatGround(),
            undrift.Compass("/compass", bias_deg=3),
            undrift.Magnetometer("/mag", at=(0, 0, 0), field=(0, 2e-5, -4e-5), bias=0.05),
            undrift.Depth("/depth", at=(0, 0, 0)),
            undrift.Pressure("/pressure", at=(0, 0, 0)),
            undrift.DVL("/dvl", at=(0, 0, 0), tilt=0.05, scale=0.02, bias=0.05),
            *more,
        )

    truth = sim.rover_drive(3)
    imu = undrift.IMU("/imu", at=(0.4, 0, 0.3), gyro_scale=0.01)
    rates = {t: 2 for t in robot().sensors if t.startswith("/")} | {"/imu": 50}
    start = undrift.Start(yaw_std_deg=100, velocity_std=2)
    for more in ([imu], []):
        messages = sim.record(robot(*more), truth, rates)
        for filter in ("ekf", "ukf", undrift.Particles(n=20)):
            robot(*more).run(messages, start, filter)
    formulas = {f"{c.__name__}.h" for c in CLASSES if vars(c).get("h")}
    steps = {f"{c}.{step}" for c in ("EKF", "UKF", "Particles") for step in ("predict", "expect")}
    assert formulas | steps | {"IMU.without_errors", "Filter.correct", "Particles.correct"} <= seen


def test_all_names_exist():
    for path in Path(undrift.__file__).parent.rglob("*.py"):
        for name in NAME.finditer(path.read_text(encoding="utf-8")):
            assert hasattr(arrays, name[0]), (path.name, name[0])
