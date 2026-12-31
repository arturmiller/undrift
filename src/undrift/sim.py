"""Simulated drives with known truth.

The true path is integrated at 2 kHz and every IMU is sampled from the path of
its own mounting point, so the filter never sees data made with its own motion
equations or with the averaging of several IMUs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import GRAVITY_W
from .parts import CORE, brought_by, declared_in, layout_of, values_of
from .robot import Message, Start
from .state import State, flip, move_origin, so3_exp, so3_log

RATE = 2000  # Hz, truth
IMU_RATE = 200  # Hz, unless given


@dataclass
class Truth:
    """The true motion of ``base_link``, sampled at ``RATE``."""

    t: np.ndarray
    C_wb: np.ndarray
    velocity_w: np.ndarray
    position_w: np.ndarray
    gyro_b: np.ndarray

    def index(self, t):
        return np.rint(np.asarray(t) * RATE).astype(int)

    def state(self, t, origin_b=(0.0, 0.0, 0.0)) -> State:
        i = self.index(t)
        vector = np.concatenate([self.velocity_w[i], self.position_w[i]])
        x = State(self.C_wb[i], vector, CORE, self.gyro_b[i])
        return move_origin(x, np.zeros((9, 9)), origin_b)[0]

    def imu(self, at, C_bs):
        """What a perfect IMU would measure there, from the path of that very point."""
        p_w = self.position_w + self.C_wb @ at
        a_w = np.gradient(np.gradient(p_w, 1 / RATE, axis=0), 1 / RATE, axis=0)
        accel_b = np.einsum("nji,nj->ni", self.C_wb, a_w - GRAVITY_W)
        return np.hstack([self.gyro_b @ C_bs, accel_b @ C_bs])


def truth_from_motion(t, rpy, velocity_b, start=(0.0, 0.0, 0.0)):
    """Integrate the attitude and the velocity of ``base_link`` in the body frame."""
    return truth_from_rotations(t, _rotations(*np.transpose(rpy)), velocity_b, start)


def truth_from_rotations(t, C_wb, velocity_b, start=(0.0, 0.0, 0.0)):
    """The same, if the attitude is given as matrices."""
    dt = 1 / RATE
    v_w = np.einsum("nij,nj->ni", C_wb, velocity_b)
    p_w = np.zeros_like(v_w)
    p_w[1:] = np.cumsum(0.5 * (v_w[1:] + v_w[:-1]) * dt, axis=0)
    p_w = p_w + np.asarray(start)
    gyro_b = np.zeros_like(v_w)
    gyro_b[1:-1] = so3_log(flip(C_wb[:-2]) @ C_wb[2:]) / (2 * dt)
    gyro_b[0], gyro_b[-1] = gyro_b[1], gyro_b[-2]
    return Truth(t, C_wb, v_w, p_w, gyro_b)


def _rotations(roll, pitch, yaw):
    """Like ``rotation_from_rpy``, for many angles at once."""
    x, y, z = np.eye(3)
    turns = (so3_exp(np.multiply.outer(a, axis)) for a, axis in ((yaw, z), (pitch, y), (roll, x)))
    about_z, about_y, about_x = turns
    return about_z @ about_y @ about_x


def record(robot, truth, rates, seed=0, available=None, delays=None, latency=None) -> list[Message]:
    """Noisy messages from a robot that moves like ``truth``.

    ``rates`` maps topics to hertz, IMUs default to 200. ``available`` maps
    topics to a function ``(t, state) -> bool`` that says when the sensor works.
    ``delays`` maps topics to seconds by which their measurements are offset,
    ``latency`` to seconds that pass before a measurement arrives.
    """
    available, delays = available or {}, delays or {}
    messages = []
    for number, (topic, imu) in enumerate(robot.imus.items()):
        rng = np.random.default_rng([seed, 2, number])
        rate = rates.get(topic, IMU_RATE)
        k = np.arange(round(delays.get(topic, 0) * RATE), len(truth.t), round(RATE / rate))
        noise = np.repeat(imu.noise, 3)
        errors = [part for part in brought_by(imu) if part.on]
        start, drift = (
            np.concatenate([np.zeros(0), *(getattr(p, what) for p in errors)])
            for what in ("start", "drift")
        )
        values = rng.normal(size=len(start)) * start
        steps = rng.normal(size=(len(k), len(start))) * drift / np.sqrt(rate)
        values = values + np.cumsum(steps, axis=0)
        z = with_errors(imu, truth.imu(imu.at, imu.C_bs)[k], errors, values)
        z += rng.normal(size=z.shape) * noise * np.sqrt(rate)
        works = available.get(topic, lambda t, x: True)
        messages += [
            Message(truth.t[i], topic, v)
            for i, v in zip(k, z, strict=True)
            if works(truth.t[i], None)
        ]
    rng = np.random.default_rng([seed, 3])
    for topic, sensor in robot.sensors.items():
        if topic not in rates:
            continue
        works = available.get(topic, lambda t, x: True)
        std = np.sqrt(np.diag(sensor.R))
        first = round(delays.get(topic, 0) * RATE)
        layout = layout_of([sensor])
        start, drift, fades = (v[9:] for v in values_of(layout, [sensor]))
        drift, kept = drift / np.sqrt(rates[topic]), np.exp(-fades / rates[topic])
        errors = rng.normal(size=len(start)) * start
        for i in range(first, len(truth.t), round(RATE / rates[topic])):
            x = truth.state(truth.t[i])
            if len(errors):
                errors = kept * errors + rng.normal(size=len(errors)) * drift
                x = State(x.C_wb, np.concatenate([x.vector, errors]), layout, x.gyro_b)
            if works(truth.t[i], x):
                z = sensor.expected(x) + rng.normal(size=sensor.dim) * std
                messages.append(Message(truth.t[i], topic, sensor.message_value(z)))
    latency = latency or {}
    return sorted(messages, key=lambda m: m.t + latency.get(m.topic, 0))  # stable: IMUs first


def with_errors(imu, true, errors, values) -> np.ndarray:
    """What an IMU shows, for each row of true readings and of the values of its errors.

    ``without_errors`` says how to correct a reading. This is the way back, step by step.
    """
    if not errors:
        return true
    found = true.copy()
    ends = np.cumsum([p.size for p in errors])[:-1]
    names = [p.key.rpartition(" ")[2] for p in errors]
    none = {name: np.zeros(p.size) for name, p in declared_in(type(imu)).items()}
    for i, row in enumerate(values):
        now = {**none, **dict(zip(names, np.split(row, ends), strict=True))}
        for _ in range(20):
            missing = true[i] - np.concatenate(
                imu.without_errors(found[i, :3], found[i, 3:], **now)
            )
            found[i] += missing
            if np.abs(missing).max() < 1e-12:
                break
    return found


def with_fault(messages, topic, change, seed=0) -> list[Message]:
    """The messages with those of one topic passed through ``change(t, value, rng)``."""
    rng = np.random.default_rng([seed, 4])
    return [
        m._replace(value=change(m.t, np.asarray(m.value, dtype=float), rng))
        if m.topic == topic
        else m
        for m in messages
    ]


def uncertain_start(truth, seed=0, **std) -> Start:
    """A start guess whose error matches the uncertainty it states."""
    rng = np.random.default_rng([seed, 1])
    s = Start(**std)
    x = truth.state(0)
    s.position = tuple(x.position_w() + rng.normal(size=3) * s.position_std)
    s.velocity = tuple(x.velocity_w() + rng.normal(size=3) * s.velocity_std)
    s.yaw_deg = float(np.degrees(x.yaw) + rng.normal() * s.yaw_std_deg)
    return s


def position_error(track, truth) -> np.ndarray:
    """Distance between the estimated and the true position, for every estimate."""
    return np.linalg.norm(track.position_w - truth.position_w[truth.index(track.t)], axis=1)


def rms(track, truth, after=20.0) -> float:
    return float(np.sqrt(np.mean(position_error(track, truth)[track.t > after] ** 2)))


def consistency(track, truth, times) -> float:
    """Squared error relative to the stated uncertainty. 1 is ideal, above 1 is too confident."""
    values = []
    for i in np.searchsorted(track.t, times):
        e = track.estimates[i]
        d = State(e.x.C_wb, e.x.vector[:6], CORE).minus(truth.state(e.t, e.x.origin_b))
        values.append(d @ np.linalg.solve(e.P_xx[:9, :9], d) / 9)
    return float(np.mean(values))


def _smooth_steps(t, steps, width):
    """Sum of smooth steps, given as (time, height)."""
    return sum(h * 0.5 * (1 + np.tanh((t - at) / width)) for at, h in steps)


def rover_drive(duration=180.0) -> Truth:
    """A lap over gently uneven ground. ``base_link`` is on the axle and moves only forward."""
    t = np.arange(0, duration, 1 / RATE)
    speed = 0.6 * np.sin(2 * np.pi * t / 45) + 1.6
    yaw = 2 * np.pi * t / duration + 0.7 * np.sin(2 * np.pi * t / 60)
    pitch = np.radians(2.5) * np.sin(2 * np.pi * t / 17)
    roll = np.radians(2.0) * np.sin(2 * np.pi * t / 11 + 1)
    rpy = np.column_stack([roll, pitch, yaw])
    velocity_b = np.column_stack([speed, 0 * t, 0 * t])
    return truth_from_motion(t, rpy, velocity_b)


def auv_dive(duration=300.0) -> Truth:
    """Start at the surface, dive to about 12 m, survey a few lanes and come back up."""
    t = np.arange(0, duration, 1 / RATE)
    dive = _smooth_steps(t, [(60, 1), (100, -1), (duration - 70, -1), (duration - 30, 1)], 3)
    pitch = np.radians(17) * dive
    roll = np.radians(1.5) * np.sin(2 * np.pi * t / 13)
    turns = [(30, 90)] + [(95 + 30 * i, 180 * (-1) ** i) for i in range(4)] + [(255, 90)]
    yaw = np.radians(_smooth_steps(t, turns, 4))
    speed = 1.0 + 0.2 * np.sin(2 * np.pi * t / 50)
    drift = 0.15 * np.sin(2 * np.pi * t / 80)  # the current pushes it sideways
    rpy = np.column_stack([roll, pitch, yaw])
    return truth_from_motion(t, rpy, np.column_stack([speed, drift, 0 * t]), start=(0, 0, -0.1))


BENDS = (  # metres from the start, degrees to the left, degrees up, radius in metres
    (60, 45, 0, 16),
    (150, -90, 0, 2),
    (260, 0, -20, 16),  # down below a river
    (330, 0, 20, 16),
    (360, 0, 20, 16),  # and up again
    (430, 0, -20, 16),
    (490, 90, 0, 2),
    (610, -30, 0, 16),
    (700, -60, 0, 2),
    (820, 90, 0, 2),
    (930, -45, 0, 16),
)


def pipeline_run(length=1000.0, turn_every=100.0, sag_deg=1.0, wobble_deg=0.5, bends=BENDS):
    """An inspection tool, a pig, that gas pushes through a pipeline at 1 to 5 m/s.

    ``base_link`` is in the middle of the pipe. The tool turns once around its own axis every
    ``turn_every`` metres. This axis is not quite that of the pipe. Its nose always hangs down by
    ``sag_deg``. And it is off by another ``wobble_deg`` in a direction that turns with the tool,
    so the nose moves like a corkscrew.
    """
    t = np.arange(0, length, 1 / RATE)  # enough even at 1 m/s
    speed = 3.0 + 1.5 * np.sin(2 * np.pi * t / 71) + 0.5 * np.sin(2 * np.pi * t / 19)
    way = np.concatenate([[0.0], np.cumsum(0.5 * (speed[1:] + speed[:-1]) / RATE)])
    t, speed, way = (values[way <= length] for values in (t, speed, way))
    left, up = np.zeros((2, len(t)))
    for at, to_left, to_up, radius in bends:
        turn = _through_bend(way - at, radius * np.radians(np.hypot(to_left, to_up)))
        left += np.radians(to_left) * turn
        up += np.radians(to_up) * turn
    none = np.zeros(len(t))
    pipe = _rotations(none, -up, left)  # x along the pipe
    hanging = _rotations(none, np.radians(sag_deg) * np.cos(up), none)
    turned = _rotations(2 * np.pi * way / turn_every, none, none)
    askew = _rotations(none, none + np.radians(wobble_deg), none)
    C_wb = pipe @ hanging @ turned @ askew
    velocity_b = np.einsum("nji,nj->ni", C_wb, pipe[:, :, 0] * speed[:, None])
    return truth_from_rotations(t, C_wb, velocity_b)


def _through_bend(way, bend, tool=1.0):
    """How much of a bend is done, from 0 to 1. Tool and bend have a length, in metres."""

    def summed(s):
        return np.where(s < bend, np.clip(s, 0, None) ** 2 / (2 * bend), s - bend / 2)

    return (summed(way + tool / 2) - summed(way - tool / 2)) / tool
