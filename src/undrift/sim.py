"""Simulated drives with known truth.

The true path is integrated at 2 kHz and every IMU is sampled from the path of
its own mounting point, so the filter never sees data made with its own motion
equations or with the averaging of several IMUs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .motion import GRAVITY
from .robot import Message, Start
from .sensors import Learned
from .state import State, move_origin, rotation_from_rpy, so3_log

RATE = 2000  # Hz, truth
IMU_RATE = 200  # Hz, unless given
LAYOUT = {"rotation": slice(0, 3), "velocity": slice(3, 6), "position": slice(6, 9)}


@dataclass
class Truth:
    """The true motion of ``base_link``, sampled at ``RATE``."""

    t: np.ndarray
    R: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    gyro: np.ndarray

    def index(self, t):
        return np.rint(np.asarray(t) * RATE).astype(int)

    def state(self, t, origin=(0.0, 0.0, 0.0)) -> State:
        i = self.index(t)
        vector = np.concatenate([self.velocity[i], self.position[i]])
        x = State(self.R[i], vector, LAYOUT, self.gyro[i])
        return move_origin(x, np.zeros((9, 9)), origin)[0]

    def imu(self, at, R_mount):
        """What a perfect IMU would measure there, from the path of that very point."""
        p = self.position + self.R @ at
        a = np.gradient(np.gradient(p, 1 / RATE, axis=0), 1 / RATE, axis=0)
        accel = np.einsum("nji,nj->ni", self.R, a - GRAVITY)
        return np.hstack([self.gyro @ R_mount, accel @ R_mount])


def truth_from_motion(t, rpy, body_velocity, start=(0.0, 0.0, 0.0)):
    """Integrate the attitude and body velocity of ``base_link``."""
    dt = 1 / RATE
    R = np.array([rotation_from_rpy(*a) for a in rpy])
    v = np.einsum("nij,nj->ni", R, body_velocity)
    p = np.zeros_like(v)
    p[1:] = np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, axis=0)
    p = p + np.asarray(start)
    gyro = np.zeros_like(v)
    gyro[1:-1] = [so3_log(R[i - 1].T @ R[i + 1]) / (2 * dt) for i in range(1, len(t) - 1)]
    gyro[0], gyro[-1] = gyro[1], gyro[-2]
    return Truth(t, R, v, p, gyro)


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
        noise, start, walk = (np.repeat(v, 3) for v in (imu.noise, imu.bias, imu.bias_walk))
        bias = rng.normal(size=6) * start
        bias = bias + np.cumsum(rng.normal(size=(len(k), 6)) * walk / np.sqrt(rate), axis=0)
        z = truth.imu(imu.at, imu.R_mount)[k] + bias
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
        layout, errors, walks, kept = dict(LAYOUT), np.zeros(0), np.zeros(0), np.zeros(0)
        for name, values in sensor.learns.items():
            sigma, walk, lasts = Learned(*values)
            n = np.size(sigma)
            layout[f"{topic} {name}"] = slice(9 + len(errors), 9 + len(errors) + n)
            errors = np.concatenate([errors, rng.normal(size=n) * sigma])
            walks = np.concatenate([walks, np.ones(n) * walk / np.sqrt(rates[topic])])
            kept = np.concatenate([kept, np.full(n, np.exp(-1 / rates[topic] / lasts))])
        for i in range(first, len(truth.t), round(RATE / rates[topic])):
            x = truth.state(truth.t[i])
            if len(errors):
                errors = kept * errors + rng.normal(size=len(errors)) * walks
                x = State(x.rotation, np.concatenate([x.vector, errors]), layout, x.gyro)
            if works(truth.t[i], x):
                z = sensor.expected(x) + rng.normal(size=sensor.dim) * std
                messages.append(Message(truth.t[i], topic, sensor.message_value(z)))
    latency = latency or {}
    return sorted(messages, key=lambda m: m.t + latency.get(m.topic, 0))  # stable: IMUs first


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
    s.position = tuple(x.position + rng.normal(size=3) * s.position_std)
    s.velocity = tuple(x.velocity + rng.normal(size=3) * s.velocity_std)
    s.yaw_deg = float(np.degrees(x.yaw) + rng.normal() * s.yaw_std_deg)
    return s


def position_error(track, truth) -> np.ndarray:
    """Distance between the estimated and the true position, for every estimate."""
    return np.linalg.norm(track.position - truth.position[truth.index(track.t)], axis=1)


def rms(track, truth, after=20.0) -> float:
    return float(np.sqrt(np.mean(position_error(track, truth)[track.t > after] ** 2)))


def consistency(track, truth, times) -> float:
    """Squared error relative to the stated uncertainty. 1 is ideal, above 1 is too confident."""
    values = []
    for i in np.searchsorted(track.t, times):
        e = track.estimates[i]
        d = State(e.x.rotation, e.x.vector[:6], LAYOUT).minus(truth.state(e.t, e.x.origin))
        values.append(d @ np.linalg.solve(e.P[:9, :9], d) / 9)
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
    body_velocity = np.column_stack([speed, 0 * t, 0 * t])
    return truth_from_motion(t, rpy, body_velocity)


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
