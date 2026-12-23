"""Simulated drives with known truth.

The true path is integrated at 2 kHz and the IMU is sampled from it, so the
filter never sees data made with its own motion equations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .robot import GRAVITY, Message, Start
from .state import State, rotation_from_rpy, so3_log

RATE = 2000  # Hz, truth
IMU_RATE = 200  # Hz


@dataclass
class Truth:
    """The true motion of the IMU, sampled at the IMU rate."""

    t: np.ndarray
    R: np.ndarray
    velocity: np.ndarray
    position: np.ndarray
    gyro: np.ndarray
    accel: np.ndarray  # what a perfect accelerometer measures

    def state(self, i) -> State:
        layout = {
            "rotation": slice(0, 3),
            "velocity": slice(3, 6),
            "position": slice(6, 9),
        }
        vector = np.concatenate([self.velocity[i], self.position[i]])
        return State(self.R[i], vector, layout, self.gyro[i])


def truth_from_motion(t, rpy, body_velocity, reference=(0.0, 0.0, 0.0), start=(0.0, 0.0, 0.0)):
    """Integrate attitude and body velocity of the point ``reference`` into the IMU's motion."""
    dt = t[1] - t[0]
    R = np.array([rotation_from_rpy(*a) for a in rpy])
    v = np.einsum("nij,nj->ni", R, body_velocity)
    p = np.zeros_like(v)
    p[1:] = np.cumsum(0.5 * (v[1:] + v[:-1]) * dt, axis=0)
    p = p + np.asarray(start) - R @ np.asarray(reference)  # reference point to IMU
    v = np.gradient(p, dt, axis=0)
    a = np.gradient(v, dt, axis=0)
    gyro = np.zeros_like(v)
    gyro[1:-1] = [so3_log(R[i - 1].T @ R[i + 1]) / (2 * dt) for i in range(1, len(t) - 1)]
    accel = np.einsum("nji,nj->ni", R, a - GRAVITY)
    k = slice(4, -4, RATE // IMU_RATE)  # skip the ends, where the derivatives are one-sided
    return Truth(t[k] - t[4], R[k], v[k], p[k], gyro[k], accel[k])


def record(robot, truth, rates, seed=0, available=None) -> list[Message]:
    """Noisy messages from a robot that moves like ``truth``.

    ``rates`` maps topics to hertz. ``available`` maps topics to a function
    ``(t, state) -> bool`` that says when the sensor works.
    """
    rng = np.random.default_rng(seed)
    imu, dt = robot.imu, 1.0 / IMU_RATE
    messages = []
    noise = np.repeat([imu.gyro_noise, imu.accel_noise], 3) / np.sqrt(dt)
    start = np.concatenate([np.full(3, s) for s, _ in imu.states.values()])
    walk = np.concatenate([np.full(3, w) for _, w in imu.states.values()]) * np.sqrt(dt)
    steps = rng.normal(size=(len(truth.t), 6)) * walk
    bias = rng.normal(size=6) * start + np.cumsum(steps, axis=0)
    clean = np.hstack([truth.gyro, truth.accel])
    readings = clean + bias + rng.normal(size=clean.shape) * noise
    messages += [Message(t, imu.topic, r) for t, r in zip(truth.t, readings, strict=True)]
    for topic, rate in rates.items():
        sensor = robot.sensors[topic]
        works = (available or {}).get(topic, lambda t, x: True)
        std = np.sqrt(np.diag(sensor.R))
        for i in range(0, len(truth.t), round(IMU_RATE / rate)):
            x = truth.state(i)
            if works(truth.t[i], x):
                z = sensor.expected(x) + rng.normal(size=sensor.dim) * std
                messages.append(Message(truth.t[i], topic, z))
    return sorted(messages, key=lambda m: m.t)  # stable: the IMU comes first


def uncertain_start(truth, seed=0, **std) -> Start:
    """A start guess whose error matches the uncertainty it states."""
    rng = np.random.default_rng([seed, 1])
    s = Start(**std)
    x = truth.state(0)
    s.position = tuple(x.position + rng.normal(size=3) * s.position_std)
    s.velocity = tuple(x.velocity + rng.normal(size=3) * s.velocity_std)
    s.yaw_deg = float(np.degrees(x.yaw) + rng.normal() * s.yaw_std_deg)
    return s


def _smooth_steps(t, steps, width):
    """Sum of smooth steps, given as (time, height)."""
    return sum(h * 0.5 * (1 + np.tanh((t - at) / width)) for at, h in steps)


def rover_drive(duration=180.0, axle=(-0.4, 0.0, -0.3)) -> Truth:
    """A lap over gently uneven ground. The axle moves only forward."""
    t = np.arange(0, duration, 1 / RATE)
    speed = 0.6 * np.sin(2 * np.pi * t / 45) + 1.6
    yaw = 2 * np.pi * t / duration + 0.7 * np.sin(2 * np.pi * t / 60)
    pitch = np.radians(2.5) * np.sin(2 * np.pi * t / 17)
    roll = np.radians(2.0) * np.sin(2 * np.pi * t / 11 + 1)
    rpy = np.column_stack([roll, pitch, yaw])
    body_velocity = np.column_stack([speed, 0 * t, 0 * t])
    return truth_from_motion(t, rpy, body_velocity, reference=axle)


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
