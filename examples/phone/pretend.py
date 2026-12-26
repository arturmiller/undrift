"""A pretended phone, to try the demo and the tests without a real one."""

import numpy as np

from undrift import LocalFrame
from undrift.motion import GRAVITY

HERE = 48.137, 11.575, 520.0  # latitude, longitude, height


def table(t):
    """Lies on a table, is tilted, then moved 40 cm to the right and back, with rests."""
    push = 0.4 * (_step(t, 8, 1) - _step(t, 12, 1))
    lift = 0.25 * (_step(t, 16, 1) - _step(t, 20, 1))
    tilt = np.radians(50) * (_step(t, 3, 1) - _step(t, 5, 1))
    turn = np.radians(90) * _step(t, 24, 1.5)
    return np.stack([push, 0 * t, lift], -1), _rotations(0.6 * tilt, tilt, turn)


def wave(t):
    """Is waved around for 15 s without a rest, then lies still again."""
    on = _step(t, 3, 1) * (1 - _step(t, 17, 1))
    position = np.stack(
        [
            0.3 * on * np.sin(2.9 * t),
            0.25 * on * np.sin(2.1 * t + 1),
            0.15 * on * np.sin(3.7 * t),
        ],
        -1,
    )
    R = _rotations(0.6 * on * np.sin(3.1 * t), 0.5 * on * np.sin(2.3 * t), on * np.sin(1.7 * t))
    return position, R


def walk(t):
    """5 s of standing, then along a square of 40 m, held in the hand."""
    s = 1.3 * np.maximum(t - 5, 0) * _step(t, 5, 2)
    a = np.radians(90) * sum(_step(t, c, 2.0) for c in (36, 67, 98))
    bob = np.where(t > 6, 1.0, 0.0)
    ds, dt = np.gradient(s), t[1] - t[0]
    position = np.stack([np.cumsum(ds * np.cos(a)), np.cumsum(ds * np.sin(a)), 0 * t], -1)
    position[:, 2] = 0.02 * bob * np.sin(2 * np.pi * 1.8 * (t - 6)) * _step(t, 6, 2)
    wobble = np.radians(4) * _step(t, 6, 2) * np.sin(2 * np.pi * 0.9 * t)
    assert dt < 0.05
    return position, _rotations(wobble, np.radians(20) * _step(t, 3, 1) * -1 + wobble, a)


def _rotations(roll, pitch, yaw):
    roll, pitch, yaw = np.broadcast_arrays(roll, pitch, yaw)
    cr, sr, cp, sp, cy, sy = (f(v) for v in (roll, pitch, yaw) for f in (np.cos, np.sin))
    rows = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    return np.moveaxis(np.array(rows), 2, 0)


def _step(t, at, width):
    u = np.clip((t - at) / width, 0, 1)
    return u**3 * (10 - 15 * u + 6 * u**2)


class Pretended:
    """Sends what a browser sends, with its habits: ``iphone`` turns the acceleration around,
    ``alpha_is_z`` counts the turn rates the other way."""

    def __init__(self, path=table, seconds=30.0, iphone=False, alpha_is_z=False, gps=False, seed=0):
        rng = np.random.default_rng(seed)
        fine = np.arange(0, seconds, 0.002)
        position, R = path(fine)  # columns of R: forward, left, up
        a = np.gradient(np.gradient(position, fine, axis=0), fine, axis=0)
        body = np.einsum("nji,nj->ni", R, a - GRAVITY)
        change = np.einsum("nji,njk->nik", R[:-1], R[1:]) / 0.002
        w = np.stack([change[:, 2, 1], change[:, 0, 2], change[:, 1, 0]], -1)
        w = np.vstack([w, w[-1:]])
        k = np.arange(0, len(fine), 8)  # 62.5 Hz, like Android
        self.t, self.position, self.rotation = fine[k], position[k], R[k]

        def device(v):  # x right, y top, z out of the screen
            return np.stack([-v[:, 1], v[:, 0], v[:, 2]], -1)

        accel = device(body[k]) + rng.normal(0, 0.06, 3) + rng.normal(0, 0.03, (len(k), 3))
        rates = np.degrees(
            device(w[k]) + rng.normal(0, 0.003, 3) + rng.normal(0, 0.002, (len(k), 3))
        )
        accel, rates = accel * rng.normal(1, 0.005, 3), rates * rng.normal(1, 0.01, 3)
        accel, rates = np.round(accel, 1), np.round(rates, 1)
        if iphone:
            accel = -accel
        if alpha_is_z:  # beta, gamma, alpha are x, y, z
            rates = rates[:, [2, 0, 1]]
        self.motion = np.column_stack([self.t, accel, rates])
        self.angles = [
            [t, *_angles(D), not iphone, _compass(D) if iphone else None]
            for t, D in zip(self.t, _device_rotation(self.rotation), strict=True)
        ]
        self.gps = self._fixes(rng, seconds) if gps else []

    def _fixes(self, rng, seconds):
        frame, rows, error = LocalFrame(), [], rng.normal(0, 2, 3)
        frame.from_latlon(*HERE)
        for t in np.arange(2.0, seconds - 1, 1.0):
            i = np.searchsorted(self.t, t)
            error = 0.98 * error + rng.normal(0, 0.4, 3)
            v = (self.position[i + 5] - self.position[i - 5]) / (self.t[i + 5] - self.t[i - 5])
            v = v[:2] + rng.normal(0, 0.15, 2)
            course = np.degrees(np.arctan2(v[0], v[1])) % 360
            lat, lon, height = frame.to_latlon(self.position[i] + error)
            rows.append([t, lat, lon, height, 5.0, 8.0, np.hypot(*v), course])
        return rows

    def news(self, t0, t1):
        """What the phone sends between two times. GPS arrives a second late."""

        def between(rows, late=0.0):
            return [list(r) for r in rows if t0 <= r[0] + late < t1]

        return {
            "session": "pretended",
            "motion": between(self.motion),
            "angles": between(self.angles),
            "gps": between(self.gps, 1.0),
        }


def _device_rotation(R):
    return np.stack([-R[:, :, 1], R[:, :, 0], R[:, :, 2]], -1)


def _angles(D):
    """alpha, beta, gamma of the standard, rounded as browsers do."""
    beta = np.arcsin(np.clip(D[2, 1], -1, 1))
    gamma = np.arctan2(-D[2, 0], D[2, 2])
    alpha = np.arctan2(-D[0, 1], D[1, 1])
    return [round(float(np.degrees(v)), 1) for v in (alpha % (2 * np.pi), beta, gamma)]


def _compass(D):
    return round(float(np.degrees(np.arctan2(D[0, 1], D[1, 1])) % 360), 1)
