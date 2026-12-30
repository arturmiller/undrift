"""A pretended phone, to try the demo and the tests without a real one."""

import cv2
import numpy as np
from marker import BACK, CELLS, LENS, NUMBER

from undrift import LocalFrame
from undrift.motion import GRAVITY_W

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


def stage(t):
    """In front of a computer: upright, moved around, turned away from 14 to 20 s, put back."""
    on = _step(t, 4, 1) * (1 - _step(t, 27, 1))
    position = np.stack(
        [
            0.25 * on * np.sin(0.9 * (t - 4)),
            0.35 * on * np.sin(1.3 * (t - 4)),
            0.12 * on * np.sin(2.1 * (t - 4)),
        ],
        -1,
    )
    away = np.radians(75) * (_step(t, 14, 1) - _step(t, 19, 1))
    look = _rotations(0.1 * on * np.sin(1.7 * t), 0.15 * on * np.sin(1.1 * t) - 0.1, away)
    upright = np.array([[0, 0, -1.0], [0, 1, 0], [1, 0, 0]])  # the back looks to the east
    return position, look @ upright


SCREEN = np.array([1.1, 0.1, -0.1])  # the middle of the marker for `stage`
TILTED = np.array([[0, 0.34, -0.94], [-1, 0, 0], [0, 0.94, 0.34]])  # right, up, out of the screen
WIDTH = 0.155  # metres


def picture(position_w, C_wb, focal=0.82, size=(720, 960), noise=None):
    """What the camera sees of the marker, as a JPEG file. Upright, ``size``: width, height."""
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    cell = 40
    page = np.full(((CELLS + 2) * cell,) * 2, 255, np.uint8)
    page[cell:-cell, cell:-cell] = cv2.aruco.generateImageMarker(book, NUMBER, CELLS * cell)
    n, half = len(page), WIDTH / 2 * (CELLS + 2) / CELLS
    corners = np.array([[-half, half], [half, half], [half, -half], [-half, -half]])
    there_w = SCREEN + corners @ TILTED[:, :2].T
    seen = (there_w - position_w - C_wb @ LENS) @ C_wb @ BACK
    image = np.full(size[::-1], 90, np.uint8)
    if np.all(seen[:, 2] > 0.05):
        f, middle = focal * max(size), (np.array(size) - 1) / 2
        flat = seen[:, :2] / seen[:, 2:] * f + middle
        square = np.array([[0, 0], [n, 0], [n, n], [0, n]]) - 0.5
        M = cv2.getPerspectiveTransform(square.astype(np.float32), flat.astype(np.float32))
        cv2.warpPerspective(page, M, size, image, cv2.INTER_AREA, cv2.BORDER_TRANSPARENT)
    image = cv2.GaussianBlur(image, (0, 0), 1.0)
    if noise is not None:
        image = np.clip(image + noise.normal(0, 4, image.shape), 0, 255).astype(np.uint8)
    return cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])[1].tobytes()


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
        position_w, C_wb = path(fine)  # columns of C_wb: forward, left, up
        a_w = np.gradient(np.gradient(position_w, fine, axis=0), fine, axis=0)
        accel_b = np.einsum("nji,nj->ni", C_wb, a_w - GRAVITY_W)
        change = np.einsum("nji,njk->nik", C_wb[:-1], C_wb[1:]) / 0.002
        w_b = np.stack([change[:, 2, 1], change[:, 0, 2], change[:, 1, 0]], -1)
        w_b = np.vstack([w_b, w_b[-1:]])
        k = np.arange(0, len(fine), 8)  # 62.5 Hz, like Android
        self.t, self.position_w, self.C_wb = fine[k], position_w[k], C_wb[k]

        def device(v):  # x right, y top, z out of the screen
            return np.stack([-v[:, 1], v[:, 0], v[:, 2]], -1)

        accel = device(accel_b[k]) + rng.normal(0, 0.06, 3) + rng.normal(0, 0.03, (len(k), 3))
        rates = np.degrees(
            device(w_b[k]) + rng.normal(0, 0.003, 3) + rng.normal(0, 0.002, (len(k), 3))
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
            for t, D in zip(self.t, _device_rotation(self.C_wb), strict=True)
        ]
        self.gps = self._fixes(rng, seconds) if gps else []

    def _fixes(self, rng, seconds):
        frame, rows, error = LocalFrame(), [], rng.normal(0, 2, 3)
        frame.from_latlon(*HERE)
        for t in np.arange(2.0, seconds - 1, 1.0):
            i = np.searchsorted(self.t, t)
            error = 0.98 * error + rng.normal(0, 0.4, 3)
            v = (self.position_w[i + 5] - self.position_w[i - 5]) / (self.t[i + 5] - self.t[i - 5])
            v = v[:2] + rng.normal(0, 0.15, 2)
            course = np.degrees(np.arctan2(v[0], v[1])) % 360
            lat, lon, height = frame.to_latlon(self.position_w[i] + error)
            rows.append([t, lat, lon, height, 5.0, 8.0, np.hypot(*v), course])
        return rows

    def pictures(self, t0, t1, every=0.1, late=0.11):
        """The time and the picture. Cameras are slow, so what it shows is older than its time."""
        rng = np.random.default_rng(round(t0 * 1000))
        for t in np.arange(np.ceil(t0 / every), np.ceil(t1 / every)) * every:
            i = np.searchsorted(self.t, t - late)
            yield t, picture(self.position_w[i], self.C_wb[i], noise=rng)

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


def _device_rotation(C_wb):
    return np.stack([-C_wb[:, :, 1], C_wb[:, :, 0], C_wb[:, :, 2]], -1)


def _angles(D):
    """alpha, beta, gamma of the standard, rounded as browsers do."""
    beta = np.arcsin(np.clip(D[2, 1], -1, 1))
    gamma = np.arctan2(-D[2, 0], D[2, 2])
    alpha = np.arctan2(-D[0, 1], D[1, 1])
    return [round(float(np.degrees(v)), 1) for v in (alpha % (2 * np.pi), beta, gamma)]


def _compass(D):
    return round(float(np.degrees(np.arctan2(D[0, 1], D[1, 1])) % 360), 1)
