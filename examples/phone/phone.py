"""A phone as a robot: turns what its browser says into measurements, and those into a position.

The robot looks along the phone: forward is the top edge, up comes out of the screen.
"""

import numpy as np
from marker import BACK, DELAY, FOCAL, LENS, TURNS, Eye, Marker

from undrift import GPS, IMU, Compass, LocalFrame, Message, Robot, Sensor, Start, Vector
from undrift.state import rotation_from_rpy

# ---------------------------------------------------------------- what undrift is told

MIDDLE = (0.0, 0.0, 0.0)
SLOW = 0.4  # m/s


class StandingStill(Sensor):
    """Not a device but knowledge: a phone on a table neither moves nor turns."""

    dim = 6
    noise = 0.01

    @staticmethod
    def h(x):
        return np.concatenate([x.velocity_w(), x.angular_velocity_b])


class InAHand(Sensor):
    """Without GPS the phone is probably in a room. Then it moves, but not fast and not for long."""

    dim = 3
    noise = SLOW

    @staticmethod
    def h(x):
        return x.velocity_w()


class WalkingSpeed(Sensor):
    """GPS also tells how fast the phone moves to the east and to the north."""

    dim = 2
    noise = 0.3
    error = Vector(1, start=0.2, lasts=20)

    @staticmethod
    def h(x, error):
        return x.velocity_w()[:2] + error


SENSORS = {  # name in the page: topics
    "GPS": ("/fix", "/speed"),
    "Compass": ("/compass",),
    "Standing still": ("/still", "/hand"),
    "Marker": ("/marker",),
}


def robot():
    return Robot(
        # Browsers round to 0.1 m/s² and 0.1 degrees/s, so that nobody can recognize a phone
        # by its sensors. The noise has to cover that. x of the phone is to its right.
        IMU("/imu", at=MIDDLE, rpy_deg=(0, 0, -90), gyro_noise=1e-2, accel_noise=1e-2,
            gyro_bias=0.02, accel_bias=Vector(3, start=0.1, drift=1e-3)),
        GPS("/fix", at=MIDDLE, offset=1.5),
        Compass("/compass", bias_deg=10.0, bias_walk=0.01),
        StandingStill("/still"),
        InAHand("/hand"),
        WalkingSpeed("/speed"),
        Marker("/marker"),
        max_delay=3.0,  # GPS takes a while
    )  # fmt: skip


# ---------------------------------------------------------------- what browsers do

# Which rotationRate belongs to x, y, z: alpha, beta, gamma in the standard, but
# some browsers and documents say that alpha is z
AXES = {"standard": [0, 1, 2], "alpha is z": [1, 2, 0]}
WINDOW = 0.4  # seconds without motion that count as standing still
STILL = {  # how much to trust "standing still": 3 times m/s, 3 times radians/s
    "table": np.diag([0.01] * 3 + [0.003] * 3) ** 2,
    "hand": np.diag([0.3] * 3 + [10.0] * 3) ** 2,  # slow movements look the same
}
COARSE = 20.0  # metres. Fixes that are less accurate are not used, like most of them indoors
ASLEEP = 1.0  # seconds without the motion sensors after which everything starts again


def rotation(alpha, beta, gamma):
    """From the phone to the world (east, north, up), as the standard defines the angles."""
    a, b, c = np.radians([alpha, beta, gamma])
    about_y = rotation_from_rpy(0, c, 0)
    return rotation_from_rpy(0, 0, a) @ rotation_from_rpy(b, 0, 0) @ about_y


class Phone:
    """Takes what the page of the phone sends, see ``phone.html``."""

    def __init__(self, filter="ekf"):
        self.filter, self.session = filter, None
        self.eye, self.size = Eye(), None
        self.restart()

    def restart(self, axes="standard"):
        self.estimator = None
        self.sign, self.up, self.axes = None, None, axes
        self.misfit, self.turned, self.before = dict.fromkeys(AXES, 0.0), np.zeros((0, 4)), None
        self.recent, self.still_since = [], None
        self.heading, self.north = None, 0.0
        self.seen, self.first_looks = -np.inf, []
        self.frame, self.origin = LocalFrame(), None
        self.fix, self.accuracy, self.gps_speed = None, None, 0.0
        self.first, self.t, self.rate = None, None, 0.0
        self.reminded = -np.inf

    def take(self, news, off=()):
        """``news`` holds lists of readings, ``off`` names of sensors that are switched off."""
        if news["session"] != self.session:  # Start was pressed
            self.session = news["session"]
            self.restart()
        off = {topic for name in off for topic in SENSORS[name]}
        readings = [(row[0], kind, row[1:]) for kind in ("angles", "motion", "gps")
                    for row in news.get(kind, [])]  # fmt: skip
        for t, kind, values in sorted(readings, key=lambda r: r[0]):
            for message in getattr(self, f"_{kind}")(t, *values):
                if self.estimator is not None and message.topic not in off:
                    self.estimator.process(message)

    # Each of these returns messages for undrift.

    def _angles(self, t, alpha, beta, gamma, absolute, compass):
        if None in (beta, gamma):
            return []
        R = rotation(alpha or 0.0, beta, gamma)
        self._check_axes(t, R[2])
        if abs(R[2, 1]) > 0.8:  # held upright, then the top edge has no heading
            return []
        if compass is not None:  # iPhone: degrees from north, clockwise
            self.heading = np.radians(90 - compass)
        elif absolute:
            self.heading = np.arctan2(R[1, 1], R[0, 1])
        else:
            return []
        if self.estimator is None or self.estimator.t is None:
            return []
        if self.north is None:  # it was not known at the start
            self.north = self.estimator.x.yaw - self.heading
        return [Message(t, "/compass", [self.heading + self.north], np.array([[0.2**2]]))]

    def _motion(self, t, ax, ay, az, *rates):
        if None in (ax, ay, az, *rates) or (self.t is not None and t <= self.t):
            return []
        if self.t is not None and t - self.t > ASLEEP:
            self.restart(self.axes)
        if self.sign is None:
            if self.up is None:
                return []  # wait for the angles, they tell where up is
            # iPhones turn the sign of the acceleration around
            self.sign = 1.0 if self.up @ [ax, ay, az] > 0 else -1.0
        if self.t is not None:
            self.rate += 0.05 * (1 / max(t - self.t, 1e-3) - self.rate)
        self.t = t
        gyro = np.radians(np.array(rates, float)[AXES[self.axes]])
        value = np.concatenate([gyro, self.sign * np.array([ax, ay, az], float)])
        self.turned = np.vstack([self.turned, [t, *np.radians(rates)]])[-200:]
        self.recent = [r for r in self.recent if r[0] > t - WINDOW] + [(t, value)]
        if self.estimator is None:
            self.first = self.first or t
            if not self.calm(t) and t - self.first < 5:
                return []
            self._begin(np.mean([v for _, v in self.recent], axis=0))
        messages = [Message(t, "/imu", value)]
        calm = self.calm(t)
        if calm == "hand" and t - self.seen < 0.5:
            calm = None  # the marker knows better how much a hand moves
        if calm:
            if self.still_since is None or t - self.still_since > 0.1:
                self.still_since = t
                messages.append(Message(t, "/still", np.zeros(6), STILL[calm]))
        else:
            self.still_since = None
        if self.fix is None and t - self.reminded > 1.0:
            self.reminded = t
            messages.append(Message(t, "/hand", np.zeros(3)))
        return messages

    def _gps(self, t, lat, lon, height, accuracy, height_accuracy, speed, course):
        self.accuracy, self.gps_speed = accuracy, speed or 0.0
        if accuracy > COARSE or self.estimator is None or self.estimator.t is None:
            return []
        if self.north != 0:
            return []  # east is not known, so GPS does not help
        z = self.frame.from_latlon(lat, lon, height or 0.0)
        if self.origin is None:  # the first fix is where undrift thinks the phone is now
            self.origin = self.estimator.x.position_w() - z
        z = z + self.origin
        self.fix = [*z, accuracy]
        # The accuracy is a radius that holds 95 % of the fixes, says the standard
        side = max(accuracy / 2, 1.0)
        up = 100.0 if height is None else max((height_accuracy or 20.0) / 2, 2.0)
        messages = [Message(t, "/fix", z, np.diag([side, side, up]) ** 2)]
        if speed is not None:
            a = np.radians(course) if course is not None and speed > 0.3 else 0.0
            messages.append(Message(t, "/speed", speed * np.array([np.sin(a), np.cos(a)])))
        return messages

    def calm(self, t):
        """Does the phone rest on something, or in a steady hand? A smooth ride feels the
        same, so GPS may object."""
        if t - self.recent[0][0] < 0.8 * WINDOW or self.gps_speed > 1.0:
            return None
        values = np.array([v for _, v in self.recent])
        turning, shaking = np.ptp(values[:, :3], axis=0).max(), values[:, 3:].std(axis=0).max()
        if turning < 0.02 and shaking < 0.08:
            return "table"
        steady = np.abs(values[:, :3]).max() < 0.15 and shaking < 0.15
        return "hand" if steady else None

    def look(self, t, picture, off=()):
        """Search the marker in a picture of the camera, taken at ``t``."""
        self.use(t, self.eye.find(picture, self.size), off)

    def use(self, t, found, off=()):
        """Tell undrift where the marker is. ``found`` is what :meth:`Eye.find` returns."""
        e, t = self.estimator, t - DELAY
        if not found or e is None or e.t is None:
            return
        marker = self.robot.sensors["/marker"]
        # The browser turns pictures, and one square can be seen in two ways. All possible
        # directions of the marker, as columns: right, up and out of the screen
        choices = [
            (place, turn, pixels, k, e.x.C_wb @ BACK @ TURNS[k] @ turn)
            for place, turn, pixels in found
            for k in range(4)
        ]
        if marker.C_wm is None:  # a screen stands upright
            best = max(choices[:4], key=lambda c: c[4][2, 1])
        else:
            best = max(choices, key=lambda c: np.sum(c[4] * marker.pose(e.x)[1]))
        place, turn, pixels, k, world = best
        middle, right, up = TURNS[k] @ place, *(TURNS[k] @ turn).T[:2]
        if marker.C_wm is None:
            here = e.x.position_w(LENS) + e.x.C_wb @ BACK @ middle
            looks = [look for look in self.first_looks if t - look[0] < 1.0] + [(t, here, world)]
            self.first_looks = looks
            places = np.array([look[1] for look in looks])
            if len(looks) < 5 or np.ptp(places, axis=0).max() > 0.1:
                return
            # Of several looks at a flat square the average is much better than one
            U, _, V = np.linalg.svd(np.mean([look[2] for look in looks], axis=0))
            marker.put(places.mean(axis=0), U @ np.diag([1, 1, np.linalg.det(U @ V)]) @ V)
        self.seen = t
        # How wrong a picture is: by a pixel, and because the phone moves meanwhile
        away = np.linalg.norm(middle)
        moves = away * np.linalg.norm(e.x.angular_velocity_b) + np.linalg.norm(e.x.velocity_w())
        across = 0.003 + 0.002 * away + 0.015 * moves
        ahead = across + 1.5 * away / pixels
        slant = 0.05 + 4 / pixels
        noise = np.diag([across, across, ahead] + [slant] * 6) ** 2
        if "Marker" not in off:
            e.process(Message(t, "/marker", np.concatenate([middle, right, up]), noise))

    def resize(self, size):
        """The marker is ``size`` metres wide, or None if none is shown."""
        if size and (self.size is None or abs(size / self.size - 1) > 0.01):
            self.size = size
            if self.estimator is not None and self.robot.sensors["/marker"].C_wm is not None:
                self.restart(self.axes)

    def _begin(self, mean):
        """The phone lies or is held still. Gravity tells how it is tilted."""
        right, top, out = mean[3:]
        forward, left = top, -right
        start = Start(
            position_std=0.01,
            velocity_std=0.05,
            yaw_deg=90.0 if self.heading is None else np.degrees(self.heading),
            yaw_std_deg=20.0,
            tilt_std_deg=3.0,
            roll_deg=np.degrees(np.arctan2(left, out)),
            pitch_deg=np.degrees(np.arctan2(-forward, np.hypot(left, out))),
        )
        self.north = None if self.heading is None else 0.0
        self.robot = robot()
        self.estimator = self.robot.estimator(start, self.filter)

    def _check_axes(self, t, up):
        """Find out which way the browser counts. ``up`` is the vertical, seen from the phone.

        The phone works out its angles by itself, so they are a second opinion.
        """
        self.up = up
        if self.before is not None:
            t0, up0 = self.before
            rows = self.turned[(self.turned[:, 0] > t0) & (self.turned[:, 0] <= t)]
            if t - t0 < 0.1:
                return
            if len(rows) > 2 and t - t0 < 0.5:
                turn = rows[:, 1:].mean(axis=0) * (t - t0)
                for name, axes in AXES.items():
                    self.misfit[name] += np.sum((up - up0 + np.cross(turn[axes], up0)) ** 2)
        self.before = t, up
        best = min(self.misfit, key=self.misfit.get)
        if best != self.axes and self.misfit[self.axes] > 0.05 > 5 * self.misfit[best]:
            self.restart(best)

    def _marker(self):
        """Where the marker is, and what was learned about the camera."""
        marker, x = self.robot.sensors["/marker"], self.estimator.x
        if marker.C_wm is None:
            return None
        position_w, C_wm = marker.pose(x)
        return {
            "position": position_w,
            "rotation": C_wm,
            "size": self.size,
            "seen": self.t - self.seen < 0.5,
            "lens": FOCAL / (1 - x[marker.lens][0]),
            "delay": DELAY + x[marker.delay][0],
        }

    def state(self):
        """For the page on the computer."""
        e = self.estimator
        if e is None or e.t is None:
            return {"session": self.session, "shown": self.size is not None}
        return {
            "t": e.t,
            "session": self.session,
            "estimate": {"position": e.x.position_w(), "rotation": e.x.C_wb},
            "unsure": np.sqrt(np.trace(e.P_xx[6:8, 6:8])),  # to the sides
            "speed": np.linalg.norm(e.x.velocity_w()),
            "fix": self.fix,
            "accuracy": self.accuracy,
            "coarse": self.accuracy is not None and self.accuracy > COARSE,
            "still": self.still_since is not None,
            "rate": self.rate,
            "sensors": list(SENSORS),
            "shown": self.size is not None,
            "marker": self._marker(),
            "events": [f"{t:.0f} s: {text}" for t, text in e.events[-2:]],
        }
