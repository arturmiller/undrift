"""Steer an underwater vehicle with the keyboard and watch undrift find out where it is.

Run with: uv run examples/underwater/play.py [ekf|ukf|particles]
"""

import sys
import time
import webbrowser
from collections import deque

import numpy as np
from cockpit import Cockpit, pose

from undrift import DVL, GPS, IMU, Depth, Magnetometer, Message, Robot, Start
from undrift.motion import GRAVITY_W
from undrift.parts import layout_of, values_of
from undrift.state import State, rotation_from_rpy, so3_log

# ---------------------------------------------------------------- what undrift is told

FIELD = (0.2e-6, 18e-6, -46e-6)  # tesla: the field of the earth to the east, north and up
SENSORS = {
    "GPS": GPS("/fix", at=(0.0, 0.0, 0.3)),
    "DVL": DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
    "Depth": Depth("/depth", at=(-0.3, 0.0, 0.1)),
    "Magnetometer": Magnetometer("/mag", at=(0.2, 0.0, 0.1), field=FIELD, bias=0.05),
}
auv = Robot(IMU("/imu", at=(0.4, 0.1, 0.0)), *SENSORS.values())

# Wrong on purpose: by 3 metres and 10 degrees
start = Start((2.0, -2.0, 0.0), 10.0, position_std=3.0, yaw_std_deg=10.0, velocity_std=0.3)

# ---------------------------------------------------------------- the simulated vehicle

STEP = 0.01  # seconds. The IMU measures in every step, the others in every n-th
EVERY = {"/fix": 100, "/dvl": 20, "/depth": 10, "/mag": 10}
FASTEST = {"forward": 1.5, "left": 0.5, "up": 0.5, "turn": 0.5}  # m/s and rad/s
SEABED = -20.0
ANTENNA = 0.3  # metres above the middle of the vehicle


class Vehicle:
    """Follows the wanted speeds slowly, and measures with noise and biases.

    The IMU gets its values from the path of its own mounting point, not from the
    equations that undrift uses.
    """

    def __init__(self, robot, seed=None):
        self.robot, self.random = robot, np.random.default_rng(seed)
        self.k = 0
        self.speed = np.zeros(4)  # forward, left, up, turn
        self.yaw, self.position_w = 0.0, np.array([0.0, 0.0, -0.1])
        self.path = deque(maxlen=3)  # the last poses, to differentiate them
        imu = robot.imus["/imu"]
        imu_bias = np.concatenate([imu.gyro_bias.start, imu.accel_bias.start])
        self.imu_bias = self.random.normal(size=6) * imu_bias
        # What the sensors bring, for example the field of the vehicle itself
        self.layout = layout_of(robot.sensors.values())
        size = values_of(self.layout, robot.sensors.values())[0][9:]
        self.errors = self.random.normal(size=len(size)) * size

    def step(self, wanted, off=()) -> list[Message]:
        """Move on by one step. Returns what the sensors measure, except those in ``off``."""
        target = np.array([wanted[name] * fastest for name, fastest in FASTEST.items()])
        # Slow down in time before the surface and the seabed
        target[2] = np.clip(target[2], SEABED + 1 - self.position_w[2], -0.1 - self.position_w[2])
        self.speed += (target - self.speed) * STEP / 1.0
        self.yaw += self.speed[3] * STEP
        t = self.k * STEP
        waves = np.exp(self.position_w[2])  # they rock the vehicle at the surface
        roll = 0.04 * waves * np.sin(1.3 * t) - 0.1 * self.speed[1]
        pitch = 0.03 * waves * np.sin(0.9 * t) - 0.15 * self.speed[2]
        C_wb = rotation_from_rpy(roll, pitch, self.yaw)
        level = rotation_from_rpy(0, 0, self.yaw)
        self.position_w = self.position_w + level @ self.speed[:3] * STEP
        self.path.append((C_wb, self.position_w))
        self.k += 1
        return self._measure(t - STEP, off) if len(self.path) == 3 else []

    def _measure(self, t, off):
        (C0_wb, p0_w), (C_wb, p_w), (C2_wb, p2_w) = self.path
        gyro_b = so3_log(C0_wb.T @ C2_wb) / (2 * STEP)
        imu = self.robot.imus["/imu"]
        q_w = [p + C @ imu.at for C, p in self.path]
        accel_b = C_wb.T @ ((q_w[0] - 2 * q_w[1] + q_w[2]) / STEP**2 - GRAVITY_W)
        noise = np.repeat(imu.noise, 3) / np.sqrt(STEP) * self.random.normal(size=6)
        value = np.concatenate([gyro_b, accel_b]) + self.imu_bias + noise
        messages = [Message(t, imu.topic, value)]

        velocity_w = (p2_w - p0_w) / (2 * STEP)
        vector = np.concatenate([velocity_w, p_w, self.errors])
        self.true = State(C_wb, vector, self.layout, gyro_b)
        for topic, sensor in self.robot.sensors.items():
            if topic in off or self.k % EVERY[topic]:
                continue
            if topic == "/fix" and self.position_w[2] + ANTENNA < 0:
                continue  # radio waves do not get into the water
            z = sensor.expected(self.true)
            z = z + np.sqrt(np.diag(sensor.R)) * self.random.normal(size=len(z))
            messages.append(Message(t, topic, sensor.message_value(z)))
        return messages


def main(filter="ekf"):
    vehicle, estimator = Vehicle(auv), auv.estimator(start, filter)
    cockpit = Cockpit()
    print(f"Open {cockpit.address} and steer. Stop with Ctrl+C.")
    webbrowser.open(cockpit.address)
    begin = time.monotonic()
    while True:
        late = time.monotonic() - begin - vehicle.k * STEP
        if late > 0.5:  # this computer is too slow, or was asleep
            begin += late
        for _ in range(int(late / STEP)):
            wanted, off = cockpit.wanted(), {SENSORS[name].topic for name in cockpit.off()}
            for message in vehicle.step(wanted, off):
                estimator.process(message)
        if estimator.t is not None:
            x, true = estimator.x, vehicle.true
            cockpit.show(
                t=estimator.t,
                true=pose(true.position_w(), true.C_wb),
                estimate=pose(x.position_w(), x.C_wb),
                sensors=list(SENSORS),
                unsure=np.sqrt(np.trace(estimator.P_xx[6:9, 6:9])),
                speed=np.linalg.norm(true.velocity_w()),
                gps=vehicle.position_w[2] + ANTENNA >= 0,
                seabed=SEABED,
                events=[f"{t:.0f} s: {text}" for t, text in estimator.events[-3:]],
            )
        time.sleep(0.01)


if __name__ == "__main__":
    try:
        main(*sys.argv[1:2])
    except KeyboardInterrupt:
        pass
