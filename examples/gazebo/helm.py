#!/usr/bin/env python3
"""Steers the vehicle: keys in, thrust of the six thrusters out.

It uses the true position from Gazebo, so that steering does not depend on undrift.
With the argument "demo" it drives a round by itself until a key is pressed.
"""

import sys

import numpy as np
import rclpy
from marine_acoustic_msgs.msg import Dvl
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64, Int32
from undrift_ros.convert import rotation, seconds

UP, DOWN = 16777235, 16777237  # the arrow keys in Qt
KEYS = {  # key: (which speed, sign)
    ord("W"): ("forward", 1), ord("S"): ("forward", -1),
    ord("Q"): ("left", 1), ord("E"): ("left", -1),
    ord("A"): ("turn", 1), ord("D"): ("turn", -1),
    UP: ("up", 1), DOWN: ("up", -1),
}  # fmt: skip
FASTEST = {"forward": 1.0, "left": 0.4, "up": 0.4, "turn": 0.4}  # m/s and rad/s
REPEAT = 0.2  # seconds. Keys that come faster are one key that is held down
SHALLOWEST, LOWEST = 0.15, 1.5  # metres below the surface, and above the seabed

# Position, and the direction in which it pushes, for each thruster in rov.sdf
D = np.sqrt(0.5)
THRUSTERS = {
    "front_left": ((0.25, 0.2, -0.02), (D, -D, 0)),
    "front_right": ((0.25, -0.2, -0.02), (D, D, 0)),
    "rear_left": ((-0.25, 0.2, -0.02), (D, D, 0)),
    "rear_right": ((-0.25, -0.2, -0.02), (D, -D, 0)),
    "up_left": ((0, 0.14, 0.05), (0, 0, 1)),
    "up_right": ((0, -0.14, 0.05), (0, 0, 1)),
}
# Force and torque per newton of each thruster, and the way back
ALLOCATION = np.linalg.pinv(np.array([[*d, *np.cross(p, d)] for p, d in THRUSTERS.values()]).T)

# From this second on: speed in m/s, heading in degrees (0 is east) and depth in metres
DEMO = [
    (0, 0.0, 0, 0.2),
    (4, 0.8, 0, 0.2),  # at the surface, with GPS
    (14, 0.8, 90, 0.2),
    (24, 0.7, 90, 9.0),  # dive
    (38, 0.8, -20, 10.0),
    (60, 0.8, -120, 10.0),
    (80, 0.8, 150, 9.0),
    (95, 0.8, None, 0.2),  # come up again and go back to the start
]
ROUND = 145  # seconds


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Helm(Node):
    def __init__(self, demo=False):
        super().__init__("helm")
        self.wanted = dict.fromkeys(FASTEST, 0.0)  # each from -1 to 1
        self.demo = demo
        self.first = self.last = None
        self.heading, self.depth, self.altitude = 0.0, SHALLOWEST, np.inf
        self.sums = np.zeros(2)  # of the errors in speed and depth
        self.pressed = (None, 0.0)
        self.thrusters = [
            self.create_publisher(Float64, f"/thrust/{name}", 10) for name in THRUSTERS
        ]
        self.create_subscription(Int32, "/key", self.key, 10)
        self.create_subscription(Dvl, "/gazebo/dvl", self.above_seabed, 10)
        self.create_subscription(Odometry, "/truth", self.steer, 10)

    def key(self, msg):
        """Each press changes a speed by a half, like the telegraph of a ship. X stops."""
        now = 1e-9 * self.get_clock().now().nanoseconds
        (before, then), self.pressed = self.pressed, (msg.data, now)
        if msg.data == before and now - then < REPEAT:
            return
        if msg.data == ord("X"):
            self.wanted = dict.fromkeys(FASTEST, 0.0)
        elif msg.data in KEYS:
            name, sign = KEYS[msg.data]
            self.wanted[name] = float(np.clip(self.wanted[name] + sign / 2, -1, 1))
        else:
            return
        self.demo = False
        speeds = [f"{name} {value:+.0%}" for name, value in self.wanted.items() if value]
        self.get_logger().info(", ".join(speeds) or "stop")

    def above_seabed(self, msg):
        self.altitude = msg.altitude if msg.num_good_beams else np.inf

    def follow_demo(self, t, dt, p):
        """Returns the speed. Turns and dives smoothly towards the plan."""
        t = (t - self.first) % ROUND
        speed, heading, depth = [p for p in DEMO if p[0] <= t][-1][1:]
        if heading is None:
            heading = np.degrees(np.arctan2(-p.y, -p.x))
            if np.hypot(p.x, p.y) < 1.5:
                speed, heading = 0.0, np.degrees(self.heading)
        turn = wrap(np.radians(heading) - self.heading)
        self.heading = wrap(self.heading + np.clip(turn, -0.3 * dt, 0.3 * dt))
        self.depth += np.clip(depth - self.depth, -0.4 * dt, 0.4 * dt)
        return speed, 0.0

    def follow_keys(self, dt):
        speed = {name: value * FASTEST[name] for name, value in self.wanted.items()}
        self.heading = wrap(self.heading + speed["turn"] * dt)
        self.depth -= speed["up"] * dt
        return speed["forward"], speed["left"]

    def steer(self, msg):
        t = seconds(msg.header.stamp)
        if self.first is None:
            self.first = self.last = t
        dt = min(t - self.last, 0.2)
        self.last = t
        p, v, w = msg.pose.pose.position, msg.twist.twist.linear, msg.twist.twist.angular
        R = rotation(msg.pose.pose.orientation)
        forward, left = self.follow_demo(t, dt, p) if self.demo else self.follow_keys(dt)
        self.depth = np.clip(self.depth, SHALLOWEST, max(-p.z + self.altitude - LOWEST, 0.2))

        turn = wrap(self.heading - np.arctan2(R[1, 0], R[0, 0]))
        rising = R[2] @ [v.x, v.y, v.z]
        errors = np.array([forward - v.x, -self.depth - p.z])
        self.sums = np.clip(self.sums + errors * dt, -1, 1)
        surge = 150 * errors[0] + 90 * self.sums[0]
        sway = 200 * (left - v.y) + 100 * left
        heave = 250 * errors[1] + 40 * self.sums[1] - 200 * rising
        yaw = 40 * turn - 15 * w.z
        thrust = np.clip(ALLOCATION @ [surge, sway, heave, -4 * w.x, 0, yaw], -60, 60)
        for publisher, value in zip(self.thrusters, thrust, strict=True):
            publisher.publish(Float64(data=float(value)))


if __name__ == "__main__":
    rclpy.init()
    try:
        rclpy.spin(Helm("demo" in sys.argv))
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
