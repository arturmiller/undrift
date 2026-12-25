"""Steers the RexROV along the demo dive with its eight thrusters.

It uses the true position from the simulator, so the dive does not depend on
undrift. The plan is a list of (seconds, speed, heading, depth) waypoints.
"""

import xml.etree.ElementTree as ET

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64
from undrift_ros.convert import rotation, seconds

from undrift.state import rotation_from_rpy

NAME = "/model/rexrov"
# From this time on: speed in m/s, heading in degrees (0 is east), depth in m
PLAN = [
    (0, 0.0, 0, 0.3),
    (8, 0.6, 0, 0.3),  # at the surface, with GNSS
    (30, 0.6, 90, 0.3),
    (50, 0.6, 90, 12.0),  # dive
    (90, 0.6, 0, 12.0),  # survey
    (100, 0.6, -90, 12.0),
    (130, 0.6, 0, 12.0),
    (140, 0.6, 90, 12.0),
    (170, 0.6, 180, 12.0),
    (190, 0.6, 180, 0.3),  # back up
]
END = 250


def thruster_matrix(path):
    """Force and torque on the vehicle (6) per newton of each thruster (8)."""
    model = ET.parse(path).getroot().find("model")
    columns = []
    for i in range(1, 9):
        joint = model.find(f"joint[@name='thruster{i}_joint']")
        link = model.find(f"link[@name='thruster{i}']")
        pose = np.array(link.find("pose").text.split(), dtype=float)
        axis = np.array(joint.find("axis/xyz").text.split(), dtype=float)
        force = rotation_from_rpy(*pose[3:]) @ axis
        columns.append(np.concatenate([force, np.cross(pose[:3], force)]))
    return np.array(columns).T


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class Thrusters:
    """Turns wanted speeds, heading and depth into the thrust of the eight thrusters."""

    def __init__(self, node, model):
        self.allocation = np.linalg.pinv(thruster_matrix(model), rcond=1e-3)
        self.publishers = [
            node.create_publisher(Float64, f"{NAME}/joint/thruster{i}_joint/cmd_thrust", 10)
            for i in range(1, 9)
        ]
        self.sums = np.zeros(2)  # integral of the depth and speed errors

    def steer(self, msg, dt, forward, left, heading, depth):
        """``msg`` is the true odometry."""
        R = rotation(msg.pose.pose.orientation)
        z = msg.pose.pose.position.z
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        yaw_error = wrap(heading - np.arctan2(R[1, 0], R[0, 0]))
        rising = R[2] @ [v.x, v.y, v.z]
        errors = np.array([-depth - z, forward - v.x])
        self.sums = np.clip(self.sums + errors * dt, -5, 5)
        surge = 1500 * errors[1] + 300 * self.sums[1]
        sway = 1500 * (left - v.y)
        heave = 2500 * errors[0] + 400 * self.sums[0] - 3000 * rising
        force = np.array([surge, sway, heave])
        torque = np.array([-300 * w.x, -300 * w.y, 1200 * yaw_error - 1200 * w.z])
        thrust = np.clip(self.allocation @ np.concatenate([force, torque]), -1500, 1500)
        for publisher, value in zip(self.publishers, thrust, strict=True):
            publisher.publish(Float64(data=float(value)))


class Pilot(Node):
    def __init__(self, model):
        super().__init__("pilot")
        self.thrusters = Thrusters(self, model)
        self.t0 = None
        self.last = -1.0
        self.heading, self.depth = 0.0, 0.3  # ramps towards the plan
        self.create_subscription(Odometry, f"{NAME}/odometry", self.steer, 10)

    def steer(self, msg):
        t = seconds(msg.header.stamp)
        self.t0 = t if self.t0 is None else self.t0
        t -= self.t0
        dt = t - self.last
        if dt < 0.04:
            return
        self.last, dt = t, min(dt, 0.2)
        if t > END:
            raise SystemExit
        speed, heading, depth = [p for p in PLAN if p[0] <= t][-1][1:]
        turn = wrap(np.radians(heading) - self.heading)
        self.heading += np.clip(turn, -0.2 * dt, 0.2 * dt)
        self.depth += np.clip(depth - self.depth, -0.35 * dt, 0.35 * dt)
        self.thrusters.steer(msg, dt, speed, 0.0, self.heading, self.depth)


if __name__ == "__main__":
    import sys

    rclpy.init()
    try:
        rclpy.spin(Pilot(sys.argv[1]))
    except (SystemExit, KeyboardInterrupt):
        pass
