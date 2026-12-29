"""Steer the RexROV in Gazebo with the keyboard and watch undrift find out where it is.

Runs inside the POSIM container, see README.md. usage: play.py <model file> [ekf|ukf|particles]
"""

import sys
from pathlib import Path

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from pilot import Thrusters, wrap
from rexrov import NAME, rexrov, start
from undrift_ros.convert import rotation, seconds
from undrift_ros.node import UndriftNode

sys.path.append(str(Path(__file__).parent.parent / "underwater"))
from cockpit import Cockpit, pose  # noqa: E402

SENSORS = {"GPS": "fix", "DVL": "dvl/velocity", "Depth": "sea_pressure"}
SENSORS |= {"Magnetometer": "magnetometer"}
FORWARD, LEFT, UP, TURN = 0.8, 0.4, 0.35, 0.25  # m/s and rad/s
DEEPEST = 28.0


class Play(UndriftNode):
    """The node of undrift, with a page to steer. The page also gets the true position."""

    def __init__(self, model, filter):
        super().__init__(rexrov(), start, filter)
        self.cockpit = Cockpit(host="0.0.0.0")  # so that it can be reached from outside
        self.thrusters = Thrusters(self, model)
        self.last, self.heading, self.depth = None, 0.0, 0.3
        self.true = self.estimate = None
        self.create_subscription(Odometry, f"{NAME}/odometry", self.steer, 10)

    def _receive(self, msg, topic, *others):
        if topic not in {f"{NAME}/{SENSORS[name]}" for name in self.cockpit.off()}:
            super()._receive(msg, topic, *others)

    def _publish(self, estimate):
        super()._publish(estimate)
        self.estimate = estimate

    def steer(self, msg):
        t, self.true = seconds(msg.header.stamp), msg
        dt = 0.05 if self.last is None else t - self.last
        if dt < 0.04:
            return
        self.last, dt = t, min(dt, 0.2)
        wanted = self.cockpit.wanted()
        self.heading = wrap(self.heading + wanted["turn"] * TURN * dt)
        self.depth = float(np.clip(self.depth - wanted["up"] * UP * dt, 0.3, DEEPEST))
        forward, left = wanted["forward"] * FORWARD, wanted["left"] * LEFT
        self.thrusters.steer(msg, dt, forward, left, self.heading, self.depth)
        if self.estimate is not None:
            self.show(msg)

    def show(self, msg):
        p, v, x = msg.pose.pose.position, msg.twist.twist.linear, self.estimate.x
        self.cockpit.show(
            t=self.last,
            model="rov",
            true=pose([p.x, p.y, p.z], rotation(msg.pose.pose.orientation)),
            estimate=pose(x.position_w(), x.C_wb),
            sensors=list(SENSORS),
            unsure=np.sqrt(np.trace(self.estimate.P_xx[6:9, 6:9])),
            speed=np.linalg.norm([v.x, v.y, v.z]),
            gps=p.z > -0.8,
            seabed=-30.0,
            events=[f"{t:.0f} s: {text}" for t, text in self.estimator.events[-3:]],
        )


if __name__ == "__main__":
    rclpy.init()
    node = Play(sys.argv[1], (sys.argv[2:] or ["ekf"])[0])
    print("\nOpen http://localhost:8000 and steer. Stop with Ctrl+C.\n", flush=True)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
