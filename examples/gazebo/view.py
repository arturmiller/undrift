#!/usr/bin/env python3
"""What the windows show in addition: the vehicle in blue, where undrift thinks it is, the haze
of the water, and as topics how far undrift is off.

The things in Gazebo are only drawn, in its window. The sensors do not see them.
"""

import numpy as np
import rclpy
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.cameratrack_pb2 import CameraTrack
from gz.msgs10.marker_pb2 import Marker
from gz.msgs10.marker_v_pb2 import Marker_V
from gz.transport13 import Node as Gazebo
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Float64
from undrift_ros.convert import rotation, seconds

WATER = np.array([0.02, 0.24, 0.34])  # the background in world.sdf
HAZE = 0.16  # how much each of the shells hides
SHELLS = [50, 41, 34, 28, 23, 19, 15.5, 12.5, 10, 8]  # metres around the vehicle, far ones first
CAMERA = (-3.2, -1.6, 0.9)  # behind the vehicle, to its right, and above
PARTS = [  # of the blue vehicle: shape, position, size, and whether it lies along x
    (Marker.CAPSULE, (0, 0.13, 0.1), (0.13, 0.13, 0.5), True),
    (Marker.CAPSULE, (0, -0.13, 0.1), (0.13, 0.13, 0.5), True),
    (Marker.BOX, (0, 0, 0.1), (0.43, 0.21, 0.055), False),
    (Marker.BOX, (0, 0, -0.04), (0.46, 0.42, 0.12), False),
]


class View(Node):
    def __init__(self):
        super().__init__("view")
        self.gazebo = Gazebo()
        self.track = self.gazebo.advertise("/gui/track", CameraTrack)
        self.truth = self.estimate = None
        self.error = self.create_publisher(Float64, "/undrift/error", 10)
        self.expected = self.create_publisher(Float64, "/undrift/expected_error", 10)
        self.create_subscription(Odometry, "/truth", self.set_truth, 10)
        self.create_subscription(Odometry, "/undrift/odometry", self.set_estimate, 10)
        self.create_timer(0.05, self.draw)
        self.create_timer(1.0, self.follow)
        self.haze_at = None
        self.following = False

    def set_truth(self, msg):
        self.truth = msg
        if self.estimate is None:
            return
        late = seconds(msg.header.stamp) - seconds(self.estimate.header.stamp)
        p, v = msg.pose.pose.position, msg.twist.twist.linear
        true = np.array([p.x, p.y, p.z])
        true -= rotation(msg.pose.pose.orientation) @ [v.x, v.y, v.z] * late
        q = self.estimate.pose.pose.position
        P_xx = np.reshape(self.estimate.pose.covariance, (6, 6))
        self.error.publish(Float64(data=float(np.linalg.norm(true - [q.x, q.y, q.z]))))
        self.expected.publish(Float64(data=float(np.sqrt(np.trace(P_xx[:3, :3])))))

    def set_estimate(self, msg):
        self.estimate = msg

    def follow(self):
        """Tell the camera to follow, once it listens."""
        if self.truth is None or self.following or not self.track.has_connections():
            return
        msg = CameraTrack(track_mode=CameraTrack.FOLLOW_LOOK_AT, follow_pgain=0.05, track_pgain=0.2)
        msg.follow_target.name = msg.track_target.name = "rov"
        msg.follow_offset.x, msg.follow_offset.y, msg.follow_offset.z = CAMERA
        self.following = self.track.publish(msg)

    def draw(self):
        markers = Marker_V()
        if self.truth is not None:
            p = self.truth.pose.pose.position
            here = np.array([p.x, p.y])
            if self.haze_at is None or np.linalg.norm(here - self.haze_at) > 0.5:
                self.haze_at = here
                markers.marker.append(haze(here))
        if self.estimate is not None:
            markers.marker.extend(blue_vehicle(self.estimate.pose.pose))
        if markers.marker:
            done, _ = self.gazebo.request("/marker_array", markers, Marker_V, Boolean, 500)
            if not done:
                self.haze_at = None  # the window is not there yet


def marker(name, number, shape):
    m = Marker(ns=name, id=number, type=shape, action=Marker.ADD_MODIFY, visibility=Marker.GUI)
    m.scale.x = m.scale.y = m.scale.z = m.pose.orientation.w = 1.0
    return m


def haze(here):
    """Gazebo has no haze, so these are thin blue walls around the vehicle, one behind the other."""
    m = marker("haze", 1, Marker.TRIANGLE_LIST)
    m.pose.position.x, m.pose.position.y = here
    m.material.diffuse.a = m.material.ambient.a = HAZE
    glow = m.material.emissive
    glow.r, glow.g, glow.b = WATER * HAZE
    glow.a = HAZE
    angles = np.linspace(0, 2 * np.pi, 41)
    for radius in SHELLS:
        x, y = radius * np.cos(angles), radius * np.sin(angles)
        for i in range(40):
            j = i + 1
            for k, z in [(i, 0), (j, 0), (i, -30), (i, -30), (j, 0), (j, -30)]:
                m.point.add(x=x[k], y=y[k], z=z)
    return m


def blue_vehicle(pose):
    R, p, q = rotation(pose.orientation), pose.position, pose.orientation
    for i, (shape, at, size, lying) in enumerate(PARTS):
        m = marker("undrift", i + 1, shape)
        m.scale.x, m.scale.y, m.scale.z = size
        x, y, z = R @ at
        m.pose.position.x, m.pose.position.y, m.pose.position.z = p.x + x, p.y + y, p.z + z
        turned = np.array([q.w, q.x, q.y, q.z])
        if lying:  # turned by 90 degrees about y
            turned = np.array([q.w - q.y, q.x - q.z, q.y + q.w, q.z + q.x]) * np.sqrt(0.5)
        o = m.pose.orientation
        o.w, o.x, o.y, o.z = turned
        for color in (m.material.ambient, m.material.diffuse):
            color.r, color.g, color.b, color.a = 0.1, 0.35, 1.0, 0.55
        yield m


if __name__ == "__main__":
    rclpy.init()
    try:
        rclpy.spin(View())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
