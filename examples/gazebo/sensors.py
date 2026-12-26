#!/usr/bin/env python3
"""Turns what Gazebo measures into what the sensors of a real vehicle would send.

Gazebo has no sensor for water pressure, and its GPS also works under water. The keys 1 to 4
switch sensors off and on again.
"""

import random

import rclpy
from geometry_msgs.msg import PointStamped
from marine_acoustic_msgs.msg import Dvl
from rclpy.node import Node
from ros_gz_interfaces.msg import Altimeter
from sensor_msgs.msg import MagneticField, NavSatFix
from std_msgs.msg import Int32

KEYS = {ord("1"): "/fix", ord("2"): "/dvl", ord("3"): "/depth", ord("4"): "/mag"}
METRE = 1 / 111_200  # in degrees of latitude
DEPTH_NOISE, GPS_NOISE = 0.02, (0.5, 0.5, 1.0)  # metres


class Sensors(Node):
    def __init__(self):
        super().__init__("sensors")
        self.off = set()
        self.out = {}
        self.create_subscription(Int32, "/key", self.switch, 10)
        for topic, type_, change in [
            ("/fix", NavSatFix, self.fix),
            ("/dvl", Dvl, lambda msg: msg),
            ("/depth", Altimeter, self.depth),
            ("/mag", MagneticField, lambda msg: msg),
        ]:
            sent = PointStamped if topic == "/depth" else type_
            self.out[topic] = self.create_publisher(sent, topic, 10)
            self.create_subscription(
                type_, f"/gazebo{topic}", lambda msg, a=(topic, change): self.pass_on(msg, *a), 10
            )

    def switch(self, key):
        if key.data in KEYS:
            topic = KEYS[key.data]
            self.off ^= {topic}
            self.get_logger().info(f"{topic} is {'off' if topic in self.off else 'on'}")

    def pass_on(self, msg, topic, change):
        changed = change(msg)
        if changed is not None and topic not in self.off:
            self.out[topic].publish(changed)

    def depth(self, msg):
        height = msg.vertical_reference + msg.vertical_position
        depth = PointStamped(header=msg.header)
        depth.point.z = -height + random.gauss(0, DEPTH_NOISE)
        return depth

    def fix(self, msg):
        if msg.altitude < 0:
            return None  # radio waves do not get into the water
        east, north, up = (random.gauss(0, std) for std in GPS_NOISE)
        msg.latitude += north * METRE
        msg.longitude += east * METRE / 0.585  # the cosine of the latitude
        msg.altitude += up
        msg.position_covariance = [0.0] * 9
        msg.position_covariance[::4] = [std**2 for std in GPS_NOISE]
        msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        return msg


if __name__ == "__main__":
    rclpy.init()
    try:
        rclpy.spin(Sensors())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
