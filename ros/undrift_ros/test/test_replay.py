"""Replaying a bag gives the same result as the messages themselves."""

import numpy as np
from geometry_msgs.msg import PointStamped
from rclpy.serialization import serialize_message
from rclpy.time import Time
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import Imu
from undrift_ros import replay

from undrift import GPS, IMU, Robot, sim


def test_replay(tmp_path):
    robot = Robot(IMU("/imu", at=(0, 0, 0)), GPS("/position", at=(0, 0, 0.5)))
    truth = sim.rover_drive(5)
    messages = sim.record(robot, truth, {"/position": 5})
    writer = SequentialWriter()
    writer.open(StorageOptions(uri=str(tmp_path / "bag")), ConverterOptions("", ""))
    types = {"/imu": "sensor_msgs/msg/Imu", "/position": "geometry_msgs/msg/PointStamped"}
    for i, (topic, name) in enumerate(types.items()):
        writer.create_topic(TopicMetadata(id=i, name=topic, type=name, serialization_format="cdr"))
    for m in messages:
        v = m.value.tolist()
        if m.topic == "/imu":
            msg = Imu()
            w, a = msg.angular_velocity, msg.linear_acceleration
            w.x, w.y, w.z, a.x, a.y, a.z = v
        else:
            msg = PointStamped()
            msg.point.x, msg.point.y, msg.point.z = v
        t = round(m.t * 1e9)
        msg.header.stamp = Time(nanoseconds=t).to_msg()
        writer.write(m.topic, serialize_message(msg), t)
    del writer

    start = sim.uncertain_start(truth)
    a, b = robot.run(messages, start), replay(robot, tmp_path / "bag", start)
    assert len(a.estimates) == len(b.estimates)
    np.testing.assert_allclose(a.position_w, b.position_w, atol=1e-6)
