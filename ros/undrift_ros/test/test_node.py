"""The node on simulated messages, with the mounting positions from TF."""

import numpy as np
import pytest
import rclpy
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Imu, NavSatFix, NavSatStatus
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener
from undrift_ros import UndriftNode
from undrift_ros.convert import quaternion

from undrift import GPS, IMU, LocalFrame, NoSideSlip, Robot, Wheels, sim

IMU_AT, IMU_RPY = (0.4, 0.1, 0.3), (0, 0, 180)
ZERO = (54.18, 7.88, 0.0)


def rover(imu_at, gps_at, frame):
    return Robot(
        IMU("/imu", at=imu_at, rpy_deg=IMU_RPY if imu_at != "tf" else (0, 0, 0)),
        GPS("/fix", at=gps_at, frame=frame),
        Wheels("/wheels", at=(0, 0, 0)),
        NoSideSlip(at=(0, 0, 0)),
    )


class World(Node):
    """Publishes what the sensors of the simulated rover measure."""

    def __init__(self):
        super().__init__("world")
        self.pubs = {
            "/imu": self.create_publisher(Imu, "/imu", 50),
            "/fix": self.create_publisher(NavSatFix, "/fix", 50),
            "/wheels": self.create_publisher(TwistStamped, "/wheels", 50),
        }
        self.odometry = []
        self.create_subscription(Odometry, "/undrift/odometry", self.odometry.append, 500)
        self.static = StaticTransformBroadcaster(self)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.local = LocalFrame(*ZERO)

    def publish_mounts(self):
        imu = IMU("/imu", at=IMU_AT, rpy_deg=IMU_RPY)
        transforms = []
        for frame, at, R in [("imu", IMU_AT, imu.R_mount), ("gps", (0.6, 0, 0.8), np.eye(3))]:
            t = TransformStamped()
            t.header.frame_id, t.child_frame_id = "base_link", frame
            v, q = t.transform.translation, t.transform.rotation
            v.x, v.y, v.z = map(float, at)
            q.x, q.y, q.z, q.w = quaternion(R).tolist()
            transforms.append(t)
        self.static.sendTransform(transforms)

    def send(self, m):
        stamp = Time(nanoseconds=round(m.t * 1e9) + 10**9).to_msg()
        if m.topic == "/imu":
            msg = Imu()
            v = m.value.tolist()
            msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z = v[:3]
            a = msg.linear_acceleration
            a.x, a.y, a.z = v[3:]
            msg.header.frame_id = "imu"
        elif m.topic == "/fix":
            lat, lon, height = self.local.to_latlon(m.value)
            msg = NavSatFix(latitude=lat, longitude=lon, altitude=height)
            msg.status.status = NavSatStatus.STATUS_FIX
            msg.header.frame_id = "gps"
        else:
            msg = TwistStamped()
            msg.twist.linear.x = float(m.value[0])
        msg.header.stamp = stamp
        self.pubs[m.topic].publish(msg)


@pytest.fixture
def ros():
    rclpy.init()
    yield
    rclpy.try_shutdown()


def test_node_follows_the_rover(ros):
    truth = sim.rover_drive(20)
    known = rover(IMU_AT, (0.6, 0, 0.8), None)
    messages = sim.record(known, truth, {"/fix": 5, "/wheels": 20}, latency={"/fix": 0.1})
    world = World()
    start = sim.uncertain_start(truth)
    node = UndriftNode(rover("tf", "tf", LocalFrame(*ZERO)), start)
    executor = SingleThreadedExecutor()
    executor.add_node(world)
    executor.add_node(node)

    def spin(seconds):
        end = world.get_clock().now().nanoseconds + seconds * 1e9
        while world.get_clock().now().nanoseconds < end:
            executor.spin_once(timeout_sec=0.01)

    spin(1.0)
    world.publish_mounts()
    spin(1.0)
    for m in messages:
        world.send(m)
        for _ in range(10):  # IMU, odometry, TF twice, and more
            executor.spin_once(timeout_sec=0.0)
    spin(1.0)

    assert node.estimator is not None and node.estimator.late_messages == 0
    np.testing.assert_allclose(node.robot.sensors["/fix"].at, (0.6, 0, 0.8))
    assert len(world.odometry) > 3900  # 20 s at 200 Hz
    last = world.odometry[-1]
    t = last.header.stamp.sec + 1e-9 * last.header.stamp.nanosec - 1.0
    p = last.pose.pose.position
    # Without ROS the same messages give the same result, but for the start: the node misses a
    # few readings while it looks for the mounting positions.
    track = known.run(messages, start)
    i = np.searchsorted(track.t, t - 1e-3)
    assert t > 19.9
    np.testing.assert_allclose([p.x, p.y, p.z], track.position[i], atol=0.1)
    tf = world.buffer.lookup_transform("map", "base_link", Time()).transform.translation
    np.testing.assert_allclose([tf.x, tf.y, tf.z], [p.x, p.y, p.z], atol=0.1)
