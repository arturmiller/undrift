"""The node: sensor topics in, odometry and TF out."""

from __future__ import annotations

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from rosidl_runtime_py.utilities import get_message
from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener

from .convert import rotation, to_message, to_odometry, to_transform

# Best effort listens to any publisher. The long queue keeps IMU readings during a hiccup.
QOS = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT)


class UndriftNode(Node):
    """Estimates where the robot is and publishes it as ``~/odometry`` and in TF.

    The message types are looked up on the running system. A sensor with
    ``at="tf"`` gets its mounting position from TF, using the frame in the
    header of its first message.
    """

    def __init__(
        self,
        robot,
        start,
        filter="ekf",
        world_frame="map",
        base_frame="base_link",
        publish_tf=True,
        name="undrift",
        **options,
    ):
        super().__init__(name, **options)
        self.robot, self.start, self.filter = robot, start, filter
        self.world_frame, self.base_frame = world_frame, base_frame
        self.estimator = None  # until all mounting positions are known
        self._events = 0
        self._late = 0
        self._empty = set()  # topics that have sent an invalid measurement
        self._publisher = self.create_publisher(Odometry, "~/odometry", 10)
        self._broadcaster = TransformBroadcaster(self) if publish_tf else None
        self._tf = Buffer()
        self._listener = TransformListener(self._tf, self)
        self._missing = {**robot.imus, **robot.sensors, **robot.inputs}
        for topic, sensor in list(self._missing.items()):
            if hasattr(sensor, "every"):  # knowledge like NoSideSlip has no topic
                del self._missing[topic]
        self._search = self.create_timer(0.2, self._subscribe)
        self._waited = 0.0
        self._subscribe()

    def _subscribe(self):
        """Subscribe to the topics that have a publisher by now."""
        for topic in list(self._missing):
            publishers = self.get_publishers_info_by_topic(topic)
            if publishers:
                sensor, type_name = self._missing.pop(topic), publishers[0].topic_type
                self.create_subscription(
                    get_message(type_name),
                    topic,
                    lambda msg, a=(topic, type_name, sensor): self._receive(msg, *a),
                    QOS,
                )
                self.get_logger().info(f"Listening to {topic} ({type_name})")
        self._waited += 0.2
        if not self._missing:
            self._search.cancel()
        elif 5.0 < self._waited < 5.3:
            self.get_logger().warning(f"Nobody publishes {', '.join(self._missing)} yet")

    def _receive(self, msg, topic, type_name, sensor):
        if self.estimator is None and not self._mount(msg, sensor):
            return
        now = 1e-9 * self.get_clock().now().nanoseconds
        message = to_message(topic, type_name, msg, sensor, now)
        if topic not in self._empty and not np.all(np.isfinite(message.value)):
            self._empty.add(topic)
            self.get_logger().warning(f"Ignoring {topic} while it holds no valid measurement")
        for estimate in self.estimator.process(message):
            self._publish(estimate)
        for _, text in self.estimator.events[self._events :]:
            self.get_logger().warning(text)
        self._events = len(self.estimator.events)
        if self.estimator.late_messages > self._late:
            self._late = self.estimator.late_messages
            self.get_logger().warning(
                f"{self._late} messages came too late to be used, the last one on {topic}",
                throttle_duration_sec=5.0,
            )

    def _mount(self, msg, sensor) -> bool:
        """Look up mounting positions in TF. Returns whether everything is known."""
        if sensor.at_tf:
            frame = msg.header.frame_id
            try:
                t = self._tf.lookup_transform(self.base_frame, frame, Time(), Duration())
            except TransformException as e:
                self.get_logger().warning(
                    f"No mounting position for {sensor.topic} yet: {e}", throttle_duration_sec=5.0
                )
                return False
            p = t.transform.translation
            sensor.mount((p.x, p.y, p.z), rotation(t.transform.rotation))
            self.get_logger().info(f"{sensor.topic} is at {p.x:.3f} {p.y:.3f} {p.z:.3f} ({frame})")
        if any(s.at_tf for s in [*self.robot.imus.values(), *self.robot.sensors.values()]):
            return False
        self.estimator = self.robot.estimator(self.start, self.filter)
        return True

    def _publish(self, estimate):
        stamp = Time(nanoseconds=round(estimate.t * 1e9)).to_msg()
        odometry = to_odometry(estimate, stamp, self.world_frame, self.base_frame)
        self._publisher.publish(odometry)
        if self._broadcaster:
            self._broadcaster.sendTransform(to_transform(odometry))


def run(robot, start, **options):
    """Run the node until it is stopped. The options are those of :class:`UndriftNode`."""
    rclpy.init()
    node = UndriftNode(robot, start, **options)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
