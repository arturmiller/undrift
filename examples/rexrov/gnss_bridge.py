"""Publishes the GNSS of POSIM as sensor_msgs/NavSatFix.

POSIM sends an array: schema, epoch, time of the measurement, state (3 is a
fix), latitude, longitude, height, three velocities, horizontal and vertical
variance, and more.
"""

import rclpy
from gz.msgs.double_v_pb2 import Double_V
from gz.transport import Node as GzNode
from rclpy.time import Time
from sensor_msgs.msg import NavSatFix, NavSatStatus

if __name__ == "__main__":
    rclpy.init()
    node = rclpy.create_node("gnss_bridge")
    publisher = node.create_publisher(NavSatFix, "/model/rexrov/fix", 10)

    def forward(msg):
        d = msg.data
        fix = d[3] == 3
        out = NavSatFix()
        out.header.stamp = Time(nanoseconds=round(d[2] * 1e9)).to_msg()
        out.header.frame_id = "gnss_link"
        out.status.status = NavSatStatus.STATUS_FIX if fix else NavSatStatus.STATUS_NO_FIX
        out.latitude, out.longitude, out.altitude = d[4], d[5], d[6]
        if fix:
            out.position_covariance[0] = out.position_covariance[4] = d[10]
            out.position_covariance[8] = d[11]
            out.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        publisher.publish(out)

    gz = GzNode()
    gz.subscribe(Double_V, "/model/rexrov/gnss", forward)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
