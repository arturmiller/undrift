"""Turns a recorded dive into what robot_localization expects.

usage: python3 prepare.py <bag> <new bag>

robot_localization takes neither a DVL, water pressure, latitude and longitude
nor a magnetic field. So this script does what one would do for it:

- DVL: a twist in the frame of the DVL, its mounting position is in TF
- pressure: a pose with only z
- GNSS: a pose with only x and y
- magnetometer: a heading, corrected for the tilt that the accelerometer shows
- gyro: once as it is, once without the bias measured during the first 5 seconds,
  in which the vehicle does not turn
- compass: once as it is, once without the field of the vehicle. That comes from the
  true attitude, so it is better than any calibration in real life

The covariances are those of the original messages.
"""

import sys
from pathlib import Path

import numpy as np
from geometry_msgs.msg import PoseWithCovarianceStamped, TwistWithCovarianceStamped
from rclpy.serialization import serialize_message
from rclpy.time import Time
from rosbag2_py import ConverterOptions, SequentialWriter, StorageOptions, TopicMetadata
from sensor_msgs.msg import Imu

sys.path.insert(0, str(Path(__file__).parent.parent))
import rexrov  # noqa: E402
from undrift_ros.convert import quaternion, rotation, seconds, to_message  # noqa: E402
from undrift_ros.replay import read  # noqa: E402

from undrift.state import rotation_from_rpy  # noqa: E402

SHIFT = 100.0  # seconds, because a time of zero means "no time" in ROS
STILL = 5.0  # seconds without a turn at the start
TILT_STD = np.radians(1.0)
HEADING_STD, HEADING_STD_CALIBRATED = np.radians(4.0), np.radians(1.0)


def xyz(target, values):
    target.x, target.y, target.z = (float(v) for v in values)


def field_of_vehicle(messages, attitudes):
    """Least squares over the whole dive, with the true attitude."""
    t = np.array([a[0] for a in attitudes])
    A, b = [], []
    for m in messages:
        if m.topic == "magnetometer":
            R = attitudes[min(np.searchsorted(t, m.t), len(t) - 1)][1]
            A.append(np.hstack([R.T, np.eye(3)]))
            b.append(m.value)
    return np.linalg.lstsq(np.concatenate(A), np.concatenate(b), rcond=None)[0][3:]


def main(source, destination):
    robot = rexrov.rexrov()
    sensors = {**robot.imus, **robot.sensors}
    odometry = f"{rexrov.NAME}/odometry"
    # The time of arrival, in the time of the simulation
    clock = np.array([(now, seconds(m.header.stamp)) for _, _, m, now in read(source, [odometry])])
    messages = [
        to_message(topic, name, msg, sensors[topic], now)._replace(
            topic=topic.removeprefix(rexrov.NAME + "/")
        )
        for topic, name, msg, now in read(source, sensors)
    ]
    arrivals = [np.interp(now, clock[:, 0], clock[:, 1]) for _, _, _, now in read(source, sensors)]
    attitudes = [
        (seconds(m.header.stamp), rotation(m.pose.pose.orientation))
        for _, _, m, _ in read(source, [odometry])
    ]
    vehicle = field_of_vehicle(messages, attitudes)
    own = {t.removeprefix(rexrov.NAME + "/"): s for t, s in sensors.items()}
    still = [m.value[:3] for m in messages if m.topic == "imu" and m.t < STILL]
    gyro_bias = np.mean(still, axis=0)

    writer = SequentialWriter()
    writer.open(StorageOptions(uri=destination), ConverterOptions("", ""))
    twist, pose = "TwistWithCovarianceStamped", "PoseWithCovarianceStamped"
    types = {
        "/imu_raw": "sensor_msgs/msg/Imu",
        "/imu_gyro_calibrated": "sensor_msgs/msg/Imu",
        "/imu_all_calibrated": "sensor_msgs/msg/Imu",
        "/dvl": f"geometry_msgs/msg/{twist}",
        "/depth": f"geometry_msgs/msg/{pose}",
        "/gps": f"geometry_msgs/msg/{pose}",
    }
    for i, (topic, name) in enumerate(types.items()):
        writer.create_topic(TopicMetadata(id=i, name=topic, type=name, serialization_format="cdr"))

    down = np.array([0, 0, 9.8])  # smoothed accelerometer
    level, heading, last = np.eye(3), None, None
    north = np.arctan2(rexrov.FIELD[1], rexrov.FIELD[0])
    for arrival, m in zip(arrivals, messages, strict=True):
        stamp = Time(nanoseconds=round((m.t + SHIFT) * 1e9)).to_msg()
        out = {}
        if m.topic == "magnetometer":
            fields = level @ np.array([m.value, m.value - vehicle]).T
            heading = north - np.arctan2(fields[1], fields[0])
        elif m.topic == "imu":
            dt = 0.0 if last is None else m.t - last
            last = m.t
            down = down + min(1.0, dt / 1.0) * (m.value[3:] - down)
            roll = np.arctan2(down[1], down[2])
            pitch = np.arctan2(-down[0], np.hypot(down[1], down[2]))
            level = rotation_from_rpy(roll, pitch, 0.0)
            if heading is None:
                continue
            for topic, bias, yaw, yaw_std in (
                ("/imu_raw", 0.0, heading[0], HEADING_STD),
                ("/imu_gyro_calibrated", gyro_bias, heading[0], HEADING_STD),
                ("/imu_all_calibrated", gyro_bias, heading[1], HEADING_STD_CALIBRATED),
            ):
                msg = Imu()
                msg.header.frame_id = "base_link"
                q = quaternion(rotation_from_rpy(roll, pitch, yaw))
                (msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w) = (
                    float(v) for v in q
                )
                variance = [TILT_STD**2, TILT_STD**2, yaw_std**2]
                msg.orientation_covariance = np.diag(variance).ravel()
                xyz(msg.angular_velocity, m.value[:3] - bias)
                msg.angular_velocity_covariance = (np.eye(3) * 2e-3**2).ravel()
                xyz(msg.linear_acceleration, m.value[3:])
                msg.linear_acceleration_covariance = (np.eye(3) * 1.5e-2**2).ravel()
                out[topic] = msg
        else:
            reading = own[m.topic].read(m.value, m.covariance)
            if reading is None:
                continue
            z, R = reading
            covariance = np.zeros((6, 6))
            if m.topic == "dvl/velocity":
                msg = TwistWithCovarianceStamped()
                msg.header.frame_id = "dvl"
                xyz(msg.twist.twist.linear, z)
                covariance[:3, :3] = R
                msg.twist.covariance = covariance.ravel()
                out["/dvl"] = msg
            else:
                msg = PoseWithCovarianceStamped()
                msg.header.frame_id = "map"
                msg.pose.pose.orientation.w = 1.0
                if m.topic == "fix":
                    xyz(msg.pose.pose.position, z)
                    covariance[:3, :3] = R
                else:
                    msg.pose.pose.position.z = -float(z[0])
                    covariance[2, 2] = R[0, 0]
                msg.pose.covariance = covariance.ravel()
                out["/gps" if m.topic == "fix" else "/depth"] = msg
        for topic, msg in out.items():
            msg.header.stamp = stamp
            writer.write(topic, serialize_message(msg), round((arrival + SHIFT) * 1e9))


if __name__ == "__main__":
    main(*sys.argv[1:])
