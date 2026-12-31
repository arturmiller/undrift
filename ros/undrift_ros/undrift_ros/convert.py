"""From ROS messages to undrift and back."""

from __future__ import annotations

import numpy as np
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry

from undrift import Compass, Message, Motion, Wheels
from undrift.state import move_origin

_CONVERTERS = {}


def converter(type_name):
    """Teach undrift another message type.

    The function gets the ROS message and the sensor, or the motion if it is its input. It
    returns the value and its covariance, or None for the covariance if it is unknown::

        @converter("my_msgs/msg/Altitude")
        def altitude(msg, sensor):
            return [msg.altitude], None
    """

    def add(function):
        _CONVERTERS[type_name] = function
        return function

    return add


def to_message(topic, type_name, msg, sensor, now=None) -> Message:
    """An undrift message. ``now`` is the time to use if the ROS message has none."""
    if type_name not in _CONVERTERS:
        raise TypeError(
            f"'{topic}' has the type {type_name}, which undrift_ros does not know. "
            "Teach it with @undrift_ros.converter."
        )
    value, covariance = _CONVERTERS[type_name](msg, sensor)
    t = seconds(msg.header.stamp) if hasattr(msg, "header") else now
    return Message(t, topic, np.asarray(value, dtype=float), covariance)


def seconds(stamp) -> float:
    return stamp.sec + 1e-9 * stamp.nanosec


def _known(covariance, shape):
    """In ROS, a covariance of zeros means unknown."""
    covariance = np.asarray(covariance, dtype=float).reshape(shape)
    return covariance if np.all(np.diag(covariance) > 0) else None


def _xyz(v):
    return [v.x, v.y, v.z]


@converter("sensor_msgs/msg/Imu")
def _imu(msg, sensor):
    if isinstance(sensor, Compass):  # the heading of an IMU that has its own filter
        R = rotation(msg.orientation)
        variance = msg.orientation_covariance[8]
        return [np.arctan2(R[1, 0], R[0, 0])], [[variance]] if variance > 0 else None
    return _xyz(msg.angular_velocity) + _xyz(msg.linear_acceleration), None


@converter("sensor_msgs/msg/NavSatFix")
def _nav_sat_fix(msg, sensor):
    if msg.status.status < 0:  # no fix, or the driver has not set the status
        return [np.nan] * 3, None
    covariance = None
    if msg.position_covariance_type != msg.COVARIANCE_TYPE_UNKNOWN:
        covariance = _known(msg.position_covariance, (3, 3))
    return [msg.latitude, msg.longitude, msg.altitude], covariance


@converter("sensor_msgs/msg/FluidPressure")
def _fluid_pressure(msg, sensor):
    return [msg.fluid_pressure], _known([msg.variance], (1, 1))


@converter("sensor_msgs/msg/MagneticField")
def _magnetic_field(msg, sensor):
    return _xyz(msg.magnetic_field), _known(msg.magnetic_field_covariance, (3, 3))


@converter("geometry_msgs/msg/PointStamped")
def _point(msg, sensor):
    return _xyz(msg.point)[3 - sensor.dim :], None  # a depth is in z


@converter("std_msgs/msg/Float64")
def _number(msg, sensor):
    return [msg.data], None


def _twist(twist, covariance, sensor):
    """Speed and turn rate for wheels, all six values for a motion, otherwise the velocity."""
    value = np.array(_xyz(twist.linear) + _xyz(twist.angular))
    if isinstance(sensor, Motion):
        return value, None
    axes = ([0, 5] if sensor.yaw_rate else [0]) if isinstance(sensor, Wheels) else [0, 1, 2]
    if covariance is not None:
        covariance = _known(np.reshape(covariance, (6, 6))[np.ix_(axes, axes)], (len(axes),) * 2)
    return value[axes], covariance


@converter("std_msgs/msg/Float64MultiArray")
def _numbers(msg, sensor):
    return list(msg.data), None


@converter("geometry_msgs/msg/WrenchStamped")
def _wrench_stamped(msg, sensor):
    return _xyz(msg.wrench.force) + _xyz(msg.wrench.torque), None


@converter("geometry_msgs/msg/Twist")
def _twist_alone(msg, sensor):
    return _twist(msg, None, sensor)


@converter("geometry_msgs/msg/TwistStamped")
def _twist_stamped(msg, sensor):
    return _twist(msg.twist, None, sensor)


@converter("geometry_msgs/msg/TwistWithCovarianceStamped")
@converter("nav_msgs/msg/Odometry")
def _twist_with_covariance(msg, sensor):
    return _twist(msg.twist.twist, msg.twist.covariance, sensor)


@converter("posim_interfaces/msg/DVL")
def _posim_dvl(msg, sensor):
    return _twist(msg.velocity.twist, msg.velocity.covariance, sensor)


@converter("marine_acoustic_msgs/msg/Dvl")
def _marine_acoustic_dvl(msg, sensor):
    if msg.num_good_beams == 0:  # it does not hear the seabed
        return [np.nan] * 3, None
    return _xyz(msg.velocity), _known(msg.velocity_covar, (3, 3))


def quaternion(R) -> np.ndarray:
    """Rotation matrix to x, y, z, w."""
    K = np.array(
        [
            [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
            [R[0, 1] + R[1, 0], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
            [R[0, 2] + R[2, 0], R[1, 2] + R[2, 1], R[2, 2] - R[0, 0] - R[1, 1], 0],
            [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], np.trace(R)],
        ]
    )
    q = np.linalg.eigh(K)[1][:, -1]
    return q if q[3] >= 0 else -q


def rotation(q) -> np.ndarray:
    """A ROS quaternion to a rotation matrix."""
    x, y, z, w = np.array([q.x, q.y, q.z, q.w]) / np.linalg.norm([q.x, q.y, q.z, q.w])
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def to_odometry(estimate, stamp, world_frame="map", base_frame="base_link") -> Odometry:
    """The estimate of base_link: pose in the world, velocity as seen from the robot."""
    x, P_xx, _ = move_origin(estimate.x, estimate.P_xx, np.zeros(3))
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = world_frame
    msg.child_frame_id = base_frame
    _fill(msg.pose.pose.position, x.position_w())
    _fill(msg.pose.pose.orientation, quaternion(x.C_wb), "xyzw")
    _fill(msg.twist.twist.linear, x.velocity_b())
    _fill(msg.twist.twist.angular, x.angular_velocity_b)

    pose = [6, 7, 8, 0, 1, 2]  # position, then rotation about the world axes, as in ROS
    msg.pose.covariance = P_xx[np.ix_(pose, pose)].ravel().tolist()
    # The velocity turns along with the orientation (see State), so this is all there is to it.
    J = np.zeros((6, x.dim))
    J[:3, x.layout["velocity_w"]] = x.C_wb.T
    J[3:] = x.angular_velocity_b_jacobian()
    msg.twist.covariance = (J @ P_xx @ J.T).ravel().tolist()
    return msg


def to_transform(odometry) -> TransformStamped:
    msg = TransformStamped()
    msg.header = odometry.header
    msg.child_frame_id = odometry.child_frame_id
    p = odometry.pose.pose.position
    _fill(msg.transform.translation, (p.x, p.y, p.z))
    msg.transform.rotation = odometry.pose.pose.orientation
    return msg


def _fill(target, values, names="xyz"):
    for name, value in zip(names, values, strict=True):
        setattr(target, name, float(value))
