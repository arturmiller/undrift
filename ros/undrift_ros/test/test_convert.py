"""Conversions between ROS messages and undrift."""

from types import SimpleNamespace as Namespace

import numpy as np
import pytest
from geometry_msgs.msg import Twist, TwistWithCovarianceStamped, WrenchStamped
from sensor_msgs.msg import FluidPressure, Imu, MagneticField, NavSatFix
from std_msgs.msg import Float64MultiArray
from undrift_ros.convert import converter, quaternion, rotation, to_message, to_odometry

from undrift import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    Magnetometer,
    Motion,
    Pressure,
    Robot,
    Start,
    Wheels,
)
from undrift.state import rotation_from_rpy, so3_exp


class Q:
    def __init__(self, q):
        self.x, self.y, self.z, self.w = q


def test_quaternion_there_and_back():
    for w in np.random.default_rng(0).normal(size=(200, 3)) * 2:
        R = so3_exp(w)
        np.testing.assert_allclose(rotation(Q(quaternion(R))), R, atol=1e-12)
    # A quarter turn to the left.
    q = quaternion(rotation_from_rpy(0, 0, np.pi / 2))
    np.testing.assert_allclose(q, [0, 0, np.sqrt(0.5), np.sqrt(0.5)], atol=1e-12)


def test_imu():
    msg = Imu()
    msg.header.stamp.sec, msg.header.stamp.nanosec = 12, 500_000_000
    msg.angular_velocity.z, msg.linear_acceleration.x = 0.3, 1.5
    m = to_message("/imu", "sensor_msgs/msg/Imu", msg, IMU("/imu", at=(0, 0, 0)))
    assert m.t == 12.5
    np.testing.assert_allclose(m.value, [0, 0, 0.3, 1.5, 0, 0])


def test_gps_without_a_fix_is_no_measurement():
    gps = GPS("/fix", at=(0, 0, 0))
    msg = NavSatFix(latitude=54.0, longitude=8.0, altitude=1.0)
    msg.status.status = -1
    m = to_message("/fix", "sensor_msgs/msg/NavSatFix", msg, gps)
    assert gps.read(m.value, m.covariance) is None
    msg.status.status = 0
    msg.position_covariance = np.diag([4.0, 4.0, 9.0]).ravel()
    msg.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
    m = to_message("/fix", "sensor_msgs/msg/NavSatFix", msg, gps)
    np.testing.assert_allclose(m.value, [54, 8, 1])
    np.testing.assert_allclose(m.covariance, np.diag([4, 4, 9]))


def test_zero_covariance_means_unknown():
    msg = FluidPressure(fluid_pressure=2e5, variance=0.0)
    args = ("/p", "sensor_msgs/msg/FluidPressure", msg, Pressure("/p", at=(0, 0, 0)))
    assert to_message(*args).covariance is None
    msg.variance = 100.0
    assert to_message(*args).covariance == 100.0


def test_input_of_a_motion():
    class Driven(Motion):
        dim = 6
        noise = 0.05

        @staticmethod
        def f(x, u, dt):
            return x.driven(u[3:], u[:3], dt)

    motion = Driven("/cmd_vel")
    twist = Twist()
    twist.linear.x, twist.angular.z = 1.0, 0.2
    m = to_message("/cmd_vel", "geometry_msgs/msg/Twist", twist, motion, now=3.0)
    assert m.t == 3.0
    np.testing.assert_allclose(motion.read(m.value, m.covariance), [1, 0, 0, 0, 0, 0.2])
    wrench = WrenchStamped()
    wrench.wrench.force.y, wrench.wrench.torque.x = 5.0, 6.0
    m = to_message("/cmd_vel", "geometry_msgs/msg/WrenchStamped", wrench, motion)
    np.testing.assert_allclose(m.value, [0, 5, 0, 6, 0, 0])
    array = Float64MultiArray(data=[1.0, 2.0])
    m = to_message("/cmd_vel", "std_msgs/msg/Float64MultiArray", array, motion, now=1.0)
    np.testing.assert_allclose(m.value, [1, 2])


def test_twist_for_wheels_and_dvl():
    msg = TwistWithCovarianceStamped()
    msg.twist.twist.linear.x, msg.twist.twist.angular.z = 1.0, 0.2
    msg.twist.covariance = np.diag([1.0, 2, 3, 4, 5, 6]).ravel()
    name = "geometry_msgs/msg/TwistWithCovarianceStamped"
    at = (0, 0, 0)
    wheels = to_message("/o", name, msg, Wheels("/o", at=at, yaw_rate=True))
    np.testing.assert_allclose(wheels.value, [1.0, 0.2])
    np.testing.assert_allclose(wheels.covariance, np.diag([1, 6]))
    dvl = to_message("/o", name, msg, DVL("/o", at=at))
    np.testing.assert_allclose(dvl.value, [1, 0, 0])
    np.testing.assert_allclose(dvl.covariance, np.diag([1, 2, 3]))


def test_marine_acoustic_dvl():
    # Not every ROS has this package, and only these fields count
    msg = Namespace(
        header=Namespace(stamp=Namespace(sec=3, nanosec=0)),
        velocity=Namespace(x=1.0, y=0.1, z=-0.2),
        velocity_covar=np.diag([1.0, 2, 3]).ravel(),
        num_good_beams=4,
    )
    dvl = DVL("/dvl", at=(0, 0, 0))
    args = ("/dvl", "marine_acoustic_msgs/msg/Dvl", msg, dvl)
    m = to_message(*args)
    assert m.t == 3
    np.testing.assert_allclose(m.value, [1, 0.1, -0.2])
    np.testing.assert_allclose(m.covariance, np.diag([1, 2, 3]))
    msg.velocity_covar = np.full(9, -1.0)  # unknown
    assert to_message(*args).covariance is None
    msg.num_good_beams = 0  # no echo from the seabed
    m = to_message(*args)
    assert dvl.read(m.value, m.covariance) is None


def test_magnetic_field():
    field = (0.0, 2e-5, -4e-5)
    msg = MagneticField()
    msg.magnetic_field.y, msg.magnetic_field.z = field[1:]
    s = Magnetometer("/m", at=(0, 0, 0), field=field)
    m = to_message("/m", "sensor_msgs/msg/MagneticField", msg, s)
    np.testing.assert_allclose(s.read(m.value, m.covariance)[0], s.field_w)


def test_heading_from_an_imu_with_its_own_filter():
    msg = Imu()
    q = quaternion(rotation_from_rpy(0.1, 0.2, 2.5))
    msg.orientation.x, msg.orientation.y, msg.orientation.z, msg.orientation.w = q.tolist()
    m = to_message("/c", "sensor_msgs/msg/Imu", msg, Compass("/c"))
    np.testing.assert_allclose(m.value, [2.5])
    assert m.covariance is None


def test_unknown_type_and_own_converter():
    class Altitude:
        altitude = 7.0

    sensor = Depth("/a", at=(0, 0, 0))
    with pytest.raises(TypeError, match="converter"):
        to_message("/a", "my_msgs/msg/Altitude", Altitude(), sensor)
    converter("my_msgs/msg/Altitude")(lambda msg, sensor: ([msg.altitude], None))
    assert to_message("/a", "my_msgs/msg/Altitude", Altitude(), sensor, now=3.0).t == 3.0


def test_odometry_is_that_of_base_link():
    robot = Robot(IMU("/imu", at=(1.0, 0.0, 0.0)))
    start = Start(position=(5, 6, 7), yaw_deg=90, velocity=(0, 2, 0), yaw_std_deg=10)
    e = robot.estimator(start)
    from undrift import Estimate

    msg = to_odometry(Estimate(0.0, e.x, e.P_xx), Imu().header.stamp)
    p, v = msg.pose.pose.position, msg.twist.twist.linear
    np.testing.assert_allclose([p.x, p.y, p.z], [5, 6, 7], atol=1e-9)
    np.testing.assert_allclose([v.x, v.y, v.z], [2, 0, 0], atol=1e-9)  # it drives forward
    P_xx = np.reshape(msg.pose.covariance, (6, 6))
    np.testing.assert_allclose(P_xx[:3, :3], np.eye(3), atol=1e-9)
    assert np.degrees(np.sqrt(P_xx[5, 5])) == pytest.approx(10)
    np.testing.assert_allclose(P_xx, P_xx.T, atol=1e-12)
