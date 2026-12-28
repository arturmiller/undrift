import numpy as np
import pytest

from undrift import (
    DVL,
    GPS,
    IMU,
    Depth,
    FlatGround,
    MissingMountError,
    NoSideSlip,
    Robot,
    Sensor,
    Start,
    Wheels,
    sim,
)

AT, RPY = (0.3, -0.2, 0.5), (10, -20, 35)
SENSORS = [GPS("/a", at=AT), Wheels("/b", at=AT, rpy_deg=RPY), NoSideSlip(at=AT)]
SENSORS += [DVL("/c", at=AT, rpy_deg=RPY), Depth("/d", at=AT), FlatGround()]
SENSORS += [DVL("/f", at=AT, rpy_deg=RPY, tilt=0.1, scale=0.1, bias=0.1)]
SENSORS += [Wheels("/e", at=AT, rpy_deg=RPY, yaw_rate=True)]


def busy_state(*sensors):
    robot = Robot(*(sensors or [IMU("/imu", at=(0.1, 0.2, -0.3))]))
    x = robot.estimator(Start()).x
    rng = np.random.default_rng(3)
    x = x.plus(rng.normal(size=x.dim) * 0.5)
    x.gyro_b = np.array([0.3, -0.5, 0.8])
    return x


@pytest.mark.parametrize("without_imu", [False, True])
@pytest.mark.parametrize("sensor", SENSORS, ids=lambda s: type(s).__name__)
def test_jacobian_matches_numeric(sensor, without_imu):
    x = busy_state(FlatGround()) if without_imu else busy_state()
    np.testing.assert_allclose(sensor.jacobian(x), sensor.numeric_jacobian(x), atol=1e-7)


def test_the_axes_are_those_that_the_names_say():
    x = Robot(IMU("/imu", at=(0.4, 0.1, 0.2))).estimator(Start(velocity=(1, 2, 3), yaw_deg=90)).x
    np.testing.assert_allclose(x.velocity_w(), (1, 2, 3))
    np.testing.assert_allclose(x.velocity_b(), (2, -1, 3))  # it looks north
    np.testing.assert_allclose(x.C_wb @ x.velocity_b(), x.velocity_w())
    np.testing.assert_allclose(x.position_w((2, 0, 1)) - x.position_w(), (0, 2, 1), atol=1e-12)


def test_velocity_b_is_the_derivative_of_position_w():
    # The simulator uses the sensor models too, so check them against the path itself.
    truth = sim.rover_drive(duration=20)
    point = np.array(AT)
    velocity_w = np.gradient(truth.position_w + truth.C_wb @ point, truth.t, axis=0)
    for t in range(1, 20, 3):
        x = truth.state(t, origin_b=(0.5, 0.1, -0.2))
        np.testing.assert_allclose(x.velocity_b(point), x.C_wb.T @ velocity_w[t * 2000], atol=1e-3)
        np.testing.assert_allclose(x.velocity_w(point), velocity_w[t * 2000], atol=1e-3)


def sensor_with(h, **attributes):
    """A class of sensors with this formula. One value and a noise of 1, unless told otherwise."""
    attributes = {"dim": 1, "noise": 1.0, "h": staticmethod(h), **attributes}
    return type(h.__name__, (Sensor,), attributes)


@pytest.mark.parametrize("make", [lambda: GPS("/fix"), lambda: IMU("/imu")])
def test_missing_mount_is_an_error(make):
    with pytest.raises(MissingMountError, match="base_link"):
        Robot(make())


def test_topic_used_twice():
    with pytest.raises(ValueError, match="twice"):
        Robot(GPS("/fix", at=AT), GPS("/fix", at=AT))


def test_dvl_in_its_own_frame():
    # Mounted upside down: forward stays forward, left and up swap sign.
    x = Robot(IMU("/imu", at=(0, 0, 0))).estimator(Start(velocity=(1.0, 0.2, 0.3))).x
    dvl = DVL("/dvl", at=(0, 0, 0), rpy_deg=(180, 0, 0))
    np.testing.assert_allclose(dvl.expected(x), [1.0, -0.2, -0.3], atol=1e-12)


def test_own_sensor():
    class OwnDepth(Sensor):
        dim = 1
        noise = 0.05

        @staticmethod
        def h(x):
            return -x.position_w()[2]

    x = busy_state()
    own, builtin = OwnDepth("/own"), Depth("/depth", at=(0, 0, 0))
    np.testing.assert_allclose(own.expected(x), builtin.expected(x))
    np.testing.assert_allclose(own.jacobian(x), builtin.jacobian(x), atol=1e-8)


def test_mounting_position_from_tf():
    robot = Robot(IMU("/imu", at="tf"))
    with pytest.raises(MissingMountError, match="TF: /imu"):
        robot.estimator(Start())
    robot.imus["/imu"].mount((1, 2, 3), np.eye(3))
    np.testing.assert_allclose(robot.estimator(Start()).x.origin_b, (1, 2, 3))
    with pytest.raises(MissingMountError):  # it has no messages that could name a frame
        Robot(NoSideSlip(at="tf"))
