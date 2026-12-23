import numpy as np
import pytest

from undrift import GPS, IMU, MissingMountError, NoSideSlip, Robot, Sensor, Start, Wheels, sim

AT, RPY = (0.3, -0.2, 0.5), (10, -20, 35)
SENSORS = [GPS("/a", at=AT), Wheels("/b", at=AT, rpy_deg=RPY), NoSideSlip(at=AT)]


def busy_state():
    x = Robot(IMU("/imu")).estimator(Start()).x
    rng = np.random.default_rng(3)
    x = x.plus(rng.normal(size=x.dim) * 0.5)
    x.gyro = np.array([0.3, -0.5, 0.8])
    return x


@pytest.mark.parametrize("sensor", SENSORS, ids=lambda s: type(s).__name__)
def test_jacobian_matches_numeric(sensor):
    x = busy_state()
    np.testing.assert_allclose(sensor.jacobian(x), Sensor.jacobian(sensor, x), atol=1e-7)


def test_velocity_at_is_the_derivative_of_position_at():
    # The simulator uses the sensor models too, so check them against the path itself.
    truth = sim.rover_drive(duration=20)
    offset = np.array(AT)
    points = np.array([truth.state(i).position_at(offset) for i in range(len(truth.t))])
    velocity = np.gradient(points, truth.t, axis=0)
    for i in range(10, len(truth.t) - 10, 500):
        x = truth.state(i)
        np.testing.assert_allclose(x.velocity_at(offset), x.R.T @ velocity[i], atol=1e-3)


def test_missing_mount_is_an_error():
    with pytest.raises(MissingMountError, match="/fix"):
        Robot(IMU("/imu"), GPS("/fix"))


def test_exactly_one_imu():
    with pytest.raises(ValueError, match="exactly one IMU"):
        Robot(GPS("/fix", at=(0, 0, 0)))


def test_topic_used_twice():
    with pytest.raises(ValueError, match="twice"):
        Robot(IMU("/imu"), GPS("/fix", at=AT), GPS("/fix", at=AT))
