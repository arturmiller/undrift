"""From message to measurement: units, frames, noise and gaps."""

import numpy as np
import pytest

from undrift import DVL, GPS, Compass, Depth, LocalFrame, Magnetometer, Pressure


def test_local_frame_there_and_back():
    frame = LocalFrame(54.18, 7.88, 12.0)
    np.testing.assert_allclose(frame.from_latlon(54.18, 7.88, 12.0), 0, atol=1e-8)
    for p in ([100, 200, -30], [-20000, 5000, 10]):
        np.testing.assert_allclose(frame.from_latlon(*frame.to_latlon(np.array(p))), p, atol=1e-6)


def test_local_frame_scale():
    # One degree of latitude is 110.574 km at the equator, of longitude 111.320 km.
    frame = LocalFrame(0.0, 0.0)
    assert frame.from_latlon(0.001, 0.0)[1] == pytest.approx(110.574, abs=1e-3)
    assert frame.from_latlon(0.0, 0.001)[0] == pytest.approx(111.320, abs=1e-3)


def test_first_fix_becomes_the_zero_point():
    gps = GPS("/fix", at=(0, 0, 0), frame=LocalFrame())
    assert gps.read([np.nan, np.nan, np.nan]) is None
    np.testing.assert_allclose(gps.read([54.0, 8.0, 3.0])[0], 0, atol=1e-8)
    assert gps.read([54.0001, 8.0, 3.0])[0][1] == pytest.approx(11.13, abs=0.01)


def test_pressure_is_depth():
    sensor = Pressure("/pressure", at=(0, 0, 0), density=1000)
    z, R = sensor.read(101325 + 1000 * 9.80665 * 7)
    np.testing.assert_allclose(z, [7.0])
    np.testing.assert_allclose(np.sqrt(R), [[500 / 9806.65]])
    _, R = sensor.read(101325, covariance=[[9806.65**2]])
    np.testing.assert_allclose(R, [[1.0]])


def test_noise_of_the_message_unless_given():
    assert Depth("/d", at=(0, 0, 0)).read(1.0, [[0.25]])[1] == 0.25
    assert Depth("/d", at=(0, 0, 0)).read(1.0)[1] == pytest.approx(0.05**2)
    assert Depth("/d", at=(0, 0, 0), noise=0.1).read(1.0, [[0.25]])[1] == pytest.approx(0.01)


@pytest.mark.parametrize(
    "sensor,z",
    [
        (DVL("/a", at=(0, 0, 0)), [1, 2, 3]),
        (GPS("/b", at=(0, 0, 0), frame=LocalFrame(54, 8)), [100, 20, 3]),
        (Pressure("/c", at=(0, 0, 0)), [12.0]),
        (Magnetometer("/d", at=(0, 0, 0), field=(0, 2e-5, -4e-5)), [0.1, 0.2, 0.3]),
        (Compass("/e"), [np.cos(3), np.sin(3)]),
    ],
)
def test_message_value_is_the_inverse_of_read(sensor, z):
    np.testing.assert_allclose(sensor.read(sensor.message_value(np.array(z)))[0], z, atol=1e-6)
