#!/usr/bin/env python3
"""The vehicle of rov.sdf, described for undrift. This is all that undrift is told."""

from undrift import DVL, GPS, IMU, Depth, LocalFrame, Magnetometer, Robot, Start

ZERO = (54.18, 7.88, 0.0)  # latitude, longitude and height of the zero point of the world
FIELD = (0.74e-6, 17.94e-6, -47.9e-6)  # tesla: the field of the earth there, east, north and up

rov = Robot(
    IMU("/imu", at=(0.1, 0, 0)),
    GPS("/fix", at=(-0.2, 0, 0.3), frame=LocalFrame(*ZERO)),
    DVL("/dvl", at=(0, 0, -0.14)),
    Depth("/depth", at=(-0.2, 0, 0)),
    Magnetometer("/mag", at=(-0.1, 0, 0), noise=0.2, field=FIELD),
)

# Wrong on purpose: by 3 metres and 10 degrees
start = Start((2.0, -2.0, 0.0), 10.0, position_std=3.0, yaw_std_deg=10.0, velocity_std=0.3)

if __name__ == "__main__":
    import sys

    from undrift_ros import run

    run(rov, start, filter=(sys.argv[1:] or ["ekf"])[0])
