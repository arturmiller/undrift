#!/usr/bin/env python3
"""The RexROV of POSIM, described for undrift.

As a node next to the running simulator:  python3 rexrov.py
On a recorded dive, compared with the truth:  python3 rexrov.py <bag> [ekf|ukf]
"""

import sys

import numpy as np

from undrift import DVL, GPS, IMU, LocalFrame, Magnetometer, Pressure, Robot, Start

NAME = "/model/rexrov"
ZERO = (54.18, 7.88, 0.0)  # latitude, longitude and height of the zero point of the world

# The field at the zero point as Gazebo gives it: in gauss instead of tesla, and as north, east
# and down where undrift expects east, north and up. For a real vehicle use (east, north, up).
FIELD = (0.1792, 0.0071, 0.4636)


def rexrov(magnetometer=True):
    robot = Robot(
        IMU(f"{NAME}/imu", at=(0, 0, 0)),
        DVL(f"{NAME}/dvl/velocity", at=(-1.34, 0, -0.75), rpy_deg=(0, 180, 0)),
        Pressure(f"{NAME}/sea_pressure", at=(0, 0, 0), density=1000),
        GPS(f"{NAME}/fix", at=(0, 0, 0.8), frame=LocalFrame(*ZERO)),
    )
    if magnetometer:
        # The vehicle has a field of its own, up to 3 % of the earth's. The large noise covers it.
        robot.add(Magnetometer(f"{NAME}/magnetometer", at=(0, 0, 0), noise=0.2, field=FIELD))
    return robot


# Off on purpose: 3 m and 10 degrees.
start = Start(position=(2, -2, 0), position_std=3, yaw_deg=10, yaw_std_deg=10, velocity_std=0.3)


def truth(bag):
    """Time and position of base_link in the simulator."""
    from undrift_ros.convert import seconds
    from undrift_ros.replay import read

    rows = []
    for _, _, msg, _ in read(bag, [f"{NAME}/odometry"]):
        p = msg.pose.pose.position
        rows.append((seconds(msg.header.stamp), p.x, p.y, p.z))
    return np.array(rows)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        from undrift_ros import run

        run(rexrov(), start)
    else:
        from undrift_ros import replay

        bag, filter = sys.argv[1], (sys.argv[2:] or ["ekf"])[0]
        true = truth(bag)
        for magnetometer in (True, False):
            track = replay(rexrov(magnetometer), bag, start, filter)
            path = np.array([np.interp(track.t, true[:, 0], true[:, i]) for i in (1, 2, 3)]).T
            error = np.linalg.norm(track.position - path, axis=1)[track.t > 20]
            print(
                f"{filter}, {'with' if magnetometer else 'without'} magnetometer: "
                f"{np.sqrt(np.mean(error**2)):.2f} m RMS after 20 s, {error.max():.2f} m at most"
            )
