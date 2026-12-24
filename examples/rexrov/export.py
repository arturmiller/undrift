"""Writes a recorded dive to a small file that needs no ROS to read.

usage: python3 export.py <bag> <file.npz>
"""

import sys

import numpy as np
import rexrov
from undrift_ros.convert import seconds, to_message
from undrift_ros.replay import read

if __name__ == "__main__":
    robot = rexrov.rexrov()
    sensors = {**robot.imus, **robot.sensors}
    out = {}
    for topic, name, msg, now in read(sys.argv[1]):
        if topic in sensors:
            m = to_message(topic, name, msg, sensors[topic], now)
            variance = [] if m.covariance is None else np.diag(np.atleast_2d(m.covariance))
            if np.all(np.isfinite(m.value)):
                out.setdefault(topic, []).append(([m.t, now], m.value, variance))
    data = {}
    for topic, rows in out.items():
        times, values, variances = zip(*rows, strict=True)
        data[f"{topic} times"] = np.array(times)  # of the measurement and of its arrival
        double = topic.endswith("fix")  # latitude and longitude need all digits
        data[f"{topic} values"] = np.array(values, dtype=np.float64 if double else np.float32)
        if len(variances[0]):
            data[f"{topic} variances"] = np.array(variances, dtype=np.float32)
    rows = [
        (seconds(m.header.stamp), p.x, p.y, p.z)
        for _, _, m, _ in read(sys.argv[1], [f"{rexrov.NAME}/odometry"])
        for p in [m.pose.pose.position]
    ]
    data["truth"] = np.array(rows, dtype=np.float32)[::5]
    np.savez_compressed(sys.argv[2], **data)
