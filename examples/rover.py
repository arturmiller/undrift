"""A wheeled robot that loses GPS for 40 seconds.

Run with: uv run examples/rover.py [ekf|ukf]
"""

import sys

import numpy as np
from plotting import figure

from undrift import GPS, IMU, NoSideSlip, Robot, Wheels, sim

rover = Robot(
    IMU("/imu", at=(0.4, 0.0, 0.3)),
    GPS("/fix", at=(0.6, 0.0, 0.8)),
    Wheels("/odom", at=(0, 0, 0)),  # base_link is on the rear axle
    NoSideSlip(at=(0, 0, 0)),
)

if __name__ == "__main__":
    filter = sys.argv[1] if len(sys.argv) > 1 else "ekf"
    outage = (70, 110)
    truth = sim.rover_drive()
    messages = sim.record(
        rover,
        truth,
        rates={"/fix": 1, "/odom": 20},
        available={"/fix": lambda t, x: not outage[0] < t < outage[1]},
    )
    start = sim.uncertain_start(truth)
    tracks = {
        filter.upper(): rover.run(messages, start, filter),
        "Smoothed": rover.smooth(messages, start, filter),
    }
    fixes = np.array([m.value for m in messages if m.topic == "/fix"])
    title = "Rover: position from above (simulated)"
    figure(truth, tracks, fixes, outage, title, f"docs/rover_{filter}.png", (0.56, 0.63))
