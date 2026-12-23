"""A wheeled robot that loses GPS for 40 seconds.

Run with: uv run examples/rover.py [ekf|ukf]
"""

import sys

import numpy as np
from plotting import figure

from undrift import GPS, IMU, NoSideSlip, Robot, Wheels, sim

AXLE = (-0.4, 0.0, -0.3)

rover = Robot(
    IMU("/imu"),
    GPS("/fix", at=(0.2, 0.0, 0.5)),
    Wheels("/odom", at=AXLE),
    NoSideSlip(at=AXLE),
)

if __name__ == "__main__":
    filter = sys.argv[1] if len(sys.argv) > 1 else "ekf"
    outage = (70, 110)
    truth = sim.rover_drive(axle=AXLE)
    messages = sim.record(
        rover,
        truth,
        rates={"/fix": 1, "/odom": 20},
        available={"/fix": lambda t, x: not outage[0] < t < outage[1]},
    )
    track = rover.run(messages, sim.uncertain_start(truth), filter)
    fixes = np.array([m.value for m in messages if m.topic == "/fix"])
    title = "Rover: position from above (simulated)"
    figure(truth, {filter.upper(): track}, fixes, outage, title, f"docs/rover_{filter}.png")
