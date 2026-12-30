"""An underwater vehicle that has GPS only at the surface.

Run with: uv run examples/auv.py [ekf|ukf]
"""

import sys

import numpy as np
from plotting import figure

from undrift import DVL, GPS, IMU, Depth, Robot, sim

auv = Robot(
    IMU("/imu", at=(0.4, 0.1, 0.0)),
    DVL("/dvl", at=(0.0, 0.0, -0.2), rpy_deg=(180, 0, 0)),
    Depth("/depth", at=(-0.3, 0.0, 0.1)),
    GPS("/fix", at=(0.0, 0.0, 0.3)),
)
RATES = {"/fix": 1, "/dvl": 5, "/depth": 10}


def at_surface(t, x):
    return x.position_w()[2] > -0.5


if __name__ == "__main__":
    filter = sys.argv[1] if len(sys.argv) > 1 else "ekf"
    truth = sim.auv_dive()
    messages = sim.record(auv, truth, RATES, available={"/fix": at_surface})
    track = auv.run(messages, sim.uncertain_start(truth), filter)
    fixes = np.array([m.value for m in messages if m.topic == "/fix"])
    under = truth.t[truth.position_w[:, 2] <= -0.5]
    title = "AUV: position from above (simulated)"
    figure(truth, {filter.upper(): track}, fixes, (under[0], under[-1]), title,
           f"docs/auv_{filter}.png", legend=(0.2, 0.55))  # fmt: skip
    print(f"Depth: {-truth.position_w[:, 2].min():.1f} m, end {-truth.position_w[-1, 2]:.2f} m")
