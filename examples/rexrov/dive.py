"""The recorded dive of the RexROV, without ROS or a simulator.

Run with: uv run examples/rexrov/dive.py [ekf|ukf]
"""

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import rexrov  # noqa: E402

from undrift import Message, sim  # noqa: E402

FILE = HERE.parent.parent / "tests/data/rexrov_dive.npz"


def load(path=FILE):
    """The messages in the order of their arrival, and the true motion."""
    data = np.load(path)
    messages, robot = [], rexrov.rexrov()
    for topic in [*robot.imus, *robot.sensors]:
        variances = data.get(f"{topic} variances")
        rows = zip(data[f"{topic} times"], data[f"{topic} values"], strict=True)
        for i, ((t, arrival), value) in enumerate(rows):
            covariance = None if variances is None else np.diag(variances[i]).astype(float)
            messages.append((arrival, Message(t, topic, value.astype(float), covariance)))
    messages = [m for _, m in sorted(messages, key=lambda m: m[0])]
    path = data["truth"].astype(float)
    t = np.arange(0, path[-1, 0] + 0.1, 1 / sim.RATE)
    position = np.array([np.interp(t, path[:, 0], path[:, i]) for i in (1, 2, 3)]).T
    return messages, sim.Truth(t, None, None, position, None)


if __name__ == "__main__":
    from plotting import figure

    filter = sys.argv[1] if len(sys.argv) > 1 else "ekf"
    messages, truth = load()
    tracks = {
        "With magnetometer": rexrov.rexrov().run(messages, rexrov.start, filter),
        "Without": rexrov.rexrov(False).run(messages, rexrov.start, filter),
    }
    gps = rexrov.rexrov().sensors[f"{rexrov.NAME}/fix"]
    fixes = [m for m in messages if m.topic == gps.topic]
    times = np.array([m.t for m in fixes])
    gap = np.argmax(np.diff(times))
    points = np.array([gps.frame.from_latlon(*m.value) for m in fixes])
    title = "RexROV in Gazebo: position from above"
    figure(truth, tracks, points, (times[gap], times[gap + 1]), title,
           f"docs/rexrov_{filter}.png", legend=(0.25, 0.2))  # fmt: skip
