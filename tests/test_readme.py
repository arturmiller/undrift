"""The code in the README has to run."""

import re
from pathlib import Path

import numpy as np

from undrift import Start, sim


def test_readme_code_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (Path(__file__).parent.parent / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) >= 2
    names = {"messages": [], "start": Start()}
    for block in blocks:
        exec(block, names)
    assert "/my_depth" in names["auv"].sensors

    # The filter in the README is an EKF
    truth = sim.rover_drive(5.0)
    rover, start = names["rover"], sim.uncertain_start(truth)
    messages = sim.record(rover, truth, {"/fix": 1, "/odom": 10})
    own, ekf = (rover.run(messages, start, f) for f in (names["MyFilter"](), "ekf"))
    np.testing.assert_allclose(own.position, ekf.position, atol=1e-6)
