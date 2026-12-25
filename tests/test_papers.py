"""The code printed in the JOSS paper has to run."""

import importlib.util
from pathlib import Path

import numpy as np

from undrift import sim

EXAMPLE = Path(__file__).parent.parent / "papers/joss/example.py"


def test_code_in_the_paper():
    spec = importlib.util.spec_from_file_location("example", EXAMPLE)
    example = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(example)
    truth, tracks, rover = example.drive(duration=20.0)
    assert all(np.mean(sim.position_error(t, truth)) < 2 for t in tracks)
    assert "H[p] = dᵀ/‖d‖" in str(rover.explain(sim.uncertain_start(truth)))


def test_blocks_are_used():
    text = (EXAMPLE.parent / "paper.md").read_text()
    assert text.count("```python") == 2
