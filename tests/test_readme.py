"""The code in the README has to run."""

import re
from pathlib import Path

from undrift import Start


def test_readme_code_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    text = (Path(__file__).parent.parent / "README.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) >= 2
    names = {"messages": [], "start": Start()}
    for block in blocks:
        exec(block, names)
    assert "/my_depth" in names["auv"].sensors
