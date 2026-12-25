"""The code in README, guide and tutorials has to run, and links have to lead somewhere."""

import re
from pathlib import Path

import numpy as np
import pytest

from undrift import Start, sim

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", ROOT / "docs/guide.md", *sorted((ROOT / "tutorials").glob("*.md"))]
ALL = [p for folder in ("", "docs", "tutorials", "papers", "papers/*", "examples/*", "examples/*/*",
                        "ros/*") for p in ROOT.glob(f"{folder}/*.md".lstrip("/"))]  # fmt: skip


def name(path):
    return str(path.relative_to(ROOT))


def run(page):
    names = {"messages": [], "start": Start()}
    for block in re.findall(r"```python\n(.*?)```", page.read_text(encoding="utf-8"), re.S):
        exec(block, names)
    return names


@pytest.mark.parametrize("page", PAGES, ids=name)
def test_code_runs(page, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    names = run(page)
    printed = capsys.readouterr().out
    if page.name == "1-install.md":
        assert "Error: 0.20 m" in printed
    if page.name == "2-sensor.md":
        errors = [float(e) for e in re.findall(r"([\d.]+) m\n", printed)]
        np.testing.assert_allclose(errors[:3], [15.1, 3.7, 0.7], atol=0.11)
        assert "H[p] = dᵀ/‖d‖" in printed
        assert names["direction"]("/x").dim == 2
    if page.name == "3-filter.md":
        errors = [float(e) for e in re.findall(r"([\d.]+) m\n", printed)]
        np.testing.assert_allclose(errors, [0.20, 0.20, 1.47, 0.29, 0.20], atol=0.011)
        normal = names["rover"]().run(names["messages"], names["start"], names["Careful"]())
        assert sim.rms(normal, names["truth"]) == pytest.approx(0.28, abs=0.011)


def anchors(text):
    """What GitHub makes of the headings."""
    headings = re.findall(r"^#+ (.*)$", re.sub(r"```.*?```", "", text, flags=re.S), re.M)
    return {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in headings}


@pytest.mark.parametrize("page", ALL, ids=name)
def test_links(page):
    text = re.sub(r"```.*?```", "", page.read_text(encoding="utf-8"), flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if link.startswith(("http", "mailto")):
            continue
        path, _, anchor = link.partition("#")
        target = (page.parent / path).resolve() if path else page
        assert target.exists(), link
        if anchor:
            assert anchor in anchors(target.read_text(encoding="utf-8")), link
