"""The code in README, guide and tutorials has to run, and links have to lead somewhere."""

import ast
import re
from pathlib import Path

import numpy as np
import pytest

import undrift
from undrift import Start, sim

ROOT = Path(__file__).parent.parent
PAGES = [ROOT / "README.md", ROOT / "docs/guide.md", ROOT / "docs/coordinate_systems.md",
         *sorted((ROOT / "tutorials").glob("*.md"))]  # fmt: skip
ALL = [p for folder in ("", "docs", "tutorials", "examples/*", "examples/*/*",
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
    if name(page) == "README.md":
        shown = re.search(r"```\n(Distance: /beacon\n.*?)```", page.read_text("utf-8"), re.S)
        assert shown.group(1) in str(names["rover"].explain())
    if page.name == "coordinate_systems.md":
        shown = re.findall(r"```\n((?:v_w|yaw).*?)```", page.read_text("utf-8"), re.S)
        assert printed == "".join(shown)
    if page.name == "1-install.md":
        assert "Error: 0.20 m" in printed
    if page.name == "2-sensor.md":
        assert "yaw: 20 degrees\ndifference: 30 degrees\n[ 5.  5. 10.]\n" in printed
        errors = [float(e) for e in re.findall(r": +([\d.]+) m\n", printed)]
        np.testing.assert_allclose(errors, [16.7, 3.4, 0.7], atol=0.11)
        assert "H[p_w] = dᵀ/‖d‖" in printed
        assert names["Direction"]("/x").dim == 2
    if page.name == "3-motion.md":
        errors = [float(e) for e in re.findall(r": +([\d.]+) m\n", printed)]
        np.testing.assert_allclose(errors, [4.6, 0.4, 0.7], atol=0.11)
        assert "drag:           0.39" in printed
        shown = re.search(r"```\n(v_w'.*?)```", page.read_text("utf-8"), re.S)[1]
        assert set(shown.splitlines()) <= {line.strip() for line in printed.splitlines()}
    if page.name == "4-filter.md":
        errors = [float(e) for e in re.findall(r"([\d.]+) m\n", printed)]
        assert errors[3] > 10  # the EKF starts in the wrong direction and stays lost
        del errors[3]
        expected = [0.20, 0.20, 0.20, 0.20, 1.47, 0.29]
        np.testing.assert_allclose(errors, expected, atol=0.011)
        normal = names["rover"]().run(names["messages"], names["start"], names["Careful"]())
        assert sim.rms(normal, names["truth"]) == pytest.approx(0.28, abs=0.011)
    if page.name == "8-pig.md":
        shown = re.findall(r"```\n((?:filter|sag).*?)```", page.read_text("utf-8"), re.S)
        shown = re.findall(r"-?\d+\.\d+", "".join(shown))
        assert len(shown) == 7
        found = re.findall(r"-?\d+\.\d+", printed)
        np.testing.assert_allclose(np.double(found), np.double(shown), atol=0.11)
        distance = np.array([0.0, 0.05, 0.15])
        speeds = names["speeds"]("/odometer1", np.array([0.0, 0.05, 0.1]), distance)
        np.testing.assert_allclose([(m.t, m.value) for m in speeds], [(0.025, 1), (0.075, 2)])


def test_pig_in_tutorial_is_the_one_in_the_example():
    text = (ROOT / "tutorials/8-pig.md").read_text(encoding="utf-8")
    example = (ROOT / "examples/pig.py").read_text(encoding="utf-8")
    parts = re.findall(r"^(?:class|def) .*?(?=\n\n\n|\n```)", text, re.S | re.M)
    parts = [part for part in parts if not part.startswith("def speeds")]
    assert len(parts) == 4 and all(part in example for part in parts)


@pytest.mark.parametrize("kind, page", [("sensors", "2-sensor.md"), ("filters", "4-filter.md")])
def test_tutorial_covers_all(kind, page):
    """Each sensor and filter has a section of its own."""
    bases = (undrift.sensors.Mounted, undrift.Filter)
    built_in = [n for n, c in vars(getattr(undrift, kind)).items()
                if isinstance(c, type) and issubclass(c, bases)
                and n not in ("Mounted", "Sensor", "InertialUnit", "Filter")]  # fmt: skip
    text = (ROOT / "tutorials" / page).read_text(encoding="utf-8")
    missing = [n for n in built_in if f"\n## {n}\n" not in text]
    assert built_in and not missing


FORMULAS = [*PAGES, ROOT / "docs/glossary.md", ROOT / "docs/rexrov_equations.md"]


@pytest.mark.parametrize("page", FORMULAS, ids=name)
def test_github_can_show_the_formulas(page):
    """It reads the inside of plain dollars as Markdown, but not that of ```math and $`...`$."""
    text = page.read_text(encoding="utf-8")
    text = re.sub(r"```.*?```|\$`[^`]+`\$|`[^`\n]+`", "", text, flags=re.S)
    assert "$" not in text


def without_docstrings(path):
    """The lines of a file, but no docstrings and no empty lines."""
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    kinds = (ast.Module, ast.ClassDef, ast.FunctionDef)
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, kinds) and ast.get_docstring(node):
            doc = node.body[0]
            lines[doc.lineno - 1 : doc.end_lineno] = [""] * (doc.end_lineno - doc.lineno + 1)
    return [line for line in lines if line]


QUOTE = re.compile(r"```py\n# (\S+\.py)\n(.*?)```", re.S)
QUOTES = [(page, *quote) for page in PAGES for quote in QUOTE.findall(page.read_text("utf-8"))]


@pytest.mark.parametrize("page, source, quote", QUOTES, ids=lambda v: getattr(v, "name", None))
def test_quoted_code_is_the_real_one(page, source, quote):
    """Line by line. Only "..." may leave something out."""
    lines = without_docstrings(ROOT / "src/undrift" / source)
    quote = [line for line in quote.split("\n") if line]
    at = lines.index(quote[0])
    skipping = False
    for line in quote:
        if line.strip() == "...":
            skipping = True
            continue
        at = lines.index(line, at) if skipping else at
        assert lines[at] == line
        at, skipping = at + 1, False


def functions_without_types(code):
    """Names of the functions that do not say what goes in and what comes out."""
    for f in ast.walk(ast.parse(code)):
        if isinstance(f, ast.FunctionDef):
            a = f.args
            given = [*a.posonlyargs, *a.args, *a.kwonlyargs, *filter(None, (a.vararg, a.kwarg))]
            untyped = [p for p in given if p.annotation is None and p.arg not in ("self", "cls")]
            if untyped or f.returns is None:
                yield f.name


PACKAGE = ROOT / "src/undrift"
TYPED = [*PACKAGE.glob("sensors/*.py"), *PACKAGE.glob("filters/*.py")]
TYPED += [PACKAGE / f"{n}.py" for n in ("state", "motion", "parts")]


@pytest.mark.parametrize("path", TYPED, ids=name)
def test_functions_say_their_types(path):
    assert not list(functions_without_types(path.read_text(encoding="utf-8")))


@pytest.mark.parametrize("page", ["2-sensor.md", "3-motion.md", "4-filter.md"])
def test_functions_in_tutorials_say_their_types(page):
    text = (ROOT / "tutorials" / page).read_text(encoding="utf-8")
    blocks = re.findall(r"```py(?:thon)?\n(.*?)```", text, re.S)
    assert not [f for block in blocks for f in functions_without_types(block)]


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
