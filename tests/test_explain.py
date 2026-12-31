"""What is shown has to be what is computed.

The formulas are read back from the text that ``explain`` writes, by the small
calculator below, and compared with the code of the filter.
"""

import re

import numpy as np
import pytest
from test_motion import Boat, Current, Driven, Unreadable

from undrift import (
    DVL,
    GPS,
    IMU,
    Compass,
    Depth,
    FlatGround,
    Magnetometer,
    NoSideSlip,
    Pressure,
    Robot,
    Sensor,
    Start,
    Vector,
    Wheels,
)
from undrift.motion import GRAVITY_W, Coasting, ModelStep, StrapdownMotion
from undrift.parts import layout_of
from undrift.sensors.virtual_imu import VirtualIMU
from undrift.state import State, skew, so3_exp, turn_jacobian

BEACON = np.array([20.0, 40.0, -15.0])
SCALE = np.array([1.0, 2.0, 3.0])


class BeaconRange(Sensor):
    """Distance to a buoy at a known position."""

    dim = 1
    noise = 0.2
    offset = Vector(1, start=1.0)

    @staticmethod
    def h(x, offset):
        return np.linalg.norm(x.position_w((0, 0, 0.3)) - BEACON) + offset[0]


class Odd(Sensor):
    """Everything that needs brackets: a - (b - c), (a + b) / c, -(a + b), a product squared."""

    dim = 2
    noise = (0.1, 0.2)

    @staticmethod
    def h(x):
        p, v = x["position_w"], x["velocity_w"]
        a = p[0] - (v[1] - p[2]) - (v[0] + p[1]) / (2.0 + p[2] ** 2)
        b = -(p[0] + v[0]) * (v[2] - 3.0) + (SCALE @ (x.C_wb.T @ v)) ** 2 / 7.0
        return np.stack([a, b])


class ValueByValue(Sensor):
    """Products and squares of each value, a turned vector and its length."""

    dim = 3
    noise = 0.1
    scale_error = Vector(3, start=0.1)

    @staticmethod
    def h(x, scale_error):
        v = (1 + scale_error) * (x.C_wb.T @ x["velocity_w"]) / SCALE
        far = np.linalg.norm(x["position_w"] - BEACON) + np.linalg.norm(x["velocity_w"] + BEACON)
        return v + 0.1 * x["position_w"] ** 2 - far * x.C_wb[2] + scale_error[1]


class Branching(Sensor):
    """A formula for each case."""

    dim = 1
    noise = 0.1

    @staticmethod
    def h(x):
        p, v = x["position_w"], x["velocity_w"]
        if p[2] > 0:
            return p[2:]  # $5
        elif v[0] <= 0.2 * p[1]:
            return v[2] * p[0]
        return 3.0


class Rounding(Sensor):
    """Not a formula."""

    dim = 1
    noise = 0.1

    @staticmethod
    def h(x):
        return float(x["position_w"][2])  # $5


class Loop(Sensor):
    """Too many formulas."""

    dim = 1
    noise = 0.1

    @staticmethod
    def h(x):
        root = square = 1 + x["position_w"] @ x["position_w"]
        while abs(root**2 - square) > 1e-9:
            root = (root + square / root) / 2
        return root


class Bent(Sensor):
    """Not straight, but without cases."""

    dim = 5
    noise = 0.1

    @staticmethod
    def h(x):
        p, v = x["position_w"], x["velocity_w"]
        either = np.where((p[2] > v[0]) & (p[1] < 1), p[0] ** 2, 3.0)
        larger = np.maximum(v[0], p[2] * p[1])
        return np.stack([np.tanh(p[0] - v[1]), np.abs(p[1]) * 2, np.mean(v), either, larger])


class Limited(Sensor):
    """The same for each value."""

    dim = 3
    noise = 0.1

    @staticmethod
    def h(x):
        return np.clip(x["position_w"], -0.5, 0.5) - abs(x["velocity_w"])


COMPARE = {"<": np.less, "≤": np.less_equal, ">": np.greater, "≥": np.greater_equal,
           "≠": np.not_equal}  # fmt: skip


class Calculator:
    """Reads the plain text formulas. Next to each other means multiplied."""

    def __init__(self, names):
        self.names = dict(names)

    def __call__(self, text):
        names = "|".join(map(re.escape, sorted(self.names, key=len, reverse=True)))
        pattern = (
            rf"\s*(∂ψ/∂θ_w|(?:{names})(?![A-Za-z0-9])|\d+\.?\d*(?:e-?\d+)?|"
            r"sqrt|sin|cos|tanh|sign|diag|exp|max|min|where|J|.)"
        )
        self.tokens = [*re.findall(pattern, text.strip()), "end"]
        value = self.sum()
        assert self.tokens == ["end"], f"cannot read {text}: left {self.tokens}"
        return value

    def take(self, *wanted):
        if not wanted or self.tokens[0] in wanted:
            return self.tokens.pop(0)
        return None

    def sum(self):
        value = -self.product() if self.take("-") else self.product()
        while sign := self.take("+", "-"):
            other = self.product()
            value = value + other if sign == "+" else value - other
        return value

    def product(self):
        value = self.factor()
        while self.tokens[0] not in ("+", "-", ")", "]", ";", ",", "end", "]×", *COMPARE):
            if self.tokens[0] == "|" and self.inside_bars:
                break
            if self.tokens[0] == "‖" and self.inside_norm:
                break
            if self.take("/"):
                value = value / self.factor()
                continue
            if sign := self.take("⊙", "⊘"):
                value = value * self.factor() if sign == "⊙" else value / self.factor()
                continue
            value = self.multiplied(value, self.factor())
        return value

    @staticmethod
    def multiplied(a, b):
        if np.ndim(a) == 0 or np.ndim(b) == 0:
            return a * b
        if np.ndim(a) == 1 and np.shape(b)[0] == 1:  # column times row
            return a[:, None] @ b
        product = a @ b
        return product if np.size(product) > 1 else float(np.squeeze(product))

    inside_norm = inside_bars = False

    def comparison(self):
        left = self.sum()
        return 1.0 * COMPARE[self.take()](left, self.sum()) if self.tokens[0] in COMPARE else left

    def in_brackets(self):
        assert self.take("(")
        value = self.factor()
        assert self.take(")")
        return value

    def factor(self):
        value = self.atom()
        while mark := self.take("ᵀ", "²", "^", "×", "_"):
            if mark == "ᵀ":
                value = value[None, :] if np.ndim(value) == 1 else value.T
            elif mark == "²":
                value = value**2
            elif mark == "^":
                self.take("∘")
                sign = -1 if self.take("-") else 1
                value = value ** (sign * float(self.take()))
            elif mark == "×":
                value = skew(value)
            else:
                picked = []
                while letter := self.take("x", "y", "z"):
                    picked.append("xyz".index(letter))
                one = np.ndim(value) == 1 and len(picked) == 1
                value = value[picked[0] if one else picked]
        return value

    def atom(self):
        token = self.take()
        if token in self.names:
            return self.names[token]
        if token == "(":
            outside, self.inside_norm = self.inside_norm, False
            value = self.sum()
            self.inside_norm = outside
            assert self.take(")")
            return value
        if token == "‖":
            self.inside_norm = True
            value = np.linalg.norm(self.sum())
            self.inside_norm = False
            assert self.take("‖")
            return value
        if token == "|":
            self.inside_bars = True
            value = np.abs(self.sum())
            self.inside_bars = False
            assert self.take("|")
            return value
        if token in ("max", "min", "where"):
            assert self.take("(")
            values = [self.comparison()]
            while self.take(","):
                values.append(self.sum())
            assert self.take(")")
            return {"max": np.maximum, "min": np.minimum, "where": np.where}[token](*values)
        if token in ("sin", "cos", "sqrt", "diag", "tanh", "sign"):
            return getattr(np, token)(self.atom())
        if token == "exp":  # of [θ]×
            K = self.in_brackets()
            return so3_exp(np.array([K[2, 1], K[0, 2], K[1, 0]]))
        if token == "J":
            return turn_jacobian(self.atom())
        if token == "[":
            outside, self.inside_norm = self.inside_norm, False
            parts = [self.comparison()]
            while self.take(";"):
                parts.append(self.sum())
            self.inside_norm = outside
            assert self.take("]")
            if len(parts) == 1:
                return parts[0]
            width = max(np.shape(p)[-1] if np.ndim(p) == 2 else 1 for p in parts)
            rows = [p if np.ndim(p) == 2 else np.full((1, width), p) for p in parts]
            return np.vstack(rows) if width > 1 else np.array(parts, dtype=float)
        return float(token)


def sections(robot, start=None):
    """The lines of the formulas, as {heading: {left side: right side}}."""
    found, lines = {}, str(robot.explain(start)).splitlines()
    for line, below in zip(lines, [*lines[1:], ""], strict=True):
        if below and set(below) == {"-"}:
            now = found.setdefault(line, {})
        elif " = " in line and line.startswith("    "):
            left, right = line.strip().split(" = ", 1)
            now[left] = right
    return found


def some_state(robot, rng):
    motion = VirtualIMU(robot.imus.values()).setup if robot.imus else robot.motion
    layout = layout_of([motion, *robot.sensors.values()])
    size = max(s.stop for s in layout.values()) - 3
    x = State(so3_exp(rng.normal(size=3)), rng.normal(size=size), layout, rng.normal(size=3))
    if not robot.imus:
        x.gyro_b = x["angular_velocity_b"]
    return x


def shown_as(name):
    topic, _, what = name.rpartition(" ")
    return f"{'b' if what == 'bias' else what}_{topic.split('/')[-1]}"


def symbols(x):
    c, s = np.cos(x.yaw), np.sin(x.yaw)
    h = np.hypot(x.C_wb[0, 0], x.C_wb[1, 0])
    e_x = x.C_wb[:, 0]
    names = {"C_wb": x.C_wb, "v_w": x["velocity_w"], "p_w": x["position_w"], "I": np.eye(3),
             "ψ": x.yaw, "ω_m_b": x.gyro_b,
             "e_x": np.eye(3)[0], "e_y": np.eye(3)[1], "e_z": np.eye(3)[2],
             "BEACON": BEACON, "SCALE": SCALE, "g_w": GRAVITY_W,
             "∂ψ/∂θ_w": np.array([-c, -s, 0]) * e_x[2] / h + np.eye(3)[2:]}  # fmt: skip
    for part, symbol in (
        ("gyro_bias", "b_ω"),
        ("accel_bias", "b_a"),
        ("gyro_scale", "s_ω"),
        ("accel_scale", "s_a"),
        ("gyro_tilt", "θ_ω"),
        ("angular_velocity_b", "ω_b"),
    ):
        if part in x.layout:
            names[symbol] = x[part]
    for name in x.layout:
        if " " in name:
            names[shown_as(name)] = x[name] if len(x[name]) > 1 else x[name][0]
    return names


MOUNT = {"at": (0.4, -0.2, 0.3), "rpy_deg": (10, 20, 30)}
SENSORS = [
    lambda: GPS("/gps", at=(0.4, -0.2, 0.3)),
    lambda: DVL("/dvl", **MOUNT),
    lambda: DVL("/dvl", tilt=0.1, scale=0.05, bias=0.1, **MOUNT),
    lambda: Wheels("/wheels", at=(0.4, 0.1, 0.0), yaw_rate=True),
    lambda: NoSideSlip(at=(0.4, 0.1, 0.0)),
    lambda: FlatGround(),
    lambda: Depth("/depth", at=(0.4, -0.2, 0.3)),
    lambda: Pressure("/pressure", at=(0, 0, 0)),
    lambda: Magnetometer("/mag", field=(0.0, 2e-5, -4e-5), bias=0.05, **MOUNT),
    lambda: Compass("/compass", bias_deg=3),
    lambda: BeaconRange("/range"),
    lambda: Odd("/odd"),
    lambda: ValueByValue("/far/away"),
    lambda: Bent("/bent"),
    lambda: Limited("/limited"),
]


@pytest.mark.parametrize("with_imu", [True, False])
@pytest.mark.parametrize("make", SENSORS)
def test_the_shown_measurement_equations_are_those_of_the_code(make, with_imu):
    s = make()
    robot = Robot(IMU("/imu", at=(0, 0, 0)), s) if with_imu else Robot(s)
    shown = next(v for v in sections(robot).values() if "h(x)" in v)
    for seed in range(3):
        x = some_state(robot, np.random.default_rng(seed))
        calculate = Calculator(symbols(x))
        if hasattr(s, "at"):
            calculate.names["r_b"] = np.asarray(s.at, dtype=float)
        if hasattr(s, "C_bs"):
            calculate.names["C_bs"] = s.C_bs
        if hasattr(s, "field_w"):
            calculate.names["m_w"] = s.field_w
        for left in [n for n in shown if n[0] == "d"]:
            calculate.names[left] = calculate(shown[left])
        np.testing.assert_allclose(calculate(shown["h(x)"]), np.squeeze(s.expected(x)), atol=2e-3)
        H, seen = s.numeric_jacobian(x), np.zeros(x.dim, dtype=bool)
        plain = {"C_wb": "C_wb", "v_w": "velocity_w", "p_w": "position_w", "b_ω": "gyro_bias",
                 "b_a": "accel_bias", "ω_b": "angular_velocity_b"}  # fmt: skip
        for left in [n for n in shown if n.startswith("H[")]:
            name = plain.get(left[2:-1]) or next(n for n in x.layout if shown_as(n) == left[2:-1])
            part = x.layout[name]
            block = np.asarray(calculate(shown[left]))
            wanted = H[:, part]
            block = block.reshape(wanted.shape) if block.size == wanted.size else block
            np.testing.assert_allclose(np.broadcast_to(block, wanted.shape), wanted, atol=2e-3)
            seen[part] = True
        np.testing.assert_allclose(H[:, ~seen], 0, atol=1e-6)  # nothing is left out
        noise = calculate(shown["R"].replace("diag(", "[").replace(")", "]").replace(",", ";"))
        noise = np.diag(noise) if np.ndim(noise) == 1 else np.eye(s.dim) * noise[0, 0] if (
            np.ndim(noise)) else np.eye(1) * noise  # fmt: skip
        np.testing.assert_allclose(noise, s.R, rtol=2e-3)


def test_each_case_has_its_formulas():
    s = Branching("/some_topic")
    robot = Robot(IMU("/imu", at=(0, 0, 0)), s)
    text = str(robot.explain()).split("Branching: ")[1].split("    R = ")[0]
    cases = [c.splitlines() for c in text.split("    If ")[1:]]
    assert len(cases) == 3
    seen, names = set(), {"H[C_wb]": "C_wb", "H[v_w]": "velocity_w", "H[p_w]": "position_w"}
    for seed in range(20):
        x = some_state(robot, np.random.default_rng(seed))
        calculate = Calculator(symbols(x))
        conditions = [case[0].strip(":").split(" and ") for case in cases]
        true = [i for i, c in enumerate(conditions) if all(calculate(f"[{one}]") for one in c)]
        assert len(true) == 1
        seen.add(true[0])
        shown = dict(line.strip().split(" = ") for line in cases[true[0]][1:])
        assert calculate(shown.pop("h(x)")) == pytest.approx(s.expected(x)[0], abs=2e-3)
        H = np.zeros((1, x.dim))
        for left, right in shown.items():
            if left != "H":
                H[:, x.layout[names[left]]] = calculate(right)
        np.testing.assert_allclose(H, s.numeric_jacobian(x), atol=2e-3)
    assert seen == {0, 1, 2}


def test_a_loop_is_not_written_down():
    text = str(Robot(IMU("/imu", at=(0, 0, 0)), Loop("/loop")).explain())
    assert "The formula is not shown" in text and "numeric" not in text


@pytest.mark.parametrize("errors", [{}, dict(gyro_scale=1, accel_scale=1, gyro_tilt=1), None])
def test_the_shown_equations_of_motion_are_those_of_the_code(errors):
    robot = Robot(GPS("/gps", at=(0, 0, 1)))
    if errors is not None:
        robot.add(IMU("/imu", at=(0, 0, 0), **errors))
    shown = next(v for k, v in sections(robot).items() if k.startswith("Motion"))
    x, dt = some_state(robot, np.random.default_rng(1)), 1e-6
    accel_b = np.array([0.3, -0.4, 9.0])
    strapdown = StrapdownMotion(np.r_[x.gyro_b, accel_b], dt)
    motion = strapdown if robot.imus else ModelStep(Coasting(), dt)
    calculate, after = Calculator({**symbols(x), "a_m_b": accel_b}), motion(x)
    names = {"C_wb": "C_wb", "v_w": "velocity_w", "p_w": "position_w", "b_ω": "gyro_bias",
             "b_a": "accel_bias", "ω_b": "angular_velocity_b", "s_ω": "gyro_scale",
             "s_a": "accel_scale", "θ_ω": "gyro_tilt"}  # fmt: skip
    for left, right in shown.items():
        if left.startswith("d"):
            before, now = ((s.C_wb if left == "dC_wb/dt" else s[names[left[1:-3]]])
                           for s in (x, after))  # fmt: skip
            np.testing.assert_allclose((now - before) / dt, calculate(right), atol=1e-4)
    A = np.zeros((x.dim, x.dim))
    for left in [n for n in shown if n.startswith("A[")]:
        row, column = (x.layout[names[n]] for n in left[2:-1].split(", "))
        A[row, column] = calculate(shown[left])
    np.testing.assert_allclose((motion.jacobian(x) - np.eye(x.dim)) / dt, A, atol=1e-4)


@pytest.mark.parametrize("kind", [Boat, Driven])
def test_the_shown_equations_of_an_own_motion_are_those_of_the_code(kind):
    robot = Robot(GPS("/gps", at=(0, 0, 1)), motion=kind("/thrust"))
    heading, shown = next((k, v) for k, v in sections(robot).items() if k.startswith("Motion"))
    assert heading == f"Motion: {kind.__name__}, driven by /thrust"
    x, u, dt = some_state(robot, np.random.default_rng(1)), np.array([0.7, -0.4]), 0.08
    step = ModelStep(robot.motion, dt, u)
    y = step(x)
    names = {"C_wb": "C_wb", "v_w": "velocity_w", "p_w": "position_w",
             "ω_b": "angular_velocity_b", "drag": "drag"}  # fmt: skip
    known = {**symbols(x), "u": u, "u_1": u[0], "u_2": u[1], "Δt": dt}
    if "drag" in x.layout:
        known["drag"] = x["drag"][0]
    after = {f"{n}'": y.C_wb if n == "C_wb" else y[names[n]] for n in names if n in known}
    calculate = Calculator({**known, **after})
    J = np.eye(x.dim, x.dim + 2)
    for left, right in shown.items():
        if left in after:
            J[x.layout[names[left[:-1]]]] = 0
            np.testing.assert_allclose(calculate(right), after[left], atol=1e-12)
        elif left[0] in "FG":
            row, *column = left[2:-1].split(", ")
            columns = x.layout[names[column[0]]] if column else slice(x.dim, None)
            where = x.layout[names[row]], columns
            block = calculate(right)
            J[where] = np.reshape(block, J[where].shape) if np.ndim(block) else block
    np.testing.assert_allclose(J, robot.motion.numeric_jacobian(x), atol=1e-7)


@pytest.mark.parametrize("kind, says", [(Unreadable, "cannot be shown"), (Current, "each case")])
def test_every_motion_can_be_explained(kind, says):
    explanation = Robot(GPS("/gps", at=(0, 0, 1)), motion=kind("/thrust")).explain(Start())
    assert says in str(explanation) and "the motion" in str(explanation)
    assert explanation.html() and explanation.latex()


def full_robot():
    return Robot(IMU("/imu", at=(0, 0, 0)), DVL("/dvl", at=(1, 0, 0)),
                 Compass("/left/compass", bias_deg=3), Compass("/right/compass", bias_deg=3),
                 BeaconRange("/range"), Branching("/some_topic"), Odd("/odd"),
                 Rounding("/rounding"), Loop("/loop"), Bent("/bent"), Limited("/limited"),
                 ValueByValue("/far/away"), GPS("/gps", at="tf"))  # fmt: skip


def test_sensors_with_the_same_ending_are_told_apart():
    text = str(full_robot().explain())
    assert "b_left_compass" in text and "b_right_compass" in text
    assert "bias of /left/compass" in text


def test_what_cannot_be_a_formula_says_so_and_a_missing_mount_too():
    text = str(full_robot().explain())
    assert "The formula cannot be shown" in text and "numeric derivative" in text
    assert "from TF" in text


def test_it_changes_nothing_on_the_robot():
    robot = full_robot()
    before = {t: dict(vars(s)) for t, s in robot.sensors.items()}
    robot.explain(Start())
    assert before == {t: dict(vars(s)) for t, s in robot.sensors.items()}


def test_it_writes_every_format(tmp_path):
    e = full_robot().explain(Start())
    jupyter, github = e._repr_markdown_(), e.markdown()
    assert "```" not in jupyter and "$`" not in jupyter
    assert re.sub(r"```math|```", "$$", github).replace("$`", "$").replace("`$", "$") == jupyter
    assert "$" not in re.sub(r"```.*?```|\$`[^`]+`\$", "", github, flags=re.S)
    for ending in ("md", "tex", "html", "txt"):
        e.save(tmp_path / f"robot.{ending}")
        assert "compass" in (tmp_path / f"robot.{ending}").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="Known are"):
        e.save(tmp_path / "robot.docx")


def test_formulas_are_well_formed():
    e = full_robot().explain(Start())
    for text in (e.markdown(), e.latex()):
        left, right = (len(re.findall(rf"\\{side}(?![a-z])", text)) for side in ("left", "right"))
        assert left == right
        assert text.count("{") == text.count("}")
        assert text.count(r"\begin{") == text.count(r"\end{")
        assert text.count("$") % 2 == 0
        assert not re.search(r"\\\\\s*\\\\", text)  # no empty lines in a formula
    assert e.latex().isascii()
