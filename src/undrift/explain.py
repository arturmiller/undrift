"""The equations of a robot as formulas, for people who think in Kalman filters.

The measurement equations and their derivatives are recorded from the code that
the filter runs, see :mod:`undrift.symbolic`. Only the equations of motion are
written by hand here. A test compares them with the code.
"""

from __future__ import annotations

import copy
import html
import re
from pathlib import Path

import numpy as np

from . import symbolic
from .motion import GRAVITY_W, Coasting
from .parts import CORE, layout_of, values_of
from .sensors.virtual_imu import VirtualIMU
from .symbolic import Expr, add, constant, expand, is_identity, is_zero, mat, neg, value_of

NAMES = {  # LaTeX, plain text. The end of an index is a coordinate system, see state.py
    "C_wb": (r"\mathbf{C}_{wb}", "C_wb"),
    "velocity_w": (r"\mathbf{v}_w", "v_w"),
    "position_w": (r"\mathbf{p}_w", "p_w"),
    "gyro_bias": (r"\mathbf{b}_\omega", "b_ω"),
    "gyro_scale": (r"\mathbf{s}_\omega", "s_ω"),
    "gyro_tilt": (r"\boldsymbol{\theta}_\omega", "θ_ω"),
    "accel_bias": (r"\mathbf{b}_a", "b_a"),
    "accel_scale": (r"\mathbf{s}_a", "s_a"),
    "angular_velocity_b": (r"\boldsymbol{\omega}_b", "ω_b"),
    "gyro_b": (r"\boldsymbol{\omega}_{m,b}", "ω_m_b"),
    "accel_b": (r"\mathbf{a}_{m,b}", "a_m_b"),
    "origin_b": (r"\mathbf{c}_b", "c_b"),
    "u": (r"\mathbf{u}", "u"),
    "dt": (r"\Delta t", "Δt"),
    "yaw": (r"\psi", "ψ"),
    "at": (r"\mathbf{r}_b", "r_b"),
    "C_bs": (r"\mathbf{C}_{bs}", "C_bs"),
    "field_w": (r"\mathbf{m}_w", "m_w"),
}
COMPARISONS = {"<": ("<", "<"), "<=": (r"\le", "≤"), ">": (">", ">"), ">=": (r"\ge", "≥"),
               "==": ("=", "="), "!=": (r"\ne", "≠")}  # fmt: skip
GRAVITY_NAME = (r"\mathbf{g}_w", "g_w")
MEANING = {
    "C_wb": "rotation from the robot to the world",
    "velocity_w": "velocity in the world",
    "position_w": "position in the world",
    "gyro_bias": "bias of the gyro",
    "accel_bias": "bias of the accelerometer",
    "gyro_scale": "wrong scale of the gyro",
    "accel_scale": "wrong scale of the accelerometer",
    "gyro_tilt": "how the gyro is turned against the accelerometer",
    "angular_velocity_b": "turn rate of the robot",
}
UNITS = {"C_wb": "rad", "velocity_w": "m/s", "position_w": "m", "gyro_bias": "rad/s",
         "accel_bias": "m/s²", "angular_velocity_b": "rad/s"}  # fmt: skip


# ---------------------------------------------------------------- formulas


def _word(name, plain=False) -> str:
    name = re.sub(r"[^0-9A-Za-z_]+", "_", str(name)).strip("_")
    return name if plain else r"\mathrm{" + name.replace("_", r"\_") + "}"


def _short_topics(topics) -> dict:
    """The end of each topic, as long as needed to tell them apart."""
    parts = {t: t.strip("/").split("/") for t in topics}
    short = {}
    for topic, own in parts.items():
        ends = [n for n in range(1, len(own) + 1)
                if sum(p[-n:] == own[-n:] for p in parts.values()) == 1]  # fmt: skip
        short[topic] = "_".join(own[-(ends[0] if ends else len(own)) :])
    return short


def symbol(name, plain=False, size=3) -> str:
    """The symbol of a part of the state, or of a parameter."""
    if name in NAMES:
        return NAMES[name][plain]
    topic, _, what = name.rpartition(" ")
    if not topic:
        return _word(name, plain)
    where = _word(topic, plain)
    if what != "bias":
        return f"{_word(what, plain)}_{where}" if plain else f"{_word(what)}_{{{where}}}"
    if plain:
        return f"b_{where}"
    return (r"\mathbf{b}" if size > 1 else "b") + f"_{{{where}}}"


def number(value, plain=False) -> str:
    text = f"{float(value):.4g}"
    if "e" not in text:
        return text
    digits, exponent = text.split("e")
    if plain:
        return text
    return (f"{digits} \\cdot " if digits != "1" else "") + f"10^{{{int(exponent)}}}"


class _Writer:
    """Writes an expression as LaTeX or as plain text."""

    SUM, PRODUCT, POWER = 1, 2, 3  # how tightly the surroundings bind

    def __init__(self, plain=False, aliases=None):
        self.plain = plain
        self.aliases = aliases or {}  # symbols that stand for a whole expression

    def _p(self, text, wanted, binding) -> str:
        if binding >= wanted:
            return text
        return f"({text})" if self.plain else rf"\left({text}\right)"

    def __call__(self, e, wanted=0) -> str:
        if e.key in self.aliases:
            return self.aliases[e.key][self.plain]
        return getattr(self, f"_{e.op}")(e, wanted)

    def _array(self, v) -> str:
        if v.ndim == 0:
            return number(v, self.plain)
        if not np.any(v):
            return "0" if self.plain else r"\mathbf{0}"
        if v.ndim == 2 and np.array_equal(v, np.eye(*v.shape)):
            return "1" if v.size == 1 else "I" if self.plain else r"\mathbf{I}"
        if v.ndim == 1 and len(v) == 3 and sorted(v) == [0, 0, 1]:
            axis = "xyz"[int(np.argmax(v))]
            return f"e_{axis}" if self.plain else rf"\mathbf{{e}}_{axis}"
        rows = np.atleast_2d(v) if v.ndim == 2 else v[:, None]
        if self.plain:
            return "[" + "; ".join(" ".join(number(n, True) for n in r) for r in rows) + "]"
        body = r" \\ ".join(" & ".join(number(n) for n in r) for r in rows)
        return rf"\begin{{pmatrix}} {body} \end{{pmatrix}}"

    def _const(self, e, wanted):
        if isinstance(e.data, tuple):
            return (
                GRAVITY_NAME[self.plain]
                if e.data[0] is GRAVITY_NAME
                else _word(e.data[0], self.plain)
            )
        text = self._array(e.data)
        return self._p(text, wanted, self.SUM) if text.startswith("-") else text

    def _param(self, e, wanted):
        return symbol(e.data[0], self.plain)

    def _sym(self, e, wanted):
        return symbol(e.data[0], self.plain, e.size)

    def _add(self, e, wanted):
        text = ""
        for a in e.args:
            minus, term = self._term(a)
            sign = (" - " if minus else " + ") if text else ("-" if minus else "")
            text += sign + term
        return self._p(text, wanted, self.SUM)

    def _product(self, e, wanted):
        minus, text = self._term(e)
        return self._p("-" + text if minus else text, wanted, self.SUM if minus else self.PRODUCT)

    _neg = _mat = _dot = _scale = _product

    def _mul(self, e, wanted):
        if min(a.size for a in e.args) == 1:
            return self._product(e, wanted)
        # Each value on its own
        a, b = e.args if e.args[0].op != "pow" or e.args[0].data != -1 else e.args[::-1]
        divided = b.op == "pow" and b.data == -1
        times = (" ⊘ " if self.plain else r" \oslash ") if divided else (
            " ⊙ " if self.plain else r" \odot ")  # fmt: skip
        left = self(a, self.PRODUCT if a.op == "mul" and min(c.size for c in a.args) > 1 else 3)
        text = left + times + self(b.args[0] if divided else b, self.POWER)
        return self._p(text, wanted, self.PRODUCT)

    def _term(self, e) -> tuple[bool, str]:
        """One term of a sum: is it negative, and the rest."""
        factor, scalars, chain, below = self._factors(e)
        rest = scalars + chain
        size = f"{abs(factor):.4g}"
        alone = size == "1" and len(rest) == 1
        texts = [] if size == "1" and rest else [number(abs(factor), self.plain)]
        tight = self.POWER
        if len(rest) == 1:
            tight = self.PRODUCT if not below else 0 if alone and not self.plain else self.POWER
        texts += [self(a, tight) for a in rest]
        between = " " if self.plain else r" \, "
        text = between.join(texts)
        if below:
            bottom = [self(a, self.POWER if self.plain or len(below) > 1 else 0) for a in below]
            text = self._fraction(text, between.join(bottom), len(below) > 1)
        return factor < 0, text

    def _fraction(self, top, bottom, several):
        if not self.plain:
            return rf"\frac{{{top}}}{{{bottom}}}"
        return f"{top} / ({bottom})" if several else f"{top} / {bottom}"

    def _factors(self, e):
        """A product as number, scalars, matrices in their order, and divisors."""
        if e.key in self.aliases:
            return (1.0, [e], [], []) if e.size == 1 else (1.0, [], [e], [])
        if e.op == "const" and not isinstance(e.data, tuple) and e.size == 1:
            return float(np.ravel(e.data)[0]), [], [], []
        if e.op == "neg":
            factor, *rest = self._factors(e.args[0])
            return -factor, *rest
        if e.op == "pow" and e.size == 1 and e.data < 0:
            base = e.args[0]
            return 1.0, [], [], [base if e.data == -1 else Expr("pow", (base,), -e.data, e.shape)]
        if e.op in ("mat", "dot", "scale") or e.op == "mul" and min(a.size for a in e.args) == 1:
            a, b = e.args
            if e.op == "dot":
                a = Expr("row", (a,), shape=(1, a.size))
            if e.op == "scale" and a.size > 1 and b.shape[0] > 1:
                a = Expr("diag", (a,), shape=(a.size, a.size))
            factor, scalars, chain, below = 1.0, [], [], []
            for part in (a, b):
                f, s, c, d = self._factors(part)
                if c and part.size == 1 and e.op in ("mul", "scale"):  # a scalar made of vectors
                    s, c = [*s, Expr("chain", tuple(c), shape=(1,))], []
                factor, scalars, chain, below = factor * f, scalars + s, chain + c, below + d
            others = [c for c in chain if not is_identity(c)]
            return factor, scalars, others or chain[:1], below
        return (1.0, [e], [], []) if e.size == 1 else (1.0, [], [e], [])

    def _chain(self, e, wanted):
        text = (" " if self.plain else r" \, ").join(self(a, self.POWER) for a in e.args)
        return self._p(text, wanted, self.PRODUCT if len(e.args) > 1 else self.POWER)

    def _diag(self, e, wanted):
        inner = self(e.args[0])
        return f"diag({inner})" if self.plain else rf"\operatorname{{diag}}\left({inner}\right)"

    def _pow(self, e, wanted):
        if e.size > 1:  # each value on its own
            base, n = self(e.args[0], self.POWER), number(e.data, self.plain)
            return f"{base}^∘{n}" if self.plain else rf"{base}^{{\circ {n}}}"
        if e.data < 0:
            return self._product(e, wanted)
        if e.data == 0.5:
            inner = self(e.args[0])
            return f"sqrt({inner})" if self.plain else rf"\sqrt{{{inner}}}"
        base, exponent = self(e.args[0], self.POWER), number(e.data, self.plain)
        return f"{base}^{exponent}" if self.plain else f"{{{base}}}^{{{exponent}}}"

    def _T(self, e, wanted):
        return self(e.args[0], self.POWER) + ("ᵀ" if self.plain else r"^\top")

    _row = _T

    def _skew(self, e, wanted):
        inner = self(e.args[0])
        return f"[{inner}]×" if self.plain else rf"\left[{inner}\right]_\times"

    def _turn(self, e, wanted):
        inner = self._skew(e, 0)
        return f"exp({inner})" if self.plain else rf"\exp\left({inner}\right)"

    def _turn_jacobian(self, e, wanted):
        inner = self(e.args[0])
        return f"J({inner})" if self.plain else rf"\mathbf{{J}}\left({inner}\right)"

    def _norm(self, e, wanted):
        inner = self(e.args[0])
        return f"‖{inner}‖" if self.plain else rf"\left\lVert {inner} \right\rVert"

    def _unit(self, e, wanted):
        a = e.args[0]
        top, bottom = self(a, self.POWER), self._norm(e, 0)
        return f"{top}ᵀ/{bottom}" if self.plain else rf"\frac{{{top}^\top}}{{{bottom}}}"

    def condition(self, e) -> str:
        """A comparison as it stands between brackets, or after an "if"."""
        sign = COMPARISONS[e.data][self.plain]
        return f"{self(e.args[0])} {sign} {self(e.args[1])}"

    def _compare(self, e, wanted):
        inner = self.condition(e)
        return f"[{inner}]" if self.plain else rf"\left[{inner}\right]"

    def _call(self, e, wanted):
        name = {"arctan2": "atan2", "maximum": "max", "minimum": "min"}.get(e.data, e.data)
        inner = ", ".join(self(a) for a in e.args)
        if name == "abs":
            return f"|{inner}|" if self.plain else rf"\left\lvert {inner} \right\rvert"
        known = name in ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "exp", "log", "tanh",
                         "max", "min")  # fmt: skip
        head = name if self.plain else "\\" + name if known else rf"\operatorname{{{name}}}"
        return f"{head}({inner})" if self.plain else rf"{head}\left({inner}\right)"

    def _picked(self, e, picked):
        source = e.args[0]
        if source.shape[0] == 1:
            return self(source, self.POWER)
        letters = "xyz" if source.shape[0] == 3 else "123456789"
        low = "".join(letters[i] for i in picked)
        inner = self(source, self.POWER)
        if source.op in ("T", "skew", "mat"):
            inner = f"({inner})" if self.plain else rf"\left({inner}\right)"
        if self.plain:
            return f"{inner}_{low}"
        # LaTeX allows one index only, so the two are joined.
        match = re.fullmatch(r"(.*?[^\\])_(\{.+\}|\\?[A-Za-z]+)", inner)
        if match and (source.op in ("sym", "param") or source.key in self.aliases):
            index = match[2][1:-1] if match[2][0] == "{" else match[2]
            return f"{match[1]}_{{{index},{low}}}"
        return f"{inner}_{{{low}}}"

    def _index(self, e, wanted):
        return self._picked(e, (e.data,) if isinstance(e.data, int) else e.data)

    def _rows(self, e, wanted):
        v = value_of(e.args[0])
        if v is not None and len(e.data) == 1:  # one row of numbers
            return self(Expr("row", (constant(v[e.data[0]]),)), wanted)
        return self._picked(e, e.data)

    def _stack(self, e, wanted):
        parts = [self(a) for a in e.args]
        if self.plain:
            return "[" + "; ".join(parts) + "]"
        return r"\begin{pmatrix} " + r" \\ ".join(parts) + r" \end{pmatrix}"

    _blocks = _stack

    def _yaw_row(self, e, wanted):
        return "∂ψ/∂θ_w" if self.plain else r"\frac{\partial \psi}{\partial \boldsymbol{\theta}_w}"


LATEX, PLAIN = _Writer(), _Writer(plain=True)


# ---------------------------------------------------------------- documents


class Explanation:
    """Headings, text, formulas and tables. A notebook shows it by itself."""

    def __init__(self, title):
        self.title = title
        self.blocks = []

    def heading(self, text):
        self.blocks.append(("heading", text))

    def text(self, text):
        """Inline formulas go between dollar signs."""
        self.blocks.append(("text", text))

    def math(self, lines):
        """Pairs of LaTeX and plain text. In LaTeX an & marks where the lines align."""
        self.blocks.append(("math", lines))

    def table(self, header, rows):
        self.blocks.append(("table", header, rows))

    def markdown(self) -> str:
        """For GitHub, which reads the inside of plain dollars as Markdown and breaks formulas."""
        text = self._markdown("```math\n{}\n```")
        return re.sub(r"\$([^$]+)\$", r"$`\1`$", text)

    def _markdown(self, formula) -> str:
        out = [f"# {self.title}"]
        for kind, *b in self.blocks:
            if kind == "heading":
                out.append(f"## {b[0]}")
            elif kind == "text":
                out.append(b[0])
            elif kind == "math":
                out.append(formula.format(_aligned(b[0])))
            else:
                rows = ["| " + " | ".join(r) + " |" for r in [b[0], ["---"] * len(b[0]), *b[1]]]
                out.append("\n".join(rows))
        return "\n\n".join(out) + "\n"

    def latex(self) -> str:
        """A part of a document. It needs the packages amsmath and booktabs."""
        out = [rf"\section*{{{_tex(self.title)}}}"]
        for kind, *b in self.blocks:
            if kind == "heading":
                out.append(rf"\subsection*{{{_tex(b[0])}}}")
            elif kind == "text":
                out.append(_tex(b[0]))
            elif kind == "math":
                out.append(f"\\[\n{_aligned(b[0])}\n\\]")
            else:
                head, *rows = [" & ".join(map(_tex, r)) + r" \\" for r in [b[0], *b[1]]]
                body = "\n".join(rows)
                out.append(
                    rf"\medskip\noindent\begin{{tabular}}{{{'l' * len(b[0])}}}" + "\n\\toprule\n"
                    f"{head}\n\\midrule\n{body}\n\\bottomrule\n\\end{{tabular}}\\medskip"
                )
        return "\n\n".join(out) + "\n"

    def html(self) -> str:
        """A page of its own. It loads KaTeX from the web to draw the formulas."""
        esc = html.escape
        out = [f"<h1>{esc(self.title)}</h1>"]
        for kind, *b in self.blocks:
            if kind == "heading":
                out.append(f"<h2>{esc(b[0])}</h2>")
            elif kind == "text":
                out.append(f"<p>{_code_tags(esc(b[0]))}</p>")
            elif kind == "math":
                out.append(f'<div class="math">$${esc(_aligned(b[0]))}$$</div>')
            else:
                rows = "".join(
                    "<tr>" + "".join(f"<td>{_code_tags(esc(c))}</td>" for c in r) + "</tr>"
                    for r in b[1]
                )
                head = "".join(f"<th>{esc(c)}</th>" for c in b[0])
                out.append(f'<div class="math"><table><tr>{head}</tr>{rows}</table></div>')
        return _PAGE.replace("TITLE", esc(self.title)).replace("BODY", "\n".join(out))

    def __str__(self) -> str:
        out = [self.title, "=" * len(self.title)]
        for kind, *b in self.blocks:
            if kind == "heading":
                out += ["", b[0], "-" * len(b[0])]
            elif kind == "text":
                out.append(_untex(b[0]))
            elif kind == "math":
                out += ["    " + plain for _, plain in b[0]]
            else:
                rows = [[_untex(c) for c in r] for r in [b[0], *b[1]]]
                widths = [max(len(r[i]) for r in rows) for i in range(len(b[0]))]
                pairs = [zip(r, widths, strict=True) for r in rows]
                out += ["    " + "  ".join(c.ljust(w) for c, w in p).rstrip() for p in pairs]
        return "\n".join(out)

    __repr__ = __str__

    def _repr_markdown_(self) -> str:
        return self._markdown("$$\n{}\n$$")  # Jupyter knows only dollars

    def save(self, path):
        """Write a file. Its ending decides the format: .md, .tex, .html or .txt."""
        path = Path(path)
        formats = {".md": self.markdown, ".tex": self.latex, ".html": self.html,
                   ".txt": self.__str__}  # fmt: skip
        if path.suffix not in formats:
            raise ValueError(f"Unknown ending '{path.suffix}'. Known are {', '.join(formats)}.")
        path.write_text(formats[path.suffix](), encoding="utf-8")


def _aligned(lines) -> str:
    lines = [line for line in lines if line[0]]  # some are for the terminal only
    if len(lines) == 1:
        return lines[0][0].replace("&", "") if r"\begin" not in lines[0][0] else lines[0][0]
    return "\\begin{aligned}\n" + " \\\\\n".join(tex for tex, _ in lines) + "\n\\end{aligned}"


def _prose(text) -> str:
    """Text of the user, in which nothing is a formula."""
    return str(text).replace("``", "`").replace("$", "")


def _tex(text) -> str:
    """Prose to LaTeX, with the formulas between dollar signs left alone."""
    parts = text.split("$")
    for i in range(0, len(parts), 2):
        part = parts[i].replace("\\", "/").replace("~", "-").replace("^", "**")
        part = re.sub(r"([%#&_])", r"\\\1", part)
        part = part.replace("²", "$^2$").replace("°", r"$^\circ$")
        parts[i] = re.sub(r"`([^`]*)`", r"\\texttt{\1}", part)
    return "$".join(parts)


def _code_tags(text) -> str:
    return re.sub(r"`([^`]*)`", r"<code>\1</code>", text)


_plain_symbols = {tex: plain for tex, plain in NAMES.values()}
_PLAIN_WORDS = (
    (r"\boxplus", "⊞"),
    (r"\top", "ᵀ"),
    (r"\delta", "δ"),
    (r"\Delta ", "Δ"),
    (r"\theta", "θ"),
    (r"\sigma", "σ"),
    (r"\,", " "),
    (r"\ ", " "),
    ("^", ""),
    ("\\", ""),
)


def _untex(text) -> str:
    """Prose with formulas to plain text."""

    def convert(match):
        inner = match[1]
        for tex, plain in sorted(_plain_symbols.items(), key=lambda p: -len(p[0])):
            inner = inner.replace(tex, plain)
        inner = re.sub(r"\\(?:mathrm|mathbf|boldsymbol|operatorname)\{([^{}]*)\}", r"\1", inner)
        inner = re.sub(r"_\{([^{}]*)\}", r"_\1", inner).replace(r"\_", "_")
        inner = re.sub(r"\s*\\cdot 10\^\{(-?\d+)\}", r"e\1", inner)
        inner = re.sub(r"10\^\{(-?\d+)\}", r"1e\1", inner)
        for tex, plain in _PLAIN_WORDS:
            inner = inner.replace(tex, plain)
        return inner

    return re.sub(r"\$([^$]*)\$", convert, text).replace("`", "")


_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TITLE</title>
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
  onload="renderMathInElement(document.body, {delimiters: [
    {left: '$$', right: '$$', display: true}, {left: '$', right: '$', display: false}]})"></script>
<style>
body { font: 16px/1.6 system-ui, sans-serif; max-width: 46rem; margin: 2rem auto; padding: 0 1rem;
  color: #1a1a1a; background: #fff; }
h1 { font-size: 1.6rem; } h2 { font-size: 1.15rem; margin-top: 2.2rem; }
.math { overflow-x: auto; } .katex-display { text-align: left; }
.katex-display > .katex { text-align: left; }
table { border-collapse: collapse; } th, td { text-align: left; padding: .35rem 1rem .35rem 0;
  border-bottom: 1px solid #ddd; vertical-align: top; }
@media (prefers-color-scheme: dark) { body { color: #e8e8e8; background: #1b1b1b; }
  th, td { border-color: #444; } }
</style>
</head>
<body>
BODY
</body>
</html>
"""


# ---------------------------------------------------------------- the robot


def error_dynamics(layout) -> dict:
    """The blocks of A in F = I + A dt, as {(row, column): expression}."""
    x = symbolic.SymbolicState(layout)
    C_wb, v_w = x.C_wb, x["velocity_w"]
    A = {("position_w", "C_wb"): neg(v_w.skew()), ("position_w", "velocity_w"): constant(np.eye(3))}
    if layout.imu:
        A["velocity_w", "C_wb"] = constant(GRAVITY_W, GRAVITY_NAME).skew()
        turn_rate_b, accel_b = _corrected(layout)
        for error, M in symbolic.derivative(turn_rate_b).items():
            A["C_wb", error] = expand(mat(C_wb, M))
            A["velocity_w", error] = expand(mat(v_w.skew(), mat(C_wb, M)))
        for error, M in symbolic.derivative(accel_b).items():
            M = expand(mat(C_wb, M))
            both = A.get(("velocity_w", error))
            A["velocity_w", error] = M if both is None else add(both, M)
    else:
        A["C_wb", "angular_velocity_b"] = C_wb
        turn = Expr("skew", (x["angular_velocity_b"],), shape=(3, 3))
        A["velocity_w", "velocity_w"] = mat(C_wb, mat(turn, C_wb.T))
    return A


def _corrected(layout):
    """Turn rate and acceleration as the IMU gets them from its reading."""
    x, imu = symbolic.SymbolicState(layout), layout.imu
    accel_b = Expr("sym", data=("accel_b",), shape=(3,))
    return [symbolic.wrap(r) for r in imu.without_errors(x.gyro_b, accel_b, **imu.errors(x))]


def explain(robot, start=None) -> Explanation:
    out = Explanation("Equations of the robot")
    # Work on a copy whose sensors go by the short name of their topic.
    robot = copy.copy(robot)
    robot.topics = {short: topic for topic, short in _short_topics(robot.sensors).items()}
    sensors = {}
    for short, topic in robot.topics.items():
        sensors[short] = copy.copy(robot.sensors[topic])
        sensors[short].topic = short
    robot.sensors = sensors
    with_imu = bool(robot.imus)
    imu = VirtualIMU([_placed(i)[0] for i in robot.imus.values()]).setup if with_imu else None
    owners = [imu or robot.motion, *robot.sensors.values()]
    layout = layout_of(owners)
    std, drift, fades = values_of(layout, owners)
    _state(out, robot, layout, start, imu, std)
    if with_imu:
        core = _imu_motion(out, robot, layout, imu)
    elif type(robot.motion) is Coasting:
        core = _coasting_motion(out, robot, layout)
    else:
        core = _own_motion(out, robot, layout)
    _noise(out, core, drift, layout, fades)
    for s in robot.sensors.values():
        _correction(out, s, layout, robot.topics[s.topic])
    _update(out, robot)
    return out


def _placed(sensor):
    """The sensor, with a stand-in if its mounting position is still to come from TF."""
    if not sensor.at_tf:
        return sensor, False
    sensor = copy.copy(sensor)
    sensor.mount((0.1, 0.2, 0.3), symbolic.skew((0.1, 0.2, 0.3)) + 0.5)
    return sensor, True


_MATH_NUMBER = re.compile(r"\d[\d.]*( \\cdot 10\^\{-?\d+\}|\^\{-?\d+\})?")


def _dollars(text) -> str:
    """Text with its numbers set as formulas."""
    return _MATH_NUMBER.sub(r"$\g<0>$", text)


def _state(out, robot, layout, start, imu, brought):
    size = max(s.stop for s in layout.values())
    out.heading(f"State: {size} values")
    names = [symbol(n, size=s.stop - s.start) for n, s in layout.items()]
    plain = [symbol(n, True) for n in layout]
    out.math([(rf"\mathbf{{x}} = \left({', '.join(names)}\right)", f"x = ({', '.join(plain)})")])

    std = {}
    if start is not None:
        tilt, yaw = number(np.radians(start.tilt_std_deg)), number(np.radians(start.yaw_std_deg))
        std = {"C_wb": f"{tilt} (tilt), {yaw} (yaw)", "velocity_w": number(start.velocity_std),
               "position_w": number(start.position_std)}  # fmt: skip
    for name, part in layout.items():
        if name not in CORE:
            std[name] = _each(brought[part])
    rows = []
    for name, part in layout.items():
        topic, _, what = name.rpartition(" ")
        n = part.stop - part.start
        owner = f"`{robot.topics[topic]}`" if topic else "the motion" if imu is None else "the IMU"
        meaning = MEANING.get(name, f"{what} of {owner}")
        value = std.get(name, "from `Start`")
        if name in std:
            value = _dollars(value)
            value += f" {UNITS[name]}" if name in UNITS else ""
        rows.append([f"${symbol(name, size=n)}$", meaning, str(n), value])
    out.table(["Symbol", "Meaning", "Size", r"Uncertainty at the start ($\sigma$)"], rows)
    out.text(
        "The end of an index says in which axes a vector is given: $w$ for the world (east, north, "
        "up), $b$ for the robot (forward, left, up), $s$ for the sensor. "
        r"$\mathbf{C}_{wb}$ turns from $b$ to $w$, and its transpose from $w$ to $b$."
    )
    if imu is not None:
        out.text(
            "Positions and velocities are those of `base_link`. Inside, the filter uses the centre "
            "of the IMUs instead and measures all mounting positions from there."
        )
    out.text(
        "The filter works with small errors instead of differences. A turn "
        r"$\boldsymbol{\theta}_w$ takes the velocity along:"
    )
    rest = r"\text{everything else: } \mathbf{a} &\to \mathbf{a} + \delta\mathbf{a}"
    out.math(
        [
            (r"\mathbf{C}_{wb} &\to "
             r"\exp\left(\left[\boldsymbol{\theta}_w\right]_\times\right) \mathbf{C}_{wb}",
             "C_wb → exp([θ_w]×) C_wb"),
            (r"\mathbf{v}_w &\to "
             r"\exp\left(\left[\boldsymbol{\theta}_w\right]_\times\right)"
             r" \left(\mathbf{v}_w + \delta\mathbf{v}_w\right)", "v_w → exp([θ_w]×) (v_w + δv_w)"),
            (rest, "everything else: a → a + δa"),
        ]
    )  # fmt: skip


def _each(values) -> str:
    """One number if all are the same, otherwise the different ones."""
    return ", ".join(dict.fromkeys(map(number, values)))


def _matrix(out, layout, A):
    """A as a matrix of blocks, for the parts that change or have an effect."""
    names = [n for n in layout if any(n in key for key in A)]
    rows, plain = [], []
    for r in names:
        rows.append(" & ".join(LATEX(A[r, c]) if (r, c) in A else r"\mathbf{0}" for c in names))
        plain += [f"A[{symbol(r, True)}, {symbol(c, True)}] = {PLAIN(A[r, c])}"
                  for c in names if (r, c) in A]  # fmt: skip
    body = r" \\ ".join(rows)
    order = ", ".join(symbol(n) for n in names)
    out.text(f"Transition of the error over a short time $\\Delta t$, in the order ${order}$:")
    out.math(
        [
            (r"\mathbf{F} \approx \mathbf{I} + \Delta t "
             rf"\begin{{pmatrix}} {body} \end{{pmatrix}}",
             "F ≈ I + A Δt, all other blocks of A are zero:"),
            *[("", line) for line in plain],
        ]
    )  # fmt: skip


def _noise(out, core, drift, layout, fades):
    rows = [[f"${symbol(n)}$", f"{_dollars(_each(np.atleast_1d(v)))} {UNITS.get(n, '')}".strip()]
            for n, v in core]  # fmt: skip
    for name, part in layout.items():
        if name not in CORE:
            value = _dollars(_each(drift[part]))
            tex = symbol(name, size=part.stop - part.start)
            rows.append([f"${tex}$", f"{value} {UNITS.get(name, '')}".strip()])
    out.text(r"Noise $\mathbf{Q}$, as standard deviation after one second:")
    out.table(["Part", r"$\sigma$"], rows)
    for name, part in layout.items():
        if fades[part.start]:
            tex = symbol(name, size=part.stop - part.start)
            out.text(f"${tex}$ fades: without corrections a third is left "
                     f"after ${number(1 / fades[part.start])}$ s.")  # fmt: skip


def _imu_motion(out, robot, layout, imu):
    topics = ", ".join(f"`{t}`" for t in robot.imus)
    out.heading(f"Motion: driven by {_untex(topics)}")
    if len(robot.imus) > 1:
        out.text("The IMUs are averaged into one at their weighted centre.")
    out.text(r"With the turn rate $\boldsymbol{\omega}_{m,b}$ and the acceleration "
             r"$\mathbf{a}_{m,b}$ that the IMU measures, in the axes of the robot:")  # fmt: skip
    try:
        turn_rate_b, accel_b = _corrected(layout)
        blocks = error_dynamics(layout)
    except symbolic.TraceError as e:
        out.text(f"The formula of the IMU cannot be shown: {_prose(e)}.")
        return [("C_wb", imu.noise[0]), ("velocity_w", imu.noise[1])]
    turn, turn_plain = LATEX(turn_rate_b), PLAIN(turn_rate_b)
    accel, accel_plain = (_Writer(plain)(accel_b, _Writer.POWER) for plain in (False, True))
    out.math(
        [
            (rf"\dot{{\mathbf{{C}}}}_{{wb}} &= \mathbf{{C}}_{{wb}} \left[{turn}\right]_\times",
             f"dC_wb/dt = C_wb [{turn_plain}]×"),
            (rf"\dot{{\mathbf{{v}}}}_w &= \mathbf{{C}}_{{wb}} {accel} + \mathbf{{g}}_w",
             f"dv_w/dt = C_wb {accel_plain} + g_w"),
            (r"\dot{\mathbf{p}}_w &= \mathbf{v}_w", "dp_w/dt = v_w"),
        ]
    )  # fmt: skip
    _matrix(out, layout, blocks)
    _say_what_J_is(out, blocks.values())
    return [("C_wb", imu.noise[0]), ("velocity_w", imu.noise[1])]


def _coasting_motion(out, robot, layout):
    out.heading("Motion: carries on as before")
    out.text("There is no IMU, so the robot is assumed to keep its speed and turn rate:")
    out.math(
        [
            (r"\dot{\mathbf{C}}_{wb} &= \mathbf{C}_{wb} \left[\boldsymbol{\omega}_b\right]_\times",
             "dC_wb/dt = C_wb [ω_b]×"),
            (r"\dot{\mathbf{v}}_w &= \mathbf{C}_{wb} \left[\boldsymbol{\omega}_b\right]_\times "
             r"\mathbf{C}_{wb}^\top \mathbf{v}_w", "dv_w/dt = C_wb [ω_b]× C_wbᵀ v_w"),
            (r"\dot{\mathbf{p}}_w &= \mathbf{v}_w", "dp_w/dt = v_w"),
            (r"\dot{\boldsymbol{\omega}}_b &= \mathbf{0}", "dω_b/dt = 0"),
        ]
    )  # fmt: skip
    _matrix(out, layout, error_dynamics(layout))
    return [("velocity_w", robot.motion.accel_noise)]


def _own_motion(out, robot, layout):
    motion = robot.motion
    kind, by = type(motion).__name__, f", driven by {motion.input}" if motion.input else ""
    out.heading(f"Motion: {kind}{by}")
    doc = (type(motion).__doc__ or "").strip().split("\n\n")[0].split("\n")[0]
    if doc:
        out.text(_prose(doc))
    noise = [("velocity_w", motion.accel_noise)]
    noise += [("u", motion.noise)] if motion.dim else []
    try:
        cases = symbolic.cases(motion, layout, motion.origin_b)
        cases = [(decisions, y, _blocks(y)) for decisions, y in cases]
    except symbolic.TooLong as e:
        out.text(f"The formula is not shown, because {e}. The motion works all the same.")
        return noise
    except symbolic.TraceError as e:
        out.text(f"The formula cannot be shown: {_prose(e)}.")
        out.text("The motion works, with a numeric derivative where this happens.")
        return noise
    out.text(r"The state $\mathbf{x}' = f(\mathbf{x})$ after a short time $\Delta t$, and its "
             r"derivative $\mathbf{F}$. Parts that are not listed stay as they are, and blocks "
             "that are not listed are zero.")  # fmt: skip
    if motion.dim:
        out.text(r"The input $\mathbf{u}$ counts until the next message. "
                 r"$\mathbf{G}$ is the derivative by it.")  # fmt: skip
    if len(cases) > 1:
        out.text("The function decides from the state, so there is a formula for each case.")
    for decisions, y, blocks in cases:
        lines = _condition(decisions)
        out.math([*lines, *_motion_formulas(y, blocks, layout)])
    _say_what_J_is(out, [M for *_, blocks in cases for M in blocks.values()])
    parameters = {}
    for decisions, y, _ in cases:
        for e in (y, *(c for c, _ in decisions)):
            _parameters(e, parameters)
    parameters.pop(("param", "dt"), None)
    if parameters:
        out.table(["Symbol", "Meaning", "Value"],
                  [[f"${symbol(n)}$", "constant" if op == "const" else "parameter", _numbers(v)]
                   for (op, n), v in parameters.items()])  # fmt: skip
    return noise


def _motion_formulas(y, blocks, layout) -> list:
    names, new, lines, changed = list(layout), {}, [], set()
    for name, value in zip(names, y.args, strict=True):
        if value.op != "sym" or value.data[0] != name:
            changed.add(name)
            tex, plain = _primed(name, value.size)
            lines.append((f"{tex} &= {LATEX(value)}", f"{plain} = {PLAIN(value)}"))
            if value.op not in ("sym", "const", "param"):
                new[value.key] = tex, plain
    latex, text = _Writer(aliases=new), _Writer(True, new)
    for i, row in enumerate(names):
        if row not in changed:
            continue
        for column in [*names, "u"]:
            M = blocks.get(column, constant(np.zeros((max(s.stop for s in layout.values()), 1))))
            M = M.args[i] if M.op == "blocks" else constant(value_of(M)[layout[row]])
            if is_zero(M) and row != column:
                continue
            where = [symbol(row, size=M.shape[0])], [symbol(row, True)]
            if column != "u":
                where[0].append(symbol(column, size=M.shape[1]))
                where[1].append(symbol(column, True))
            letter = "G" if column == "u" else "F"
            lines.append((rf"\mathbf{{{letter}}}_{{{', '.join(where[0])}}} &= {latex(M)}",
                          f"{letter}[{', '.join(where[1])}] = {text(M)}"))  # fmt: skip
    return lines


def _primed(name, size) -> tuple[str, str]:
    """The symbol of a part of the state after the motion."""
    tex = symbol(name, size=size)
    head, low, rest = tex.partition("_")
    return f"{head}'{low}{rest}" if name in NAMES else f"{tex}'", f"{symbol(name, True)}'"


def _angles(R) -> str:
    """Roll, pitch and yaw of a rotation in degrees."""
    level = np.hypot(R[0, 0], R[1, 0])
    if level > 1e-9:
        roll, yaw = np.arctan2(R[2, 1], R[2, 2]), np.arctan2(R[1, 0], R[0, 0])
    else:
        roll, yaw = np.arctan2(-R[1, 2], R[1, 1]), 0.0
    angles = np.round(np.degrees([roll, np.arctan2(-R[2, 0], level), yaw]), 1)
    # The same rotation can be written in a second way. Take the one with more zeros.
    other = np.array(
        [(angles[0] + 360) % 360 - 180, 180 - angles[1], (angles[2] + 360) % 360 - 180]
    )
    best = min(angles, other, key=np.count_nonzero)
    return ", ".join(f"{a + 0.0:g}°" for a in best)


def _contains(e, op) -> bool:
    return e.op == op or any(_contains(a, op) for a in e.args)


def _say_what_J_is(out, matrices):
    if any(_contains(M, "compare") for M in matrices):
        out.text("A comparison in brackets is 1 where it is true, and 0 otherwise.")
    if any(_contains(M, "turn_jacobian") for M in matrices):
        out.text(r"$\mathbf{J}(\boldsymbol{\theta})$ is the left Jacobian of the turn "
                 r"$\boldsymbol{\theta}$. For small turns it is about $\mathbf{I}$.")  # fmt: skip


def _parameters(e, found=None) -> dict:
    found = {} if found is None else found
    if e.op == "param" or e.op == "const" and isinstance(e.data, tuple):
        found[e.op, e.data[0]] = value_of(e)
    for a in e.args:
        _parameters(a, found)
    return found


def _blocks(h) -> dict:
    """The parts of H. TooLong if nobody wants to read them."""
    blocks = {k: expand(M) for k, M in symbolic.derivative(h).items()}
    if max(symbolic.length(e) for e in (h, *blocks.values())) > 1000:
        raise symbolic.TooLong("it is very long")
    return blocks


def _formulas(h, blocks, layout) -> list:
    aliases = _aliases(h)
    lines = [(f"{tex} &= {LATEX(e)}", f"{plain} = {PLAIN(e)}") for e, (tex, plain) in aliases]
    aliases = {e.key: names for e, names in aliases}
    latex, text = _Writer(aliases=aliases), _Writer(True, aliases)
    lines.append((rf"h(\mathbf{{x}}) &= {latex(h)}", f"h(x) = {text(h)}"))
    for name in sorted(blocks, key=lambda n: layout[n].start):
        size = layout[name].stop - layout[name].start
        M = blocks[name]
        lines.append((rf"\mathbf{{H}}_{{{symbol(name, size=size)}}} &= {latex(M)}",
                      f"H[{symbol(name, True)}] = {text(M)}"))  # fmt: skip
    return lines if blocks else [*lines, (r"\mathbf{H} &= \mathbf{0}", "H = 0")]


def _condition(decisions) -> list:
    """The line that says when the formulas below it hold, if they do not always."""
    if not decisions:
        return []
    true = [c if so else symbolic.opposite(c) for c, so in decisions]
    tex = r" \text{ and } ".join(map(LATEX.condition, true))
    plain = " and ".join(map(PLAIN.condition, true))
    return [(rf"&\text{{If }} {tex}\text{{:}}", f"If {plain}:")]


def _correction(out, sensor, layout, topic):
    kind = type(sensor).__name__
    every = getattr(sensor, "every", None)
    out.heading(f"{kind}: {'known' if every else topic}")
    doc = (type(sensor).__doc__ or "").strip().split("\n\n")[0].split("\n")[0]
    if doc:
        out.text(_prose(doc))
    if every:
        out.text(f"This is knowledge without a message, applied every {every:g} s.")
    placed, from_tf = _placed(sensor)
    try:
        cases = symbolic.cases(placed, layout, origin_b=np.zeros(3))
        cases = [(decisions, h, _blocks(h)) for decisions, h in cases]
    except symbolic.TooLong as e:
        out.text(f"The formula is not shown, because {e}. The sensor works all the same.")
        out.math([_measurement_noise(sensor)])
        return
    except symbolic.TraceError as e:
        out.text(f"The formula cannot be shown: {_prose(e)}.")
        out.text("The sensor works, with a numeric derivative where this happens.")
        out.math([_measurement_noise(sensor)])
        return
    if len(cases) > 1:
        out.text("The function decides from the state, so there is a formula for each case.")
    for decisions, h, blocks in cases:
        lines = [*_condition(decisions), *_formulas(h, blocks, layout)]
        out.math(lines if decisions else [*lines, _measurement_noise(sensor)])
    if len(cases) > 1:
        out.math([_measurement_noise(sensor)])
    _say_what_J_is(out, [M for *_, blocks in cases for M in blocks.values()])
    unseen = [n for n in layout if any(n in blocks for *_, blocks in cases)
              and all(is_zero(blocks[n]) for *_, blocks in cases if n in blocks)]  # fmt: skip
    if unseen:
        names = " and ".join(f"${symbol(n)}$" for n in unseen)
        out.text(f"It says nothing about {names}: that block is exactly zero.")
    rows, parameters = [], {}
    for decisions, h, _ in cases:
        for e in (h, *(c for c, _ in decisions)):
            _parameters(e, parameters)
    for (op, name), value in parameters.items():
        if op == "const":
            rows.append([f"${_word(name)}$", "constant", _numbers(value)])
        elif name == "at":
            text = "from TF" if from_tf else f"({', '.join(f'{v:g}' for v in value)}) m"
            rows.append([f"${symbol(name)}$", "mounting position", text])
        elif name == "C_bs":
            text = "from TF" if from_tf else _angles(value)
            rows.append([f"${symbol(name)}$", "mounting orientation, as roll, pitch, yaw", text])
        else:
            field = "direction of the earth's field: east, north, up"
            meaning = field if name == "field_w" else "parameter"
            rows.append([f"${symbol(name)}$", meaning, _numbers(value)])
    if rows:
        out.table(["Symbol", "Meaning", "Value"], rows)
    if not every and not sensor.fixed_noise:
        out.text(r"If the message brings a covariance, it takes the place of $\mathbf{R}$.")


def _numbers(value) -> str:
    if np.ndim(value) == 2:
        return "[" + "; ".join(" ".join(f"{v:.4g}" for v in row) for row in value) + "]"
    return "(" + ", ".join(f"{v:.4g}" for v in np.ravel(value)) + ")"


def _aliases(e) -> list:
    """Vectors whose length is taken come up again in the derivative, so they get a symbol."""
    found = {}

    def look(e):
        if e.op == "norm" and e.args[0].op not in ("sym", "param", "const"):
            found[e.args[0].key] = e.args[0]
        for a in e.args:
            look(a)

    look(e)
    if len(found) == 1:
        return [(*found.values(), (r"\mathbf{d}", "d"))]
    return [(v, (rf"\mathbf{{d}}_{{{i}}}", f"d{i}")) for i, v in enumerate(found.values(), 1)]


def _measurement_noise(sensor) -> tuple[str, str]:
    values = [float(f"{s:.4g}") for s in np.sqrt(np.diag(sensor.R))]

    def square(v):
        text = number(v)
        return rf"\left({text}\right)^2" if "10^" in text else f"{text}^2"

    if len(set(values)) == 1:
        many = len(values) > 1
        tex = square(values[0]) + (r" \, \mathbf{I}" if many else "")
        return rf"\mathbf{{R}} &= {tex}", f"R = {number(values[0], True)}²" + " I" * many
    tex = ", ".join(map(square, values))
    plain = ", ".join(f"{number(v, True)}²" for v in values)
    return rf"\mathbf{{R}} &= \operatorname{{diag}}\left({tex}\right)", f"R = diag({plain})"


def _update(out, robot):
    out.heading("Correction")
    out.text(r"For each measurement $\mathbf{z}$, with its $h$, $\mathbf{H}$ and $\mathbf{R}$ "
             "from above:")  # fmt: skip
    out.math(
        [
            (r"\mathbf{K} &= \mathbf{P}_{xx} \mathbf{H}^\top \left("
             r"\mathbf{H} \mathbf{P}_{xx} \mathbf{H}^\top + \mathbf{R}\right)^{-1}",
             "K = P_xx Hᵀ (H P_xx Hᵀ + R)^-1"),
            (r"\mathbf{x} &\leftarrow \mathbf{x} \boxplus \mathbf{K} \left(\mathbf{z} - "
             r"h(\mathbf{x})\right)", "x ← x ⊞ K (z - h(x))"),
            (r"\mathbf{P}_{xx} &\leftarrow \left(\mathbf{I} - \mathbf{K} \mathbf{H}\right) "
             r"\mathbf{P}_{xx}", "P_xx ← (I - K H) P_xx"),
        ]
    )  # fmt: skip
    out.text(r"Here $\boxplus$ applies the errors as defined at the top. The UKF uses $h$ directly "
             r"and needs no $\mathbf{H}$.")  # fmt: skip
