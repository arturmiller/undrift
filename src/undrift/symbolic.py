"""Reads formulas and derivatives out of the code of a sensor.

A sensor is a function that says what it should measure in a state. Called with
symbols instead of numbers, that function leaves behind what it computes. From
this record come the formulas in :mod:`undrift.explain` and the exact Jacobian.

Not everything can be recorded: a decision that depends on the state, a loop
over measured values or a call to another library cannot. Such a sensor still
works, with a numeric derivative. And since a record could be wrong without
anyone noticing, for example if the function reads something that changes, every
result is compared with the function itself before it is used.

The derivatives refer to ``State.plus``: a small turn in the world frame, which
takes the velocity along.
"""

from __future__ import annotations

import copy
import logging
import weakref

import numpy as np

from .state import State, _skew_many, rotate, skew, so3_exp, turn_jacobian

log = logging.getLogger("undrift")


class TraceError(Exception):
    """The function does something that cannot be recorded."""


class Expr:
    """A value that is not known yet: how it was computed, and its shape."""

    __slots__ = ("op", "args", "data", "shape", "_key")

    def __init__(self, op, args=(), data=None, shape=()):
        self.op, self.args, self.data, self.shape = op, tuple(args), data, tuple(shape)
        self._key = None

    @property
    def key(self):
        if self._key is None:
            data = self.data
            if isinstance(data, np.ndarray):
                data = (data.shape, data.tobytes())
            self._key = (self.op, repr(data), tuple(a.key for a in self.args))
        return self._key

    @property
    def size(self) -> int:
        return int(np.prod(self.shape))

    # What Python and numpy do with it
    def __array_ufunc__(self, ufunc, method, *inputs, **options):
        if method != "__call__" or options or ufunc not in _UFUNCS:
            raise TraceError(f"numpy.{ufunc.__name__} is not supported")
        return _UFUNCS[ufunc](*map(wrap, inputs))

    def __array_function__(self, function, types, args, options):
        if function not in _FUNCTIONS or options:
            raise TraceError(f"numpy.{function.__name__} is not supported")
        return _FUNCTIONS[function](*args)

    def __add__(self, other):
        return add(self, wrap(other))

    def __radd__(self, other):
        return add(wrap(other), self)

    def __sub__(self, other):
        return add(self, neg(wrap(other)))

    def __rsub__(self, other):
        return add(wrap(other), neg(self))

    def __mul__(self, other):
        return mul(self, wrap(other))

    def __rmul__(self, other):
        return mul(wrap(other), self)

    def __truediv__(self, other):
        return mul(self, power(wrap(other), -1))

    def __rtruediv__(self, other):
        return mul(wrap(other), power(self, -1))

    def __pow__(self, exponent):
        return power(self, exponent)

    def __matmul__(self, other):
        return mat(self, wrap(other))

    def __rmatmul__(self, other):
        return mat(wrap(other), self)

    def __neg__(self):
        return neg(self)

    @property
    def T(self):
        return transpose(self)

    def skew(self):
        return neg(self.args[0].skew()) if self.op == "neg" else _skew(self)

    def turn(self):
        return _turn(self)

    def __getitem__(self, i):
        return index(self, i)

    def __len__(self):
        if not self.shape:
            raise TypeError("a single value has no length")
        return self.shape[0]

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def _unknown(self, *_):
        raise TraceError("it depends on a value that is known only at run time")

    __bool__ = __float__ = __int__ = __index__ = __complex__ = _unknown
    __lt__ = __le__ = __gt__ = __ge__ = _unknown


# ---------------------------------------------------------------- building


def constant(value, name=None) -> Expr:
    value = np.asarray(value, dtype=float)
    return Expr("const", data=value if name is None else (name, value), shape=value.shape)


def value_of(e):
    """The numbers of a constant or of a parameter that stays as it is, otherwise None."""
    if e.op == "const":
        return e.data[1] if isinstance(e.data, tuple) else e.data
    return e.data[2] if e.op == "param" else None


_names: dict = {}  # id of an array: its name in the traced function


def wrap(value) -> Expr:
    if isinstance(value, Expr):
        return value
    array = np.asarray(value)
    if array.dtype == object:
        return stack(list(array.ravel()) if array.ndim == 1 else _refuse("a matrix of values"))
    return constant(value, _names.get(id(value)))


def _refuse(what):
    raise TraceError(f"{what} is not supported")


def is_zero(e) -> bool:
    v = value_of(e)
    return v is not None and not np.any(v)


def is_identity(e) -> bool:
    v = value_of(e)
    return v is not None and v.ndim == 2 and np.array_equal(v, np.eye(*v.shape))


def depends_on_state(e) -> bool:
    if e.op == "sym":
        return e.data[0] not in ("origin", "gyro", "accel")
    return any(depends_on_state(a) for a in e.args)


def _terms(e, sign=1):
    if e.op == "add":
        return [t for a in e.args for t in _terms(a, sign)]
    if e.op == "neg":
        return _terms(e.args[0], -sign)
    return [] if is_zero(e) else [(sign, e)]


def _sum(terms, shape) -> Expr:
    """The sum of signed terms. Opposite ones cancel."""
    kept = []
    for sign, e in terms:
        for i, (other_sign, other) in enumerate(kept):
            if other_sign == -sign and other.key == e.key:
                del kept[i]
                break
        else:
            kept.append((sign, e))
    if not kept:
        return constant(np.zeros(shape))
    plain = all(e.op == "const" and not isinstance(e.data, tuple) for _, e in kept)
    if plain and (len(kept) > 1 or kept[0][1].shape != tuple(shape)):  # such as 1 + [0]
        return constant(np.broadcast_to(sum(sign * e.data for sign, e in kept), shape))
    kept.sort(key=lambda t: t[0] < 0)  # positive ones first, which reads better
    parts = [e if sign > 0 else Expr("neg", (e,), shape=e.shape) for sign, e in kept]
    if len(parts) == 1 and parts[0].shape == tuple(shape):
        return parts[0]
    return Expr("add", parts, shape=shape)


def add(a, b) -> Expr:
    try:
        shape = np.broadcast_shapes(a.shape, b.shape)
    except ValueError:
        raise TraceError(f"shapes {a.shape} and {b.shape} do not fit") from None
    return _sum(_terms(a) + _terms(b), shape)


def neg(a) -> Expr:
    if a.op == "const" and not isinstance(a.data, tuple) and len(a.shape) < 2:
        return constant(-a.data)
    return _sum(_terms(a, -1), a.shape)


def mul(a, b) -> Expr:
    if len(a.shape) > 1 or len(b.shape) > 1:
        _refuse("an elementwise product with a matrix")
    shape = np.broadcast_shapes(a.shape, b.shape)
    if is_zero(a) or is_zero(b):
        return constant(np.zeros(shape))
    for one, other in ((a, b), (b, a)):
        v = value_of(one)
        if v is not None and other.shape == shape and np.all(v == 1):
            return other
        if one.op == "neg":
            return neg(mul(one.args[0], other))
    if a.op == b.op == "const" and not isinstance(a.data, tuple) and not isinstance(b.data, tuple):
        return constant(a.data * b.data)
    return Expr("mul", (a, b), shape=shape)


def power(a, exponent) -> Expr:
    if isinstance(exponent, Expr) or np.ndim(exponent) or len(a.shape) > 1:
        _refuse("this kind of power")
    exponent = float(exponent)
    if exponent == 1:
        return a
    if a.op == "const" and not isinstance(a.data, tuple):
        return constant(a.data**exponent)
    if a.op == "pow":
        base, inner = a.args[0], a.data
        if inner == 0.5 and exponent == 2:
            return base
    return Expr("pow", (a,), exponent, a.shape)


def transpose(a) -> Expr:
    if len(a.shape) < 2 or is_identity(a):
        return a
    if a.op == "T":
        return a.args[0]
    if a.op == "mat":
        return mat(transpose(a.args[1]), transpose(a.args[0]))
    if a.op == "skew":
        return neg(a)
    if a.op == "turn":
        return _turn(neg(a.args[0]))
    if a.op == "neg":
        return neg(transpose(a.args[0]))
    return Expr("T", (a,), shape=a.shape[::-1])


def _is_rotation(e) -> bool:
    if e.op == "T":
        return _is_rotation(e.args[0])
    named = e.op in ("sym", "param") and e.data[0] in ("rotation", "R_mount")
    return named or e.op == "turn"


def mat(a, b) -> Expr:
    if len(a.shape) == len(b.shape) == 1:
        if a.shape != b.shape:
            _refuse("a product of vectors of different length")
        return Expr("dot", (a, b)) if not (is_zero(a) or is_zero(b)) else constant(0.0)
    if len(a.shape) == 1:
        return mat(transpose(b), a)
    if len(a.shape) != 2 or not b.shape or a.shape[1] != b.shape[0]:
        raise TraceError(f"shapes {a.shape} and {b.shape} do not fit")
    shape = (a.shape[0], *b.shape[1:])
    if is_zero(a) or is_zero(b):
        return constant(np.zeros(shape))
    if is_identity(a):
        return b
    if is_identity(b):
        return a
    if a.op == "neg":
        return neg(mat(a.args[0], b))
    if b.op == "neg":
        return neg(mat(a, b.args[0]))
    if a.op == "mat":
        return mat(a.args[0], mat(a.args[1], b))
    left = b.args[0] if b.op == "mat" else b
    if _is_rotation(a) and transpose(a).key == left.key:  # a rotation and its inverse
        return b.args[1] if b.op == "mat" else constant(np.eye(a.shape[0]))
    return Expr("mat", (a, b), shape=shape)


def _skew(a) -> Expr:
    if a.shape != (3,):
        _refuse("a cross product that is not in three dimensions")
    return constant(skew(value_of(a))) if is_zero(a) else Expr("skew", (a,), shape=(3, 3))


def _turn(a) -> Expr:
    if a.shape != (3,):
        _refuse("a turn that is not in three dimensions")
    return constant(np.eye(3)) if is_zero(a) else Expr("turn", (a,), shape=(3, 3))


def index(a, i) -> Expr:
    if isinstance(i, Expr) or (isinstance(i, tuple) and any(isinstance(j, Expr) for j in i)):
        _refuse("an index that depends on the state")
    if len(a.shape) == 2:  # a row or column of a matrix is a product with a unit vector
        row, column = i if isinstance(i, tuple) else (i, slice(None))
        if isinstance(row, (int, np.integer)):
            unit = np.zeros(a.shape[0])
            unit[row] = 1.0
            return index(mat(transpose(a), constant(unit)), column)
        if isinstance(column, (int, np.integer)):
            return index(transpose(a), (column, row))
        _refuse("a part of a matrix")
    if not a.shape:
        _refuse("an index into a single value")
    picked = np.arange(a.shape[0])[i]
    if np.ndim(picked) and np.array_equal(picked, np.arange(a.shape[0])):
        return a
    v = value_of(a)
    if v is not None:
        return constant(v[i])
    if a.op == "stack" and not np.ndim(picked):
        return a.args[picked]
    data = int(picked) if not np.ndim(picked) else tuple(int(k) for k in picked)
    return Expr("index", (a,), data, np.shape(picked))


def stack(values) -> Expr:
    """A vector made of single values and vectors."""
    parts = [wrap(v) for v in values]
    if any(len(p.shape) > 1 for p in parts):
        _refuse("stacking matrices")
    return Expr("stack", parts, shape=(sum(p.size for p in parts),))


def _stack_scalars(values):
    if any(wrap(v).shape for v in values):
        _refuse("an array of vectors")
    return stack(values)


def function(name, *args) -> Expr:
    if any(len(a.shape) > 1 for a in args):
        _refuse(f"{name} of a matrix")
    return Expr("call", args, name, np.broadcast_shapes(*(a.shape for a in args)))


def norm(a, *rest) -> Expr:
    a = wrap(a)
    return Expr("norm", (a,)) if len(a.shape) == 1 and not rest else _refuse("this norm")


_CALLS = ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "exp", "log")
_UFUNCS = {
    np.add: add,
    np.subtract: lambda a, b: add(a, neg(b)),
    np.multiply: mul,
    np.divide: lambda a, b: mul(a, power(b, -1)),
    np.negative: neg,
    np.positive: lambda a: a,
    np.matmul: mat,
    np.square: lambda a: power(a, 2),
    np.sqrt: lambda a: power(a, 0.5),
    np.hypot: lambda a, b: power(add(power(a, 2), power(b, 2)), 0.5),
    np.power: lambda a, b: power(a, value_of(b)) if value_of(b) is not None else _refuse("power"),
    **{getattr(np, n): (lambda *a, n=n: function(n, *a)) for n in _CALLS},
}
_FUNCTIONS = {
    np.linalg.norm: norm,
    np.dot: lambda a, b: mat(wrap(a), wrap(b)),
    np.cross: lambda a, b: mat(wrap(a).skew(), wrap(b)),
    np.sum: lambda a: mat(constant(np.ones(wrap(a).shape)), wrap(a)),
    np.atleast_1d: lambda a: a,
    np.append: lambda a, b: stack([a, b]),
    np.concatenate: stack,
    np.hstack: stack,
    np.stack: _stack_scalars,
}


# ---------------------------------------------------------------- derivatives


def _scale(factor, M) -> Expr:
    """Each row of M times the matching entry of the factor."""
    if is_zero(factor) or is_zero(M):
        return constant(np.zeros((max(factor.size, M.shape[0]), M.shape[1])))
    v = value_of(factor)
    if v is not None and np.all(v == 1) and factor.size in (1, M.shape[0]):
        return M
    if factor.op == "neg":
        return neg(_scale(factor.args[0], M))
    if M.op == "neg":
        return neg(_scale(factor, M.args[0]))
    return Expr("scale", (factor, M), shape=(max(factor.size, M.shape[0]), M.shape[1]))


def _rows(M, picked) -> Expr:
    if is_zero(M):
        return constant(np.zeros((len(picked), M.shape[1])))
    if M.op == "neg":
        return neg(_rows(M.args[0], picked))
    if picked == tuple(range(M.shape[0])):
        return M
    return Expr("rows", (M,), picked, (len(picked), M.shape[1]))


def _row(a) -> Expr:
    return neg(_row(a.args[0])) if a.op == "neg" else Expr("row", (a,), shape=(1, a.shape[0]))


def _merge(*blocks) -> dict:
    out = {}
    for block in blocks:
        for name, M in block.items():
            out[name] = add(out[name], M) if name in out else M
    return out


def _map(f, block) -> dict:
    return {name: f(M) for name, M in block.items()}


def derivative(e) -> dict:
    """The derivative by each part of the state it uses, as matrices of (rows of e, part)."""
    if not depends_on_state(e):
        return {}
    a = e.args
    if e.op == "sym":
        name = e.data[0]
        if name == "velocity":  # it turns along with the rotation
            return {"rotation": neg(e.skew()), "velocity": constant(np.eye(3))}
        if name == "yaw":
            return {"rotation": Expr("yaw_row", shape=(1, 3))}
        if name == "rotation":
            _refuse("a whole matrix as a result")
        return {name: constant(np.eye(e.shape[0]))}
    if e.op == "add":
        rows = constant(np.ones(e.size))  # a single value counts for every row

        def fit(M):
            return M if M.shape[0] == max(e.size, 1) else _scale(rows, M)

        return _merge(*(_map(fit, derivative(q)) for q in a))
    if e.op == "neg":
        return _map(neg, derivative(a[0]))
    if e.op == "index":
        picked = (e.data,) if isinstance(e.data, int) else e.data
        return _map(lambda M: _rows(M, picked), derivative(a[0]))
    if e.op == "mul":
        return _merge(
            _map(lambda M: _scale(a[0], M), derivative(a[1])),
            _map(lambda M: _scale(a[1], M), derivative(a[0])),
        )
    if e.op == "pow":
        outer = mul(constant(e.data), power(a[0], e.data - 1)) if e.data != 0 else constant(0.0)
        return _map(lambda M: _scale(outer, M), derivative(a[0]))
    if e.op == "norm":
        return _map(lambda M: mat(Expr("unit", a, shape=(1, a[0].size)), M), derivative(a[0]))
    if e.op == "dot":
        return _merge(
            _map(lambda M: mat(_row(a[0]), M), derivative(a[1])),
            _map(lambda M: mat(_row(a[1]), M), derivative(a[0])),
        )
    if e.op == "call":
        return _merge(
            *(_map(lambda M, o=o: _scale(o, M), derivative(q))
              for o, q in zip(_outer(e.data, *a), a, strict=True))
        )  # fmt: skip
    if e.op == "stack":
        parts = [derivative(q) for q in a]
        widths = {name: M.shape[1] for block in parts for name, M in block.items()}
        out = {}
        for name, width in widths.items():
            rows = [
                block.get(name, constant(np.zeros((q.size, width))))
                for q, block in zip(a, parts, strict=True)
            ]
            out[name] = Expr("blocks", rows, shape=(e.size, width))
        return out
    if e.op == "mat":
        A, b = a
        inner = _map(lambda M: mat(A, M), derivative(b))
        if not depends_on_state(A):
            return inner
        if A.op == "sym":  # C b, with a turn in the world frame
            return _merge(inner, {"rotation": neg(mat(A, b).skew())})
        if A.op == "T" and A.args[0].op == "sym":
            return _merge(inner, {"rotation": mat(A, b.skew())})
        if A.op == "turn":
            J = Expr("turn_jacobian", A.args, shape=(3, 3))
            lever = mat(A, b).skew()
            turned = _map(lambda M: neg(mat(lever, mat(J, M))), derivative(A.args[0]))
            return _merge(inner, turned)
        if A.op == "skew":
            return _merge(inner, _map(lambda M: neg(mat(b.skew(), M)), derivative(A.args[0])))
    _refuse("this product of matrices")


def _outer(name, u, v=None):
    """The derivatives of the functions in _CALLS."""
    one = constant(1.0)
    if name == "arctan2":
        square = power(add(power(u, 2), power(v, 2)), -1)
        return mul(v, square), neg(mul(u, square))
    return (
        {
            "sin": lambda: function("cos", u),
            "cos": lambda: neg(function("sin", u)),
            "tan": lambda: power(function("cos", u), -2),
            "arcsin": lambda: power(add(one, neg(power(u, 2))), -0.5),
            "arccos": lambda: neg(power(add(one, neg(power(u, 2))), -0.5)),
            "arctan": lambda: power(add(one, power(u, 2)), -1),
            "exp": lambda: function("exp", u),
            "log": lambda: power(u, -1),
        }[name](),
    )


def expand(M) -> Expr:
    """Multiply sums out, so that opposite terms meet and cancel."""
    if M.op in ("add", "neg"):
        parts = [(sign, t) for sign, e in _terms(M) for sign, t in _signed(expand(e), sign)]
        return _sum(parts, M.shape)
    if M.op == "mat":
        A, B = M.args[0], expand(M.args[1])
        if B.op in ("add", "neg"):
            return _sum([(s, t) for q, e in _terms(B) for s, t in _signed(mat(A, e), q)], M.shape)
        return mat(A, B)
    if M.op in ("rows", "scale"):
        inner = expand(M.args[-1])
        f = (lambda e: _rows(e, M.data)) if M.op == "rows" else (lambda e: _scale(M.args[0], e))
        if inner.op in ("add", "neg"):
            return _sum([(s, t) for q, e in _terms(inner) for s, t in _signed(f(e), q)], M.shape)
        return f(inner)
    if M.op == "blocks":
        rows = [expand(a) for a in M.args]
        zero = all(is_zero(r) for r in rows)
        return constant(np.zeros(M.shape)) if zero else Expr("blocks", rows, shape=M.shape)
    return M


def _signed(e, sign):
    return _terms(e, sign)


# ---------------------------------------------------------------- recording


class SymbolicState(State):
    """A state made of symbols. It computes like the real one, whose code it shares."""

    __slots__ = ()

    def __init__(self, layout, origin=None):
        def symbol(name, shape=(3,)):
            return Expr("sym", data=(name,), shape=shape)

        super().__init__(
            symbol("rotation", (3, 3)),
            None,
            layout,
            symbol("gyro"),
            symbol("origin") if origin is None else constant(origin),
        )

    @property
    def dim(self) -> int:
        return max(s.stop for s in self.layout.values())

    def __getitem__(self, part) -> Expr:
        name = getattr(part, "key", part)
        if name is not part and name not in self.layout:
            return constant(np.zeros(part.size))
        s = self.layout[name]
        return Expr("sym", data=(name,), shape=(s.stop - s.start,))

    @property
    def yaw(self) -> Expr:
        return Expr("sym", data=("yaw",))


def _inputs(sensor) -> dict:
    """What the function reads besides the state: attributes of the sensor and outer variables."""
    function = type(sensor).expected
    function = getattr(function, "function", function)  # the one that @sensor or @imu has got
    code = function.__code__
    outer = {n: function.__globals__[n] for n in code.co_names if n in function.__globals__}
    for name, cell in zip(code.co_freevars, function.__closure__ or (), strict=True):
        outer[name] = cell.cell_contents
    return {**{f"self.{k}": v for k, v in vars(sensor).items()}, **outer}


def record(sensor, layout, origin=None) -> Expr:
    """What the sensor computes, as one expression. Raises TraceError if that is not possible."""
    twin = copy.copy(sensor)
    for name, value in vars(sensor).items():
        if isinstance(value, np.ndarray) and value.dtype == float and name not in ("R", "value"):
            known = None if name in sensor.readings else value
            setattr(twin, name, Expr("param", data=(name, sensor.topic, known), shape=value.shape))
    _names.clear()
    _names.update({id(v): n for n, v in _inputs(sensor).items() if isinstance(v, np.ndarray)})
    try:
        return wrap(twin.expected(SymbolicState(layout, origin)))
    except TraceError:
        raise
    except Exception as e:  # whatever the function does with symbols, it is not to fail for it
        raise TraceError(f"{type(e).__name__}: {e}") from e
    finally:
        _names.clear()


# ---------------------------------------------------------------- running


def _yaw_row(C):
    """Derivative of the yaw by a turn in the world frame."""
    x, y, z = C[:, 0]
    level = x * x + y * y
    return np.array([[-z * x / level, -z * y / level, 1.0]])


def _unit(a):
    return (a / np.sqrt(a @ a))[None, :]


_SCOPE = {"np": np, "so3_exp": so3_exp, "turn_jacobian": turn_jacobian}
_SCOPE_OF_ONE = {**_SCOPE, "skew": skew, "yaw_row": _yaw_row, "unit": _unit}


class _Program:
    """Python code for the measurement and its Jacobian, made from the record."""

    def __init__(self, sensor, layout):
        self.layout, self.inputs = layout, _inputs(sensor)
        self.scope = dict(_SCOPE_OF_ONE)
        self.lines, self.known = [], {}
        h = record(sensor, layout)
        blocks = {k: expand(M) for k, M in derivative(h).items()}
        if max(h.size, 1) != sensor.dim:
            raise TraceError(f"it returns {max(h.size, 1)} values instead of {sensor.dim}")
        result = self.emit(h)
        dim = max(s.stop for s in layout.values())
        self.lines.append(f"H = np.zeros(({sensor.dim}, {dim}))")
        for name, M in blocks.items():
            if not is_zero(M):
                s = layout[name]
                self.lines.append(f"H[:, {s.start}:{s.stop}] = {self.emit(M)}")
        body = "\n    ".join(self.lines)
        self.source = f"def program(sensor, x):\n    {body}\n    return {result}, H\n"
        exec(compile(self.source, f"<undrift {sensor.topic}>", "exec"), self.scope)  # noqa: S102
        self.run = self.scope["program"]

    def fits(self, sensor, x) -> bool:
        """Whether everything is still as it was when this was recorded."""
        now = _inputs(sensor)
        return (
            (self.layout is x.layout or self.layout == x.layout)
            and now.keys() == self.inputs.keys()
            and all(now[k] is v for k, v in self.inputs.items())
        )

    def emit(self, e) -> str:
        """The name of a variable that holds the value."""
        if e.key in self.known:
            return self.known[e.key]
        a = [self.emit(q) for q in e.args]
        if e.op == "const":
            code = f"c{len(self.known)}"
            self.scope[code] = value_of(e)
            self.known[e.key] = code
            return code
        code = {
            "param": lambda: f"sensor.{e.data[0]}",
            "sym": lambda: (
                f"x.{e.data[0]}"
                if e.data[0] in ("rotation", "origin", "gyro", "yaw")
                else f"x[{e.data[0]!r}]"
            ),
            "add": lambda: " + ".join(a),
            "neg": lambda: f"-{a[0]}",
            "mul": lambda: f"{a[0]} * {a[1]}",
            "pow": lambda: f"{a[0]} ** {e.data!r}",
            "mat": lambda: f"{a[0]} @ {a[1]}",
            "dot": lambda: f"{a[0]} @ {a[1]}",
            "T": lambda: f"{a[0]}.T",
            "skew": lambda: f"skew({a[0]})",
            "turn": lambda: f"so3_exp({a[0]})",
            "turn_jacobian": lambda: f"turn_jacobian({a[0]})",
            "norm": lambda: f"np.sqrt({a[0]} @ {a[0]})",
            "call": lambda: f"np.{e.data}({', '.join(a)})",
            "index": lambda: f"{a[0]}[{e.data if isinstance(e.data, int) else list(e.data)}]",
            "stack": lambda: f"np.hstack([{', '.join(a)}])",
            "scale": lambda: f"np.reshape({a[0]}, (-1, 1)) * {a[1]}",
            "rows": lambda: f"{a[0]}[{list(e.data)}]",
            "row": lambda: f"{a[0]}[None, :]",
            "unit": lambda: f"unit({a[0]})",
            "blocks": lambda: f"np.vstack([{', '.join(a)}])",
            "yaw_row": lambda: "yaw_row(x.rotation)",
        }[e.op]()
        name = f"v{len(self.known)}"
        self.lines.append(f"{name} = {code}")
        self.known[e.key] = name
        return name


def _flip(a):
    return np.swapaxes(a, -1, -2)


def _dot(a, b):
    return np.sum(a * b, axis=-1, keepdims=True)


def _stack_many(*parts):
    n = np.broadcast_shapes(*(p.shape[:-1] for p in parts))
    return np.concatenate([np.broadcast_to(p, (*n, p.shape[-1])) for p in parts], axis=-1)


def _blocks_many(*parts):
    n = np.broadcast_shapes(*(p.shape[:-2] for p in parts))
    return np.concatenate([np.broadcast_to(p, (*n, *p.shape[-2:])) for p in parts], axis=-2)


def _yaw_row_many(C):
    x, y, z = np.moveaxis(C[..., 0], -1, 0)
    level = x * x + y * y
    return np.stack([-z * x / level, -z * y / level, np.ones_like(z)], axis=-1)[:, None]


class _ManyProgram:
    """Code for the measurement and its Jacobian in many states at once.

    The first axis is that of the states. A single value has a last axis of length one,
    so that it fits to vectors. What is the same for all states has no first axis.
    """

    def __init__(self, sensor, layout):
        self.single = _Program(sensor, layout)
        self.scope = {**_SCOPE, "skew": _skew_many, "rotate": rotate, "dot": _dot}
        self.scope |= {"flip": _flip, "stack": _stack_many, "one": np.atleast_1d}
        self.scope |= {"blocks": _blocks_many, "yaw_row": _yaw_row_many}
        self.lines, self.known = [], {}
        h = record(sensor, layout)
        result = self.emit(h)
        self.expected = self.compile(sensor, result)
        dim = max(s.stop for s in layout.values())
        self.lines.append(f"H = np.zeros((len(x.vector), {sensor.dim}, {dim}))")
        for name, M in derivative(h).items():
            if not is_zero(M := expand(M)):
                s = layout[name]
                self.lines.append(f"H[..., {s.start}:{s.stop}] = {self.emit(M)}")
        self.jacobian = self.compile(sensor, "H")

    def compile(self, sensor, result):
        body = "\n    ".join(self.lines)
        source = f"def program(sensor, x):\n    {body}\n    return {result}\n"
        scope = dict(self.scope)
        exec(compile(source, f"<undrift {sensor.topic}, many>", "exec"), scope)  # noqa: S102
        return scope["program"]

    def emit(self, e) -> str:
        if e.key in self.known:
            return self.known[e.key]
        a = [self.emit(q) for q in e.args]
        name = f"v{len(self.known)}"
        self.known[e.key] = name
        if e.op == "const":
            self.scope[name] = np.atleast_1d(value_of(e))
            return name
        rows = [e.data] if isinstance(e.data, int) else list(e.data or ()) if e.op == "index" else 0
        code = {
            "param": lambda: f"one(sensor.{e.data[0]})",
            "sym": lambda: (
                "np.arctan2(x.rotation[:, 1, 0], x.rotation[:, 0, 0])[:, None]"
                if e.data[0] == "yaw"
                else f"x.{e.data[0]}"
                if e.data[0] in ("rotation", "origin", "gyro")
                else f"x[{e.data[0]!r}]"
            ),
            "add": lambda: " + ".join(a),
            "neg": lambda: f"-{a[0]}",
            "mul": lambda: f"{a[0]} * {a[1]}",
            "pow": lambda: f"{a[0]} ** {e.data!r}",
            "mat": lambda: f"{a[0]} @ {a[1]}" if len(e.shape) > 1 else f"rotate({a[0]}, {a[1]})",
            "dot": lambda: f"dot({a[0]}, {a[1]})",
            "T": lambda: f"flip({a[0]})",
            "skew": lambda: f"skew({a[0]})",
            "turn": lambda: f"so3_exp({a[0]})",
            "turn_jacobian": lambda: f"turn_jacobian({a[0]})",
            "norm": lambda: f"np.sqrt(dot({a[0]}, {a[0]}))",
            "call": lambda: f"np.{e.data}({', '.join(a)})",
            "index": lambda: f"{a[0]}[..., {rows}]",
            "stack": lambda: f"stack({', '.join(a)})",
            "scale": lambda: f"{a[0]}[..., None] * {a[1]}",
            "rows": lambda: f"{a[0]}[..., {list(e.data)}, :]",
            "row": lambda: f"{a[0]}[..., None, :]",
            "unit": lambda: f"({a[0]} / np.sqrt(dot({a[0]}, {a[0]})))[..., None, :]",
            "blocks": lambda: f"blocks({', '.join(a)})",
            "yaw_row": lambda: "yaw_row(x.rotation)",
        }[e.op]()
        self.lines.append(f"{name} = {code}")
        return name


_many = weakref.WeakKeyDictionary()  # sensor: program for many states, or None


def _many_program(sensor, x):
    program = _many.get(sensor)
    if sensor not in _many or (program and not program.single.fits(sensor, x)):
        try:
            program = _ManyProgram(sensor, x.layout)
        except TraceError as e:
            log.debug("%s: one state at a time, because %s", sensor.topic, e)
            program = None
        _many[sensor] = program
    return program


def jacobian_many(sensor, x) -> np.ndarray:
    """The derivatives of the sensor in each of many states."""
    program, first = _many_program(sensor, x), sensor.jacobian(x.pick(0))
    if program:
        with np.errstate(all="ignore"):
            H = program.jacobian(sensor, x)
        if np.allclose(H[0], first, rtol=1e-6, atol=1e-9):
            return H
    return np.array([sensor.jacobian(x.pick(i)) for i in range(len(x.vector))])


def expected_many(sensor, x) -> np.ndarray:
    """What the sensor should measure in each of many states, one row for each.

    One by one if the function cannot be recorded, or if the first row turns out wrong.
    """
    n, program = len(x.vector), _many_program(sensor, x)
    if program:
        with np.errstate(all="ignore"):
            Z = np.broadcast_to(program.expected(sensor, x), (n, sensor.dim))
        truth = np.atleast_1d(sensor.expected(x.pick(0)))
        if np.all(np.abs(Z[0] - truth) <= 1e-9 * (1.0 + np.abs(truth))):
            return Z
    return np.array([np.atleast_1d(sensor.expected(x.pick(i))) for i in range(n)])


def evaluate(e, x, sensor=None):
    """The numbers behind an expression in state ``x``."""
    program = object.__new__(_Program)
    program.scope = dict(_SCOPE_OF_ONE)
    program.lines, program.known = [], {}
    result = program.emit(e)
    scope = {**program.scope, "x": x, "sensor": sensor}
    exec("\n".join(program.lines), scope)  # noqa: S102
    return scope[result]


_programs = weakref.WeakKeyDictionary()  # sensor: program, or None if it cannot be recorded


def _record_program(sensor, layout):
    try:
        program = _Program(sensor, layout)
    except TraceError as e:
        log.debug("%s: numeric derivative, because %s", sensor.topic, e)
        program = None
    _programs[sensor] = program
    return program


def jacobian(sensor, x):
    """The exact derivative, or None if there is none for this sensor."""
    known = sensor in _programs
    program = _programs[sensor] if known else _record_program(sensor, x.layout)
    if program is not None and not program.fits(sensor, x):
        program = _record_program(sensor, x.layout)
    if program is None:
        return None
    with np.errstate(all="ignore"):
        h, H = program.run(sensor, x)
    truth = np.atleast_1d(sensor.expected(x))
    close = np.abs(np.ravel(h) - truth) <= 1e-9 * (1.0 + np.abs(truth))
    return H if np.all(close) and np.all(np.isfinite(H)) else None
