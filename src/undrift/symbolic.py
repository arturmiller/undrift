"""Reads formulas and derivatives out of the code of a sensor or a motion.

A sensor is a function that says what it should measure in a state. Called with
symbols instead of numbers, that function leaves behind what it computes. From
this record come the formulas in :mod:`undrift.explain` and the exact Jacobian.

Where the function decides something from the state, with ``if`` or ``while``, only
one way through it is recorded: the one that the current state takes. The others
follow when a state takes them for the first time. So a loop has one way for each
number of rounds. If there are too many, the rest is left to the numeric derivative.

Not everything can be recorded, for example a call to another library or a number of
rounds that is computed with ``int``. Such a sensor still works, with a numeric
derivative. And since a record could be wrong without anyone noticing, for example if
the function reads something that changes, every result is compared with the function
itself before it is used.

The derivatives refer to ``State.plus``: a small turn in the world frame, which
takes the velocity along.

The function of a motion returns a state instead of a vector. Its derivative says how that
changes, as a difference in the sense of ``State.minus``. There it has further columns, for
the input ``u`` of the motion.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import weakref

import numpy as np

from .state import State, _skew_many, flip, skew, so3_exp, times, turn_jacobian

log = logging.getLogger("undrift")


class TraceError(Exception):
    """The function does something that cannot be recorded."""


class TooLong(TraceError):
    """It can be recorded, but not be written down as a few formulas."""


class Expr:
    """A value that is not known yet: how it was computed, and its shape."""

    __slots__ = ("op", "args", "data", "shape", "_key", "_varies", "_derivative", "_expanded")

    def __init__(self, op, args=(), data=None, shape=()):
        self.op, self.args, self.data, self.shape = op, tuple(args), data, tuple(shape)
        # Kept, because a loop uses the result of one round several times in the next one
        self._key = self._varies = self._derivative = self._expanded = None

    @property
    def key(self) -> bytes:
        """The same for all that are computed in the same way."""
        if self._key is None:
            data = self.data
            if isinstance(data, np.ndarray):
                data = (data.shape, data.tobytes())
            own = repr((self.op, data, len(self.args))).encode()
            self._key = hashlib.blake2b(own + b"".join(a.key for a in self.args)).digest()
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

    def __abs__(self):
        return function("abs", self)

    def __lt__(self, other):
        return compare(self, "<", wrap(other))

    def __le__(self, other):
        return compare(self, "<=", wrap(other))

    def __gt__(self, other):
        return compare(self, ">", wrap(other))

    def __ge__(self, other):
        return compare(self, ">=", wrap(other))

    def __eq__(self, other):
        return compare(self, "==", wrap(other))

    def __ne__(self, other):
        return compare(self, "!=", wrap(other))

    __hash__ = object.__hash__

    # Comparisons are 1 or 0, so they are combined by computing with them
    def __and__(self, other):
        return mul(self, wrap(other))

    def __or__(self, other):
        return function("maximum", self, wrap(other))

    def __invert__(self):
        return opposite(self) if self.op == "compare" else compare(self, "==", constant(0.0))

    __rand__, __ror__ = __and__, __or__

    def __bool__(self):
        """Python asks for this at each ``if`` and before each round of a ``while``."""
        if self.size != 1:
            _refuse("a decision by several values at once")
        condition = self if self.op == "compare" else compare(self, "!=", constant(0.0))
        known = value_of(condition)
        return bool(known) if known is not None else _decide(condition)

    def _unknown(self, *_):
        raise TraceError("it depends on a value that is known only at run time")

    __float__ = __int__ = __index__ = __complex__ = _unknown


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
_decide = Expr._unknown  # takes a condition and says which way to go while recording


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
    """Whether it changes with the state. A comparison does not, except where it jumps."""
    if e._varies is None:
        if e.op == "sym":
            e._varies = e.data[0] not in ("origin_b", "gyro_b", "accel_b")
        else:
            e._varies = e.op != "compare" and any([depends_on_state(a) for a in e.args])
    return e._varies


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
    named = e.op in ("sym", "param") and e.data[0] in ("C_wb", "C_bs")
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
    if a.op == "skew" and a.args[0].op == "mat" and _is_rotation(left):
        C, r = a.args[0].args
        if C.key == left.key:  # [C r]x C = C [r]x
            rest = b.args[1] if b.op == "mat" else constant(np.eye(3))
            return mat(C, mat(_skew(r), rest))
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


OPPOSITE = {"<": ">=", ">=": "<", ">": "<=", "<=": ">", "==": "!=", "!=": "=="}


def compare(a, sign, b) -> Expr:
    """1 where it is true and 0 where it is not."""
    if len(a.shape) > 1 or len(b.shape) > 1:
        _refuse("comparing matrices")
    if value_of(a) is not None and value_of(b) is not None:
        return constant(_COMPARISONS[sign](value_of(a), value_of(b)))
    return Expr("compare", (a, b), sign, np.broadcast_shapes(a.shape, b.shape))


def opposite(condition) -> Expr:
    return Expr("compare", condition.args, OPPOSITE[condition.data], condition.shape)


def where(condition, *values) -> Expr:
    if len(values) != 2:
        _refuse("numpy.where without two values to choose from")
    return function("where", *map(wrap, (condition, *values)))


def clip(a, low, high) -> Expr:
    a = wrap(a) if low is None else function("maximum", wrap(a), wrap(low))
    return a if high is None else function("minimum", a, wrap(high))


def _total(a) -> Expr:
    a = wrap(a)
    if len(a.shape) > 1:
        _refuse("the sum of a matrix")
    return mat(constant(np.ones(a.shape)), a) if a.shape else a


def norm(a, *rest) -> Expr:
    a = wrap(a)
    return Expr("norm", (a,)) if len(a.shape) == 1 and not rest else _refuse("this norm")


_CALLS = ("sin", "cos", "tan", "arcsin", "arccos", "arctan", "arctan2", "exp", "log", "tanh",
          "maximum", "minimum")  # fmt: skip
_COMPARISONS = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
                "==": np.equal, "!=": np.not_equal}  # fmt: skip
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
    np.bitwise_and: lambda a, b: a & b,
    np.bitwise_or: lambda a, b: a | b,
    np.absolute: abs,
    np.fabs: abs,
    **{getattr(np, n): (lambda *a, n=n: function(n, *a)) for n in _CALLS},
    **{f: (lambda a, b, sign=sign: compare(a, sign, b)) for sign, f in _COMPARISONS.items()},
}
_FUNCTIONS = {
    np.linalg.norm: norm,
    np.dot: lambda a, b: mat(wrap(a), wrap(b)),
    np.cross: lambda a, b: mat(wrap(a).skew(), wrap(b)),
    np.sum: _total,
    np.mean: lambda a: mul(_total(a), constant(1.0 / wrap(a).size)),
    np.where: where,
    np.clip: clip,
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


def _turn_derivative(e) -> dict:
    """The derivative of a rotation, as a small turn in the axes on its left."""
    if not depends_on_state(e):
        return {}
    if e.op == "sym" and e.data[0] == "C_wb":
        return {"C_wb": constant(np.eye(3))}
    if e.op == "T":
        return _map(lambda M: neg(mat(e, M)), _turn_derivative(e.args[0]))
    if e.op == "mat":
        A, B = e.args
        turned = _map(lambda M: mat(A, M), _turn_derivative(B))
        return _merge(_turn_derivative(A), turned)
    if e.op == "turn":
        J = Expr("turn_jacobian", e.args, shape=(3, 3))
        return _map(lambda M: mat(J, M), derivative(e.args[0]))
    _refuse("a rotation that is not a product of rotations")


def _stack_blocks(sizes, blocks) -> dict:
    """The derivatives of several values, one below the other."""
    out = {}
    for name, width in {n: M.shape[1] for block in blocks for n, M in block.items()}.items():
        rows = [
            block.get(name, constant(np.zeros((size, width))))
            for size, block in zip(sizes, blocks, strict=True)
        ]
        out[name] = Expr("blocks", rows, shape=(sum(sizes), width))
    return out


def derivative(e) -> dict:
    """The derivative by each part of the state it uses, as matrices of (rows of e, part)."""
    if e._derivative is None:
        e._derivative = _derivative(e) if depends_on_state(e) else {}
    return e._derivative


def _derivative(e) -> dict:
    a = e.args

    def fit(M):  # a single value counts for every row
        return M if M.shape[0] == max(e.size, 1) else _scale(constant(np.ones(e.size)), M)

    if e.op == "sym":
        name = e.data[0]
        if name == "velocity_w":  # it turns along with the rotation
            return {"C_wb": neg(e.skew()), "velocity_w": constant(np.eye(3))}
        if name == "yaw":
            return {"C_wb": Expr("yaw_row", shape=(1, 3))}
        if name == "C_wb":
            _refuse("a whole matrix as a result")
        return {name: constant(np.eye(e.shape[0]))}
    if e.op == "add":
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
            *(_map(lambda M, o=o: fit(_scale(o, M)), derivative(q))
              for o, q in zip(_outer(e.data, *a), a, strict=True))
        )  # fmt: skip
    if e.op == "stack":
        return _stack_blocks([q.size for q in a], [derivative(q) for q in a])
    if e.op == "state":
        turned = _turn_derivative(a[0])
        blocks = [turned, *(derivative(q) for q in a[1:])]
        faster = _map(lambda M: mat(a[1].skew(), M), turned)  # the velocity turns along
        blocks[1] = _merge(blocks[1], faster)
        return _stack_blocks([3, *(q.size for q in a[1:])], blocks)
    if e.op == "mat":
        A, b = a
        inner = _map(lambda M: mat(A, M), derivative(b))
        if not depends_on_state(A):
            return inner
        if A.op == "sym":  # C b, with a turn in the world frame
            return _merge(inner, {"C_wb": neg(mat(A, b).skew())})
        if A.op == "T" and A.args[0].op == "sym":
            return _merge(inner, {"C_wb": mat(A, b.skew())})
        if A.op == "turn":
            J = Expr("turn_jacobian", A.args, shape=(3, 3))
            lever = mat(A, b).skew()
            turned = _map(lambda M: neg(mat(lever, mat(J, M))), derivative(A.args[0]))
            return _merge(inner, turned)
        if A.op == "skew":
            return _merge(inner, _map(lambda M: neg(mat(b.skew(), M)), derivative(A.args[0])))
    _refuse("this product of matrices")


def _outer(name, u, v=None, w=None):
    """The derivatives of the functions by each of their arguments."""
    one, zero = constant(1.0), constant(0.0)
    if name == "where" and u.op == "compare":
        return zero, u, opposite(u)
    if name == "where":
        return zero, compare(u, "!=", zero), compare(u, "==", zero)
    if name == "maximum":
        return compare(u, ">=", v), compare(u, "<", v)
    if name == "minimum":
        return compare(u, "<=", v), compare(u, ">", v)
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
            "tanh": lambda: add(one, neg(power(function("tanh", u), 2))),
            "abs": lambda: function("sign", u),
        }[name](),
    )


MANY_TERMS = 60


def expand(M) -> Expr:
    """Multiply sums out, so that opposite terms meet and cancel.

    A sum that would become very long stays as it is. In a loop they grow with each round.
    """
    if M._expanded is None:
        e = _expand(M)
        M._expanded = M if e.op == "add" and len(e.args) > MANY_TERMS else e
    return M._expanded


def _expand(M) -> Expr:
    if M.op in ("add", "neg"):
        parts = [(sign, t) for sign, e in _terms(M) for sign, t in _signed(expand(e), sign)]
        whole = _sum(parts, M.shape)
        if not any(e.op == "skew" for _, e in parts):
            return whole
        split = _sum([(q, t) for s, e in parts for q, t in _split_skew(e, s)], M.shape)
        return split if len(_terms(split)) < len(_terms(whole)) else whole
    if M.op == "mat":
        A, B = M.args[0], expand(M.args[1])
        if B.op in ("add", "neg"):
            terms = [(s, t) for q, e in _terms(B) for s, t in _signed(expand(mat(A, e)), q)]
            return _sum(terms, M.shape)
        if B.op == "scale" and B.args[0].size == 1:  # numbers to the front
            return _scale(B.args[0], expand(mat(A, B.args[1])))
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


def _split_skew(e, sign):
    """The cross product with a sum, as signed terms: one for each part of the sum."""
    if e.op != "skew" or e.args[0].op not in ("add", "neg", "mul"):
        return [(sign, e)]
    a = e.args[0]
    if a.op == "mul":
        factor, vector = a.args if a.args[0].size == 1 else a.args[::-1]
        return _terms(_scale(factor, _skew(vector)), sign) if factor.size == 1 else [(sign, e)]
    return [t for s, part in _terms(a, sign) for t in _split_skew(_skew(part), s)]


def _signed(e, sign):
    return _terms(e, sign)


# ---------------------------------------------------------------- recording


class SymbolicState(State):
    """A state made of symbols. It computes like the real one, whose code it shares."""

    __slots__ = ("parts",)

    def __init__(self, layout, origin_b=None):
        def symbol(name, shape=(3,)):
            return Expr("sym", data=(name,), shape=shape)

        super().__init__(
            symbol("C_wb", (3, 3)),
            None,
            layout,
            symbol("gyro_b"),
            symbol("origin_b") if origin_b is None else constant(origin_b),
        )
        self.parts = {}  # what is not as it was, by name

    @property
    def dim(self) -> int:
        return max(s.stop for s in self.layout.values())

    def __getitem__(self, part) -> Expr:
        name = getattr(part, "key", part)
        if name is not part and name not in self.layout:
            return constant(np.zeros(part.size))
        if name in self.parts:
            return self.parts[name]
        s = self.layout[name]
        return Expr("sym", data=(name,), shape=(s.stop - s.start,))

    @property
    def yaw(self) -> Expr:
        if self.C_wb.op != "sym":
            return function("arctan2", self.C_wb[1, 0], self.C_wb[0, 0])
        return Expr("sym", data=("yaw",))

    def replace(self, **parts) -> SymbolicState:
        x = copy.copy(self)
        x.C_wb = wrap(parts.pop("C_wb", self.C_wb))
        x.parts = dict(self.parts)
        for name in self._estimated(parts):
            value, size = wrap(parts[name]), self[name].shape
            if value.shape != size:  # one number for each value, if it fits at all
                value = add(constant(np.zeros(size)), value) if not value.shape else value
            if value.shape != size or x.C_wb.shape != (3, 3):
                raise TraceError(f"'{name}' has the shape {size}, not {value.shape}")
            x.parts[name] = value
        return x

    def flat(self) -> Expr:
        """The whole state as one expression."""
        values = [self[name] for name in self.layout if name != "C_wb"]
        return Expr("state", [self.C_wb, *values], shape=(6 + self.dim,))


def _inputs(sensor) -> dict:
    """What the function reads besides the state: attributes of the sensor and outer variables."""
    formulas = (getattr(sensor, name, None) for name in ("h", "without_errors", "f"))
    function = next(filter(None, formulas), type(sensor).expected)
    code = function.__code__
    outer = {n: function.__globals__[n] for n in code.co_names if n in function.__globals__}
    for name, cell in zip(code.co_freevars, function.__closure__ or (), strict=True):
        outer[name] = cell.cell_contents
    own = {f"self.{k}": v for k, v in vars(sensor).items() if k not in sensor.readings}
    return {**own, **outer}


def record(sensor, layout, origin_b=None, decide=_decide) -> Expr:
    """What the sensor computes, as one expression. Raises TraceError if that is not possible.

    ``decide`` gets each condition that depends on the state and says whether it is true.
    """
    global _decide
    twin = copy.copy(sensor)
    for name, value in vars(sensor).items():
        if isinstance(value, np.ndarray) and value.dtype == float and name not in ("R", "value"):
            known = None if name in sensor.readings else value
            symbol = Expr("param", data=(name, sensor.topic, known), shape=value.shape)
            if name == "u":  # the input of a motion, whose derivative is needed as well
                symbol = Expr("sym", data=(name,), shape=value.shape)
            setattr(twin, name, symbol)
    _names.clear()
    _names.update({id(v): n for n, v in _inputs(sensor).items() if isinstance(v, np.ndarray)})
    before, _decide = _decide, decide
    try:
        return wrap(twin.expected(SymbolicState(layout, origin_b)))
    except TraceError:
        raise
    except Exception as e:  # whatever the function does with symbols, it is not to fail for it
        raise TraceError(f"{type(e).__name__}: {e}") from e
    finally:
        _names.clear()
        _decide = before


class Decisions:
    """The conditions on one way through a function, and whether each of them was true.

    ``ask`` answers a condition that has not come up before.
    """

    def __init__(self, ask):
        self.ask = ask
        self.taken = []  # (condition, outcome)
        self.known = {}

    def __call__(self, condition) -> bool:
        if condition.key not in self.known:
            outcome = self.ask(condition)
            self.taken.append((condition, outcome))
            self.known[condition.key] = outcome
            self.known[opposite(condition).key] = not outcome
        return self.known[condition.key]


def length(e, known=None) -> int:
    """How many operations it has when it is written down."""
    known = {} if known is None else known
    if e.key not in known:
        known[e.key] = 1 + sum([length(a, known) for a in e.args])
    return known[e.key]


def cases(sensor, layout, origin_b=None, limit=6) -> list:
    """All ways through the function, as (decisions, expression). TooLong if there are many."""
    found, todo = [], [[]]
    while todo:
        plan = todo.pop()
        rest = iter(list(plan))

        def ask(condition, plan=plan, rest=rest):
            outcome = next(rest, None)
            if outcome is None:  # go on where it is true, and come back for the other way
                todo.append([*plan, False])
                plan.append(True)
                if len(found) + len(todo) >= limit:
                    raise TooLong("it can take too many ways, depending on the state")
            return outcome is not False

        decisions = Decisions(ask)
        h = record(sensor, layout, origin_b, decisions)
        found.append((decisions.taken, h))
    return found


# ---------------------------------------------------------------- running


def _size(h, sensor, layout) -> tuple:
    """How many rows and columns the derivative has."""
    n = max(s.stop for s in layout.values())
    return (n, n + sensor.dim) if h.op == "state" else (sensor.dim, n)


def _columns(name, layout) -> str:
    """Which columns of the derivative belong to a part of the state, or to the input."""
    if name == "u":
        return f"{max(s.stop for s in layout.values())}:"
    return f"{layout[name].start}:{layout[name].stop}"


def _yaw_row(C):
    """Derivative of the yaw by a turn in the world frame."""
    x, y, z = C[:, 0]
    level = x * x + y * y
    return np.array([[-z * x / level, -z * y / level, 1.0]])


def _unit(a):
    return (a / np.sqrt(a @ a))[None, :]


_SCOPE = {"np": np, "so3_exp": so3_exp, "turn_jacobian": turn_jacobian}
_SCOPE_OF_ONE = {**_SCOPE, "skew": skew, "yaw_row": _yaw_row, "unit": _unit}


class _Code:
    """Lines of Python that compute expressions. Each value gets a variable of its own."""

    def __init__(self):
        self.scope = dict(_SCOPE_OF_ONE)
        self.lines, self.known = [], {}
        self.compares = False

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
                "sensor.u"
                if e.data[0] == "u"
                else f"x.{e.data[0]}"
                if e.data[0] in ("C_wb", "origin_b", "gyro_b", "yaw")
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
            "state": lambda: f"np.hstack([{a[0]}.ravel(), {', '.join(a[1:])}])",
            "compare": lambda: f"1.0 * ({a[0]} {e.data} {a[1]})",
            "scale": lambda: (
                f"np.where(np.reshape({a[0]}, (-1, 1)), {a[1]}, 0.0)"
                if e.args[0].op == "compare"  # then what is not chosen may be infinite
                else f"np.reshape({a[0]}, (-1, 1)) * {a[1]}"
            ),
            "rows": lambda: f"{a[0]}[{list(e.data)}]",
            "row": lambda: f"{a[0]}[None, :]",
            "unit": lambda: f"unit({a[0]})",
            "blocks": lambda: f"np.vstack([{', '.join(a)}])",
            "yaw_row": lambda: "yaw_row(x.C_wb)",
        }[e.op]()
        self.compares |= e.op == "compare"
        name = f"v{len(self.known)}"
        self.lines.append(f"{name} = {code}")
        self.known[e.key] = name
        return name


MANY_DECISIONS = 50


class _Program(_Code):
    """Python code for the measurement and its Jacobian, made from the record.

    It is that of the way through the function that state ``x`` takes. For a state that takes
    another way, it returns the number of the first decision that is different.
    """

    def __init__(self, sensor, x):
        super().__init__()
        values = {"sensor": sensor, "x": x}

        def ask(condition):
            i, done = len(decisions.taken), len(self.lines)
            if i == MANY_DECISIONS:
                raise TraceError("it takes too many decisions")
            name = self.emit(condition)
            exec("\n".join(self.lines[done:]), self.scope, values)  # noqa: S102
            outcome = bool(values[name])
            self.lines.append(f"if {'not ' * outcome}{name}: return {i}")
            return outcome

        decisions = Decisions(ask)
        self.many, self.error, result = None, None, None
        try:
            origin_b = getattr(sensor, "origin_b", None)
            self.h = record(sensor, x.layout, origin_b, decisions)
            self.blocks = {k: expand(M) for k, M in derivative(self.h).items()}
            if self.h.op != "state" and max(self.h.size, 1) != sensor.dim:
                raise TraceError(f"it returns {max(self.h.size, 1)} values, not {sensor.dim}")
            result = f"{self.emit(self.h)}, H"
            self.lines.append(f"H = np.zeros({_size(self.h, sensor, x.layout)})")
            for name, M in self.blocks.items():
                if not is_zero(M):
                    self.lines.append(f"H[:, {_columns(name, x.layout)}] = {self.emit(M)}")
        except (TraceError, RecursionError) as e:
            log.debug("%s: numeric derivative, because %s", sensor.topic, e)
            self.error = e
        self.decisions = decisions.taken
        self.outcomes = [outcome for _, outcome in self.decisions]
        # Steps can hide a derivative: where a loop halves an interval until it is small, each
        # way through it returns a constant. So the first result is compared with a numeric one.
        self.trusted = not self.decisions and not self.compares
        self.doubts = 0
        body = "\n    ".join(self.lines)
        self.source = f"def program(sensor, x):\n    {body}\n    return {result}\n"
        exec(compile(self.source, f"<undrift {sensor.topic}>", "exec"), self.scope)  # noqa: S102
        self.run = self.scope["program"]

    def agrees(self, H, numeric, h) -> bool:
        """Whether the exact derivative can be right. If not again and again, it is given up."""
        far = 1e-4 * np.max(np.abs(numeric)) + 1e-9 * (1.0 + np.max(np.abs(h)))
        self.trusted = bool(np.all(np.abs(H - numeric) <= far))
        self.doubts += not self.trusted
        return self.trusted


class _Record:
    """What is known about a sensor so far: a program for each way through its function."""

    limit = 16

    def __init__(self, sensor, layout):
        self.layout, self.inputs = layout, _inputs(sensor)
        self.programs = []  # the last one that was right comes first

    def fits(self, sensor, x) -> bool:
        """Whether everything is still as it was when this was recorded."""
        now = _inputs(sensor)
        return (
            (self.layout is x.layout or self.layout == x.layout)
            and now.keys() == self.inputs.keys()
            and all(now[k] is v for k, v in self.inputs.items())
        )

    def run(self, sensor, x):
        """The program for this state and its result. Without a program there are too many."""
        candidates = self.programs
        while candidates:
            program = candidates[0]
            result = program.run(sensor, x)
            if not isinstance(result, int):
                if program is not self.programs[0]:
                    self.programs.remove(program)
                    self.programs.insert(0, program)
                return program, result
            way = [*program.outcomes[:result], not program.outcomes[result]]
            candidates = [p for p in candidates if p.outcomes[: len(way)] == way]
        if len(self.programs) == self.limit:
            return None, None
        program = _Program(sensor, x)
        self.programs.insert(0, program)
        if len(self.programs) == self.limit:
            log.debug("%s: %d ways, numeric derivative for others", sensor.topic, self.limit)
        result = program.run(sensor, x)
        return program, None if isinstance(result, int) else result


_records = weakref.WeakKeyDictionary()  # sensor: _Record


def _record_of(sensor, x) -> _Record:
    found = _records.get(sensor)
    if found is None or not found.fits(sensor, x):
        found = _records[sensor] = _Record(sensor, x.layout)
    return found


def jacobian(sensor, x):
    """The exact derivative, or None if there is none for this sensor in this state."""
    with np.errstate(all="ignore"):
        program, result = _record_of(sensor, x).run(sensor, x)
    if result is None or program.doubts > 10:
        return None
    h, H = result
    truth = np.atleast_1d(sensor.expected(x))
    close = np.abs(np.ravel(h) - truth) <= 1e-9 * (1.0 + np.abs(truth))
    if not (np.all(close) and np.all(np.isfinite(H))):
        return None
    if program.trusted or program.agrees(H, sensor.numeric_jacobian(x), truth):
        return H
    return None


def evaluate(e, x, sensor=None):
    """The numbers behind an expression in state ``x``."""
    code = _Code()
    result = code.emit(e)
    scope = {**code.scope, "x": x, "sensor": sensor}
    exec("\n".join(code.lines), scope)  # noqa: S102
    return scope[result]


# ---------------------------------------------------------------- many states at once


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

    def __init__(self, single, sensor, layout):
        self.scope = {**_SCOPE, "skew": _skew_many, "times": times, "dot": _dot}
        self.scope |= {"flip": flip, "stack": _stack_many, "one": np.atleast_1d}
        self.scope |= {"blocks": _blocks_many, "yaw_row": _yaw_row_many}
        self.lines, self.known = [], {}
        self.expected = self.jacobian = self.same = None
        if single.decisions:
            conditions = [f"({self.emit(c)} != {int(not true)})" for c, true in single.decisions]
            self.same = self.compile(sensor, f"np.ravel({' & '.join(conditions)})")
        if single.error:
            return
        self.expected = self.compile(sensor, self.emit(single.h))
        size = _size(single.h, sensor, layout)
        self.lines.append(f"H = np.zeros((len(x.vector), *{size}))")
        for name, M in single.blocks.items():
            if not is_zero(M):
                self.lines.append(f"H[..., {_columns(name, layout)}] = {self.emit(M)}")
        self.jacobian = self.compile(sensor, "H")

    def compile(self, sensor, result):
        body = "\n    ".join([*self.lines, f"return {result}"])
        source = f"def program(sensor, x):\n    {body}\n"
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
                "np.arctan2(x.C_wb[:, 1, 0], x.C_wb[:, 0, 0])[:, None]"
                if e.data[0] == "yaw"
                else "sensor.u"
                if e.data[0] == "u"
                else f"x.{e.data[0]}"
                if e.data[0] in ("C_wb", "origin_b", "gyro_b")
                else f"x[{e.data[0]!r}]"
            ),
            "add": lambda: " + ".join(a),
            "neg": lambda: f"-{a[0]}",
            "mul": lambda: f"{a[0]} * {a[1]}",
            "pow": lambda: f"{a[0]} ** {e.data!r}",
            "mat": lambda: f"{a[0]} @ {a[1]}" if len(e.shape) > 1 else f"times({a[0]}, {a[1]})",
            "dot": lambda: f"dot({a[0]}, {a[1]})",
            "T": lambda: f"flip({a[0]})",
            "skew": lambda: f"skew({a[0]})",
            "turn": lambda: f"so3_exp({a[0]})",
            "turn_jacobian": lambda: f"turn_jacobian({a[0]})",
            "norm": lambda: f"np.sqrt(dot({a[0]}, {a[0]}))",
            "call": lambda: f"np.{e.data}({', '.join(a)})",
            "index": lambda: f"{a[0]}[..., {rows}]",
            "stack": lambda: f"stack({', '.join(a)})",
            "state": lambda: (
                f"stack({a[0]}.reshape(*{a[0]}.shape[:-2], 9), {', '.join(a[1:])})"
            ),
            "compare": lambda: f"1.0 * ({a[0]} {e.data} {a[1]})",
            "scale": lambda: (
                f"np.where({a[0]}[..., None], {a[1]}, 0.0)"
                if e.args[0].op == "compare"
                else f"{a[0]}[..., None] * {a[1]}"
            ),
            "rows": lambda: f"{a[0]}[..., {list(e.data)}, :]",
            "row": lambda: f"{a[0]}[..., None, :]",
            "unit": lambda: f"({a[0]} / np.sqrt(dot({a[0]}, {a[0]})))[..., None, :]",
            "blocks": lambda: f"blocks({', '.join(a)})",
            "yaw_row": lambda: "yaw_row(x.C_wb)",
        }[e.op]()
        self.lines.append(f"{name} = {code}")
        return name


def _in_groups(sensor, x, what, alone, close) -> np.ndarray:
    """The results for many states, computed together for those that take the same way.

    ``alone`` is what counts: it computes the result for one state. The first one of each group
    has to agree with it. Otherwise, and where nothing is recorded, it is one by one.
    """
    n, record = len(x.vector), _record_of(sensor, x)
    known, rest, out = iter(list(record.programs)), np.arange(n), None
    while len(rest):
        some = x if len(rest) == n else x.pick(rest)
        program = next(known, None)
        new = program is None
        with np.errstate(all="ignore"):
            if new:
                program, _ = record.run(sensor, some.pick(0))
            if program and not program.many:
                program.many = _ManyProgram(program, sensor, x.layout)
            many = program and program.many
            same = np.ones(len(rest), dtype=bool)
            if many and many.same:
                same &= many.same(sensor, some)
            if new and not same[0]:  # it is so close that rounding decides
                many, same[:] = None, True
            if not np.any(same):
                continue
            compute = getattr(many, what, None)
            some = some if np.all(same) else some.pick(same)
            values = compute(sensor, some) if compute else None
        size = len(some.vector)
        first = alone(some.pick(0))
        if values is not None:
            values = np.broadcast_to(values, (size, *first.shape))
        if values is None or not close(values[0], first):
            values = np.array([first, *(alone(some.pick(i)) for i in range(1, size))])
        if size == n:
            return values
        out = np.empty((n, *first.shape)) if out is None else out
        out[rest[same]], rest = values, rest[~same]
    return out


def jacobian_many(sensor, x) -> np.ndarray:
    """The derivatives of the sensor in each of many states."""

    def close(H, first):
        return np.allclose(H, first, rtol=1e-6, atol=1e-9)

    return _in_groups(sensor, x, "jacobian", sensor.jacobian, close)


def expected_many(sensor, x) -> np.ndarray:
    """What the sensor should measure in each of many states, one row for each."""

    def alone(x):
        return np.atleast_1d(sensor.expected(x))

    def close(z, truth):
        return np.all(np.abs(z - truth) <= 1e-9 * (1.0 + np.abs(truth)))

    return _in_groups(sensor, x, "expected", alone, close)
