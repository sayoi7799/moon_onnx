"""Differential testing: random small ONNX graphs, run by moon_onnx and by
onnxruntime, outputs compared.

    python scripts/fuzz_ops.py --count 200                   # CI: fixed seed, native
    python scripts/fuzz_ops.py --count 200 --backend js
    python scripts/fuzz_ops.py --count 20000 --seed 7        # a large local run
    python scripts/fuzz_ops.py --seed 7 --case 1234 --keep   # replay one graph
    python scripts/fuzz_ops.py --seed 7 --case 1234 --outputs t9 --save-regression NAME
    python scripts/fuzz_ops.py --regenerate-regressions      # recompute onnxruntime outputs of the saved regression graphs

Regression tests. A graph that exposed a bug is saved, after the fix, with
--save-regression: only the outputs named with --outputs are kept and every
node they do not need is removed. The model and inputs go to
testdata/fuzz/NAME/, onnxruntime's outputs to testdata/expected/fuzz/NAME/,
and the entry (NAME, seed, case, outputs, reason) to
scripts/fuzz_regressions.txt; tests/fuzz runs them all on every backend.
The saved model and inputs are the regression test: --regenerate-regressions
only recomputes onnxruntime's outputs for them, so later changes to the
generator (which renumber the random graphs) do not change the regressions.

How a graph is built (graph i depends only on (seed, i)):
* 1-3 graph inputs with random dtype (float32, float64, int32, int64, uint8,
  bool) and shape (rank 0-4, small dimensions);
* then 1-6 nodes, each drawn from the operators moon_onnx supports, with
  random attributes, random constant operands (broadcastable shapes,
  in-range indices, ...) and a random opset (11-21) for the whole graph.

Validity. Every candidate node is appended to the graph built so far, and the
partial graph must pass onnx.checker.check_model(full_check=True), strict
shape inference, and an onnxruntime run (CPU, graph optimizations disabled).
Otherwise the node is dropped and another is drawn ("discarded" in the
report). The real values of every intermediate tensor are therefore known,
which lets later nodes avoid undefined behaviour: no integer division by
zero, no Cast of NaN, infinities or out-of-range values to integers, no
negative integer exponents, indices always in range. NaN and infinity in
floating-point data are allowed (they are well defined), except as input to
ArgMax, ReduceMax and MaxPool: the spec does not say how NaN compares there,
and onnxruntime is not consistent (ArgMax treats NaN as the maximum, ArgMax
with select_last_index and ReduceMax skip it). ReduceMean never reduces an
empty set (undefined in the spec: numpy gives NaN, onnxruntime 0). Log, Sqrt,
a Pow base and a float divisor only get computed values at least 1e-3 away
from 0: a value within rounding error of 0 may be +tiny in one runtime and
-tiny in the other, which turns -inf into NaN.

Exactness. Two correct runtimes may differ in the last bits of anything
computed with rounding (sums, products, exp, ...). Operators whose output
jumps on such a difference (Equal on floats, ArgMax on floats, Cast from
float to an integer or bool, Where's condition) therefore only get "exact"
inputs: graph inputs, constants and values produced from exact values by
operators that do not round (shape operators, Max/Min, Relu, Neg, Abs,
Clip, MaxPool, ReduceMax, integer arithmetic, ...).

Shapes. A node whose onnxruntime output shape differs from ONNX shape
inference (onnxruntime's MaxPool/AveragePool in ceil mode, for instance) is
not built upon: later nodes would be sized for onnxruntime's shape. Such
nodes are counted in the report, by operator.

onnxruntime errors. A node that onnxruntime cannot load or run is never
compared: it is dropped while building, and counted. If onnxruntime fails on
a complete graph (it should not, since every prefix ran) the graph counts as
"ort_error" and is listed but not compared.

Comparison (fuzz/runner, fuzz/check): same dtype and shape, integers and
booleans exact, floats within 1e-4 + 1e-3 * |onnxruntime|, NaN and
infinities in the same places. Results per graph: ok, mismatch, error
(moon_onnx raised an error on a graph onnxruntime ran), crash (the MoonBit
process died). Anything but ok fails the run (exit code 1), with one
exception: for a mismatch, ONNX's own reference implementation
(onnx.reference) is asked as a third opinion. If onnxruntime disagrees with
it and moon_onnx agrees with it on every output where moon_onnx and
onnxruntime differ, the graph is reported as "ort_deviation"
(an onnxruntime quirk, listed but not a failure). Likewise, when moon_onnx
raises an error and onnx.reference cannot run the graph either, it is
reported as "reference_fails_too" (only onnxruntime accepts it).
"""

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(__file__))
from common import CACHE, ROOT  # noqa: E402

DEFAULT_SEED = 20261221
OPSETS = [11, 13, 14, 15, 17, 18, 19, 20, 21]
NP_OF = {
    TensorProto.FLOAT: np.float32,
    TensorProto.DOUBLE: np.float64,
    TensorProto.INT32: np.int32,
    TensorProto.INT64: np.int64,
    TensorProto.UINT8: np.uint8,
    TensorProto.BOOL: np.bool_,
}
TP_OF = {np.dtype(v): k for k, v in NP_OF.items()}
FLOATS = (np.float32, np.float64)
INTS = (np.int32, np.int64, np.uint8)
SIGNED = (np.float32, np.float64, np.int32, np.int64)
NUMERIC = FLOATS + INTS
ALL = NUMERIC + (np.bool_,)

ort.set_default_logger_severity(4)


# ------------------------------------------------------------------ values

class Value:
    def __init__(self, name, arr, exact=True):
        self.name = name
        self.arr = arr
        self.exact = exact

    @property
    def dtype(self):
        return self.arr.dtype.type

    @property
    def shape(self):
        return tuple(self.arr.shape)

    @property
    def rank(self):
        return self.arr.ndim


class Builder:
    def __init__(self, rng, nrng, opset):
        self.rng = rng
        self.nrng = nrng
        self.opset = opset
        self.inputs = []      # Values fed at run time
        self.inits = []       # TensorProto initializers
        self.nodes = []
        self.values = []      # every Value available to later nodes
        self.counter = 0

    def fresh(self, prefix):
        self.counter += 1
        return f"{prefix}{self.counter}"

    # random data -------------------------------------------------------
    def random_array(self, dtype, shape, special=True):
        return np.array(self._random_array(dtype, shape, special), dtype=dtype)

    def _random_array(self, dtype, shape, special):
        n = self.nrng
        if dtype in FLOATS:
            a = np.array(n.standard_normal(shape) * self.rng.choice([0.5, 1.0, 2.0, 10.0]), dtype=dtype)
            if special and a.size and self.rng.random() < 0.08:
                flat = a.reshape(-1)
                flat[self.rng.randrange(flat.size)] = self.rng.choice([np.nan, np.inf, -np.inf, 0.0, -0.0])
            return a
        if dtype == np.uint8:
            return n.integers(0, 12, size=shape).astype(np.uint8)
        if dtype in (np.int32, np.int64):
            return n.integers(-6, 7, size=shape).astype(dtype)
        return n.random(shape) < 0.5

    def random_shape(self, min_rank=0, max_rank=4):
        r = self.rng.randint(min_rank, max_rank)
        return tuple(self.rng.choice([1, 1, 2, 3, 4, 5]) for _ in range(r))

    def broadcast_partner(self, shape):
        """A shape that broadcasts with `shape` (dims dropped from the left or set to 1)."""
        s = list(shape)
        drop = self.rng.randint(0, len(s)) if self.rng.random() < 0.4 else 0
        s = s[drop:]
        s = [1 if self.rng.random() < 0.3 else d for d in s]
        if self.rng.random() < 0.1:
            s = [1] + s  # one extra leading dimension
        return tuple(s)

    # graph pieces ------------------------------------------------------
    def add_input(self, dtype, shape):
        v = Value(self.fresh("in"), self.random_array(dtype, shape))
        self.inputs.append(v)
        self.values.append(v)
        return v

    def const(self, arr, prefix="c"):
        """A constant operand: an initializer or (sometimes) a Constant node."""
        name = self.fresh(prefix)
        arr = np.asarray(arr)
        if self.rng.random() < 0.2:
            self.nodes.append(helper.make_node("Constant", [], [name], value=numpy_helper.from_array(arr, name)))
        else:
            self.inits.append(numpy_helper.from_array(arr, name))
        return name

    def is_exact(self, name):
        for v in self.values:
            if v.name == name:
                return v.exact
        return True  # a constant

    def pick(self, dtypes=ALL, min_rank=0, max_rank=8, pred=None):
        cands = [v for v in self.values if v.dtype in dtypes and min_rank <= v.rank <= max_rank and (pred is None or pred(v))]
        return self.rng.choice(cands) if cands else None

    def model(self, outputs):
        def vi(v, shape=True):
            dims = list(v.shape) if shape else [f"{v.name}_d{i}" for i in range(v.rank)]
            return helper.make_tensor_value_info(v.name, TP_OF[np.dtype(v.dtype)], dims)
        # graph outputs declare their dtype and rank, with symbolic sizes:
        # onnxruntime's actual sizes can differ from shape inference (README)
        g = helper.make_graph(
            self.nodes, "fuzz", [vi(v) for v in self.inputs], [vi(v, False) for v in outputs], initializer=self.inits
        )
        m = helper.make_model(g, opset_imports=[helper.make_opsetid("", self.opset)], producer_name="moon_onnx fuzz")
        m.ir_version = 8 if self.opset <= 18 else 9
        return m

    def feeds(self):
        return {v.name: v.arr for v in self.inputs}


def run_ort(model, feeds, names):
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), so, providers=["CPUExecutionProvider"])
    return sess.run(names, feeds)


def check(model):
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, check_type=True, strict_mode=True)


# --------------------------------------------------------------- operators
# Each template appends one node (plus constant operands) and returns the
# names of its outputs, or None if no suitable input exists.

def axis_of(b, rank, allow_neg=True):
    a = b.rng.randrange(rank) if rank else 0
    return a - rank if allow_neg and rank and b.rng.random() < 0.3 else a


def t_unary(b):
    op = b.rng.choice(["Relu", "LeakyRelu", "Sigmoid", "Tanh", "Sqrt", "Exp", "Log", "Neg", "Abs", "Erf", "Identity"])
    types = {"Relu": SIGNED if b.opset >= 14 else FLOATS, "Neg": SIGNED, "Abs": NUMERIC, "Identity": ALL}.get(op, FLOATS)
    x = b.pick(types, pred=away_from_zero if op in ("Log", "Sqrt") else None)
    if x is None:
        return None
    out = b.fresh("t")
    attrs = {"alpha": b.rng.choice([0.01, 0.2, 1.5])} if op == "LeakyRelu" else {}
    b.nodes.append(helper.make_node(op, [x.name], [out], **attrs))
    return [out]


def t_clip(b):
    x = b.pick(FLOATS + ((np.int32, np.int64, np.uint8) if b.opset >= 12 else ()))
    if x is None:
        return None
    lo, hi = sorted(b.random_array(np.float64, (2,), special=False) * 2)
    if b.rng.random() < 0.15:
        lo, hi = hi, lo  # min > max
    ins = [x.name]
    out = b.fresh("t")
    for v, keep in ((lo, b.rng.random() < 0.8), (hi, b.rng.random() < 0.8)):
        if keep:
            arr = np.array(v).astype(x.dtype) if x.dtype in FLOATS else np.array(int(round(v)) % 256 if x.dtype == np.uint8 else int(round(v))).astype(x.dtype)
            ins.append(b.const(arr))
        else:
            ins.append("")
    while ins and ins[-1] == "":
        ins.pop()
    b.nodes.append(helper.make_node("Clip", ins, [out]))
    return [out]


def exact_or_int(v):
    return v.exact or v.dtype not in FLOATS


def away_from_zero(v):
    """Log, Sqrt, a Pow base and a float divisor change sign or blow up at 0;
    a computed float within rounding error of 0 may be +tiny in one runtime
    and -tiny in another (NaN vs -inf), so only exact values may be near 0."""
    return exact_or_int(v) or bool((~(np.abs(v.arr) < 1e-3)).all())


def t_binary(b):
    op = b.rng.choice(["Add", "Sub", "Mul", "Div", "Pow", "Equal"])
    if op == "Pow":
        x = b.pick(FLOATS, pred=away_from_zero)
    elif op == "Equal":
        x = b.pick(ALL if b.opset >= 11 else (np.bool_, np.int32, np.int64), pred=exact_or_int)
    else:
        x = b.pick(NUMERIC, pred=away_from_zero if op == "Div" else None)
    if x is None:
        return None
    shape = b.broadcast_partner(x.shape)
    if b.rng.random() < 0.3:
        x, shape = None, shape  # the constant comes first
    dtype = x.dtype if x is not None else b.pick(NUMERIC if op != "Pow" else FLOATS).dtype if b.pick(NUMERIC) else np.float32
    if x is None:
        x = b.pick((dtype,), pred=exact_or_int if op == "Equal" else away_from_zero if op in ("Div", "Pow") else None)
        if x is None:
            return None
        shape = b.broadcast_partner(x.shape)
        first_const = True
    else:
        first_const = False
    arr = b.random_array(x.dtype, shape)
    if op == "Div" and x.dtype in INTS:
        arr[arr == 0] = 3
    if op == "Pow":
        arr = np.nan_to_num(np.abs(arr)) % 3 if b.rng.random() < 0.5 else arr
    if op == "Equal" and x.dtype not in (np.bool_,) and b.rng.random() < 0.5 and x.arr.size:
        # reuse some of x's own values so that equalities occur
        arr = np.broadcast_to(x.arr, np.broadcast_shapes(x.shape, shape)).copy().reshape(-1)[: int(np.prod(shape))].reshape(shape) if np.prod(shape) <= x.arr.size else arr
    c = b.const(arr.astype(x.dtype))
    ins = [c, x.name] if first_const and not (op == "Div" and x.dtype in INTS) else [x.name, c]
    out = b.fresh("t")
    b.nodes.append(helper.make_node(op, ins, [out]))
    return [out]


def t_binary_values(b):
    """Binary op between two existing values of the same dtype (broadcast if compatible)."""
    op = b.rng.choice(["Add", "Sub", "Mul", "Max", "Min", "Equal"])
    x = b.pick(NUMERIC, pred=exact_or_int if op == "Equal" else None)
    if x is None:
        return None
    def ok(v):
        try:
            np.broadcast_shapes(v.shape, x.shape)
            return v.dtype == x.dtype and (op != "Equal" or exact_or_int(v))
        except ValueError:
            return False
    y = b.pick(NUMERIC, pred=ok)
    if y is None:
        return None
    if op in ("Max", "Min") and b.opset < 12 and x.dtype not in FLOATS:
        return None
    out = b.fresh("t")
    b.nodes.append(helper.make_node(op, [x.name, y.name], [out]))
    return [out]


def t_minmax(b):
    op = b.rng.choice(["Min", "Max"])
    x = b.pick(NUMERIC if b.opset >= 12 else FLOATS)
    if x is None:
        return None
    ins = [x.name] + [b.const(b.random_array(x.dtype, b.broadcast_partner(x.shape))) for _ in range(b.rng.randint(0, 2))]
    out = b.fresh("t")
    b.nodes.append(helper.make_node(op, ins, [out]))
    return [out]


def t_where(b):
    x = b.pick(ALL)
    if x is None:
        return None
    cond = b.pick((np.bool_,), pred=lambda v: v.exact and _bcast(v.shape, x.shape))
    cname = cond.name if cond is not None and b.rng.random() < 0.6 else b.const(b.random_array(np.bool_, b.broadcast_partner(x.shape)))
    y = b.const(b.random_array(x.dtype, b.broadcast_partner(x.shape)))
    ins = [cname, x.name, y] if b.rng.random() < 0.5 else [cname, y, x.name]
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Where", ins, [out]))
    return [out]


def _bcast(a, c):
    try:
        np.broadcast_shapes(a, c)
        return True
    except ValueError:
        return False


def t_matmul(b):
    x = b.pick((np.float32,), min_rank=1)
    if x is None:
        return None
    k = x.shape[-1]
    n = b.rng.randint(1, 5)
    if x.rank == 1 or b.rng.random() < 0.15:
        wshape = (k,) if b.rng.random() < 0.3 else (k, n)
    else:
        batch = b.broadcast_partner(x.shape[:-2]) if b.rng.random() < 0.5 else ()
        wshape = tuple(batch) + (k, n)
    w = b.const(b.random_array(np.float32, wshape, special=False))
    out = b.fresh("t")
    ins = [x.name, w]
    if b.rng.random() < 0.2 and x.rank >= 2:
        # constant on the left: [.., m', rows] @ x
        m2 = b.rng.randint(1, 4)
        w2 = b.const(b.random_array(np.float32, (m2, x.shape[-2]), special=False))
        ins = [w2, x.name]
    b.nodes.append(helper.make_node("MatMul", ins, [out]))
    return [out]


def t_gemm(b):
    x = b.pick((np.float32,), min_rank=2, max_rank=2)
    if x is None:
        return None
    ta = b.rng.random() < 0.3
    tb = b.rng.random() < 0.5
    m, k = (x.shape[1], x.shape[0]) if ta else x.shape
    n = b.rng.randint(1, 5)
    w = b.const(b.random_array(np.float32, (n, k) if tb else (k, n), special=False))
    ins = [x.name, w]
    if b.rng.random() < 0.7:
        cshape = b.rng.choice([(), (n,), (1, n), (m, 1), (m, n), (1, 1)])
        ins.append(b.const(b.random_array(np.float32, cshape, special=False)))
    attrs = {}
    if ta:
        attrs["transA"] = 1
    if tb:
        attrs["transB"] = 1
    if b.rng.random() < 0.4:
        attrs["alpha"] = b.rng.choice([0.5, 2.0, -1.0])
    if b.rng.random() < 0.4:
        attrs["beta"] = b.rng.choice([0.0, 0.5, 3.0])
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Gemm", ins, [out], **attrs))
    return [out]


def t_softmax(b):
    x = b.pick(FLOATS, min_rank=1)
    if x is None:
        return None
    op = b.rng.choice(["Softmax", "LogSoftmax"])
    attrs = {"axis": axis_of(b, x.rank)} if b.rng.random() < 0.8 else {}
    out = b.fresh("t")
    b.nodes.append(helper.make_node(op, [x.name], [out], **attrs))
    return [out]


def finite(v):
    """onnxruntime's MaxPool starts from lowest() and compares with >, so a
    window holding only -inf gives lowest() instead of -inf."""
    return v.dtype not in FLOATS or bool(np.isfinite(v.arr).all())


def no_nan(v):
    return v.dtype not in FLOATS or not np.isnan(v.arr).any()


def nonempty(v):
    """ReduceMean over an empty set is undefined in the spec (numpy: NaN,
    onnxruntime: 0)."""
    return v.arr.size > 0


def t_reduce(b):
    op = b.rng.choice(["ReduceMean", "ReduceSum", "ReduceMax"])
    x = b.pick(NUMERIC if op != "ReduceMean" else FLOATS + (np.int32, np.int64), pred=no_nan if op == "ReduceMax" else nonempty if op == "ReduceMean" else None)
    if x is None:
        return None
    axes = sorted(b.rng.sample(range(x.rank), b.rng.randint(0, x.rank))) if x.rank else []
    axes = [a - x.rank if b.rng.random() < 0.3 else a for a in axes]
    attrs = {}
    if b.rng.random() < 0.5:
        attrs["keepdims"] = b.rng.randint(0, 1)
    axes_as_input = (op == "ReduceSum" and b.opset >= 13) or b.opset >= 18
    ins = [x.name]
    if axes:
        if axes_as_input:
            ins.append(b.const(np.array(axes, np.int64)))
        else:
            attrs["axes"] = axes
    if axes_as_input and b.rng.random() < 0.2:
        attrs["noop_with_empty_axes"] = b.rng.randint(0, 1)
    out = b.fresh("t")
    b.nodes.append(helper.make_node(op, ins, [out], **attrs))
    return [out]


def t_argmax(b):
    x = b.pick(NUMERIC, min_rank=1, pred=lambda v: v.arr.size > 0 and no_nan(v) and exact_or_int(v))
    if x is None:
        return None
    attrs = {"axis": axis_of(b, x.rank)}
    if b.rng.random() < 0.5:
        attrs["keepdims"] = b.rng.randint(0, 1)
    if b.opset >= 12 and b.rng.random() < 0.3:
        attrs["select_last_index"] = 1
    out = b.fresh("t")
    b.nodes.append(helper.make_node("ArgMax", [x.name], [out], **attrs))
    return [out]


def t_transpose(b):
    x = b.pick(ALL, min_rank=1)
    if x is None:
        return None
    attrs = {}
    if b.rng.random() < 0.8:
        perm = list(range(x.rank))
        b.rng.shuffle(perm)
        attrs["perm"] = perm
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Transpose", [x.name], [out], **attrs))
    return [out]


def t_reshape(b):
    x = b.pick(ALL)
    if x is None:
        return None
    n = int(np.prod(x.shape)) if x.shape else 1
    dims = []
    rest = n
    for _ in range(b.rng.randint(0, 3)):
        divs = [d for d in range(1, rest + 1) if rest % d == 0] if rest else [0]
        d = b.rng.choice(divs)
        dims.append(d)
        rest = rest // d if d else 0
    dims.append(rest)
    b.rng.shuffle(dims)
    if dims and b.rng.random() < 0.4 and n:
        dims[b.rng.randrange(len(dims))] = -1
    for i in range(min(len(dims), x.rank)):
        if dims[i] == x.shape[i] and b.rng.random() < 0.3:
            dims[i] = 0  # copy the input dimension
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Reshape", [x.name, b.const(np.array(dims, np.int64))], [out]))
    return [out]


def t_flatten(b):
    x = b.pick(ALL, min_rank=1)
    if x is None:
        return None
    attrs = {"axis": b.rng.randint(-x.rank, x.rank)} if b.rng.random() < 0.8 else {}
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Flatten", [x.name], [out], **attrs))
    return [out]


def t_concat(b):
    x = b.pick(ALL, min_rank=1)
    if x is None:
        return None
    axis = axis_of(b, x.rank)
    ins = [x.name]
    for _ in range(b.rng.randint(1, 2)):
        s = list(x.shape)
        s[axis] = b.rng.randint(0 if b.rng.random() < 0.1 else 1, 3)
        ins.append(b.const(b.random_array(x.dtype, tuple(s))))
    b.rng.shuffle(ins)
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Concat", ins, [out], axis=axis))
    return [out]


def t_squeeze(b):
    if b.rng.random() < 0.5:
        x = b.pick(ALL, max_rank=4)
        if x is None:
            return None
        r = x.rank + b.rng.randint(1, 2)
        axes = sorted(b.rng.sample(range(r), r - x.rank))
        axes = [a - r if b.rng.random() < 0.3 else a for a in axes]
        op = "Unsqueeze"
    else:
        x = b.pick(ALL, pred=lambda v: 1 in v.shape)
        if x is None:
            return None
        ones = [i for i, d in enumerate(x.shape) if d == 1]
        axes = sorted(b.rng.sample(ones, b.rng.randint(1, len(ones))))
        op = "Squeeze"
        if b.rng.random() < 0.2:
            axes = None
    out = b.fresh("t")
    if axes is None:
        b.nodes.append(helper.make_node(op, [x.name], [out]))
    elif b.opset >= 13:
        b.nodes.append(helper.make_node(op, [x.name, b.const(np.array(axes, np.int64))], [out]))
    else:
        b.nodes.append(helper.make_node(op, [x.name], [out], axes=axes))
    return [out]


def t_slice(b):
    x = b.pick(ALL, min_rank=1)
    if x is None:
        return None
    naxes = b.rng.randint(1, x.rank)
    axes = b.rng.sample(range(x.rank), naxes)
    starts, ends, steps = [], [], []
    for a in axes:
        d = x.shape[a]
        step = b.rng.choice([1, 1, 1, 2, -1, -2, 3])
        s = b.rng.randint(-d - 2, d + 2)
        e = b.rng.choice([b.rng.randint(-d - 2, d + 2), 2**62, -(2**62)])
        starts.append(s)
        ends.append(e)
        steps.append(step)
    ins = [x.name, b.const(np.array(starts, np.int64)), b.const(np.array(ends, np.int64))]
    if b.rng.random() < 0.8 or any(s != 1 for s in steps):
        ins.append(b.const(np.array([a - x.rank if b.rng.random() < 0.3 else a for a in axes], np.int64)))
        if any(s != 1 for s in steps) or b.rng.random() < 0.5:
            ins.append(b.const(np.array(steps, np.int64)))
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Slice", ins, [out]))
    return [out]


def t_gather(b):
    x = b.pick(ALL, min_rank=1, pred=lambda v: all(d > 0 for d in v.shape))
    if x is None:
        return None
    axis = axis_of(b, x.rank)
    d = x.shape[axis]
    ishape = b.random_shape(0, 2)
    idx = b.nrng.integers(-d, d, size=ishape).astype(b.rng.choice([np.int64, np.int32]))
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Gather", [x.name, b.const(idx)], [out], axis=axis))
    return [out]


def t_shape(b):
    x = b.pick(ALL)
    if x is None:
        return None
    attrs = {}
    if b.opset >= 15 and b.rng.random() < 0.4:
        attrs["start"] = b.rng.randint(-x.rank - 1, x.rank + 1)
        if b.rng.random() < 0.5:
            attrs["end"] = b.rng.randint(-x.rank - 1, x.rank + 1)
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Shape", [x.name], [out], **attrs))
    nodes = [out]
    # often feed the shape to ConstantOfShape or Expand right away
    if b.rng.random() < 0.5:
        out2 = b.fresh("t")
        dtype = b.rng.choice(list(NP_OF))
        val = b.random_array(NP_OF[dtype], (1,), special=False)
        b.nodes.append(helper.make_node("ConstantOfShape", [out], [out2], value=numpy_helper.from_array(val)))
        nodes = [out2]
    return nodes


def t_cast(b):
    x = b.pick(ALL)
    if x is None:
        return None
    to = b.rng.choice(list(NP_OF))
    target = NP_OF[to]
    a = x.arr
    if x.dtype in FLOATS and target in INTS + (np.bool_,) and not x.exact:
        return None  # truncation / non-zero test would amplify last-bit differences
    if x.dtype in FLOATS and target in INTS + (np.int64,):
        # Cast of NaN, infinities and out-of-range values to integers is undefined
        if not np.all(np.isfinite(a)):
            return None
        lo, hi = (0, 255) if target == np.uint8 else (-(2**31), 2**31 - 1)
        if a.size and (a.min() < lo or a.max() > hi):
            return None
    if x.dtype in (np.int32, np.int64) and target == np.uint8 and a.size and (a.min() < 0 or a.max() > 255):
        return None
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Cast", [x.name], [out], to=to))
    return [out]


def t_pad(b):
    x = b.pick(NUMERIC, min_rank=1, pred=lambda v: all(d > 0 for d in v.shape))
    if x is None:
        return None
    modes = ["constant", "reflect", "edge"] + (["wrap"] if b.opset >= 19 else [])
    mode = b.rng.choice(modes)
    r = x.rank
    pads = []
    for side in range(2):
        for a in range(r):
            d = x.shape[a]
            hi = d - 1 if mode == "reflect" else (d if mode == "wrap" else 3)
            pads.append(b.rng.randint(0, max(0, hi)) if b.rng.random() < 0.7 else 0)
    ins = [x.name, b.const(np.array(pads, np.int64))]
    if mode == "constant" and b.rng.random() < 0.6:
        ins.append(b.const(b.random_array(x.dtype, (), special=False)))
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Pad", ins, [out], mode=mode))
    return [out]


def t_expand(b):
    x = b.pick(ALL, max_rank=3)
    if x is None:
        return None
    target = list(x.shape)
    target = [b.rng.choice([d, d, 3]) if d == 1 else d for d in target]
    if b.rng.random() < 0.5:
        target = [b.rng.randint(1, 3)] + target
    if b.rng.random() < 0.3 and target:
        target[b.rng.randrange(len(target))] = 1  # 1 keeps the input size
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Expand", [x.name, b.const(np.array(target, np.int64))], [out]))
    return [out]


def t_conv(b):
    x = b.pick((np.float32,), min_rank=3, max_rank=5, pred=lambda v: all(d > 0 for d in v.shape) and v.shape[1] <= 6)
    if x is None:
        return None
    c = x.shape[1]
    sp = x.shape[2:]
    group = b.rng.choice([g for g in range(1, c + 1) if c % g == 0])
    m = group * b.rng.randint(1, 2)
    k = [b.rng.randint(1, min(3, d + 2)) for d in sp]
    w = b.const(b.random_array(np.float32, (m, c // group) + tuple(k), special=False))
    ins = [x.name, w]
    if b.rng.random() < 0.5:
        ins.append(b.const(b.random_array(np.float32, (m,), special=False)))
    attrs = {"group": group} if group > 1 or b.rng.random() < 0.3 else {}
    if b.rng.random() < 0.4:
        attrs["strides"] = [b.rng.randint(1, 2) for _ in sp]
    if b.rng.random() < 0.3:
        attrs["dilations"] = [b.rng.randint(1, 2) for _ in sp]
    pad_kind = b.rng.random()
    if pad_kind < 0.3:
        attrs["pads"] = [b.rng.randint(0, 2) for _ in range(2 * len(sp))]
    elif pad_kind < 0.45:
        attrs["auto_pad"] = b.rng.choice(["SAME_UPPER", "SAME_LOWER", "VALID"])
    if b.rng.random() < 0.3:
        attrs["kernel_shape"] = k
    out = b.fresh("t")
    b.nodes.append(helper.make_node("Conv", ins, [out], **attrs))
    return [out]


def t_pool(b):
    op = b.rng.choice(["MaxPool", "AveragePool", "GlobalAveragePool"])
    dtypes = (np.float32,) + ((np.uint8,) if op == "MaxPool" and b.opset >= 12 else ())
    x = b.pick(dtypes, min_rank=3, max_rank=5, pred=lambda v: all(d > 0 for d in v.shape) and (op != "MaxPool" or finite(v)))
    if x is None:
        return None
    out = b.fresh("t")
    if op == "GlobalAveragePool":
        b.nodes.append(helper.make_node(op, [x.name], [out]))
        return [out]
    sp = x.shape[2:]
    k = [b.rng.randint(1, min(3, d + 1)) for d in sp]
    attrs = {"kernel_shape": k}
    if b.rng.random() < 0.5:
        attrs["strides"] = [b.rng.randint(1, 2) for _ in sp]
    if b.rng.random() < 0.4:
        attrs["pads"] = [b.rng.randint(0, kk - 1) for kk in k + k]
    elif b.rng.random() < 0.2:
        attrs["auto_pad"] = b.rng.choice(["SAME_UPPER", "SAME_LOWER", "VALID"])
    if b.rng.random() < 0.3:
        attrs["ceil_mode"] = 1
    if (op == "MaxPool" or b.opset >= 19) and b.rng.random() < 0.25 and "auto_pad" not in attrs:
        # not with SAME_UPPER/SAME_LOWER: onnxruntime then computes the
        # padding as if the kernel were not dilated (see README)
        attrs["dilations"] = [b.rng.randint(1, 2) for _ in sp]
    if op == "AveragePool" and b.rng.random() < 0.5:
        attrs["count_include_pad"] = 1
    outs = [out]
    if op == "MaxPool" and x.dtype == np.float32 and b.rng.random() < 0.3:
        outs.append(b.fresh("t"))
        if b.rng.random() < 0.5:
            attrs["storage_order"] = 1
    b.nodes.append(helper.make_node(op, [x.name], outs, **attrs))
    return outs


def t_batchnorm(b):
    x = b.pick(FLOATS, min_rank=2, max_rank=5)
    if x is None:
        return None
    c = x.shape[1]
    dt = x.dtype
    scale = b.const(b.random_array(dt, (c,), special=False))
    bias = b.const(b.random_array(dt, (c,), special=False))
    mean = b.const(b.random_array(dt, (c,), special=False))
    var = b.const(np.abs(b.random_array(dt, (c,), special=False)).astype(dt) + dt(0.1))
    attrs = {"epsilon": b.rng.choice([1e-5, 1e-3, 0.5])} if b.rng.random() < 0.5 else {}
    out = b.fresh("t")
    b.nodes.append(helper.make_node("BatchNormalization", [x.name, scale, bias, mean, var], [out], **attrs))
    return [out]


def t_dropout(b):
    x = b.pick(FLOATS)
    if x is None:
        return None
    outs = [b.fresh("t")]
    if b.opset >= 12 and b.rng.random() < 0.3:
        # the mask output: below opset 12 onnxruntime returns all false in
        # inference mode, while onnx.reference (and onnxruntime from 12 on)
        # return all true
        outs.append(b.fresh("t"))
    ins = [x.name]
    if b.rng.random() < 0.5:
        ins.append(b.const(np.array(b.rng.choice([0.0, 0.3, 0.5]), x.dtype)))
    b.nodes.append(helper.make_node("Dropout", ins, outs))
    return outs


TEMPLATES = [
    (t_unary, 6), (t_clip, 2), (t_binary, 6), (t_binary_values, 3), (t_minmax, 2), (t_where, 2),
    (t_matmul, 3), (t_gemm, 2), (t_softmax, 2), (t_reduce, 3), (t_argmax, 2), (t_transpose, 2),
    (t_reshape, 3), (t_flatten, 1), (t_concat, 2), (t_squeeze, 2), (t_slice, 3), (t_gather, 2),
    (t_shape, 2), (t_cast, 2), (t_pad, 2), (t_expand, 2), (t_conv, 3), (t_pool, 3),
    (t_batchnorm, 1), (t_dropout, 1),
]


# ---------------------------------------------------------------- generate

EXACT_OPS = {
    "Identity", "Reshape", "Transpose", "Slice", "Gather", "Concat", "Squeeze", "Unsqueeze", "Flatten",
    "Expand", "Pad", "Where", "Equal", "ArgMax", "Max", "Min", "Relu", "Neg", "Abs", "Clip", "MaxPool",
    "ReduceMax", "Cast", "Dropout",
}
ALWAYS_EXACT = {"Shape", "ConstantOfShape"}
INT_EXACT = {"Add", "Sub", "Mul", "Div", "ReduceSum"}


class Stats:
    def __init__(self):
        self.discarded_checker = 0
        self.discarded_ort = 0
        self.shape_disagree = Counter()
        self.ops = Counter()


def generate(seed, index, stats):
    """Graph `index` of `seed`: (model, feeds, output names, expected outputs)."""
    rng = random.Random(f"{seed}:{index}")
    nrng = np.random.default_rng([seed, index])
    b = Builder(rng, nrng, rng.choice(OPSETS))
    for _ in range(rng.randint(1, 3)):
        dt = rng.choices([np.float32, np.float64, np.int32, np.int64, np.uint8, np.bool_], [60, 8, 8, 10, 6, 8])[0]
        b.add_input(dt, b.random_shape(0, 4))
    target = rng.randint(1, 6)
    added = 0
    attempts = 0
    while added < target and attempts < target * 8:
        attempts += 1
        fn = rng.choices([t for t, _ in TEMPLATES], [w for _, w in TEMPLATES])[0]
        snap = (len(b.nodes), len(b.inits))
        outs = fn(b)
        if outs is None:
            continue
        values = [Value(o, None) for o in outs]
        try:
            m = b.model([])
            # outputs of the new node become the graph outputs of the probe
            probe = onnx.helper.make_model(
                helper.make_graph(
                    b.nodes, "probe", m.graph.input,
                    [helper.make_empty_tensor_value_info(o) for o in outs], initializer=b.inits,
                ),
                opset_imports=m.opset_import,
            )
            probe.ir_version = m.ir_version
            inferred = onnx.shape_inference.infer_shapes(probe, check_type=True, strict_mode=True)
            onnx.checker.check_model(inferred, full_check=True)
            inferred_dims = {}
            for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
                t = vi.type.tensor_type
                if t.HasField("shape"):
                    inferred_dims[vi.name] = [d.dim_value if d.HasField("dim_value") else None for d in t.shape.dim]
        except Exception:
            stats.discarded_checker += 1
            del b.nodes[snap[0]:]
            del b.inits[snap[1]:]
            continue
        try:
            arrs = run_ort(probe, b.feeds(), outs)
        except Exception:
            stats.discarded_ort += 1
            del b.nodes[snap[0]:]
            del b.inits[snap[1]:]
            continue
        node = b.nodes[-1]
        disagree = False
        for o, a in zip(outs, arrs):
            dims = inferred_dims.get(o)
            if dims is not None and (len(dims) != np.ndim(a) or any(d is not None and d != s for d, s in zip(dims, np.shape(a)))):
                disagree = True
        if disagree:
            stats.shape_disagree[node.op_type] += 1
            del b.nodes[snap[0]:]
            del b.inits[snap[1]:]
            continue
        op = node.op_type
        ins_exact = all(b.is_exact(i) for i in node.input if i)
        for v, a in zip(values, arrs):
            v.arr = np.asarray(a)
            v.exact = op in ALWAYS_EXACT or (ins_exact and (op in EXACT_OPS or (op in INT_EXACT and v.arr.dtype.kind in "iub")))
            b.values.append(v)
        added += 1
        stats.ops[op] += 1
    if added == 0:
        return None
    produced = [v for v in b.values if v not in b.inputs]
    used = {i for n in b.nodes for i in n.input}
    outputs = [v for v in produced if v.name not in used]
    extra = [v for v in produced if v not in outputs]
    if extra and rng.random() < 0.3:
        outputs.append(rng.choice(extra))
    model = b.model(outputs)
    try:
        check(model)
    except Exception:
        stats.discarded_checker += 1
        return None
    return model, b.feeds(), [v.name for v in outputs]


def write_case(d, model, feeds, outputs, expected):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "model.onnx"), "wb") as f:
        f.write(model.SerializeToString())
    meta = []
    for k, (name, arr) in enumerate(feeds.items()):
        with open(os.path.join(d, f"input_{k}.pb"), "wb") as f:
            f.write(numpy_helper.from_array(np.asarray(arr), name).SerializeToString())
        meta.append(f"in {name}")
    for k, (name, arr) in enumerate(zip(outputs, expected)):
        with open(os.path.join(d, f"output_{k}.pb"), "wb") as f:
            f.write(numpy_helper.from_array(np.asarray(arr[1]), name).SerializeToString())
        meta.append(f"out {name}")
    with open(os.path.join(d, "meta.txt"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(meta) + "\n")


# ------------------------------------------------------------- regressions

REGRESSIONS = os.path.join(ROOT, "scripts", "fuzz_regressions.txt")


def prune(model, keep):
    """Keep only the graph outputs in `keep` and what they depend on."""
    g = model.graph
    need = set(keep)
    nodes = []
    for n in reversed(g.node):
        if any(o in need for o in n.output):
            nodes.append(n)
            need.update(i for i in n.input if i)
    nodes.reverse()
    outputs = [o for o in g.output if o.name in keep]
    inputs = [i for i in g.input if i.name in need]
    inits = [t for t in g.initializer if t.name in need]
    ng = helper.make_graph(nodes, g.name, inputs, outputs, initializer=inits)
    m = helper.make_model(ng, opset_imports=model.opset_import, producer_name=model.producer_name)
    m.ir_version = model.ir_version
    return m


def regression_case(seed, case, keep):
    g = generate(seed, case, Stats())
    if g is None:
        sys.exit(f"graph {case} of seed {seed} is not generated")
    model, feeds, outputs = g
    if keep:
        model = prune(model, keep)
        outputs = [o for o in outputs if o in keep]
        names = {i.name for i in model.graph.input}
        feeds = {k: v for k, v in feeds.items() if k in names}
    check(model)
    return model, feeds, outputs, list(zip(outputs, run_ort(model, feeds, outputs)))


def save_regression(name, model, feeds, outputs, expected):
    d = os.path.join(ROOT, "testdata", "fuzz", name)
    e = os.path.join(ROOT, "testdata", "expected", "fuzz", name)
    for p in (d, e):
        shutil.rmtree(p, ignore_errors=True)
        os.makedirs(p)
    write_case(d, model, feeds, outputs, expected)
    with open(os.path.join(d, "NOTICE.md"), "w", encoding="utf-8", newline="\n") as f:
        f.write(
            "# Notice for files in this directory\n\n"
            "`model.onnx` and the `input_*.pb` tensors are this project's own data:\n"
            "a random graph and random inputs made by `scripts/fuzz_ops.py` with a fixed\n"
            "seed (see `scripts/fuzz_regressions.txt`). No third-party material.\n"
            "The expected outputs in `testdata/expected/fuzz/` come from onnxruntime 1.31.1.\n"
            "See [`../../../THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md), section 9.\n"
        )
    for k in range(len(outputs)):
        os.replace(os.path.join(d, f"output_{k}.pb"), os.path.join(e, f"output_{k}.pb"))


def refresh_regression(name):
    """Recomputes onnxruntime's outputs for a committed regression graph.
    The model and inputs are kept as committed (seed and case in
    scripts/fuzz_regressions.txt say where they came from), so later changes
    to the generator do not change the regression graphs."""
    d = os.path.join(ROOT, "testdata", "fuzz", name)
    e = os.path.join(ROOT, "testdata", "expected", "fuzz", name)
    model = onnx.load(os.path.join(d, "model.onnx"))
    check(model)
    ins, outs = [], []
    with open(os.path.join(d, "meta.txt"), encoding="utf-8") as f:
        for line in f:
            kind, _, n = line.strip().partition(" ")
            (ins if kind == "in" else outs).append(n)
    feeds = {n: numpy_helper.to_array(onnx.load_tensor(os.path.join(d, f"input_{k}.pb"))) for k, n in enumerate(ins)}
    shutil.rmtree(e, ignore_errors=True)
    os.makedirs(e)
    for k, (n, arr) in enumerate(zip(outs, run_ort(model, feeds, outs))):
        with open(os.path.join(e, f"output_{k}.pb"), "wb") as f:
            f.write(numpy_helper.from_array(np.asarray(arr), n).SerializeToString())


def read_regressions():
    out = []
    if os.path.exists(REGRESSIONS):
        with open(REGRESSIONS, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                head, _, reason = line.partition("#")
                name, seed, case, outs = head.split()
                out.append((name, int(seed), int(case), [o for o in outs.split(",") if o and o != "-"], reason.strip()))
    return out


def write_regression_manifest(entries):
    from common import mbt_string, write_generated
    body = "///|\n/// Regression graphs from the differential tests: (name, reason).\n"
    body += "let fuzz_regressions : Array[(String, String)] = [\n"
    body += "".join(f"  ({mbt_string(n)}, {mbt_string(r)}),\n" for n, _, _, _, r in entries)
    body += "]\n"
    write_generated(
        os.path.join(ROOT, "tests", "fuzz", "manifest_wbtest.mbt"),
        "scripts/fuzz_ops.py",
        "scripts/fuzz_regressions.txt; graphs from scripts/fuzz_ops.py, outputs from onnxruntime 1.31.1",
        ".cache/venv/Scripts/python scripts/fuzz_ops.py --regenerate-regressions",
        body,
    )


# ------------------------------------------------------- third opinion

def close(a, b):
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    if a.dtype.kind == "f":
        a64, b64 = a.astype(np.float64), b.astype(np.float64)
        with np.errstate(invalid="ignore"):
            ok = (np.isnan(a64) & np.isnan(b64)) | (a64 == b64) | (np.abs(a64 - b64) <= 1e-4 + 1e-3 * np.abs(b64))
        return bool(np.all(ok))
    return bool(np.array_equal(a, b))


def reference_outputs(case_dir):
    """The case with both onnxruntime's and onnx.reference's outputs, or None
    if they agree or the reference cannot run it."""
    import warnings
    from onnx.reference import ReferenceEvaluator
    m = onnx.load(os.path.join(case_dir, "model.onnx"))
    with open(os.path.join(case_dir, "meta.txt"), encoding="utf-8") as f:
        meta = f.read().split("\n")
    ins = [l[3:] for l in meta if l.startswith("in ")]
    outs = [l[4:] for l in meta if l.startswith("out ")]
    feeds = {n: numpy_helper.to_array(onnx.load_tensor(os.path.join(case_dir, f"input_{k}.pb"))) for k, n in enumerate(ins)}
    ort_out = [numpy_helper.to_array(onnx.load_tensor(os.path.join(case_dir, f"output_{k}.pb"))) for k in range(len(outs))]
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = [np.asarray(r) for r in ReferenceEvaluator(m).run(outs, feeds)]
    except Exception:
        return None
    if all(close(r, o) for r, o in zip(ref, ort_out)):
        return None
    return m, feeds, outs, ort_out, ref


def reference_fails(case_dir):
    import warnings
    from onnx.reference import ReferenceEvaluator
    m = onnx.load(os.path.join(case_dir, "model.onnx"))
    with open(os.path.join(case_dir, "meta.txt"), encoding="utf-8") as f:
        meta = f.read().split("\n")
    ins = [l[3:] for l in meta if l.startswith("in ")]
    feeds = {n: numpy_helper.to_array(onnx.load_tensor(os.path.join(case_dir, f"input_{k}.pb"))) for k, n in enumerate(ins)}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ReferenceEvaluator(m).run(None, feeds)
        return False
    except Exception:
        return True


def third_opinion(work, failures, backend, timeout):
    """Reclassifies mismatches where onnxruntime disagrees with onnx.reference
    and moon_onnx agrees with the reference. Decided output by output: only
    an output that differs from onnxruntime's is checked against the
    reference, because the reference has quirks of its own (its Slice does
    not clamp `starts` as the spec says for negative steps)."""
    refdir = os.path.join(work, "reference")
    shutil.rmtree(refdir, ignore_errors=True)
    os.makedirs(refdir)
    def mismatching_output(r):
        return r.split(" ", 2)[1].rstrip(":") if r.startswith("mismatch ") else None

    cases, replaced, deviations = {}, {}, {}
    pending = {i: mismatching_output(r) for i, r in failures.items()}
    while True:
        ids = []
        for i, name in pending.items():
            if name is None or name in replaced.setdefault(i, set()):
                continue  # not a mismatch, or it differs from the reference too
            if i not in cases:
                cases[i] = reference_outputs(os.path.join(work, f"case_{i}"))
            if cases[i] is None:
                continue
            m, feeds, outs, ort_out, ref = cases[i]
            replaced[i].add(name)
            want = [(n, r if n in replaced[i] else o) for n, o, r in zip(outs, ort_out, ref)]
            write_case(os.path.join(refdir, f"case_{i}"), m, feeds, outs, want)
            ids.append(i)
        if not ids:
            return deviations
        again = run_moon(refdir, ids, backend, timeout)
        deviations.update({i: failures[i] for i in ids if again.get(i, "").startswith("ok")})
        pending = {i: mismatching_output(again.get(i, "")) for i in ids}


# --------------------------------------------------------------------- run

def run_moon(workdir, ids, backend, timeout):
    """Runs fuzz/runner over the cases; returns {id: result string}."""
    with open(os.path.join(workdir, "cases.txt"), "w", newline="\n") as f:
        f.write("\n".join(map(str, ids)) + "\n")
    subprocess.run(["moon", "build", "fuzz/runner", "--target", backend, "--release"], cwd=ROOT, capture_output=True)
    results = {}
    pos = 0
    def launch(start, count):
        cmd = ["moon", "run", "fuzz/runner", "--target", backend, "--release", "--", workdir, str(start), str(count)]
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, timeout=timeout, encoding="utf-8", errors="replace")
            out, ok = p.stdout, p.returncode == 0
        except subprocess.TimeoutExpired as e:
            out, ok = (e.stdout.decode("utf-8", "replace") if isinstance(e.stdout, bytes) else e.stdout or ""), False
        got = {}
        for line in out.splitlines():
            if line.startswith("RESULT "):
                _, cid, rest = line.split(" ", 2)
                got[int(cid)] = rest
        return got, ok
    while pos < len(ids):
        got, ok = launch(pos, -1)
        results.update(got)
        while pos < len(ids) and ids[pos] in results:
            pos += 1
        if pos >= len(ids):
            break
        if ok:
            # finished without reporting some cases: should not happen
            for i in ids[pos:]:
                results.setdefault(i, "crash runner exited early")
            break
        # the process died (or hung): run the first unreported case alone
        alone, ok1 = launch(pos, 1)
        if ids[pos] in alone and ok1:
            results[ids[pos]] = alone[ids[pos]]
        else:
            results[ids[pos]] = "crash process died or timed out"
        pos += 1
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--count", type=int, default=200)
    ap.add_argument("--first", type=int, default=0, help="index of the first graph")
    ap.add_argument("--case", type=int, help="replay only this graph")
    ap.add_argument("--backend", default="native", choices=["native", "wasm-gc", "js"])
    ap.add_argument("--workdir", default=os.path.join(CACHE, "fuzz"))
    ap.add_argument("--keep", action="store_true", help="keep the case files")
    ap.add_argument("--report", help="write a JSON report here")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--outputs", help="comma-separated outputs to keep (with --save-regression)")
    ap.add_argument("--save-regression", metavar="NAME", help="save --case as a regression test")
    ap.add_argument("--reason", default="", help="one-line description for --save-regression")
    ap.add_argument("--regenerate-regressions", action="store_true")
    args = ap.parse_args()

    if args.regenerate_regressions:
        entries = read_regressions()
        for name, _, _, _, _ in entries:
            refresh_regression(name)
        write_regression_manifest(entries)
        print(f"{len(entries)} regression graphs written")
        return
    if args.save_regression:
        if args.case is None:
            sys.exit("--save-regression needs --case")
        keep = [o for o in (args.outputs or "").split(",") if o]
        save_regression(args.save_regression, *regression_case(args.seed, args.case, keep))
        entries = [e for e in read_regressions() if e[0] != args.save_regression]
        entries.append((args.save_regression, args.seed, args.case, keep, args.reason))
        with open(REGRESSIONS, "w", encoding="utf-8", newline="\n") as f:
            f.write("# Regression graphs from scripts/fuzz_ops.py: name seed case outputs  # what it caught\n")
            for n, sd, c, k, r in entries:
                f.write(f"{n} {sd} {c} {','.join(k) or '-'}  # {r}\n")
        write_regression_manifest(entries)
        print(f"saved regression {args.save_regression}")
        return

    ids = [args.case] if args.case is not None else list(range(args.first, args.first + args.count))
    work = os.path.join(args.workdir, f"seed{args.seed}")
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    stats = Stats()
    t0 = time.time()
    generated, ort_errors, empty = [], {}, 0
    for i in ids:
        g = generate(args.seed, i, stats)
        if g is None:
            empty += 1
            continue
        model, feeds, outputs = g
        try:
            expected = list(zip(outputs, run_ort(model, feeds, outputs)))
        except Exception as e:  # onnxruntime fails on the complete graph
            ort_errors[i] = str(e).splitlines()[0][:200]
            continue
        write_case(os.path.join(work, f"case_{i}"), model, feeds, outputs, expected)
        generated.append(i)
    gen_s = time.time() - t0
    results = run_moon(work, generated, args.backend, args.timeout)
    failures = {i: r for i, r in sorted(results.items()) if not r.startswith("ok")}
    deviations = third_opinion(work, failures, args.backend, args.timeout) if failures else {}
    for i in deviations:
        results[i] = "ort_deviation " + failures.pop(i)
    # moon_onnx raised an error and onnx.reference cannot run the graph either:
    # only onnxruntime accepts it (usually shapes onnxruntime computes
    # differently from the spec, see README); listed, not counted as a failure
    ref_fail = {i: r for i, r in failures.items() if r.startswith("error") and reference_fails(os.path.join(work, f"case_{i}"))}
    for i in ref_fail:
        results[i] = "reference_fails_too " + failures.pop(i)
        deviations[i] = results[i]
    kinds = Counter(r.split(" ", 1)[0] for r in results.values())
    print(f"seed {args.seed}, graphs {ids[0]}..{ids[-1]}, backend {args.backend}, generated in {gen_s:.0f} s")
    print(f"  compared {len(results)}: " + ", ".join(f"{k} {v}" for k, v in sorted(kinds.items())))
    print(f"  not compared: onnxruntime error on the full graph {len(ort_errors)}, no valid graph {empty}")
    print(f"  candidate nodes discarded while building: invalid (checker / shape inference) {stats.discarded_checker}, "
          f"onnxruntime could not run {stats.discarded_ort}")
    if stats.shape_disagree:
        print("  nodes whose onnxruntime output shape differs from ONNX shape inference (not used): "
              + ", ".join(f"{k} {v}" for k, v in sorted(stats.shape_disagree.items())))
    print("  nodes per operator: " + ", ".join(f"{k} {v}" for k, v in sorted(stats.ops.items())))
    for i, r in failures.items():
        print(f"  FAIL graph {i}: {r[:300]}")
        print(f"       replay: python scripts/fuzz_ops.py --seed {args.seed} --case {i} --keep --backend {args.backend}")
    for i, r in sorted(deviations.items()):
        if r.startswith("reference_fails_too"):
            print(f"  only onnxruntime runs it (moon_onnx and onnx.reference both reject it), graph {i}: {r[20:220]}")
        else:
            print(f"  onnxruntime differs from onnx.reference (moon_onnx agrees with the reference), graph {i}: {r[:200]}")
    for i, e in ort_errors.items():
        print(f"  onnxruntime error, graph {i}: {e}")
    if args.report:
        with open(args.report, "w", encoding="utf-8") as f:
            json.dump({
                "seed": args.seed, "graphs": len(ids), "backend": args.backend, "results": kinds,
                "failures": failures, "ort_deviations": deviations, "ort_errors": ort_errors, "empty": empty,
                "discarded_checker": stats.discarded_checker, "discarded_ort": stats.discarded_ort,
                "shape_disagree": stats.shape_disagree,
                "ops": stats.ops,
            }, f, indent=1)
    if not args.keep:
        for i in generated:
            if i not in failures and i not in deviations:
                shutil.rmtree(os.path.join(work, f"case_{i}"), ignore_errors=True)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
