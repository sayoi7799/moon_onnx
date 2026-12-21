"""Generate edge-case models for tests/edge/fixtures_wbtest.mbt.

Small hand-built models (onnx.helper, not passed through the checker so
invalid graphs are possible): unsupported operators/domains/attributes/
dtypes/opsets, structurally invalid graphs, runtime failures and empty
tensors. The expected behaviour (which error, naming which node) is part of
the MoonBit test; for the cases that do run, the expected values are
computed here with onnxruntime.

Run: .cache/venv/Scripts/python scripts/gen_edge_fixtures.py
"""

import base64
import os
import sys

import numpy as np
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, os.path.dirname(__file__))
from common import ROOT, mbt_string, write_generated  # noqa: E402

F = TensorProto.FLOAT
I64 = TensorProto.INT64


def model(nodes, inputs, outputs, inits=(), opset=17, domains=()):
    g = helper.make_graph(nodes, "edge", inputs, outputs, initializer=list(inits))
    ops = [helper.make_opsetid("", opset)] + [helper.make_opsetid(d, 1) for d in domains]
    m = helper.make_model(g, opset_imports=ops, producer_name="moon_onnx edge fixtures")
    m.ir_version = 8
    return m.SerializeToString()


def vi(name, t, shape):
    return helper.make_tensor_value_info(name, t, shape)


def main():
    cases = {}
    x = vi("x", F, [2, 3])
    y = vi("y", F, [2, 3])
    cases["unsupported_op"] = model([helper.make_node("Det", ["x"], ["y"], name="det_node")], [x], [y])
    cases["custom_domain"] = model(
        [helper.make_node("FusedThing", ["x"], ["y"], name="fused", domain="com.example")], [x], [y], domains=["com.example"]
    )
    cases["unknown_attribute"] = model(
        [helper.make_node("Relu", ["x"], ["y"], name="relu_bad", flavour=3)], [x], [y]
    )
    cases["float16_input"] = model([helper.make_node("Relu", ["h"], ["y"], name="r")], [vi("h", TensorProto.FLOAT16, [2])], [vi("y", TensorProto.FLOAT16, [2])])
    cases["opset_too_new"] = model([helper.make_node("Relu", ["x"], ["y"], name="r")], [x], [y], opset=30)
    cases["legacy_version"] = model([helper.make_node("Relu", ["x"], ["y"], name="old_relu")], [x], [y], opset=1)
    cases["bad_auto_pad"] = model(
        [helper.make_node("MaxPool", ["x"], ["y"], name="pool", kernel_shape=[2], auto_pad="WEIRD")], [vi("x", F, [1, 1, 4])], [vi("y", F, None)]
    )
    cases["bn_training"] = model(
        [helper.make_node("BatchNormalization", ["x", "s", "b", "m", "v"], ["y"], name="bn", training_mode=1)],
        [vi("x", F, [1, 2, 2])],
        [vi("y", F, None)],
        inits=[numpy_helper.from_array(np.ones(2, np.float32), n) for n in "sbmv"],
        opset=15,
    )
    cases["undefined_input"] = model([helper.make_node("Relu", ["nowhere"], ["y"], name="lost")], [x], [y])
    cases["cycle"] = model(
        [helper.make_node("Add", ["x", "b"], ["a"], name="n1"), helper.make_node("Relu", ["a"], ["b"], name="n2")],
        [x],
        [vi("a", F, None)],
    )
    cases["duplicate_output"] = model(
        [helper.make_node("Relu", ["x"], ["y"], name="first"), helper.make_node("Neg", ["x"], ["y"], name="second")], [x], [y]
    )
    cases["output_not_produced"] = model([helper.make_node("Relu", ["x"], ["y"], name="r")], [x], [vi("z", F, None)])
    cases["sequence_input"] = model(
        [helper.make_node("Identity", ["s"], ["y"], name="id")],
        [helper.make_tensor_sequence_value_info("s", F, [2])],
        [helper.make_tensor_sequence_value_info("y", F, [2])],
    )
    # runtime failures
    cases["reshape_runtime"] = model(
        [helper.make_node("Reshape", ["x", "shape"], ["y"], name="reshape_bad")],
        [vi("x", F, ["N", 3]), vi("shape", I64, [2])],
        [vi("y", F, None)],
    )
    cases["gather_out_of_range"] = model(
        [helper.make_node("Gather", ["x", "idx"], ["y"], name="gather_bad", axis=0)],
        [vi("x", F, [2, 3]), vi("idx", I64, [1])],
        [vi("y", F, None)],
    )
    cases["int_div_zero"] = model(
        [helper.make_node("Div", ["a", "b"], ["c"], name="div0")],
        [vi("a", TensorProto.INT32, [2]), vi("b", TensorProto.INT32, [2])],
        [vi("c", TensorProto.INT32, [2])],
    )
    # symbolic dims shared by two inputs
    cases["symbolic_pair"] = model(
        [helper.make_node("Add", ["p", "q"], ["r"], name="add")],
        [vi("p", F, ["N", 3]), vi("q", F, ["N", 3])],
        [vi("r", F, ["N", 3])],
    )
    # empty tensors flowing through several ops
    empty_graph = model(
        [
            helper.make_node("Add", ["e", "e"], ["s"], name="add_empty"),
            helper.make_node("Relu", ["s"], ["r"], name="relu_empty"),
            helper.make_node("ReduceSum", ["r", "axes"], ["sum"], name="sum_empty", keepdims=0),
            helper.make_node("Transpose", ["r"], ["t"], name="transpose_empty"),
        ],
        [vi("e", F, [0, 3])],
        [vi("sum", F, None), vi("t", F, None)],
        inits=[numpy_helper.from_array(np.array([0], np.int64), "axes")],
    )
    cases["empty_tensors"] = empty_graph
    sess = ort.InferenceSession(empty_graph, providers=["CPUExecutionProvider"])
    s, t = sess.run(None, {"e": np.zeros((0, 3), np.float32)})
    empty_expect = (list(s.shape), [float(v) for v in s.tolist()], list(t.shape))

    # Conv + BatchNormalization folding (graph/fuse.mbt). Weights, inputs and
    # BN parameters are small dyadic numbers and var + epsilon is an exact
    # square, so every result is exact in float32 and independent of the
    # summation order: the regenerated values are byte-identical on any CPU,
    # yet a wrong folding formula still shows up. onnxruntime runs with graph
    # optimizations disabled, i.e. the unfused reference semantics.
    rng = np.random.default_rng(7)

    def dy(shape, lo, hi, denom):
        return (rng.integers(lo, hi + 1, size=shape) / denom).astype(np.float32)

    def bn_params(prefix, m, var_choices, eps):
        scale = dy([m], -4, 4, 2)
        shift = dy([m], -8, 8, 4)
        mean = dy([m], -8, 8, 4)
        var = (np.array(rng.choice(var_choices, size=m), np.float32) - np.float32(eps)).astype(np.float32)
        return [
            numpy_helper.from_array(scale, prefix + "_scale"),
            numpy_helper.from_array(shift, prefix + "_shift"),
            numpy_helper.from_array(mean, prefix + "_mean"),
            numpy_helper.from_array(var, prefix + "_var"),
        ]

    def bn_inputs(src, prefix, out, name, **kw):
        return helper.make_node(
            "BatchNormalization",
            [src, prefix + "_scale", prefix + "_shift", prefix + "_mean", prefix + "_var"],
            [out],
            name=name,
            **kw,
        )

    fusion_inputs = {}
    fusion_expected = {}

    def fusion_case(key, nodes, x_shape, outputs, inits, opset=17):
        m = model(nodes, [vi("x", F, x_shape)], [vi(o, F, None) for o in outputs], inits=inits, opset=opset)
        cases[key] = m
        xv = dy(x_shape, -4, 4, 2)
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess = ort.InferenceSession(m, so, providers=["CPUExecutionProvider"])
        res = sess.run(outputs, {"x": xv})
        fusion_inputs[key] = (list(x_shape), [float(v) for v in xv.ravel()])
        fusion_expected[key] = [(o, list(r.shape), [float(v) for v in r.ravel()]) for o, r in zip(outputs, res)]

    # grouped 3x3 conv with bias, epsilon 0.75 (var + eps in {0.25, 1, 4})
    fusion_case(
        "fuse_conv_bn",
        [
            helper.make_node("Conv", ["x", "w", "cb"], ["c"], name="conv", group=2, pads=[1, 1, 1, 1]),
            bn_inputs("c", "bn", "y", "bn", epsilon=0.75),
        ],
        [2, 4, 5, 5],
        ["y"],
        [numpy_helper.from_array(dy([6, 2, 3, 3], -3, 3, 4), "w"), numpy_helper.from_array(dy([6], -4, 4, 4), "cb")]
        + bn_params("bn", 6, [0.25, 1.0, 4.0], 0.75),
    )
    # opset 7 (BatchNormalization-7 with spatial=1), no conv bias, stride 2, then Relu
    fusion_case(
        "fuse_conv_bn_opset7",
        [
            helper.make_node("Conv", ["x", "w"], ["c"], name="conv", strides=[2, 2]),
            bn_inputs("c", "bn", "b", "bn", epsilon=0.0, spatial=1),
            helper.make_node("Relu", ["b"], ["y"], name="relu"),
        ],
        [1, 3, 7, 7],
        ["y"],
        [numpy_helper.from_array(dy([4, 3, 3, 3], -3, 3, 4), "w")] + bn_params("bn", 4, [0.25, 1.0, 16.0], 0.0),
        opset=7,
    )
    # the conv output is also read by Add: must not be folded
    fusion_case(
        "nofuse_conv_read_twice",
        [
            helper.make_node("Conv", ["x", "w"], ["c"], name="conv"),
            bn_inputs("c", "bn", "b", "bn", epsilon=0.0),
            helper.make_node("Add", ["c", "b"], ["y"], name="add"),
        ],
        [1, 2, 4, 4],
        ["y"],
        [numpy_helper.from_array(dy([3, 2, 1, 1], -3, 3, 4), "w")] + bn_params("bn", 3, [1.0, 4.0], 0.0),
    )
    # the conv output is a graph output: must not be folded
    fusion_case(
        "nofuse_conv_is_output",
        [
            helper.make_node("Conv", ["x", "w"], ["c"], name="conv"),
            bn_inputs("c", "bn", "y", "bn", epsilon=0.0),
        ],
        [1, 2, 4, 4],
        ["c", "y"],
        [numpy_helper.from_array(dy([3, 2, 1, 1], -3, 3, 4), "w")] + bn_params("bn", 3, [1.0, 4.0], 0.0),
    )
    # two convs share one weight; only the first is followed by BN, so the
    # second must still see the original weight
    fusion_case(
        "fuse_shared_weight",
        [
            helper.make_node("Conv", ["x", "w"], ["c1"], name="conv1", pads=[1, 1, 1, 1]),
            bn_inputs("c1", "bn", "y1", "bn", epsilon=0.0),
            helper.make_node("Conv", ["x", "w"], ["y2"], name="conv2", pads=[1, 1, 1, 1]),
        ],
        [1, 2, 4, 4],
        ["y1", "y2"],
        [numpy_helper.from_array(dy([3, 2, 3, 3], -3, 3, 4), "w")] + bn_params("bn", 3, [0.25, 4.0], 0.0),
    )
    # training-mode BatchNormalization after a Conv is still rejected
    cases["conv_bn_training"] = model(
        [
            helper.make_node("Conv", ["x", "w"], ["c"], name="conv"),
            bn_inputs("c", "bn", "y", "bn_train", training_mode=1),
        ],
        [vi("x", F, [1, 2, 4, 4])],
        [vi("y", F, None)],
        inits=[numpy_helper.from_array(dy([3, 2, 1, 1], -3, 3, 4), "w")] + bn_params("bn", 3, [1.0], 0.0),
    )

    # Erf accuracy over its whole range, including the tails and special
    # values. Expected values: Python's math.erf (double) rounded to float32.
    import math
    erf_x = [float(np.float32(v)) for v in np.linspace(-7.0, 7.0, 141)]
    erf_x += [0.0, -0.0, 1e-30, -1e-30, 3.4999, 3.5, 3.5001, 5.9999, 6.0, 6.0001, float("inf"), float("-inf"), float("nan")]
    erf_x = [float(np.float32(v)) for v in erf_x]
    erf_y = [float(np.float32(math.erf(v))) if not math.isnan(v) else float("nan") for v in erf_x]
    cases["erf_grid"] = model(
        [helper.make_node("Erf", ["x"], ["y"], name="erf")], [vi("x", F, [len(erf_x)])], [vi("y", F, [len(erf_x)])]
    )

    body = ["///|\nlet edge_models : Map[String, String] = {\n"]
    for k, v in cases.items():
        body.append(f"  {mbt_string(k)}: {mbt_string(base64.b64encode(v).decode())},\n")
    body.append("}\n\n")
    sh, vals, tsh = empty_expect
    body.append(
        "///|\n/// onnxruntime result for empty_tensors: (sum shape, sum values, transpose shape)\n"
        f"let empty_expected : (Array[Int], Array[Double], Array[Int]) = ({sh}, {vals}, {tsh})\n"
    )
    body.append(
        "\n///|\n/// Input x of each Conv + BatchNormalization fixture: (shape, values)\n"
        "let fusion_inputs : Map[String, (Array[Int], Array[Double])] = {\n"
    )
    for k, (sh_, v_) in fusion_inputs.items():
        body.append(f"  {mbt_string(k)}: ({sh_}, {v_}),\n")
    body.append("}\n")
    body.append(
        "\n///|\n/// onnxruntime outputs of each fixture: (name, shape, values)\n"
        "let fusion_expected : Map[String, Array[(String, Array[Int], Array[Double])]] = {\n"
    )
    for k, outs in fusion_expected.items():
        items = ", ".join(f"({mbt_string(o)}, {sh_}, {v_})" for o, sh_, v_ in outs)
        body.append(f"  {mbt_string(k)}: [{items}],\n")
    body.append("}\n")
    def mbt_double(v):
        if math.isnan(v):
            return "@double.not_a_number"
        if math.isinf(v):
            return "@double.infinity" if v > 0 else "@double.neg_infinity"
        return repr(v)

    body.append(
        "\n///|\n/// Erf inputs and math.erf results rounded to float32\n"
        "let erf_grid : (Array[Double], Array[Double]) = (\n"
        f"  [{', '.join(mbt_double(v) for v in erf_x)}],\n"
        f"  [{', '.join(mbt_double(v) for v in erf_y)}],\n)\n"
    )
    write_generated(
        os.path.join(ROOT, "tests", "edge", "fixtures_wbtest.mbt"),
        "scripts/gen_edge_fixtures.py",
        "hand-built models (onnx.helper); expected values from onnxruntime 1.31.1",
        ".cache/venv/Scripts/python scripts/gen_edge_fixtures.py",
        "".join(body),
    )
    print("empty_tensors via onnxruntime:", empty_expect)


if __name__ == "__main__":
    main()
