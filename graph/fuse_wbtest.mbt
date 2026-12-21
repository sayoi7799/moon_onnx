///|
fn attr(name : String, f? : Float, i? : Int64) -> @proto.AttributeProto {
  {
    name,
    ref_attr_name: "",
    attr_type: if f is Some(_) {
      1
    } else {
      2
    },
    f,
    i,
    s: None,
    t: None,
    g: None,
    floats: [],
    ints: [],
    strings: [],
    tensors: [],
    graphs: [],
    sparse_tensor_count: 0,
    type_proto_count: 0,
  }
}

///|
fn node(
  op : String,
  inputs : Array[String],
  outputs : Array[String],
  attributes~ : Array[@proto.AttributeProto] = [],
) -> @proto.NodeProto {
  { inputs, outputs, name: "", op_type: op, domain: "", attributes, }
}

///|
/// Runs the pass over `nodes` with float32 initializers for every name in
/// `consts` (each of length `m`, W of shape [m, 1, 1, 1]) and returns the
/// op types left plus the number of constants added.
fn fuse_ops(
  nodes : Array[@proto.NodeProto],
  outputs : Array[String],
  consts : Array[String],
  opset~ : Int32 = 17,
  m~ : Int32 = 2,
) -> (Array[String], Int32) raise {
  let table : Map[String, @tensor.Tensor] = Map([])
  for c in consts {
    let shape : Array[Int32] = if c == "w" { [m, 1, 1, 1] } else { [m] }
    table[c] = @tensor.Tensor::f32(shape, Array::make(m, (1.0 : Float)))
  }
  let added = []
  let (out, orig, folded) = fuse_conv_batchnorm(
    nodes,
    opset,
    outputs,
    fn(n) { table.get(n) },
    fn(n) { table.contains(n) },
    fn(n, _) { added.push(n) },
  )
  assert_eq(out.length(), orig.length())
  assert_eq(folded.length(), nodes.length() - out.length())
  (out.map(fn(n) { n.op_type }), added.length())
}

///|
let bn_params : Array[String] = ["s", "b", "mean", "var"]

///|
fn bn(
  src : String,
  out : String,
  attributes~ : Array[@proto.AttributeProto] = [],
) -> @proto.NodeProto {
  node("BatchNormalization", [src, "s", "b", "mean", "var"], [out], attributes~)
}

///|
test "Conv followed by BatchNormalization is folded" {
  let all = ["w", "cb", ..bn_params]
  let (ops, added) = fuse_ops(
    [
      node("Conv", ["x", "w", "cb"], ["c"]),
      bn("c", "y"),
      node("Relu", ["y"], ["z"]),
    ],
    ["z"],
    all,
  )
  assert_eq(ops, ["Conv", "Relu"])
  assert_eq(added, 2)
  // opset 7 with spatial = 1, no conv bias
  let (ops, _) = fuse_ops(
    [
      node("Conv", ["x", "w"], ["c"]),
      bn("c", "y", attributes=[attr("spatial", i=1L), attr("epsilon", f=0.5)]),
    ],
    ["y"],
    ["w", ..bn_params],
    opset=7,
  )
  assert_eq(ops, ["Conv"])
}

///|
test "Conv + BatchNormalization is left alone when folding is not safe" {
  let all = ["w", ..bn_params]
  let keep = ["Conv", "BatchNormalization"]
  // conv output read twice
  let (ops, _) = fuse_ops(
    [
      node("Conv", ["x", "w"], ["c"]),
      bn("c", "y"),
      node("Add", ["c", "y"], ["z"]),
    ],
    ["z"],
    all,
  )
  assert_eq(ops, [..keep, "Add"])
  // conv output is a graph output
  assert_eq(
    fuse_ops([node("Conv", ["x", "w"], ["c"]), bn("c", "y")], ["c", "y"], all).0,
    keep,
  )
  // training mode, spatial = 0, unknown attribute
  for a in [attr("training_mode", i=1L), attr("flavour", i=1L)] {
    assert_eq(
      fuse_ops(
        [node("Conv", ["x", "w"], ["c"]), bn("c", "y", attributes=[a])],
        ["y"],
        all,
      ).0,
      keep,
    )
  }
  assert_eq(
    fuse_ops(
      [
        node("Conv", ["x", "w"], ["c"]),
        bn("c", "y", attributes=[attr("spatial", i=0L)]),
      ],
      ["y"],
      all,
      opset=7,
    ).0,
    keep,
  )
  // BatchNormalization before opset 7 (is_test semantics)
  assert_eq(
    fuse_ops(
      [node("Conv", ["x", "w"], ["c"]), bn("c", "y")],
      ["y"],
      all,
      opset=6,
    ).0,
    keep,
  )
  // a parameter that is not an initializer (here: missing "var")
  assert_eq(
    fuse_ops([node("Conv", ["x", "w"], ["c"]), bn("c", "y")], ["y"], [
      "w", "s", "b", "mean",
    ]).0,
    keep,
  )
  // weight that is not an initializer
  assert_eq(
    fuse_ops([node("Conv", ["x", "w"], ["c"]), bn("c", "y")], ["y"], bn_params).0,
    keep,
  )
  // running-statistics outputs present
  assert_eq(
    fuse_ops(
      [
        node("Conv", ["x", "w"], ["c"]),
        node("BatchNormalization", ["c", "s", "b", "mean", "var"], ["y", "rm"]),
      ],
      ["y"],
      all,
    ).0,
    keep,
  )
}
