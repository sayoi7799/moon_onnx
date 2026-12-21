// Load-time graph rewrites.

///|
/// Folds every BatchNormalization that directly follows a Conv into that
/// Conv's weights and bias:
///
///   a[c]  = scale[c] / sqrt(var[c] + epsilon)
///   W'[c] = W[c] * a[c]
///   B'[c] = B[c] * a[c] + (bias[c] - mean[c] * a[c])
///
/// computed in Double and rounded to Float once. The fused graph is
/// mathematically the same; the last bits can differ from running the two
/// nodes separately (one rounding instead of two).
///
/// A pair is fused only when nothing else could observe the difference or
/// lose an error:
/// - the Conv output is read by the BatchNormalization alone and is not a
///   graph output;
/// - W, the optional Conv bias and all four BatchNormalization parameters
///   are float32 initializers of the right size;
/// - the BatchNormalization is in inference form (opset >= 7, one output,
///   spatial = 1, training_mode = 0) with only the attributes epsilon,
///   momentum, spatial and training_mode.
/// Anything else is left alone, so unsupported or invalid nodes are still
/// rejected by their own checks.
///
/// Returns the rewritten node list, for each node its index in the original
/// list (for error labels), and the versioned labels of the removed
/// BatchNormalization nodes (so `Model::operators` still lists them). New
/// weight tensors are registered with `add_constant` under fresh names.
fn fuse_conv_batchnorm(
  nodes : Array[@proto.NodeProto],
  opset : Int32,
  graph_outputs : Array[String],
  constant : (String) -> @tensor.Tensor?,
  name_taken : (String) -> Bool,
  add_constant : (String, @tensor.Tensor) -> Unit,
) -> (Array[@proto.NodeProto], Array[Int32], Array[String]) {
  let readers : Map[String, Int32] = Map([])
  let producer : Map[String, Int32] = Map([])
  for i, n in nodes {
    for s in n.inputs {
      if s != "" {
        readers[s] = readers.get(s).unwrap_or(0) + 1
      }
    }
    for o in n.outputs {
      if o != "" {
        producer[o] = i
      }
    }
  }
  for o in graph_outputs {
    readers[o] = readers.get(o).unwrap_or(0) + 1
  }
  let replaced : Map[Int32, @proto.NodeProto] = Map([])
  let removed : Map[Int32, Bool] = Map([])
  let folded_labels = []
  let fresh = fn(base : String) {
    let mut name = base
    let mut k = 1
    while name_taken(name) || producer.contains(name) {
      name = "\{base}_\{k}"
      k += 1
    }
    name
  }
  for bi, bn in nodes {
    guard bn.op_type == "BatchNormalization" &&
      is_default_domain(bn.domain) &&
      bn.inputs.length() == 5 &&
      bn.outputs.length() == 1 &&
      bn.outputs[0] != "" else {
      continue
    }
    guard producer.get(bn.inputs[0]) is Some(ci) else { continue }
    let conv = nodes[ci]
    guard conv.op_type == "Conv" &&
      is_default_domain(conv.domain) &&
      conv.outputs.length() == 1 &&
      readers.get(conv.outputs[0]) == Some(1) &&
      !replaced.contains(ci) else {
      continue
    }
    guard batchnorm_epsilon(bn, opset) is Some((eps, since)) else { continue }
    guard conv.inputs.length() >= 2 &&
      float_initializer(constant, conv.inputs[1]) is Some(w) else {
      continue
    }
    let ws = w.shape()
    guard ws.length() >= 3 && ws[0] > 0 else { continue }
    let m = ws[0]
    let conv_bias : FixedArray[Float]? = if conv.inputs.length() >= 3 &&
      conv.inputs[2] != "" {
      match float_initializer(constant, conv.inputs[2]) {
        Some(t) if t.size() == m => Some(data_f32(t))
        _ => continue
      }
    } else {
      None
    }
    let params = []
    for k in 1..<5 {
      match float_initializer(constant, bn.inputs[k]) {
        Some(t) if t.size() == m => params.push(data_f32(t))
        _ => break
      }
    }
    guard params.length() == 4 else { continue }
    let (scale, shift, mean, var_) = (
      params[0],
      params[1],
      params[2],
      params[3],
    )
    let wv = data_f32(w)
    let per = wv.length() / m
    let w2 = FixedArray::make(wv.length(), (0.0 : Float))
    let b2 = FixedArray::make(m, (0.0 : Float))
    for c in 0..<m {
      let a = scale[c].to_double() / (var_[c].to_double() + eps).sqrt()
      let b = shift[c].to_double() - mean[c].to_double() * a
      for j in (c * per)..<((c + 1) * per) {
        w2[j] = Float::from_double(wv[j].to_double() * a)
      }
      let b0 = match conv_bias {
        Some(cb) => cb[c].to_double()
        None => 0.0
      }
      b2[c] = Float::from_double(b0 * a + b)
    }
    let w_name = fresh("\{conv.inputs[1]}__bn_folded")
    let w_t = @tensor.Tensor::new(ws, F32(w2)) catch { _ => continue }
    add_constant(w_name, w_t)
    let b_name = fresh("\{bn.outputs[0]}__bias_folded")
    let b_t = @tensor.Tensor::new([m], F32(b2)) catch { _ => continue }
    add_constant(b_name, b_t)
    replaced[ci] = {
      inputs: [conv.inputs[0], w_name, b_name],
      outputs: [bn.outputs[0]],
      name: conv.name,
      op_type: "Conv",
      domain: conv.domain,
      attributes: conv.attributes,
    }
    removed[bi] = true
    folded_labels.push("BatchNormalization-\{since}")
  }
  let out = []
  let orig = []
  for i, n in nodes {
    if removed.contains(i) {
      continue
    }
    out.push(replaced.get(i).unwrap_or(n))
    orig.push(i)
  }
  (out, orig, folded_labels)
}

///|
fn is_default_domain(d : String) -> Bool {
  d == "" || d == "ai.onnx"
}

///|
/// Epsilon and resolved version of an inference-mode BatchNormalization that
/// is safe to fold, or None when the node must keep its own checks.
fn batchnorm_epsilon(bn : @proto.NodeProto, opset : Int32) -> (Double, Int32)? {
  let since = @ops.resolve_version("BatchNormalization", opset) catch {
    _ => return None
  }
  if since < 7 {
    return None
  }
  let attrs = @ops.Attrs::from_proto(bn.attributes) catch { _ => return None }
  for name in attrs.names() {
    match name {
      "epsilon" | "momentum" => ()
      "spatial" if since < 9 => ()
      "training_mode" if since >= 14 => ()
      _ => return None
    }
  }
  let ok = try
    attrs.flag("spatial", true) && !attrs.flag("training_mode", false)
  catch {
    _ => false
  }
  if !ok {
    return None
  }
  try {
    ignore(attrs.float("momentum", 0.9))
    Some((attrs.float("epsilon", 1.0e-5).to_double(), since))
  } catch {
    _ => None
  }
}

///|
/// A float32 initializer by name.
fn float_initializer(
  constant : (String) -> @tensor.Tensor?,
  name : String,
) -> @tensor.Tensor? {
  match constant(name) {
    Some(t) if t.dtype() == F32 => Some(t)
    _ => None
  }
}

///|
fn data_f32(t : @tensor.Tensor) -> FixedArray[Float] {
  match t.data() {
    F32(a) => a
    _ => []
  }
}
