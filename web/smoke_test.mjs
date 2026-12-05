// Node smoke test for the wasm-gc browser build:
//   moon build web/demo --target wasm-gc --release
//   node web/smoke_test.mjs
// Loads mnist-12 through web/moon_onnx.js, classifies examples/digit3.ppm and
// compares every score with onnxruntime's output for the same drawn digit
// (testdata/expected/mnist-12/digit_3.pb), then checks error reporting.
import { readFileSync } from "node:fs";
import { createRuntime, topK } from "./moon_onnx.js";

const wasm = readFileSync("_build/wasm-gc/release/build/web/demo/demo.wasm");
const rt = await createRuntime(wasm);
const model = rt.load(new Uint8Array(readFileSync("testdata/models/mnist-12.onnx")));
console.log("input", model.inputName, model.dtype, model.dims.join("x"));
console.log("operators", model.operators.join(" "));

// testdata/mnist/digit_3.pb is a TensorProto; its float32 payload is the
// last 28*28*4 bytes (raw_data is the final field).
function floatsFromPb(path, count) {
  const b = readFileSync(path);
  const off = b.length - count * 4;
  return new Float32Array(b.buffer.slice(b.byteOffset + off, b.byteOffset + b.length));
}
const x = floatsFromPb("testdata/mnist/digit_3.pb", 28 * 28);
const t0 = performance.now();
const scores = rt.run(model, x, [1, 1, 28, 28]);
const ms = performance.now() - t0;
const expected = floatsFromPb("testdata/expected/mnist-12/digit_3.pb", 10);
let worst = 0;
for (let i = 0; i < 10; i++) {
  const d = Math.abs(scores[i] - expected[i]);
  if (!(d <= 1e-4 + 1e-3 * Math.abs(expected[i]))) {
    throw new Error(`score ${i}: ${scores[i]} vs onnxruntime ${expected[i]}`);
  }
  worst = Math.max(worst, d);
}
const top = topK(scores, 3);
console.log(`top-3 ${top.join(",")} in ${ms.toFixed(1)} ms; max diff vs onnxruntime ${worst}`);
if (top[0] !== topK(expected, 1)[0]) throw new Error("top-1 differs from onnxruntime");

// errors surface as exceptions with the runtime's message
try {
  rt.run(model, x, [1, 1, 27, 28]);
  throw new Error("shape mismatch was not reported");
} catch (e) {
  if (!String(e.message).includes("dimension 2 must be 28")) throw e;
  console.log("error ok:", e.message);
}
try {
  rt.load(new Uint8Array([0xff, 0xff, 0xff, 0x07]));
  throw new Error("garbage model was accepted");
} catch (e) {
  if (!String(e.message).startsWith("decode error")) throw e;
  console.log("error ok:", e.message);
}
console.log("smoke test passed");
