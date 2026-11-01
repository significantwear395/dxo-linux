"""DirectML-on-vkd3d-proton smoke test.

Builds a small CNN (similar in shape to a denoising network), runs it on the
CPU execution provider and on the DirectML execution provider, and compares
results and timings. Run inside the PhotoLab Wine prefix with Windows Python
and the onnxruntime-directml wheel (see tools/run-dml-test.sh).
"""
import sys
import time

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort

H = W = 1024
CH = 64
LAYERS = 8


def build_model(dtype):
    np_dtype = np.float16 if dtype == TensorProto.FLOAT16 else np.float32
    rng = np.random.default_rng(1234)
    nodes, inits = [], []
    prev, cin = "input", 3
    for i in range(LAYERS):
        cout = 3 if i == LAYERS - 1 else CH
        w = (rng.standard_normal((cout, cin, 3, 3)) * (1.0 / np.sqrt(cin * 9))).astype(np_dtype)
        b = np.zeros((cout,), dtype=np_dtype)
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(b, f"b{i}")]
        out = "output" if i == LAYERS - 1 else f"c{i}"
        nodes.append(helper.make_node("Conv", [prev, f"w{i}", f"b{i}"], [out if i == LAYERS - 1 else out + "_pre"], pads=[1, 1, 1, 1]))
        if i != LAYERS - 1:
            nodes.append(helper.make_node("Relu", [out + "_pre"], [out]))
        prev, cin = out, cout
    graph = helper.make_graph(
        nodes, "denoise_like",
        [helper.make_tensor_value_info("input", dtype, [1, 3, H, W])],
        [helper.make_tensor_value_info("output", dtype, [1, 3, H, W])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    return model.SerializeToString(), np_dtype


def run(model_bytes, providers, x, iters=3):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model_bytes, so, providers=providers)
    used = sess.get_providers()
    sess.run(None, {"input": x})  # warm-up (shader compilation)
    t0 = time.perf_counter()
    for _ in range(iters):
        y = sess.run(None, {"input": x})[0]
    dt = (time.perf_counter() - t0) / iters
    return y, dt, used


def main():
    print("onnxruntime", ort.__version__, "available providers:", ort.get_available_providers())
    ok = True
    for name, dt in (("fp32", TensorProto.FLOAT), ("fp16", TensorProto.FLOAT16)):
        model, np_dtype = build_model(dt)
        x = np.random.default_rng(7).random((1, 3, H, W)).astype(np_dtype)
        y_cpu, t_cpu, _ = run(model, ["CPUExecutionProvider"], x, iters=1)
        y_dml, t_dml, used = run(model, [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"], x)
        diff = float(np.max(np.abs(y_cpu.astype(np.float32) - y_dml.astype(np.float32))))
        scale = float(np.max(np.abs(y_cpu.astype(np.float32)))) or 1.0
        rel = diff / scale
        good = used[0] == "DmlExecutionProvider" and np.isfinite(y_dml).all() and rel < (2e-2 if name == "fp16" else 1e-3)
        ok &= bool(good)
        print(f"[{name}] providers={used} CPU={t_cpu*1000:.0f} ms  DML={t_dml*1000:.0f} ms  "
              f"speedup={t_cpu/t_dml:.1f}x  max|diff|={diff:.3g} (rel {rel:.3g})  -> {'PASS' if good else 'FAIL'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
