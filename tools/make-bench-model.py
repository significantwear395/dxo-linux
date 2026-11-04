#!/usr/bin/env python3
"""Write the synthetic denoiser-like CNN used by tools/dml_test.py as ONNX files.

8 conv layers (3x3, 64 channels, ReLU) on a 1x3xHxW image; H and W are free dimensions
("height", "width") so the same file can be benchmarked at any tile size.
    tools/make-bench-model.py OUTDIR      -> OUTDIR/bench-fp32.onnx, OUTDIR/bench-fp16.onnx
Needs numpy + onnx (python-onnx).
"""
import os
import sys

import numpy as np
from onnx import TensorProto, helper, numpy_helper

CH, LAYERS = 64, 8


def build(dtype):
    np_dtype = np.float16 if dtype == TensorProto.FLOAT16 else np.float32
    rng = np.random.default_rng(1234)
    nodes, inits = [], []
    prev, cin = "input", 3
    for i in range(LAYERS):
        cout = 3 if i == LAYERS - 1 else CH
        w = (rng.standard_normal((cout, cin, 3, 3)) * (1.0 / np.sqrt(cin * 9))).astype(np_dtype)
        inits += [numpy_helper.from_array(w, f"w{i}"), numpy_helper.from_array(np.zeros((cout,), np_dtype), f"b{i}")]
        last = i == LAYERS - 1
        out = "output" if last else f"c{i}"
        nodes.append(helper.make_node("Conv", [prev, f"w{i}", f"b{i}"], [out if last else out + "_pre"], pads=[1, 1, 1, 1]))
        if not last:
            nodes.append(helper.make_node("Relu", [out + "_pre"], [out]))
        prev, cin = out, cout
    shape = [1, 3, "height", "width"]
    graph = helper.make_graph(nodes, "denoise_like",
                              [helper.make_tensor_value_info("input", dtype, shape)],
                              [helper.make_tensor_value_info("output", dtype, shape)], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="dxo-linux")
    model.ir_version = 8
    return model.SerializeToString()


out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
for name, dt in (("fp32", TensorProto.FLOAT), ("fp16", TensorProto.FLOAT16)):
    with open(os.path.join(out, f"bench-{name}.onnx"), "wb") as f:
        f.write(build(dt))
print("wrote", out)
