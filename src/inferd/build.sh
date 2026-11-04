#!/usr/bin/env bash
# Build dxo-inferd (native Linux). Needs ONNX Runtime (onnxruntime-cuda for NVIDIA); the
# OpenVINO backends (Intel GPU/NPU) are compiled in when OpenVINO's C headers are installed.
#   ./build.sh [output]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
OUT="${1:-$HERE/dxo-inferd}"
CFLAGS=(-O2 -g -Wall -Wextra -Wno-unused-parameter -std=gnu11 -I/usr/include/onnxruntime)
LIBS=(-lonnxruntime -lpthread -ldl)
if [ -e /usr/include/openvino/c/openvino.h ]; then LIBS+=(-lopenvino_c); else
    echo "note: OpenVINO C headers not found, building without the gpu/npu backends" >&2; fi
${CC:-cc} "${CFLAGS[@]}" -o "$OUT" "$HERE/inferd.c" "${LIBS[@]}"
echo "built $OUT"
