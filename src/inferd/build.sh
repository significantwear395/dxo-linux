#!/usr/bin/env bash
# Build dxo-inferd (native Linux). Needs ONNX Runtime (onnxruntime-cuda for NVIDIA); the
# OpenVINO backends (Intel GPU/NPU) are compiled in when OpenVINO's C headers are installed.
#   ./build.sh [output]
set -euo pipefail
HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
OUT="${1:-$HERE/dxo-inferd}"

ORT_CFLAGS=()
if [ -n "${ORT_INC:-}" ]; then
    ORT_CFLAGS=(-I"$ORT_INC")
elif pkg-config --exists libonnxruntime 2>/dev/null; then
    read -r -a ORT_CFLAGS <<<"$(pkg-config --cflags libonnxruntime)"
else
    for d in /usr/include/onnxruntime /usr/include/onnxruntime/core/session \
             /usr/local/include/onnxruntime /usr/local/include/onnxruntime/core/session; do
        if [ -e "$d/onnxruntime_c_api.h" ]; then
            ORT_CFLAGS=(-I"$d")
            break
        fi
    done
fi
if [ "${#ORT_CFLAGS[@]}" -eq 0 ] && [ ! -e /usr/include/onnxruntime_c_api.h ]; then
    echo "error: onnxruntime_c_api.h not found (install onnxruntime or set ORT_INC=/path/to/include)" >&2
    exit 1
fi

CFLAGS=(-O2 -g -Wall -Wextra -Wno-unused-parameter -std=gnu11 "${ORT_CFLAGS[@]}")
LIBS=(-lonnxruntime -lpthread -ldl)
if [ -e /usr/include/openvino/c/openvino.h ] || [ -e /usr/local/include/openvino/c/openvino.h ]; then
    LIBS+=(-lopenvino_c)
else
    echo "note: OpenVINO C headers not found, building without the gpu/npu backends" >&2
fi
${CC:-cc} "${CFLAGS[@]}" -o "$OUT" "$HERE/inferd.c" "${LIBS[@]}"
echo "built $OUT"
