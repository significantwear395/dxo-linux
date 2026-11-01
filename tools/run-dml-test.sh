#!/usr/bin/env bash
# Verify GPU inference (ONNX Runtime + DirectML -> vkd3d-proton -> Vulkan) inside the
# PhotoLab prefix, independent of PhotoLab itself. Installs an embeddable Windows
# Python + onnxruntime-directml into C:\pytest on first run.
set -euo pipefail
DXO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
export DXO_ROOT
source "$DXO_ROOT/bin/dxo-env.sh"

PY=3.12.10
T="$WINEPREFIX/drive_c/pytest"
DL="${XDG_CACHE_HOME:-$HOME/.cache}/dxo-photolab/downloads/pywin"
if [ ! -x "$T/python/python.exe" ]; then
    mkdir -p "$DL/wheels" "$T/python" "$T/site"
    curl -fsSLo "$DL/py.zip" "https://www.python.org/ftp/python/$PY/python-$PY-embed-amd64.zip"
    python3 -m pip download --only-binary=:all: --platform win_amd64 --python-version 3.12 \
        --implementation cp -d "$DL/wheels" onnxruntime-directml numpy onnx
    (cd "$T/python" && unzip -qo "$DL/py.zip")
    for w in "$DL"/wheels/*.whl; do unzip -qo "$w" -d "$T/site"; done
    printf 'python312.zip\n.\nC:\\pytest\\site\nimport site\n' > "$T/python/python312._pth"
fi
"$WINE" 'C:\pytest\python\python.exe' -I "$("$WINE" winepath -w "$DXO_ROOT/tools/dml_test.py")"
"$WINE" 'C:\pytest\python\python.exe' -I "$("$WINE" winepath -w "$DXO_ROOT/tools/opencl_probe.py")"
