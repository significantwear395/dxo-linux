# Shared environment for running DxO PhotoLab 8 / FilmPack 7 / PureRAW 4 under Wine.
# Sourced by bin/photolab, bin/filmpack, bin/pureraw and setup.sh. Override any variable
# before calling (e.g. DXO_PREFIX=/elsewhere bin/photolab).

if [ -z "${DXO_ROOT:-}" ]; then
    if [ -n "${BASH_VERSION:-}" ]; then
        _dxo_src="${BASH_SOURCE[0]}"
    elif [ -n "${ZSH_VERSION:-}" ]; then
        eval '_dxo_src="${(%):-%x}"'
    fi
    if [ -z "${_dxo_src:-}" ] || [ ! -f "$_dxo_src" ]; then
        echo "dxo-env.sh: cannot locate myself; set DXO_ROOT" >&2
        return 1 2>/dev/null || exit 1
    fi
    DXO_ROOT="$(cd "$(dirname "$_dxo_src")/.." && pwd)"
    unset _dxo_src
fi

export WINEPREFIX="${DXO_PREFIX:-$DXO_ROOT/prefix}"
export WINEARCH=win64
# Wine binary to use (system wine-staging by default).
export WINE="${WINE:-wine}"

# Quiet logs by default; set DXO_DEBUG=1 for DXVK / vkd3d-proton / Wine errors.
if [ "${DXO_DEBUG:-0}" = "1" ]; then
    export WINEDEBUG="${WINEDEBUG:-err+all,fixme-all}"
    export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-info}"
    export VKD3D_DEBUG="${VKD3D_DEBUG:-warn}"
    export DXVK_LOG_PATH="${DXVK_LOG_PATH:-${XDG_CACHE_HOME:-$HOME/.cache}/dxo-photolab/logs}"
    mkdir -p "$DXVK_LOG_PATH"
else
    export WINEDEBUG="${WINEDEBUG:--all}"
    export DXVK_LOG_LEVEL="${DXVK_LOG_LEVEL:-none}"
    export DXVK_LOG_PATH="${DXVK_LOG_PATH:-none}"
    export VKD3D_DEBUG="${VKD3D_DEBUG:-none}"
    export VKD3D_SHADER_DEBUG="${VKD3D_SHADER_DEBUG:-none}"
fi

# Keep GPU shader caches out of the program directory.
DXO_CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/dxo-photolab"
mkdir -p "$DXO_CACHE/vkd3d" "$DXO_CACHE/dxvk"
export VKD3D_SHADER_CACHE_PATH="${VKD3D_SHADER_CACHE_PATH:-$DXO_CACHE/vkd3d}"
export DXVK_STATE_CACHE_PATH="${DXVK_STATE_CACHE_PATH:-$DXO_CACHE/dxvk}"

# FilmPack's QtWebEngine (Chromium) pages (DxO Hub) stay blank under Wine with the
# sandbox / GPU process enabled. Wine passes this Unix env var through to the app.
export QTWEBENGINE_CHROMIUM_FLAGS="${QTWEBENGINE_CHROMIUM_FLAGS:---no-sandbox --disable-gpu}"

# GPU selection. PhotoLab picks GPUs on its own (its D3D12 engine and DeepPRIME chose the
# Intel iGPU over an NVIDIA dGPU), so restrict what DXVK (D3D9/D3D11/DXGI) and vkd3d-proton
# (D3D12, i.e. the engine and DeepPRIME via DirectML) expose instead:
#   DXO_GPU=auto (default)  NVIDIA if its driver and Vulkan ICD are present, else all GPUs
#   DXO_GPU=nvidia|intel|amd|<device name substring>|all
# An explicit DXVK_FILTER_DEVICE_NAME / VKD3D_FILTER_DEVICE_NAME still wins.
_dxo_gpu="${DXO_GPU:-auto}"
if [ "$_dxo_gpu" = auto ]; then
    _dxo_gpu=all
    if [ -n "$(ls -A /proc/driver/nvidia/gpus 2>/dev/null)" ] &&
       { compgen -G '/usr/share/vulkan/icd.d/nvidia_icd*.json' >/dev/null ||
         compgen -G '/etc/vulkan/icd.d/nvidia_icd*.json' >/dev/null; }; then
        _dxo_gpu=nvidia
    fi
fi
case "$_dxo_gpu" in
    nvidia) _dxo_gpu=NVIDIA ;;
    intel)  _dxo_gpu=Intel ;;
    amd)    _dxo_gpu=AMD ;;
esac
if [ "$_dxo_gpu" != all ]; then
    export DXVK_FILTER_DEVICE_NAME="${DXVK_FILTER_DEVICE_NAME:-$_dxo_gpu}"
    export VKD3D_FILTER_DEVICE_NAME="${VKD3D_FILTER_DEVICE_NAME:-$_dxo_gpu}"
fi
unset _dxo_gpu

# WPF draws popups/menus as layered windows: it renders them with D3D9 and copies the pixels
# out via GDI, without ever presenting the swap chain it created for them. DXVK would still
# create a Vulkan surface for that window, and Wine's (never presented, black) Vulkan child
# window then covers the popup. Create surfaces only on the first real Present instead.
export DXVK_CONFIG="${DXVK_CONFIG:+$DXVK_CONFIG; }d3d9.deferSurfaceCreation = True"

# Don't let Wine generate extra menu entries / desktop icons when DxO updates itself.
export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+$WINEDLLOVERRIDES;}winemenubuilder.exe=d"

DXO_PL_DIR="${DXO_PL_DIR:-$WINEPREFIX/drive_c/Program Files/DxO/DxO PhotoLab 8}"
DXO_FP_DIR="${DXO_FP_DIR:-$WINEPREFIX/drive_c/Program Files/DxO/DxO FilmPack 7}"
DXO_PR_DIR="${DXO_PR_DIR:-$WINEPREFIX/drive_c/Program Files/DxO/DxO PureRAW 4}"

# Display server. On a Wayland session Wine uses its native Wayland driver (winewayland.drv)
# instead of X11 via Xwayland; DXO_WAYLAND=0 keeps X11. Wine picks Wayland when DISPLAY is unset,
# so the launchers hide DISPLAY from every Wine process (xrdb below still reads the X11 DPI).
# Call this before the first Wine command: the first Wine process decides the display driver
# for the whole Wine session.
dxo_select_display() {
    DXO_X11_DISPLAY="${DXO_X11_DISPLAY:-${DISPLAY:-}}"
    if [ "${DXO_WAYLAND:-1}" != 0 ] && [ -n "${WAYLAND_DISPLAY:-}" ]; then
        unset DISPLAY
    fi
}

# Match Wine's DPI to the desktop. X11 (Xwayland): the X11 DPI (GNOME/KDE publish it as Xft.dpi; with
# Xwayland native scaling at 200% this is 192). Wayland: 96 x the primary monitor's scale (GNOME:
# Mutter's DisplayConfig; else Xft.dpi). Wine's Wayland driver renders DPI-aware windows at this DPI
# and scales them by monitor scale x 96 / DPI, so the primary monitor gets them 1:1 (sharp), also with
# fractional scaling. Without this the UI is half-size on HiDPI screens. DXO_DPI=<n> forces a
# value, DXO_DPI=off leaves the prefix alone.
dxo_wayland_dpi() {
    python3 -I - 2>/dev/null <<'PY'
from gi.repository import Gio
bus = Gio.bus_get_sync(Gio.BusType.SESSION)
state = bus.call_sync('org.gnome.Mutter.DisplayConfig', '/org/gnome/Mutter/DisplayConfig', 'org.gnome.Mutter.DisplayConfig',
                      'GetCurrentState', None, None, Gio.DBusCallFlags.NONE, 2000, None).unpack()
scales = [lm[2] for lm in state[2] if lm[4]] or [lm[2] for lm in state[2]]
print(round(96 * scales[0]))
PY
}

dxo_sync_dpi() {
    local dpi="${DXO_DPI:-auto}" stamp="$WINEPREFIX/.dxo-dpi"
    [ "$dpi" = "off" ] && return 0
    if [ "$dpi" = "auto" ]; then
        dpi=
        [ -z "${DISPLAY:-}" ] && [ -n "${WAYLAND_DISPLAY:-}" ] && dpi="$(dxo_wayland_dpi)"
        [ -n "$dpi" ] || dpi="$(DISPLAY="${DXO_X11_DISPLAY:-${DISPLAY:-}}" xrdb -query 2>/dev/null | awk '/^Xft\.dpi:/ {printf "%d", $2; exit}')"
        [ -n "$dpi" ] || return 0
    fi
    [ "$(cat "$stamp" 2>/dev/null)" = "$dpi" ] && return 0
    "$WINE" reg add 'HKCU\Control Panel\Desktop' /v LogPixels /t REG_DWORD /d "$dpi" /f >/dev/null 2>&1 &&
    "$WINE" reg add 'HKCU\Software\Wine\Fonts' /v LogPixels /t REG_DWORD /d "$dpi" /f >/dev/null 2>&1 &&
    echo "$dpi" > "$stamp"
}

# Convert Linux paths in "$@" to Windows paths (for "Open with" from a file manager).
dxo_winargs() {
    DXO_ARGS=()
    local a
    for a in "$@"; do
        if [ -e "$a" ]; then
            DXO_ARGS+=("$("$WINE" winepath -w "$(readlink -f "$a")" 2>/dev/null)")
        else
            DXO_ARGS+=("$a")
        fi
    done
}

# ---------------------------------------------------------------- native inference
# PhotoLab runs its neural networks (DeepPRIME, ...) through WinML. src/winml-bridge replaces
# WinML in PhotoLab's folder and hands every model to dxo-inferd (src/inferd), which runs it
# natively: CUDA on NVIDIA, OpenVINO on the Intel GPU or NPU. Without a running dxo-inferd the
# bridge passes everything to the original WinML (DirectML on vkd3d-proton), as before.
#   DXO_INFERENCE=auto  follow the GPU choice above: NVIDIA -> CUDA, else the Intel GPU (OpenVINO),
#                       else the NPU; DXO_GPU=intel -> Intel GPU, else NPU (the dGPU stays asleep).
#                 cuda | gpu | npu | cpu    use that dxo-inferd backend (or a list: gpu,cuda)
#                 dml   original WinML / DirectML
DXO_INFERD="$DXO_ROOT/src/inferd/dxo-inferd"
DXO_WINML_BRIDGE="$DXO_ROOT/src/winml-bridge/Microsoft.AI.MachineLearning.dll"
export DXO_WINML_BRIDGE_LOG="${DXO_WINML_BRIDGE_LOG:-$DXO_CACHE/logs/winml-bridge.log}"

# Keep the bridge installed: a DxO update puts the original WinML back in place, which then
# becomes the new Microsoft.AI.MachineLearning.orig.dll. $1: program folder (default: PhotoLab's).
dxo_install_winml_bridge() {
    local dir="${1:-$DXO_PL_DIR}"
    local cur="$dir/Microsoft.AI.MachineLearning.dll" orig="$dir/Microsoft.AI.MachineLearning.orig.dll"
    [ -f "$DXO_WINML_BRIDGE" ] && [ -f "$cur" ] || return 0
    if ! grep -qa 'winml-bridge: ' "$cur"; then
        mv -f "$cur" "$orig"
    fi
    [ -f "$orig" ] || return 0
    cmp -s "$DXO_WINML_BRIDGE" "$cur" || cp -f "$DXO_WINML_BRIDGE" "$cur"
}

# Start dxo-inferd for this PhotoLab run (sets DXO_INFERD_SOCKET / DXO_INFERD_PID). It takes the
# first backend of the list that passes a self-test; if none does, it exits and PhotoLab uses
# DirectML. (No CPU fallback in auto: DirectML on a GPU is faster than that.)
dxo_start_inferd() {
    local want="${DXO_INFERENCE:-auto}" backend sock log
    DXO_INFERD_PID=
    [ "$want" = dml ] && return 0
    [ -x "$DXO_INFERD" ] || return 0
    backend="$want"
    if [ "$want" = auto ]; then
        case "${VKD3D_FILTER_DEVICE_NAME:-}" in
            Intel) backend=gpu,npu ;;
            *)     backend=cuda,gpu,npu ;;
        esac
    fi
    sock="${XDG_RUNTIME_DIR:-/tmp}/dxo-inferd-$$.sock"
    log="$DXO_CACHE/logs/dxo-inferd.log"
    mkdir -p "$DXO_CACHE/logs"
    DXO_INFERD_CACHE="$DXO_CACHE/inferd" "$DXO_INFERD" serve --socket "$sock" --backend "$backend" >"$log" 2>&1 &
    DXO_INFERD_PID=$!
    for _ in $(seq 300); do  # up to 15 s: CUDA/OpenVINO initialisation + self-test
        [ -S "$sock" ] && break
        kill -0 "$DXO_INFERD_PID" 2>/dev/null || break
        sleep 0.05
    done
    if [ -S "$sock" ]; then
        export DXO_INFERD_SOCKET="$sock"
    else
        kill "$DXO_INFERD_PID" 2>/dev/null
        DXO_INFERD_PID=
        echo "dxo-inferd: backend '$backend' unavailable, PhotoLab uses DirectML (see $log)" >&2
    fi
}

dxo_stop_inferd() {
    [ -n "${DXO_INFERD_PID:-}" ] && kill "$DXO_INFERD_PID" 2>/dev/null
    [ -n "${DXO_INFERD_SOCKET:-}" ] && rm -f "$DXO_INFERD_SOCKET"
    return 0
}
