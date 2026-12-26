#!/usr/bin/env bash
# Reproducible installer for DxO PhotoLab 8 (and optional FilmPack 7 / PureRAW 4) Windows builds on Linux.
#
#   ./setup.sh            # build prefix, install runtimes, DXVK, vkd3d-proton, then run DxO installer(s)
#   ./setup.sh --no-dxo   # only prepare/update the prefix (runtimes, graphics layers, shims)
#
# Place DxO_PhotoLab8_Setup.exe (and optionally DxO_FilmPack7.exe) in ./installer/ before running.
# DxO_PureRaw_v4.exe works there too, with or without PhotoLab.
# Requirements on the host: wine (>= 10, tested with wine-staging 11.x), winetricks,
# clang, lld (lld-link), llvm (llvm-dlltool), winedump, curl, tar with zstd,
# and a Vulkan driver (Mesa ANV/RADV or NVIDIA).
set -euo pipefail

DXO_ROOT="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export DXO_ROOT
source "$DXO_ROOT/bin/dxo-env.sh"

DXVK_VER="${DXVK_VER:-3.1.1}"
VKD3D_VER="${VKD3D_VER:-3.1}"
INSTALLERS="${INSTALLERS:-$DXO_ROOT/installer}"
DL="${XDG_CACHE_HOME:-$HOME/.cache}/dxo-photolab/downloads"
mkdir -p "$DL" "$INSTALLERS"

log() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
reg() { "$WINE" reg add "$@" /f >/dev/null; }

for cmd in "$WINE" wineserver winedump winetricks clang lld-link llvm-dlltool curl tar; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "error: required command '$cmd' not found in PATH" >&2
        exit 1
    fi
done

find_installer() {
    local pat="$1" f
    for f in "$INSTALLERS"/$pat; do
        [ -f "$f" ] && { printf '%s\n' "$f"; return 0; }
    done
    return 1
}

PL_EXE="${PHOTOLAB_INSTALLER:-$(find_installer 'DxO_PhotoLab*.exe' || true)}"
FP_EXE="${FILMPACK_INSTALLER:-$(find_installer 'DxO_FilmPack*.exe' || true)}"
PR_EXE="${PURERAW_INSTALLER:-$(find_installer 'DxO_PureRaw*.exe' || true)}"

if [ "${1:-}" != "--no-dxo" ] && [ -z "$PL_EXE" ] && [ ! -d "$DXO_PL_DIR" ] &&
   [ -z "$PR_EXE" ] && [ ! -d "$DXO_PR_DIR" ]; then
    echo "error: no PhotoLab or PureRAW installer found in $INSTALLERS/" >&2
    echo "Place DxO_PhotoLab8_Setup.exe or DxO_PureRaw_v4.exe (and optionally DxO_FilmPack7.exe) in $INSTALLERS/" >&2
    echo "or run '$0 --no-dxo' to only prepare the Wine prefix." >&2
    exit 1
fi

# Never block on lingering Wine services (NGen / EdgeUpdate keep wineserver alive).
wait_wine() { timeout "${1:-600}" wineserver -w || true; }

log "Prefix: $WINEPREFIX"
if [ ! -f "$WINEPREFIX/system.reg" ]; then
    WINEDLLOVERRIDES="mscoree,mshtml=;$WINEDLLOVERRIDES" "$WINE" wineboot -i
    wait_wine 120
fi

log ".NET Framework 4.8, VC++ 2015-2022 runtime, d3dcompiler_47, core fonts (winetricks)"
# corefonts: WPF only sees font files in C:\windows\Fonts (empty in a fresh prefix);
# without them some UI characters render as boxes.
winetricks -q --unattended dotnet48 vcrun2022 d3dcompiler_47 corefonts
"$WINE" winecfg -v win10
wait_wine 120

log "DXVK $DXVK_VER (d3d9/d3d11/dxgi) + vkd3d-proton $VKD3D_VER (d3d12)"
cd "$DL"
[ -f "dxvk-$DXVK_VER.tar.gz" ] || curl -fsSLO "https://github.com/doitsujin/dxvk/releases/download/v$DXVK_VER/dxvk-$DXVK_VER.tar.gz"
[ -f "vkd3d-proton-$VKD3D_VER.tar.zst" ] || curl -fsSLO "https://github.com/HansKristian-Work/vkd3d-proton/releases/download/v$VKD3D_VER/vkd3d-proton-$VKD3D_VER.tar.zst"
tar xf "dxvk-$DXVK_VER.tar.gz"
tar --zstd -xf "vkd3d-proton-$VKD3D_VER.tar.zst"
SYS="$WINEPREFIX/drive_c/windows"
for f in d3d9 dxgi d3d11 d3d10core; do
    cp "dxvk-$DXVK_VER/x64/$f.dll" "$SYS/system32/"
    cp "dxvk-$DXVK_VER/x32/$f.dll" "$SYS/syswow64/"
done
for f in d3d12 d3d12core; do
    cp "vkd3d-proton-$VKD3D_VER/x64/$f.dll" "$SYS/system32/"
    cp "vkd3d-proton-$VKD3D_VER/x86/$f.dll" "$SYS/syswow64/"
done
for f in d3d9 dxgi d3d11 d3d10core d3d12 d3d12core; do
    reg 'HKCU\Software\Wine\DllOverrides' /v "$f" /d native
done

# WPF draws its UI through Direct3D 9. With DXVK's d3d9 the hardware path renders correctly
# (Wine's own d3d9 draws transparent windows black) and takes WPF's software rasterizer
# off the CPU: zooming the viewer at 3840x2400 needs ~40% less CPU and no longer saturates
# WPF's render thread. Set DisableHWAcceleration=1 to go back to software rendering.
log "WPF hardware rendering (via DXVK d3d9)"
reg 'HKCU\Software\Microsoft\Avalon.Graphics' /v DisableHWAcceleration /t REG_DWORD /d 0

if [ "${1:-}" != "--no-dxo" ]; then
    if [ -n "$PL_EXE" ]; then
        log "DxO PhotoLab installer: $(basename "$PL_EXE") (click through the wizard; untick 'Start the application')"
        ( cd "$(dirname "$PL_EXE")" && "$WINE" "$(basename "$PL_EXE")" )
    fi
    if [ -n "$FP_EXE" ]; then
        log "DxO FilmPack installer: $(basename "$FP_EXE") (click through the wizard)"
        ( cd "$(dirname "$FP_EXE")" && "$WINE" "$(basename "$FP_EXE")" )
    fi
    if [ -n "$PR_EXE" ]; then
        log "DxO PureRAW installer: $(basename "$PR_EXE") (click through the wizard; untick starting PureRAW at the end)"
        ( cd "$(dirname "$PR_EXE")" && "$WINE" "$(basename "$PR_EXE")" )
    fi
fi

log "Building Wine compatibility shims (see src/*/ and README)"
"$DXO_ROOT/src/mscms-proxy/build.sh" >/dev/null
"$DXO_ROOT/src/winrt-streamref/build.sh" >/dev/null
"$DXO_ROOT/src/d3d9-fullpresent/build.sh" >/dev/null
"$DXO_ROOT/src/winml-bridge/build.sh" >/dev/null
# Native inference server (needs a C compiler and ONNX Runtime; see README "Native inference").
if command -v cc >/dev/null &&
   { [ -e /usr/include/onnxruntime/onnxruntime_c_api.h ] ||
     [ -e /usr/include/onnxruntime/core/session/onnxruntime_c_api.h ] ||
     [ -e /usr/local/include/onnxruntime/onnxruntime_c_api.h ] ||
     pkg-config --exists libonnxruntime 2>/dev/null; }; then
    "$DXO_ROOT/src/inferd/build.sh" >/dev/null || echo "warning: building dxo-inferd failed" >&2
fi
# 1) WinRT RandomAccessStreamReference.CreateFromStream (needed by WinML -> DeepPRIME).
cp "$DXO_ROOT/src/winrt-streamref/dxo-winrt-streamref.dll" "$SYS/system32/"
reg 'HKLM\Software\Microsoft\WindowsRuntime\ActivatableClassId\Windows.Storage.Streams.RandomAccessStreamReference' \
    /v DllPath /d 'C:\windows\system32\dxo-winrt-streamref.dll'
# 2) mscms display-profile query (removes the "ICC profile is invalid" popup); PhotoLab only.
if [ -d "$DXO_PL_DIR" ]; then
    cp "$DXO_ROOT/src/mscms-proxy/mscms.dll" "$DXO_PL_DIR/mscms.dll"
    reg 'HKCU\Software\Wine\AppDefaults\DxO.PhotoLab.exe\DllOverrides' /v mscms /d native,builtin
    # 2b) d3d9 proxy: WPF's partial presents make DXVK fall back to GDI underneath its Vulkan
    #     window (stale/flickering hover states); the proxy always presents the whole frame.
    #     Loaded from PhotoLab's folder; it loads DXVK's d3d9.dll from system32.
    cp "$DXO_ROOT/src/d3d9-fullpresent/d3d9.dll" "$DXO_PL_DIR/d3d9.dll"
    # 2c) WinML bridge: PhotoLab's neural networks run natively in dxo-inferd (CUDA / OpenVINO).
    #     The original WinML stays next to it as Microsoft.AI.MachineLearning.orig.dll.
    dxo_install_winml_bridge
fi
# 2d) PureRAW 4: same colour profile query and WinML bridge. (Its UI is Qt, not WPF.)
if [ -d "$DXO_PR_DIR" ]; then
    cp "$DXO_ROOT/src/mscms-proxy/mscms.dll" "$DXO_PR_DIR/mscms.dll"
    reg 'HKCU\Software\Wine\AppDefaults\PureRawv4.exe\DllOverrides' /v mscms /d native,builtin
    dxo_install_winml_bridge "$DXO_PR_DIR"
fi
# 3) No Wine crash dialog: PhotoLab's WPF/WebView2 teardown throws after settings are saved.
reg 'HKCU\Software\Wine\WineDbg' /v ShowCrashDialog /t REG_DWORD /d 0

log "Disable Edge/WebView2 updater services (they keep Wine running in the background)"
for s in edgeupdate edgeupdatem; do
    reg "HKLM\\System\\CurrentControlSet\\Services\\$s" /v Start /t REG_DWORD /d 4 || true
done
"$WINE" taskkill /f /im MicrosoftEdgeUpdate.exe >/dev/null 2>&1 || true

log "Precompile .NET assemblies (faster PhotoLab start-up)"
"$WINE" 'C:\windows\Microsoft.NET\Framework64\v4.0.30319\ngen.exe' executeQueuedItems >/dev/null 2>&1 || true
"$WINE" 'C:\windows\Microsoft.NET\Framework\v4.0.30319\ngen.exe' executeQueuedItems >/dev/null 2>&1 || true

log "Desktop integration"
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS"
if [ -d "$DXO_PL_DIR" ] || [ ! -d "$DXO_PR_DIR" ]; then
    sed "s|@ROOT@|$DXO_ROOT|g" "$DXO_ROOT/share/dxo-photolab8.desktop" > "$APPS/dxo-photolab8.desktop"
fi
if [ -d "$DXO_FP_DIR" ] || [ -n "$FP_EXE" ]; then
    sed "s|@ROOT@|$DXO_ROOT|g" "$DXO_ROOT/share/dxo-filmpack7.desktop" > "$APPS/dxo-filmpack7.desktop"
fi
if [ -d "$DXO_PR_DIR" ]; then
    sed "s|@ROOT@|$DXO_ROOT|g" "$DXO_ROOT/share/dxo-pureraw4.desktop" > "$APPS/dxo-pureraw4.desktop"
fi
# Remove the duplicate plain-wine entries/desktop icons Wine generated during install.
rm -f "$APPS/wine/Programs/DxO PhotoLab 8.desktop" "$APPS/wine/Programs/DxO FilmPack 7.desktop" \
      "${XDG_DESKTOP_DIR:-$HOME/Desktop}/DxO PhotoLab 8.desktop" "${XDG_DESKTOP_DIR:-$HOME/Desktop}/DxO PhotoLab 8.lnk"
update-desktop-database "$APPS" 2>/dev/null || true

if [ ! -d "$DXO_PL_DIR" ] && [ -d "$DXO_PR_DIR" ]; then
    log "Done. Start with: $DXO_ROOT/bin/pureraw   (or from the application menu)"
else
    log "Done. Start with: $DXO_ROOT/bin/photolab   (or from the application menu)"
fi
