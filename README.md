# DxO PhotoLab 8 (+ FilmPack 7) on Linux with GPU-Accelerated DeepPRIME

Run the **Windows builds** of DxO PhotoLab 8 (and optionally FilmPack 7) on Linux under Wine with full GPU acceleration and native Linux neural-network inference for DeepPRIME.

* **Graphics & Compute**: DXVK translates Direct3D 9/11 to Vulkan (including hardware-accelerated WPF UI rendering), and vkd3d-proton translates Direct3D 12.
* **Native Linux DeepPRIME Inference**: A custom WinML replacement (`src/winml-bridge/`) forwards PhotoLab's ONNX neural networks over a Unix socket to `dxo-inferd` (`src/inferd/`), running them natively on Linux via **CUDA** (NVIDIA GPUs) or **OpenVINO** (Intel GPUs and Intel NPUs). This makes DeepPRIME **2–4× faster** than running DirectML over vkd3d-proton, while keeping the original DirectML/Vulkan path as an automatic fallback (including for AMD GPUs).
* **Wine Compatibility Shims**: Three small freestanding C DLL shims (`src/`) implement Windows APIs that Wine stubs (`RandomAccessStreamReference.CreateFromStream`, `WcsGetDefaultColorProfile*`) and fix partial-present flickering with WPF on DXVK (`d3d9-fullpresent`).

## Requirements

* **Host**:
  * `wine` (≥ 10, tested with `wine-staging` 11.x, including `winedump`) and `winetricks`
  * `clang`, `lld` (`lld-link`), and `llvm` (`llvm-dlltool`) to build the freestanding Windows PE shims (no MinGW or Windows SDK needed)
  * Vulkan driver (`mesa` ANV/RADV or `nvidia-utils`)
  * `curl`, `tar` (with `zstd` support)
* **Optional — Native DeepPRIME inference (`dxo-inferd`)**:
  * A C compiler (`cc`) and ONNX Runtime C headers/library (`onnxruntime`) to build `src/inferd/dxo-inferd`
  * **NVIDIA GPU**: ONNX Runtime with CUDA (`onnxruntime-opt-cuda` on Arch/CachyOS, or ONNX Runtime built with CUDA + cuDNN)
  * **Intel GPU**: OpenVINO + Intel GPU plugin (`openvino openvino-intel-gpu-plugin intel-compute-runtime` on Arch)
  * **Intel NPU**: OpenVINO NPU plugin + driver (`openvino-intel-npu-plugin intel-npu-driver intel-npu-compiler`; ensure your user is in the `render` group for `/dev/accel/accel0`: `sudo usermod -aG render $USER`)

## Quick start

1. Download the Windows installer **`DxO_PhotoLab8_Setup.exe`** (and optionally **`DxO_FilmPack7.exe`**) from DxO and place it in `./installer/`.
2. Run the setup script:

```bash
./setup.sh                       # builds ./prefix, runs the DxO installer(s), builds dxo-inferd, applies all fixes
bin/photolab [file]              # launch PhotoLab 8 (or use "DxO PhotoLab 8" from your app menu)
bin/filmpack [file]              # launch FilmPack 7 standalone (if installed)
bin/pureraw [file]               # launch PureRAW 4 (if installed)
```

**PureRAW 4** (optional, also works without PhotoLab): place **`DxO_PureRaw_v4.exe`** in `./installer/` before running `./setup.sh`.

Useful commands & environment overrides:

```bash
DXO_DEBUG=1 bin/photolab         # enable DXVK / vkd3d-proton / Wine error logs
DXO_INFERENCE=dml bin/photolab   # force the original DirectML -> vkd3d-proton path
src/inferd/dxo-inferd list       # list available native inference backends on this machine
tools/run-dml-test.sh            # verify DirectML GPU inference inside the Wine prefix
tools/gpu-time.sh                # show GPU busy time of running PhotoLab processes (DRM fdinfo, no root)
```

**Activation**: Enter your DxO license key (or start a 30-day trial) on first launch. Licensing goes through LicenseSpring (`api.licensespring.com`). The Wine prefix counts as **one machine**: rebuilding the prefix from scratch changes the Host ID and uses another activation slot. Deactivate inside PhotoLab before rebuilding, or back up `prefix/`.

## Status

| Feature | Status |
|---|---|
| Installer (MSI + .NET custom actions, WebView2 download; FilmPack NSIS) | ✅ |
| Online activation (PhotoLab 8 and FilmPack 7) | ✅ |
| PhotoLibrary / Customize UI, menus, preferences, palettes | ✅ (WPF hardware rendering via DXVK d3d9) |
| RAW decoding + image viewer (D3D11/D2D via DXVK) | ✅ |
| DxO optics module download + lens correction | ✅ |
| **DeepPRIME / DeepPRIME XD2s (native inference: CUDA / OpenVINO GPU / NPU)** | ✅ matches DirectML output (≥ 52 dB PSNR); 1.6–3.8× faster export |
| **DeepPRIME / DeepPRIME XD2s (DirectML → vkd3d-proton → Vulkan)** | ✅ works on Intel, NVIDIA, and AMD GPUs |
| FilmPack tools inside PhotoLab & FilmPack 7 standalone (Qt 6 + DxO Hub) | ✅ |
| PureRAW 4 (DeepPRIME / DeepPRIME XD2 via CUDA) | ✅ tested with 4.16 on X11 + NVIDIA; Intel, AMD and Wayland untested |
| HiDPI scaling (Wayland fractional scaling and Xwayland) | ✅ auto-detected by the launchers |
| Native Wayland (`winewayland.drv`, fractional scaling) | ✅ default on Wayland sessions (`DXO_WAYLAND=0` for Xwayland) |
| In-app web content (Edge WebView2 runtime) | ✅ |

## Benchmarks

Reference system: CachyOS (Linux 7.3), GNOME Wayland, Intel Core Ultra 7 255H (Arc 140T iGPU + Intel AI Boost NPU, Mesa ANV) + NVIDIA RTX 5060 Laptop GPU (100–115 W, driver 615), `wine-staging` 11.21, DXVK 3.1.1, vkd3d-proton 3.1, OpenVINO 2026.4.1, ONNX Runtime 1.29.0 (CUDA 13.4, cuDNN 9.27).

### Real-world export (24 MP Sony A7 III ARW, DeepPRIME XD2s, full-size JPEG, 54 tiles of 768×768)

| PhotoLab D3D12 engine on | DeepPRIME inference on | Whole export | DeepPRIME inference |
|---|---|---|---|
| RTX 5060 | **CUDA, RTX 5060** (`DXO_INFERENCE=auto`) | **19 s** | **4.2 s** (65 ms/tile) |
| RTX 5060 | OpenVINO, Arc 140T (`DXO_INFERENCE=gpu`) | 24 s | 9.7 s |
| RTX 5060 | OpenVINO, NPU (`DXO_INFERENCE=npu`) | 27 s (36 s first run: compile) | 14.1 s |
| RTX 5060 | DirectML → vkd3d-proton (`DXO_INFERENCE=dml`) | 31 s | |
| RTX 5060 | ONNX Runtime CPU, 16 threads (`DXO_INFERENCE=cpu`) | 113 s | |
| Arc 140T (`DXO_GPU=intel`) | **OpenVINO, Arc 140T** (`DXO_INFERENCE=auto`) | **22 s** | 9.4 s |
| Arc 140T (`DXO_GPU=intel`) | OpenVINO, NPU (`DXO_INFERENCE=npu`) | 27 s | 14.0 s |
| Arc 140T (`DXO_GPU=intel`) | DirectML → vkd3d-proton (`DXO_INFERENCE=dml`) | 84 s | |
| Arc 140T (`DXO_GPU=intel`) | CPU only (16 cores) | 116 s | |

All native-inference exports match the DirectML output (52–53.5 dB PSNR; differences are floating-point rounding).

* **Why native inference is much faster**:
  * **CUDA**: PhotoLab's NVIDIA DeepPRIME model uses fp16 internally and upsamples via four `ConvTranspose` layers with `auto_pad=SAME` (from `tf2onnx`). ONNX Runtime's CUDA Execution Provider rejects `auto_pad` on `ConvTranspose` ("may lead to asymmetric padding") and falls back to the CPU with fp16↔fp32 casts around every layer. `dxo-inferd` rewrites those nodes in memory before creating a CUDA session, converting `SAME` padding into explicit symmetric `pads` (plus a `Slice` node when total padding is odd) and enabling `prefer_nhwc=1` so tensor cores run the entire graph on the GPU.
  * **OpenVINO (Intel GPU)**: Uses Intel XMX matrix engines natively. Under DirectML → vkd3d-proton, Intel's Windows DirectML metacommands are unavailable, forcing DirectML to fall back to generic HLSL compute shaders.
  * **Intel NPU**: Keeps both GPUs free while still beating DirectML on an iGPU. First use of a model shape compiles it for ~10 s and caches it in `~/.cache/dxo-photolab/inferd`.
  * **`DXO_INFERENCE=auto`**: Follows `DXO_GPU` — when using an NVIDIA GPU it prefers `cuda` (then `gpu`, then `npu`); when `DXO_GPU=intel` it uses `gpu` (then `npu`) so a discrete NVIDIA GPU can stay in runtime suspend on battery.

### Synthetic benchmark (`dxo-inferd bench`, 8-layer 64-channel 3×3 CNN at 1024×1024 from `tools/make-bench-model.py`)

| Backend | fp32 median | fp16 median |
|---|---|---|
| CUDA (ONNX Runtime 1.29, cuDNN 9, NHWC), RTX 5060 | 71 ms | 33 ms |
| OpenVINO 2026.4, Arc 140T | 35 ms | 33 ms |
| OpenVINO 2026.4, Intel NPU | 136 ms | 114 ms |
| DirectML → vkd3d-proton, RTX 5060 | ≈ 135 ms | not supported by WinML on vkd3d-proton |
| DirectML → vkd3d-proton, Arc 140T | ≈ 315 ms | not supported |
| ONNX Runtime CPU (16 threads) | ≈ 700 ms | — |

## Architecture & How It Works

| PhotoLab component | Provided by |
|---|---|
| WPF UI on .NET Framework 4.8 | `winetricks dotnet48` + DXVK `d3d9` + `d3d9-fullpresent` proxy |
| MSVC runtime & fonts | `winetricks vcrun2022 d3dcompiler_47 corefonts` |
| Image viewer (SharpDX D3D11 + Direct2D + DirectWrite) | DXVK `d3d11/dxgi` + Wine `d2d1/dwrite` |
| Core engine GPU compute + rasterization (D3D12) | vkd3d-proton `d3d12/d3d12core` |
| **DeepPRIME**: `LibInferenceWinML.dll` → `Microsoft.AI.MachineLearning.dll` | **WinML bridge → `dxo-inferd`** (CUDA / OpenVINO); fallback: original WinML → DirectML 1.15 → vkd3d-proton + `dxo-winrt-streamref.dll` |
| Display ICC profile query (`mscms!WcsGetDefaultColorProfile`) | **`mscms.dll` proxy** (`src/mscms-proxy/`) |
| In-app web content | Edge WebView2 runtime (installed by DxO's MSI) |
| FilmPack's Qt WebEngine (Chromium) pages | `QTWEBENGINE_CHROMIUM_FLAGS="--no-sandbox --disable-gpu"` (set by `bin/dxo-env.sh`) |
| PureRAW's Qt UI (translucent welcome dialog) | `QSG_RHI_BACKEND=opengl` (set by `bin/pureraw`), as DXVK has no `CreateSwapChainForComposition` |

### The three compatibility shims (`src/`, freestanding C, built with `clang` + `lld-link`, no MinGW/SDK needed)

1. **`src/winrt-streamref/` → `C:\windows\system32\dxo-winrt-streamref.dll`**
   Original WinML loads each DeepPRIME network from an `InMemoryRandomAccessStream` through `RandomAccessStreamReference.CreateFromStream()`. Wine 11 stubs that method (`E_NOTIMPL`), causing every DeepPRIME render on the original WinML path to fail with `HResult error (0x80004001): Not implemented` in `DeepRaw2RGB`. The shim is registered as the WinRT `DllPath` for `Windows.Storage.Streams.RandomAccessStreamReference`, implements `CreateFromStream` and `OpenReadAsync`, and forwards everything else to Wine's `windows.storage.dll`.
2. **`src/mscms-proxy/` → `PhotoLab dir\mscms.dll`** (per-app override `mscms=native,builtin` for `DxO.PhotoLab.exe`)
   Wine's `WcsGetDefaultColorProfile[Size]` / `WcsGetUsePerUserProfiles` are stubs, which causes PhotoLab to display *"The current device's ICC profile is invalid"* on every startup. The proxy implements those three functions (returning Wine's default sRGB profile or `$DXO_DISPLAY_ICC`) and forwards the other 101 exports to Wine's builtin `mscms.dll`.
3. **`src/d3d9-fullpresent/` → `PhotoLab dir\d3d9.dll`**
   WPF renders with D3D9 `D3DSWAPEFFECT_COPY`, redrawing only dirty areas and calling `Present(rect, rect, hwnd, dirtyRegion)` with the dirty bounding box. DXVK cannot present a sub-rectangle through Vulkan and falls back to GDI (`StretchBlt`, *"Using GDI for swapchain presentation"*), which lands underneath the Vulkan child window and causes hover highlights in the top bar and palette switcher to stick or flicker. Because the back buffer always holds a complete frame under `D3DSWAPEFFECT_COPY`, this proxy patches DXVK's device and swapchain vtables to pass `NULL` rectangles so every present covers the full frame.

### Native inference (`src/winml-bridge/` + `src/inferd/`)

PhotoLab's `LibInferenceWinML.dll` interacts with WinML through its public COM/WinRT API: `LearningModelDevice` created from a D3D12 compute queue, `LearningModel::LoadFromStream` (models are decrypted in memory), and sessions/bindings using **CPU tensors** (`ITensorNative` for inputs and `GetAsVectorView` for outputs). Because no D3D12 resources cross the WinML boundary, WinML can be replaced cleanly:

* **`src/winml-bridge/` → `PhotoLab dir\Microsoft.AI.MachineLearning.dll`** (original backed up as `Microsoft.AI.MachineLearning.orig.dll`): Implements the WinML classes (`LearningModel`, `LearningModelDevice`, `LearningModelSession`, `LearningModelSessionOptions`, `LearningModelBinding`, `LearningModelEvaluationResult`, all tensor types, and WinRT collections/async ops) in freestanding C. It streams models and tensor evaluations over an `AF_UNIX` socket to `dxo-inferd`. If `$DXO_INFERD_SOCKET` is unset or unreachable, it transparently forwards all calls to `Microsoft.AI.MachineLearning.orig.dll`.
* **`src/inferd/` → `dxo-inferd`**: Native Linux daemon using the ONNX Runtime C API (`cuda`, `cpu`) and OpenVINO C API (`gpu`, `npu`, `ov-cpu`). Parses ONNX protobuf headers directly for instant feature descriptors, runs a startup self-test before opening the socket, rewrites `ConvTranspose` `auto_pad=SAME` nodes for CUDA, and caches compiled OpenVINO blobs in `~/.cache/dxo-photolab/inferd`.
* **`bin/photolab`**: Ensures the WinML bridge stays installed across PhotoLab updates, starts `dxo-inferd` for the session, and stops it on exit.

### Environment Variables

| Variable | Default | Description |
|---|---|---|
| `DXO_GPU` | `auto` | GPU exposed to DXVK/vkd3d-proton: `auto` (prefers NVIDIA if active, else all), `nvidia`, `intel`, `amd`, `<device substring>`, or `all` |
| `DXO_INFERENCE` | `auto` | DeepPRIME backend: `auto` (follows `DXO_GPU`: `cuda,gpu,npu` or `gpu,npu`), `cuda`, `gpu` (OpenVINO), `npu` (OpenVINO), `cpu`, or `dml` (original DirectML) |
| `DXO_WAYLAND` | `1` | Use Wine's native Wayland driver (`winewayland.drv`) when `WAYLAND_DISPLAY` is set; set `0` to force X11/Xwayland |
| `DXO_DPI` | `auto` | Desktop DPI sync (`auto`, `<number>` e.g. `144`, or `off`) |
| `DXO_DISPLAY_ICC` | sRGB | ICC profile filename in `C:\windows\system32\spool\drivers\color` or full Windows path reported by `mscms-proxy` |
| `DXO_EXIT_GRACE` | `5` | Seconds after PhotoLab logs `Closing service 'ServiceLocator'` before the launcher terminates the hung Wine process (`0` to disable) |
| `DXO_DEBUG` | `0` | Set to `1` to enable Wine, DXVK, and vkd3d-proton logs in `~/.cache/dxo-photolab/logs` |
| `DXO_PREFIX` | `./prefix` | Path to the Wine prefix |
| `WINE` | `wine` | Wine binary to use |

### All tweaks applied by `setup.sh` & launchers

1. **DXVK + vkd3d-proton**: DLL overrides `d3d9, dxgi, d3d11, d3d10core, d3d12, d3d12core = native`.
2. **WPF hardware rendering**: `HKCU\Software\Microsoft\Avalon.Graphics\DisableHWAcceleration = 0` plus `DXVK_CONFIG="d3d9.deferSurfaceCreation = True"` (prevents unpresented layered popup windows from turning black under DXVK) and the `d3d9-fullpresent` proxy. Reduces CPU usage while zooming by ~40% compared to software WPF.
3. **Windows version**: Set back to Windows 10 after `winetricks dotnet48` lowers it.
4. **Core fonts**: `winetricks corefonts` so `C:\windows\Fonts` is populated for WPF.
5. **Compatibility shims & WinML bridge**: Installed into `system32` and the PhotoLab application folder.
6. **Crash dialog suppression**: `HKCU\Software\Wine\WineDbg\ShowCrashDialog = 0` hides Wine's dialog on WPF/WebView2 exit teardown after settings and database have already been saved.
7. **EdgeUpdate disabled**: Stops background `MicrosoftEdgeUpdate.exe` services from keeping `wineserver` alive indefinitely while keeping WebView2 functional.
8. **.NET NGen**: Precompiles .NET assemblies (`ngen executeQueuedItems`) for faster startup.
9. **Desktop & HiDPI integration**: Syncs Wine `LogPixels` DPI with the desktop (GNOME Wayland DisplayConfig scale or `Xft.dpi`), stores shader caches in `~/.cache/dxo-photolab`, converts Linux file paths for "Open with", and installs `.desktop` files for RAW MIME types.
10. **Exit watchdog (`bin/photolab`)**: Under Wine, PhotoLab finishes saving its database/settings (`Closing service 'ServiceLocator'`) and then deadlocks in WPF window teardown. The launcher watches the log and terminates the process `DXO_EXIT_GRACE` seconds after shutdown completes.

## Repository Layout

| Path | Description |
|---|---|
| `setup.sh` | Reproducible prefix setup and installer runner (`./setup.sh` or `./setup.sh --no-dxo`) |
| `bin/` | `photolab`, `filmpack`, `pureraw`, and shared `dxo-env.sh` |
| `src/winml-bridge/` | Freestanding C replacement for `Microsoft.AI.MachineLearning.dll` + test suite |
| `src/inferd/` | `dxo-inferd` native Linux inference server (ONNX Runtime CUDA/CPU + OpenVINO GPU/NPU/CPU) |
| `src/d3d9-fullpresent/` | `d3d9.dll` proxy forcing full-frame presents for WPF under DXVK |
| `src/mscms-proxy/` | `mscms.dll` proxy implementing `WcsGetDefaultColorProfile*` |
| `src/winrt-streamref/` | `dxo-winrt-streamref.dll` implementing `RandomAccessStreamReference.CreateFromStream` |
| `share/` | `.desktop` launchers and icons |
| `tools/` | `dml_test.py` + `run-dml-test.sh` (DirectML test), `gpu-time.sh`, `make-bench-model.py` |
| `installer/` | Place `DxO_PhotoLab8_Setup.exe` (and optional `DxO_FilmPack7.exe`, `DxO_PureRaw_v4.exe`) here (gitignored) |
| `prefix/` | Generated Wine prefix (gitignored) |

PhotoLab logs are written to `prefix/drive_c/users/$USER/AppData/Local/DxO/DxO PhotoLab 8/Logs/` (`DxO.PhotoLab.txt` for the main app; `DopCor.txt` for the export/DeepPRIME worker).

## Known Limitations

* **OpenCL option greyed out ("Your graphics card does not support OpenCL")**: This is by design in PhotoLab 8.22 (`OpenCLActivationForced` + `OpenCLLimitationD3D12` in `DopCor.txt`). When the D3D12 engine initializes, PhotoLab skips OpenCL initialization entirely.
* **DeepPRIME device dropdown**: PhotoLab's *Preferences → Performance → DeepPRIME acceleration* dropdown still lists the D3D12 GPU(s). When the WinML bridge is active, `DXO_INFERENCE` selects the actual inference backend, except that choosing *Use CPU only* in PhotoLab forces CPU inference.

## Troubleshooting

* **Nothing appears / "already running"**: PhotoLab is single-instance. Run `source bin/dxo-env.sh && wineserver -k`.
* **DeepPRIME is slow / native inference not used**: Check `~/.cache/dxo-photolab/logs/winml-bridge.log` (`bridge active` vs `not reachable`) and `~/.cache/dxo-photolab/logs/dxo-inferd.log`. Run `src/inferd/dxo-inferd list` to see which backends are available on your system.
* **DeepPRIME fails with the bridge**: Test with `DXO_INFERENCE=dml bin/photolab`. Unimplemented WinML calls are logged as `not implemented: …` in `winml-bridge.log`.
* **DeepPRIME export fails with `0x80004001` (in `dml` mode)**: The streamref shim isn't registered; re-run `./setup.sh --no-dxo`.
* **UI too small or too large**: Override DPI with `DXO_DPI=144 bin/photolab`.
* **Wayland window/popup/scaling issues**: Switch back to Xwayland with `DXO_WAYLAND=0 bin/photolab` (close all Wine processes first via `source bin/dxo-env.sh && wineserver -k`).
* **Black dropdowns / menus or flickering hover highlights**: Always launch via `bin/photolab` (sets `DXVK_CONFIG`) and ensure `d3d9.dll` is present in the PhotoLab folder (`./setup.sh --no-dxo` reinstalls shims if a PhotoLab update overwrote them).
* **Updating DXVK / vkd3d-proton**: Run `DXVK_VER=x.y VKD3D_VER=x.y ./setup.sh --no-dxo`.

## License

MIT License — see [LICENSE](LICENSE).
