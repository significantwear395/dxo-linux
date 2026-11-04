# DxO PhotoLab 8 + FilmPack 7 on Linux (with GPU-accelerated DeepPRIME)

The **Windows builds** of DxO PhotoLab 8.22 and FilmPack 7.28 run under Wine.
DXVK translates Direct3D 9/11 to Vulkan and vkd3d-proton translates Direct3D 12. DeepPRIME and
PhotoLab's other neural networks run **natively on Linux**: a WinML replacement hands every network to
`dxo-inferd`, which runs it with OpenVINO on the Intel GPU (or NPU) or with CUDA on an NVIDIA GPU.
That makes DeepPRIME 2–4× faster than DirectML on vkd3d-proton, which stays available as a fallback.
The Intel NPU works too (slower than either GPU, but it leaves both free).
Three small shims (sources in `src/`) fill in Windows APIs that Wine only stubs and work around a
DXVK presentation gap.

Tested 2026-11-01 on: CachyOS (kernel 7.3), GNOME 51 Wayland (Xwayland, 200 % scaling), Intel Core
Ultra 7 255H / Arc 140T iGPU (Mesa 26.2.5 ANV, i915), wine-staging 11.21, DXVK 3.1.1,
vkd3d-proton 3.1, .NET Framework 4.8. Native inference (2026-11-04): OpenVINO 2026.4.1,
ONNX Runtime 1.29.0 (CUDA 13.4, cuDNN 9.27), RTX 5060 Laptop GPU (driver 615).

## Quick start

```bash
./setup.sh                 # builds ./prefix, runs both DxO installers (click through), applies all fixes
bin/photolab [file]        # or "DxO PhotoLab 8" from the app menu
bin/filmpack [file]        # or "DxO FilmPack 7"
DXO_DEBUG=1 bin/photolab   # with DXVK / vkd3d-proton / Wine error logs
tools/run-dml-test.sh      # verify DirectML GPU inference inside the prefix
tools/gpu-time.sh          # GPU busy time of the running PhotoLab processes (DRM fdinfo, no root)
DXO_INFERENCE=dml bin/photolab   # DeepPRIME through the original DirectML path (see "Native inference")
src/inferd/dxo-inferd list       # which native inference backends work on this machine
```

**Activation**: enter your DxO code (or a 30-day trial key) on first start. Licensing goes through
LicenseSpring (`api.licensespring.com`). The Wine prefix counts as **one machine**: rebuilding the
prefix changes the Host ID and uses another activation slot. Deactivate first, or better, back up
`prefix/` instead of rebuilding.

## Verified working

| Feature | Result |
|---|---|
| Install (MSI + .NET custom actions, WebView2 download; FilmPack NSIS) | ✅ |
| Activation of PhotoLab 8 and FilmPack 7 (by the owner) | ✅ |
| PhotoLibrary / Customize UI, menus, preferences, palettes | ✅ (WPF hardware rendering via DXVK d3d9, see tweaks) |
| RAW decoding + image viewer (D3D11/D2D via DXVK) | ✅ Sony A7 III ARW |
| DxO optics module download + lens correction | ✅ (Sony A7 III + FE 16-35 GM downloaded and applied) |
| **DeepPRIME XD2s on the GPU** | ✅ `selected inference device is Intel(R) Graphics (ARL)`; export OK, output clean |
| **DeepPRIME XD2s, native inference** (CUDA on RTX 5060, OpenVINO on Arc 140T or the NPU) | ✅ same output as DirectML (≥ 52 dB PSNR); exports 1.6× (NVIDIA) / 3.8× (Intel) faster |
| DeepPRIME acceleration setting | ✅ offers *Auto / Use CPU only / Intel(R) Graphics (ARL)* (GPU listed as fully supported) |
| FilmPack tools inside PhotoLab (grain, frames, vignetting, film filters, …) | ✅ unlocked and rendering |
| FilmPack 7 standalone (Qt 6): film presets, preview, DxO Hub web page | ✅ |
| HiDPI (Xwayland native scaling, 192 dpi) | ✅ auto-detected by the launchers |
| Native Wayland (Wine's `winewayland.drv`, fractional scaling) | 🧪 default on Wayland sessions since 2026-11-04, being tested; `DXO_WAYLAND=0` = Xwayland |
| In-app web content (Edge WebView2 runtime 145) | ✅ starts and renders |

### DeepPRIME performance (24 MP Sony A7 III ARW, ISO 400, DeepPRIME XD2s, full-size JPEG export)

| | DeepPRIME stage | whole export | GPU busy |
|---|---|---|---|
| GPU: Arc 140T via DirectML → vkd3d-proton | **78 s** | 96 s | 67.8 s (≈ 87 % busy) |
| CPU only (16 cores) | 99 s | 116 s | 0 |

The GPU path is about 1.3× faster than the 16-core CPU and leaves the CPU free. The gain is modest
because Intel's Windows driver ships DirectML *metacommands* (XMX-accelerated kernels). Those don't
exist under vkd3d-proton, so DirectML falls back to its generic HLSL compute shaders. The synthetic
test in `tools/dml_test.py` shows the same ratio.

On a machine with an NVIDIA dGPU (RTX 5060 Laptop, driver 615) the same DirectML path is about 2.2× faster
than the Arc 140T: sustained 8-layer 64-channel conv net at 1024×1024 (fp32), ≈135 ms vs ≈315 ms per
inference (16-core CPU: ≈760 ms). The 3-iteration `tools/run-dml-test.sh` understates the dGPU, because
it wakes from runtime suspend at minimum clocks. The launchers prefer the NVIDIA GPU (tweak 11).

### Native inference: DeepPRIME with CUDA / OpenVINO / NPU (`DXO_INFERENCE`)

Same DeepPRIME XD2s full-size JPEG export of a 24 MP Sony ARW (54 tiles of 768×768), Core Ultra 7 255H
(Arc 140T, NPU "Intel AI Boost") + RTX 5060 Laptop GPU on its full power supply (100–115 W limit):

| PhotoLab's engine on | DeepPRIME on | whole export | DeepPRIME inference |
|---|---|---|---|
| RTX 5060 | DirectML → vkd3d-proton (old path) | 31 s | |
| RTX 5060 | **CUDA, RTX 5060** (`auto`) | **19 s** | **4.2 s** (65 ms/tile) |
| RTX 5060 | OpenVINO, Arc 140T (`DXO_INFERENCE=gpu`) | 24 s | 9.7 s |
| RTX 5060 | OpenVINO, NPU (`DXO_INFERENCE=npu`) | 27 s (36 s the first time: compile) | 14.1 s |
| RTX 5060 | ONNX Runtime CPU, 16 threads (`DXO_INFERENCE=cpu`) | 113 s | |
| Arc 140T (`DXO_GPU=intel`) | DirectML → vkd3d-proton (old path) | 84 s | |
| Arc 140T (`DXO_GPU=intel`) | **OpenVINO, Arc 140T** (`auto`) | **22 s** | 9.4 s |
| Arc 140T (`DXO_GPU=intel`) | OpenVINO, NPU (`DXO_INFERENCE=npu`) | 27 s | 14.0 s |

All exports match the DirectML output (52–53.5 dB PSNR; the differences are float rounding).

* **CUDA** needed one fix. The DeepPRIME network that PhotoLab picks for an NVIDIA engine is fp16 inside and
  upsamples with four `ConvTranspose` layers that use `auto_pad=SAME` (tf2onnx's translation of TensorFlow's
  `conv2d_transpose`). ONNX Runtime's CUDA EP refuses `auto_pad` on `ConvTranspose` ("may lead to asymmetric
  padding") and ran those layers on the CPU, with fp16↔fp32 casts and copies around them: 181 of 265 ms per
  tile. `dxo-inferd` rewrites such nodes before creating a CUDA session. SAME padding depends only on kernel,
  stride, dilation and output padding, so it becomes explicit symmetric `pads`, plus a `Slice` when the total
  is odd. `dxo-inferd check --backend cuda --model M.onnx` compares a backend with the CPU running the original graph.
* **OpenVINO** uses the Arc's XMX units, which DirectML can't reach under vkd3d-proton (no metacommands). It runs
  fp32 networks in fp16 internally, without visible effect.
* **NPU**: about half as fast as the Arc and a third as fast as CUDA here, but it keeps both GPUs free. Its first use
  of a network compiles it for about 10 s (cached afterwards).
* `auto` follows the GPU PhotoLab's engine uses (`DXO_GPU`): NVIDIA → CUDA (then Arc, then NPU); `DXO_GPU=intel` →
  Arc (then NPU), so the dGPU stays asleep.
* On a weaker (USB-C) power supply this laptop caps the RTX 5060 at 30 W (`nvidia-smi`: "SW Power Cap"). The
  cTGP offset in TUXEDO Control Center doesn't lift that. Synthetic numbers then drop to about 60 % of the table below.

Synthetic 8-layer 64-channel conv net at 1024×1024 (`dxo-inferd bench`, model from
`tools/make-bench-model.py`), median per inference:

| | fp32 | fp16 |
|---|---|---|
| DirectML → vkd3d-proton, RTX 5060 | ≈ 135 ms | not supported (WinML rejects fp16 models on vkd3d-proton) |
| DirectML → vkd3d-proton, Arc 140T | ≈ 315 ms | not supported |
| CUDA (ONNX Runtime 1.29, cuDNN 9, NHWC), RTX 5060 | 71 ms (30 W: 120 ms) | 33 ms (30 W: 52 ms) |
| OpenVINO 2026.4, Arc 140T | 35 ms | 33 ms |
| OpenVINO 2026.4, NPU (compiled per tile size, 2–5 s) | 136 ms | 114 ms |
| ONNX Runtime CPU, 16 threads | ≈ 700 ms | |

## Options considered

| Option | Verdict |
|---|---|
| **Wine + DXVK + vkd3d-proton (Windows build)** | **Chosen.** Native CPU speed, GPU via Vulkan, no VM, no extra licenses. |
| macOS build via Darling | Not viable: Darling can't run Cocoa/Metal GUI apps; CoreML/Metal (DeepPRIME on macOS) don't exist on Linux. |
| macOS VM (OSX-KVM) | No GPU acceleration (no Metal on virtual GPUs). It also breaks Apple's license on non-Apple hardware. |
| Windows VM + GPU | Needs a Windows license and root. The Arc iGPU is the only GPU and GVT-g isn't supported on Arrow Lake, so it needs full passthrough (host loses its display) or experimental xe SR-IOV. Fallback only. |
| Proton / GE-Proton via umu | Would also work (same DXVK/vkd3d-proton). System wine-staging + winetricks is simpler for a .NET app. |

## How it works

| PhotoLab needs | Provided by |
|---|---|
| WPF UI on .NET Framework 4.8 | `winetricks dotnet48` |
| MSVC runtime | `winetricks vcrun2022` |
| Fonts WPF can see (`C:\windows\Fonts` is empty in a new prefix) | `winetricks corefonts` |
| Viewer: SharpDX D3D11 + Direct2D + DirectWrite | DXVK `d3d11/dxgi` + Wine `d2d1/dwrite` |
| Engine GPU compute + rasterization (D3D12) | vkd3d-proton `d3d12/d3d12core` (SM 6.8 on ANV) |
| **DeepPRIME**: `LibInferenceWinML.dll` → WinML (`Microsoft.AI.MachineLearning.dll`) → ONNX Runtime → `DirectML.dll` 1.15 → D3D12 | **WinML bridge → `dxo-inferd`** (OpenVINO / CUDA, below); fallback: original WinML on vkd3d-proton, plus `dxo-winrt-streamref.dll` |
| Display ICC profile query (`mscms!WcsGetDefaultColorProfile`) | **`mscms.dll` proxy** (below) |
| In-app web content | Edge WebView2 runtime (installed by DxO's MSI) |
| FilmPack's Qt WebEngine (Chromium) pages | `QTWEBENGINE_CHROMIUM_FLAGS=--no-sandbox --disable-gpu` (set by `bin/dxo-env.sh`) |

### The three shims (`src/`, freestanding C, built with clang + lld-link, no MinGW)

1. **`src/winrt-streamref/` → `C:\windows\system32\dxo-winrt-streamref.dll`**
   WinML loads each DeepPRIME network from an `InMemoryRandomAccessStream` through
   `RandomAccessStreamReference.CreateFromStream()`. Wine 11 stubs that method (`E_NOTIMPL`), so
   *every* DeepPRIME render failed with `HResult error (0x80004001): Not implemented` in
   `DeepRaw2RGB`. The shim is registered as the WinRT `DllPath` for that one class only
   (`HKLM\Software\Microsoft\WindowsRuntime\ActivatableClassId\Windows.Storage.Streams.RandomAccessStreamReference`).
   It implements `CreateFromStream` and `OpenReadAsync` (an already-completed async op returning a
   rewound clone of the stream) and forwards everything else to Wine's `windows.storage.dll`.
   Undo: set that `DllPath` back to `C:\windows\system32\windows.storage.dll`.
2. **`src/mscms-proxy/` → `PhotoLab dir\mscms.dll`** (per-app override `mscms=native,builtin` for `DxO.PhotoLab.exe` only)
   Wine's `WcsGetDefaultColorProfile[Size]`/`WcsGetUsePerUserProfiles` are stubs. PhotoLab then shows
   *"The current device's ICC profile is invalid"* on every start. The proxy implements those three
   and forwards the other 101 exports to Wine's real `mscms.dll`. It reports Wine's sRGB profile,
   which is correct on GNOME (the compositor colour-manages the display). Set
   `DXO_DISPLAY_ICC=<file in C:\windows\system32\spool\drivers\color or full path>` to report a different profile.
3. **`src/d3d9-fullpresent/` → `PhotoLab dir\d3d9.dll`** (found before DXVK's `d3d9.dll` in system32, which it loads)
   WPF renders with D3D9 `D3DSWAPEFFECT_COPY`. It redraws only dirty areas and presents just their bounding box
   (`Present(rect, rect, hwnd, dirtyRegion)`). DXVK can't present part of a window through Vulkan, so it falls
   back to GDI (`StretchBlt`, "Using GDI for swapchain presentation"). That lands underneath the Vulkan child
   window showing the last full frame, so hover highlights in the top bar and the palette switcher stuck or
   flickered. The proxy patches the vtables of DXVK's device and swap chain so every present covers the whole
   back buffer. That is correct for `COPY`, since the back buffer always holds the complete frame. All other
   exports are forwarded unchanged.

### Native inference (`src/winml-bridge/` + `src/inferd/`)

PhotoLab runs all its networks through `LibInferenceWinML.dll`, which uses WinML's public API: a
`LearningModelDevice` made from PhotoLab's own D3D12 compute queue, `LearningModel::LoadFromStream`
(the network is decrypted in memory), and sessions and bindings with **CPU tensors**. It writes
inputs through `ITensorNative` and reads outputs with `GetAsVectorView`. Because no D3D12 resources
cross that API, the whole of WinML can be replaced:

* **`src/winml-bridge/` → `PhotoLab dir\Microsoft.AI.MachineLearning.dll`** (the original is kept as
  `Microsoft.AI.MachineLearning.orig.dll`). A WinML implementation in freestanding C: learning models, devices,
  sessions, session options, bindings, evaluation results, all tensor types, and the WinRT collections and
  async operations they use. Interface IDs are generated from the WinML NuGet package's ABI header
  (`gen_iids.py`). It sends each model and evaluation to `dxo-inferd` over a Unix socket (Wine's
  Winsock supports `AF_UNIX`). If `$DXO_INFERD_SOCKET` is unset or nothing answers, it loads the
  original WinML and passes every call through, so DirectML works exactly as before.
* **`src/inferd/` → `dxo-inferd`** (native Linux, ONNX Runtime C API + OpenVINO C API). Backends: `gpu` /
  `npu` / `ov-cpu` (OpenVINO), `cuda` / `cpu` (ONNX Runtime). It reads the model's inputs and outputs from
  the ONNX file itself, so WinML's feature descriptors can be answered without a session. Before it opens
  its socket it runs a one-node self-test on the chosen backend. OpenVINO's compiled networks are cached
  in `~/.cache/dxo-photolab/inferd` (70–100 MB per DeepPRIME variant and device; delete freely). With "Use CPU only"
  in PhotoLab's preferences, WinML gets a CPU device and the bridge runs that session on the `cpu` backend.
* **`bin/photolab`** reinstalls the bridge if a DxO update replaced it, starts `dxo-inferd` with
  `DXO_INFERENCE` (below) for that run, and stops it afterwards. Logs: `~/.cache/dxo-photolab/logs/winml-bridge.log`
  and `dxo-inferd.log` (`DXO_WINML_BRIDGE_VERBOSE=1`, `DXO_INFERD_VERBOSE=1` log every call).

| `DXO_INFERENCE` | DeepPRIME runs on |
|---|---|
| `auto` (default) | follows `DXO_GPU`: NVIDIA → CUDA, else OpenVINO on the Intel GPU, else the NPU; `DXO_GPU=intel` → Intel GPU, else NPU (the dGPU stays asleep); DirectML if none works |
| `gpu`, `npu`, `cuda`, `cpu` | that backend; a list such as `gpu,cuda` takes the first that works |
| `dml` | the original WinML / DirectML path |

Packages (Arch / CachyOS): `openvino openvino-intel-gpu-plugin` (Intel GPU, needs `intel-compute-runtime`),
`openvino-intel-npu-plugin intel-npu-driver intel-npu-compiler` (NPU; the driver's udev rule restricts
`/dev/accel/accel0` to group `render`: `sudo usermod -aG render $USER`, then log in again),
`onnxruntime-opt-cuda` (NVIDIA; pulls in CUDA + cuDNN, ≈ 7 GB). `setup.sh` builds `dxo-inferd` when
ONNX Runtime's headers are installed (the OpenVINO backends when OpenVINO's are); otherwise run
`src/inferd/build.sh`.

PhotoLab's own NPU / OpenVINO support can't be used instead: it belongs to the Windows ML path in
`InferenceHelpersProviderOnnx.dll`, which PhotoLab 8.22 doesn't ship (and Windows ML needs the
Windows App SDK and Microsoft Store downloads).

### All tweaks applied by `setup.sh`

1. DLL overrides `d3d9, dxgi, d3d11, d3d10core, d3d12, d3d12core = native` (DXVK + vkd3d-proton).
2. WPF hardware rendering: `HKCU\Software\Microsoft\Avalon.Graphics\DisableHWAcceleration = 0`. WPF draws
   the whole UI, including the viewer's image tiles, through Direct3D 9. With Wine's own d3d9 the
   hardware path draws transparent windows (splash, popups) black, so software rendering used to be
   forced. With DXVK's d3d9 it renders correctly. Zooming the viewer at 3840×2400 then needs about
   40 % less CPU (19.2 → 11.3 core-seconds for the same zoom sequence), and WPF's render thread is no
   longer pegged (67 % → 27 % of a core). In software mode, WPF's rasterizer `wpfgfx` took 38 % of all
   CPU while zooming. WPF draws dropdowns and menus as layered windows: it renders them with D3D9 and
   copies the pixels out via GDI, without ever presenting the swap chain it made for them. DXVK would
   still create a Vulkan surface for that window, and Wine's never-presented, black Vulkan child window
   would cover the popup. So `bin/dxo-env.sh` sets `DXVK_CONFIG="d3d9.deferSurfaceCreation = True"`.
3. Windows 10 version (winetricks lowers it during the .NET install).
4. `corefonts`: otherwise some UI characters render as boxes.
5. The shims above.
6. `HKCU\Software\Wine\WineDbg\ShowCrashDialog = 0`: PhotoLab's WPF/WebView2 teardown throws an
   unhandled .NET exception on exit, after settings and the database are saved. This only hides Wine's popup.
7. EdgeUpdate services disabled (they keep `wineserver` alive forever); WebView2 itself keeps working.
8. `ngen executeQueuedItems` so .NET assemblies are precompiled (faster start).
9. Launchers: DPI follows the desktop (Wayland: 96 × the primary monitor's scale from GNOME's DisplayConfig;
   X11: `Xft.dpi`; `DXO_DPI=<n>` or `off` to override), shader caches in
   `~/.cache/dxo-photolab`, `winemenubuilder` disabled, Linux paths converted for "Open with".
10. Exit watchdog in `bin/photolab`. Under Wine PhotoLab never exits by itself, in both software and
   hardware WPF mode. Its shutdown closes every service (database and settings saved) and logs
   `Closing service 'ServiceLocator'` last. Then the main thread blocks in WPF's window teardown, and
   the window turns black. The launcher watches the log and ends the process 5 s after that line
   (`DXO_EXIT_GRACE=<s>`, `0` disables it).
11. GPU selection in `bin/dxo-env.sh`. PhotoLab picks GPUs itself: its D3D12 engine and DeepPRIME's auto
   selection chose the Intel iGPU over an NVIDIA dGPU. So the launchers restrict what DXVK (D3D9/D3D11/DXGI)
   and vkd3d-proton (D3D12: engine and DeepPRIME) expose, via `DXVK_FILTER_DEVICE_NAME` /
   `VKD3D_FILTER_DEVICE_NAME`. With the default `DXO_GPU=auto`, that's the NVIDIA GPU if its kernel driver
   (`/proc/driver/nvidia/gpus`) and Vulkan ICD are present, otherwise every GPU. `DXO_GPU=nvidia|intel|amd|
   <name substring>|all` overrides. The dGPU then stays powered while PhotoLab runs; use `DXO_GPU=intel` to
   save battery.
12. Display driver in `bin/dxo-env.sh` (`dxo_select_display`). On a Wayland session the launchers hide
   `DISPLAY` from Wine, so Wine uses its native Wayland driver instead of X11 on Xwayland. Wine 11's driver
   supports fractional scaling (`wp_fractional_scale_v1` + `wp_viewporter`), real popups (`xdg_popup`), text
   input, cursor shapes and Wayland colour management. The DPI then follows the primary monitor's scale
   (tweak 9), so PhotoLab renders at, e.g., 128 DPI on a 133 % screen and Wine shows its pixels 1:1 instead
   of having GNOME stretch a 96 DPI window. The first Wine process of a session picks the driver, so the
   switch happens before the DPI sync. GNOME lacks two optional protocols Wine logs about at start-up:
   window icons (`xdg_toplevel_icon_manager_v1`) and full clipboard sync (`zwlr_data_control_manager_v1`;
   copy/paste works while a Wine window has focus). `DXO_WAYLAND=0` goes back to X11/Xwayland.

## Layout

| Path | What |
|---|---|
| `prefix/` | Wine prefix (≈ 6 GB). PhotoLab: `drive_c/Program Files/DxO/DxO PhotoLab 8` |
| `bin/` | `photolab`, `filmpack`, shared `dxo-env.sh` |
| `setup.sh` | Reproducible from-scratch install |
| `src/` | The three shims and the WinML bridge (source, `build.sh`, prebuilt DLL); `inferd/` = native inference server |
| `share/` | `.desktop` files + icons (installed to `~/.local/share/applications`, registered for RAW MIME types) |
| `tools/` | `dml_test.py` + `run-dml-test.sh` (DirectML vs CPU), `gpu-time.sh`, `make-bench-model.py` (model for `dxo-inferd bench`) |
| `installer/` | Original DxO installers (the Windows `.exe` files are used) |

Logs: `prefix/drive_c/users/$USER/AppData/Local/DxO/DxO PhotoLab 8/Logs/` (`DxO.PhotoLab.txt`; `DopCor.txt` = export/DeepPRIME process).

## Known limitations

* **OpenCL option greyed out ("Your graphics card does not support OpenCL").** This is by design in PL 8.22,
  not a Wine problem. PhotoLab configures its engine with `OpenCLActivationForced` + `OpenCLLimitationD3D12`
  (see `DopCor.txt`). With that pair, `DxO::Engine::Initialize` starts its Direct3D 12 GPU engine and never
  initialises OpenCL, so no OpenCL device is ever probed. Adding an OpenCL ICD doesn't help: a Windows ICD on
  top of Wine's `opencl.dll` was built and worked on both GPUs through the Khronos loader, but PhotoLab never loaded it.
* PhotoLab's *DeepPRIME acceleration* preference still lists only the D3D12 GPUs. With the bridge active it
  doesn't choose the inference device any more (`DXO_INFERENCE` does), except that *Use CPU only* keeps
  inference on the CPU.
* Without the bridge, DeepPRIME on DirectML is slow (Intel iGPU about 1.3× faster than the CPU, see above).
* PhotoLab doesn't exit by itself after closing (see tweak 10). Start it via `bin/photolab` or the menu entry so
  the watchdog ends it; otherwise end it with `source bin/dxo-env.sh && wineserver -k`.
* Analytics (Mixpanel) requests fail if your DNS blocks them; harmless.
* System `wine-staging` updates can change behaviour. Re-test with `DXO_DEBUG=1`, or pin a build via `WINE=`.
  If a future Wine implements `RandomAccessStreamReference.CreateFromStream`, the streamref shim can be dropped.

## Troubleshooting

* **Nothing appears / "already running"**: PhotoLab is single-instance. `source bin/dxo-env.sh && wineserver -k`.
* **DeepPRIME export fails with 0x80004001**: the streamref shim isn't registered (check the `DllPath` above).
* **DeepPRIME is as slow as before / native inference not used**: check `~/.cache/dxo-photolab/logs/winml-bridge.log`
  ("bridge active" vs "not reachable") and `dxo-inferd.log`; `src/inferd/dxo-inferd list` shows which backends
  work. `npu` needs access to `/dev/accel/accel0` (`sudo usermod -aG render $USER`, then log in again). Arch's
  `onnxruntime-opt-cuda` 1.29.0-3 lacks its cuDNN dependency entry; `dxo-inferd` preloads `libcudnn.so.9` to work around it.
* **DeepPRIME fails with the bridge**: compare with `DXO_INFERENCE=dml bin/photolab`. Calls the bridge doesn't
  implement are logged as "not implemented: …" in `winml-bridge.log`.
* **DeepPRIME uses the CPU**: Preferences → Performance → DeepPRIME acceleration → *Auto* or the GPU (with an
  NVIDIA dGPU only that one is listed, see tweak 11),
  check `DopCor.txt` for `selected inference device`, run `tools/run-dml-test.sh`, watch `tools/gpu-time.sh` during an export.
* **UI too small/large**: `DXO_DPI=144 bin/photolab` (the value is stored in the prefix).
* **Problems with native Wayland** (popups, menus, dialogs placed oddly, drag & drop, blurry or wrongly sized
  UI): compare with `DXO_WAYLAND=0 bin/photolab` (X11 via Xwayland). Close all DxO windows first; the first
  Wine process decides the display driver for the session (`source bin/dxo-env.sh && wineserver -k`).
* **Black dropdowns / menus**: start PhotoLab via `bin/photolab` (it sets `DXVK_CONFIG`, see tweak 2).
* **Hover highlights stick / flicker (top bar, palette switcher)**: the `d3d9.dll` proxy is missing from the
  PhotoLab folder (shim 3; a PhotoLab update may remove it). Re-run the shim step of `setup.sh` or copy
  `src/d3d9-fullpresent/d3d9.dll` there. With `DXO_DEBUG=1`, DXVK's `DxO.PhotoLab_d3d9.log` must not contain
  "Using GDI for swapchain presentation".
* **Window stays black after closing**: the exit watchdog isn't running (PhotoLab started without
  `bin/photolab`). Run `source bin/dxo-env.sh && wineserver -k`.
* **Black windows / broken UI drawing**: check that `d3d9` is overridden to `native` (DXVK). As a fallback, set
  `HKCU\Software\Microsoft\Avalon.Graphics\DisableHWAcceleration` to `1` (software WPF: slower zooming, but always correct).
* **Updating DXVK / vkd3d-proton**: `DXVK_VER=x.y VKD3D_VER=x.y ./setup.sh --no-dxo`.
