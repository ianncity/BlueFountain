# BlueFountain

Dual-PC real-time vision, per-tracklet temporal memory, ABCurves motion planning, and MAKCU HID controller.

## Repository Layout

- **`release/`** — Ready-to-run binary bundles committed directly in the repo (`release/DisplayHelper/`, `release/PC2/` for Windows, and `release/PC2-ubuntu/` for Ubuntu 24.04+ x86_64) containing compiled binaries, shared libraries, configs, `abcurves_models/`, and `model/detector.onnx`.
- **`DisplayHelper/`** — Game-PC display helper (`display_helper.exe`, ~240 KB standalone).
  - DXGI Desktop Duplication (`IDXGIOutput5::DuplicateOutput1` / `IDXGIOutputDuplication`), center `736×736` crop, `4:4:4` JPEG (`quality = 90`, ~20 Mbps @ 30 Hz) MTU-safe `"BF02"` UDP chunks with XOR parity FEC.
  - Strictly RAM-only: zero disk writes, zero overlays/hooks, zero mouse/input crates or APIs.
- **`PC2/`** — Cross-platform inference & control host (`pc2_controller.exe` on Windows, `pc2_controller` on Ubuntu Linux).
  - Prevents OS sleep on Windows (`SetThreadExecutionState`) and sets 1 ns timer slack on Linux (`PR_SET_TIMERSLACK`).
  - Includes a built-in PC2-only live terminal diagnostics view (`[diagnostics]` in `pc2.toml`) showing RX FPS and drops, vision timings, active tracks, and MAKCU status. The frame line shows estimated capture-to-result time, time spent before vision, and the age of the observation when the next movement is written to MAKCU.
  - Reassembles `"BF02"` UDP frames (`zune-jpeg` SIMD `4:4:4` decode + legacy LZ4 support) with XOR FEC recovery, applies PC2-side image conditioning (`CAS 0.25`, `contrast 1.15`, `saturation 1.22`), and runs 6-class YOLO26 (`head`, `torso`, `legs`, `alibi`, `kill`, `dead`) via DirectML on Windows or WebGPU/Vulkan (`libonnxruntime.so`, with automatic CPU fallback) on Linux.
  - PC2 benchmarks execution backends at startup using the configured model size. The default model uses a 640 x 640 input. On Linux, the CPU probe also measures a 640 x 640 variant that uses INT8 for selected convolution layers and keeps the early layers and detection head in float. The INT8 variant is eligible if its probe latency is at least 10% lower than the float model on the same CPU backend. Diagnostics show the selected backend and timing.
  - When probing the built-in CPU backend, PC2 compares ordinary thread waits against a 50 microsecond spin window. On four-core hosts it also tries three inference threads to leave room for frame reception and mouse output. The three-thread profile can take priority within the 28 ms vision budget when its measured probe time is within 1.5 ms of the faster profile.
  - When inference exceeds 35 ms, the receive thread can match a recent detector-confirmed head in newer decoded frames while the button is held. A first match must fall within 180 ms of the detection. Consecutive matches can continue for up to 240 ms and must pass texture and ambiguity checks. Matching background motion across separate patches keeps camera pan and recoil out of the target velocity estimate. `Interframe` on the diagnostics panel reports these updates separately from model FPS.
  - From `PC2/`, run `cargo test --release realtime_30hz_replay -- --ignored --nocapture` for a 60-frame offline check of decode, inference, and tracking. It reports conditioning and inference p95 and projects the first software report at the 1 kHz control cadence. Set `PC2_REPLAY_ENFORCE_BUDGET=1` to require all 60 frames and a 50 ms latency budget.
  - Set `PC2_REPLAY_MODEL_SIDE` to `448`, `512`, or `640` for both `realtime_30hz_replay` and `recorded_frames_reach_abcurves`. The latter checks annotated head positions and decoy rejection on recorded JPEGs. Set `PC2_REPLAY_COMMITMENT_MS` to `8`, `16`, or `32` for `closed_loop_tracking_replay` to compare the motion profiles.
  - On Linux, run `cargo test --release recorded_cpu_inference_profiles -- --ignored --nocapture` to compare FP32 and INT8 at 640 px across CPU thread counts on the same recorded frames. The test reports conditioning plus inference p50 and p95 and checks annotated heads and decoy rejection. It includes OpenVINO CPU profiles when the selected ONNX Runtime library provides OpenVINO.
  - For a human aim comparison, set `PC2_REPLAY_TRAJECTORIES` to an output CSV path and run `cargo test --release aim_trajectory_reference_replay -- --ignored --nocapture` from `PC2/`. Save the study's [trials.csv.xz](https://osf.io/download/5zn4h/) and [trackers.csv.xz](https://osf.io/download/2aqm4/) in one directory, then run `python tests/compare_aim_reference.py <study-directory> <replay-csv>` with NumPy installed. The comparison measures elapsed time from movement onset to 95% progress, relative peak timing, and path length on a shared 10 ms time grid. The study sample uses successful hit-to-hit intervals of 0.15 to 2 seconds with at least 25 raw units of displacement.
  - **10-frame per-tracklet memory (`PC2/src/memory.rs`):** 2-level sub-pixel masked CMC, `OneEuroFilter` smoothing, manual target switching, crosshair-gated 1–4 frame `kill` pulse & vanished-corpse isolation, closest-visible-part (`legs`/`torso`) -> `154–196 ms` head migration, firing calibration freeze, and online X/Y `counts_per_pixel` adaptation.
  - **Motion & Hardware (`PC2/src/curve.rs`, `PC2/src/makcu_out.rs`):** Pure `ABCurves` (`dexmEl/ABCurves-Lib` Continuous Planner, `8 ms` commitment — `abcurves.dll` embedded model on Windows, `libabcurves.so.1` + `abcurves_models/` on Linux) with one native sample per 1 ms report. PC2 timestamps observations, compensates for recorded camera movement during frame processing, and uses a stationary deadband to suppress detector jitter. The **MAKCU** output is gated by Right Mouse Button hold.

## Quick Setup

### 1. PC1 (Game PC)
Copy `release/DisplayHelper/` (`display_helper.exe` + `display_helper.toml`) to PC1 (or build from source with `cargo build --release` in `DisplayHelper/`) and run `display_helper.exe`. By default (`peer_addr = "auto"`), PC1 auto-discovers PC2 on the LAN over UDP port `29736` (zero IP config needed).

- **Fullscreen capture:** Keep Windows **Fullscreen Optimizations** enabled (default on Windows 10/11 — do not tick *"Disable fullscreen optimizations"* in the game `.exe` compatibility properties, or legacy Exclusive Fullscreen bypasses DWM and causes `DXGI_ERROR_ACCESS_LOST` on Desktop Duplication). `display_helper.exe` supports `DuplicateOutput1` (8-bit/10-bit/HDR fullscreen) and Borderless Windowed with automatic mode-switch recovery.

### 2. PC2 (Windows Laptop)
Ensure Windows stays active when the lid is closed (one-time power config):
```powershell
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```
Set your mouse's polling rate to **`1000 Hz`** (saved to onboard memory), plug the mouse through the **MAKCU** board connected to PC2, copy `release/PC2/` (`pc2_controller.exe`, `abcurves.dll`, `DirectML.dll`, `pc2.toml`, and `model/detector.onnx`) to PC2, and run `pc2_controller.exe` (allow Windows Firewall Private-network UDP port `29736` on PC2 for auto-discovery).

### 3. PC2 (Ubuntu Linux Laptop, 24.04+ x86_64)

On the build machine, run `bash PC2/tests/package_linux_replay.sh /path/to/pc2-linux-replay.tar.gz` from the repository root. Extract the archive on the laptop and run `bash pc2-linux-replay/run-replay.sh`. The runner verifies the archive contents and writes a report with the host CPU, precision and thread benchmarks, recorded accuracy, 30 Hz timing, and offline tracking results. Each check records pass or fail, and the runner returns a nonzero status if any check fails. Set `ORT_DYLIB_PATH` to an installed OpenVINO-enabled ONNX Runtime library to measure it. The bundled ABCurves library requires glibc 2.38 or newer.

1. **Grant serial access for MAKCU (`/dev/ttyACM*`):**
   ```bash
   sudo usermod -aG dialout "$USER"
   ```
   Log out and back in once so `/dev/ttyACM0` opens without `sudo`.
2. **Allow UDP port `29736` (if `ufw` is enabled):**
   ```bash
   sudo ufw allow 29736/udp
   ```
3. **Ensure Vulkan / OpenCL GPU runtime:**
   - Ubuntu Desktop includes `mesa-vulkan-drivers` (`libvulkan1`) out of the box.
   - **Intel UHD / Iris / Arc GPUs (including UHD 600):** Run `./setup_intel_gpu.sh` inside `release/PC2-ubuntu/`. The script selects the matching OpenCL driver, verifies the GPU is visible, and installs the OpenVINO runtime. Log out and back in after a group change.
4. **Run `release/PC2-ubuntu/`:**
   Copy `release/PC2-ubuntu/` (`pc2_controller`, `libonnxruntime.so`, `libabcurves.so.1`, `setup_intel_gpu.sh`, `abcurves_models/`, `pc2.toml`, `model/detector.onnx`) to the Ubuntu laptop, set mouse polling to **`1000 Hz`** (onboard memory) plugged through **MAKCU**, and start it:
   ```bash
   cd PC2-ubuntu
   chmod +x pc2_controller libabcurves.so.1 libonnxruntime.so setup_intel_gpu.sh   # if copied via USB/Windows
   ./setup_intel_gpu.sh   # recommended on Intel UHD/Iris laptops for GPU FP16 acceleration
   systemd-inhibit --what=handle-lid-switch:sleep:idle ./pc2_controller
   ```
   *(To build from source on Ubuntu: `sudo apt install pkg-config libudev-dev` and run `cargo build --release` in `PC2/` — prebuilt `PC2/vendor/abcurves/lib/linux-x64/libabcurves.so` and `models/` are already included.)*
