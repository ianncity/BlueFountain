# BlueFountain

Dual-PC real-time vision, per-tracklet temporal memory, ABCurves motion planning, and MAKCU HID controller.

## Repository Layout

- **`release/`** — Ready-to-run binary bundles committed directly in the repo (`release/DisplayHelper/` and `release/PC2/`) containing compiled `.exe`s, DLLs, configs, and `model/detector.onnx`.
- **`DisplayHelper/`** — Game-PC display helper (`display_helper.exe`, ~240 KB standalone).
  - DXGI Desktop Duplication (`IDXGIOutput5::DuplicateOutput1` / `IDXGIOutputDuplication`), center `736×736` crop, `4:4:4` JPEG (`quality = 90`, ~20 Mbps @ 30 Hz) MTU-safe `"BF02"` UDP chunks with XOR parity FEC.
  - Strictly RAM-only: zero disk writes, zero overlays/hooks, zero mouse/input crates or APIs.
- **`PC2/`** — Inference & control host (`pc2_controller.exe`) for a Windows 10 laptop.
  - Prevents OS sleep while open (`SetThreadExecutionState`).
  - Reassembles `"BF02"` UDP frames (`zune-jpeg` SIMD `4:4:4` decode + legacy LZ4 support) with XOR FEC recovery, applies PC2-side image conditioning (`CAS 0.25`, `contrast 1.15`, `saturation 1.22`), and runs 6-class YOLO26 (`head`, `torso`, `legs`, `alibi`, `kill`, `dead`) via DirectML (`PC2/model/detector.onnx`).
  - **10-frame per-tracklet memory (`PC2/src/memory.rs`):** 2-level sub-pixel masked CMC, `OneEuroFilter` smoothing, manual target switching, crosshair-gated 1–4 frame `kill` pulse & vanished-corpse isolation, closest-visible-part (`legs`/`torso`) -> `154–196 ms` head migration, firing calibration freeze, and online X/Y `counts_per_pixel` adaptation.
  - **Motion & Hardware (`PC2/src/curve.rs`, `PC2/src/makcu_out.rs`):** Pure `abcurves.dll` (`dexmEl/ABCurves-Lib` Continuous Planner, `16 ms` commitment) at 1 kHz over a **MAKCU** board at `4,000,000` baud gated by Right Mouse Button hold.

## Quick Setup

### 1. PC1 (Game PC)
Copy `release/DisplayHelper/` (`display_helper.exe` + `display_helper.toml`) to PC1 (or build from source with `cargo build --release` in `DisplayHelper/`) and run `display_helper.exe`. By default (`peer_addr = "auto"`), PC1 auto-discovers PC2 on the LAN over UDP port `29736` (zero IP config needed).

- **Fullscreen capture:** Keep Windows **Fullscreen Optimizations** enabled (default on Windows 10/11 — do not tick *"Disable fullscreen optimizations"* in the game `.exe` compatibility properties, or legacy Exclusive Fullscreen bypasses DWM and causes `DXGI_ERROR_ACCESS_LOST` on Desktop Duplication). `display_helper.exe` supports `DuplicateOutput1` (8-bit/10-bit/HDR fullscreen) and Borderless Windowed with automatic mode-switch recovery.

### 2. PC2 (Windows 10 Laptop)
Ensure Windows stays active when the lid is closed (one-time power config):
```powershell
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```
Set your mouse's polling rate to **`1000 Hz`** (saved to onboard memory), plug the mouse through the **MAKCU** board connected to PC2, copy `release/PC2/` (`pc2_controller.exe`, `abcurves.dll`, `DirectML.dll`, `pc2.toml`, and `model/detector.onnx`) to PC2, and run `pc2_controller.exe` (allow Windows Firewall Private-network UDP port `29736` on PC2 for auto-discovery).
