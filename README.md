# BlueFountain

Dual-PC real-time vision, per-tracklet temporal memory, ABCurves motion planning, and MAKCU HID controller.

## Repository Layout

- **`PC1/`** — Discrete game-PC sender (`pc1_sender.exe`, ~207 KB standalone).
  - Standard Windows DXGI Desktop Duplication (`IDXGIOutputDuplication`), center `736×736` crop, LZ4-compressed MTU-safe UDP chunks.
  - Strictly RAM-only: zero disk writes, zero overlays/hooks, zero mouse/input crates or APIs.
- **`PC2/`** — Inference & control host (`pc2_controller.exe`) for a Windows 10 laptop.
  - Prevents OS sleep while open (`SetThreadExecutionState`).
  - Reassembles UDP frames in RAM, applies PC2-side image conditioning (`CAS 0.25` sharpening + contrast + saturation), and runs 6-class YOLO26 (`head`, `torso`, `legs`, `alibi`, `kill`, `dead`) via DirectML (`PC2/model/detector.onnx`).
  - **10-frame per-tracklet memory (`PC2/src/memory.rs`):** 2-level masked Camera-Motion Compensation (`±224 px`), color-assisted body matching, crosshair-gated 1–4 frame `kill` pulse debounce & vanished-corpse isolation (so killing target `B` never marks enemies `E`/`H` as dead), torso-first-when-closer-then-head stepping, and online X/Y `counts_per_pixel` adaptation.
  - **Motion & Hardware (`PC2/src/curve.rs`, `PC2/src/makcu_out.rs`):** Integrates `abcurves.dll` (`dexmEl/ABCurves-Lib` Continuous Planner) at 1 kHz and emits fire-and-forget moves over a **MAKCU** board at `4,000,000` baud gated by Right Mouse Button hold.
- **Root scripts** — Dataset preparation, training, annotation review, and ONNX export (`manual_annotator.py`, `prepare_full_dataset.py`, `train_model.py`, `export_onnx.py`, `AutoBound.py`).

## Quick Setup

### 1. PC1 (Game PC)
Build with `cargo build --release` in `PC1/` and run `pc1_sender.exe`. By default (`pc2_addr = "auto"` in `PC1/pc1.toml`), PC1 automatically discovers PC2 on the LAN over UDP port `29736` (zero IP config needed). Run the game in **Borderless Windowed** mode (DWM flip-model) for lowest-latency DXGI Desktop Duplication capture without `DXGI_ERROR_ACCESS_LOST` or black frames on focus transitions.

### 2. PC2 (Windows 10 Laptop)
Ensure Windows stays active when the lid is closed (one-time power config):
```powershell
powercfg /setacvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setdcvalueindex SCHEME_CURRENT SUB_BUTTONS LIDACTION 0
powercfg /setactive SCHEME_CURRENT
```
Plug the mouse through the **MAKCU** board connected to PC2, place `pc2_controller.exe` alongside `abcurves.dll`, `DirectML.dll`, `pc2.toml`, and `model/detector.onnx`, and run `pc2_controller.exe` (allow Windows Firewall private-network UDP port `29736` on PC2 so auto-discovery succeeds).
