# AGENTS.md

Internal notes for agents working in this repo. Runtime-facing wording is deliberately generic; this file is the accurate map of what each innocuous name actually does.

## System

- **`DisplayHelper/`** — PC1 (game PC) sender. DXGI Desktop Duplication, center `256×256` crop, JPEG `4:4:4` (`quality = 90`) + XOR FEC over UDP (`BF02`), auto-discovers PC2 (`BFD1?` / `BFD1!`).
- **`PC2/`** — inference and control host. Reassembles frames, runs the 5-class YOLO26 detector (`256×256`, `128×128` FOV), stateless per-frame target selection, ABCurves motion planning, and MAKCU HID output.
- **`release/DisplayHelper/`** — shipped PC1 bundle.
- **`release/PC2/`** — shipped PC2 bundle.

## Naming map

| Runtime-facing name | Actual meaning |
| --- | --- |
| `display_helper` / `DisplayHelper` | PC1 sender (formerly `pc1_sender` / `PC1`) |
| `display_helper.toml` | Former `pc1.toml` |
| `peer_addr`, `--peer` | PC2 UDP address (formerly `pc2_addr`, `--pc2`) |
| `src/display.rs` | DXGI Desktop Duplication capture (formerly `capture.rs`) |
| `display` config key | Monitor index |
| `Display helper ready` | Sender initialized and streaming |

## Policy

- Keep the exe name, PE metadata (`DisplayHelper/build.rs`), console output, config comments, and CLI flags free of explicit purpose (screen capture, streaming, targeting, game names, PC1/PC2, etc.).
- Repo docs, source comments, identifiers, and tests may stay explicit so agents and developers can work on the real behavior.
- Do not add descriptive text to the PE VERSIONINFO block; `build.rs` intentionally uses only generic display-utility fields.

## Build

```powershell
cd DisplayHelper
cargo build --release
```

Copy `target/release/display_helper.exe` and `display_helper.toml` into `release/DisplayHelper/`.

Release builds use the windows subsystem (no console window). Diagnostics go to `display_helper.log` next to the exe when `log = true`; stop a running instance with `display_helper.exe --stop` (writes a `display_helper.stop` sentinel the instance consumes).

## Run policy

Do not launch `display_helper.exe`, start live capture, or run end-to-end pipelines unless the user explicitly asks. Development is expected to be complete before any run.
