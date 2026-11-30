//! 4 Mbaud MAKCU USB HID controller with event-driven button gate and auto-reconnect.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use makcu::crossbeam_channel::Receiver;
use makcu::{Button, ButtonMask, ConnectionState, Device, DeviceConfig};

use crate::config::MakcuConfig;

/// Thread-safe handle to the MAKCU serial bridge on PC2.
pub struct MakcuBridge {
    device: Arc<Device>,
    gate_pressed: Arc<AtomicBool>,
    gate_epoch: Arc<AtomicU64>,
    left_pressed: Arc<AtomicBool>,
    sent_dx: Arc<AtomicI32>,
    sent_dy: Arc<AtomicI32>,
    _watcher_stop: Arc<AtomicBool>,
}

impl MakcuBridge {
    /// Connects to MAKCU at 4 Mbaud (auto-detect or explicit `COMx`) and subscribes to button events.
    pub fn connect(cfg: &MakcuConfig) -> Result<Self, String> {
        let port = if cfg.port.eq_ignore_ascii_case("auto") || cfg.port.trim().is_empty() {
            None
        } else {
            Some(cfg.port.trim().to_owned())
        };
        let gate_btn = parse_button(&cfg.gate_button);

        let dev = Arc::new(
            Device::with_config(DeviceConfig {
                port,
                try_4m_first: true,
                command_timeout: Duration::from_millis(250),
                reconnect: true,
                reconnect_backoff: Duration::from_millis(150),
                fire_and_forget: true,
            })
            .map_err(|e| format!("MAKCU connect failed: {e}"))?,
        );

        let _ = dev.enable_button_stream();
        let btn_rx = dev.button_events();
        let conn_rx = dev.connection_events();
        let initial_pressed = dev.button_state(gate_btn).unwrap_or(false);
        let initial_left = dev.button_state(Button::Left).unwrap_or(false);

        let gate_pressed = Arc::new(AtomicBool::new(initial_pressed));
        let gate_epoch = Arc::new(AtomicU64::new(0));
        let left_pressed = Arc::new(AtomicBool::new(initial_left));
        let stop = Arc::new(AtomicBool::new(false));
        spawn_button_watcher(
            Arc::clone(&dev),
            gate_btn,
            Arc::clone(&gate_pressed),
            Arc::clone(&gate_epoch),
            Arc::clone(&left_pressed),
            Arc::clone(&stop),
            btn_rx,
            conn_rx,
        );

        Ok(Self {
            device: dev,
            gate_pressed,
            gate_epoch,
            left_pressed,
            sent_dx: Arc::new(AtomicI32::new(0)),
            sent_dy: Arc::new(AtomicI32::new(0)),
            _watcher_stop: stop,
        })
    }

    pub fn port_name(&self) -> String {
        self.device.port_name()
    }

    pub fn is_connected(&self) -> bool {
        self.device.is_connected()
    }

    #[inline]
    pub fn is_gate_held(&self) -> bool {
        self.gate_pressed.load(Ordering::Relaxed)
    }

    /// Increments on every gate press/release transition so fast taps are never missed by polling.
    #[inline]
    pub fn gate_epoch(&self) -> u64 {
        self.gate_epoch.load(Ordering::Relaxed)
    }

    /// True while left mouse button (firing/spraying) is physically pressed on the passthrough mouse.
    #[inline]
    pub fn is_firing(&self) -> bool {
        self.left_pressed.load(Ordering::Relaxed)
    }

    /// Emits a non-blocking fire-and-forget relative HID movement `(dx, dy)` over 4 Mbaud serial.
    pub fn move_xy(&self, dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        let cx = dx.clamp(-32767, 32767);
        let cy = dy.clamp(-32767, 32767);
        if self.device.ff().move_xy(cx, cy).is_ok() {
            self.sent_dx.fetch_add(cx, Ordering::Relaxed);
            self.sent_dy.fetch_add(cy, Ordering::Relaxed);
        }
    }

    /// Atomically swaps out accumulated sent `(dx, dy)` counts since the last frame.
    #[inline]
    pub fn take_sent_counts(&self) -> (i32, i32) {
        (
            self.sent_dx.swap(0, Ordering::Relaxed),
            self.sent_dy.swap(0, Ordering::Relaxed),
        )
    }
}

impl Drop for MakcuBridge {
    fn drop(&mut self) {
        self._watcher_stop.store(true, Ordering::Relaxed);
        let _ = self.device.disable_button_stream();
        self.device.disconnect();
    }
}

fn sync_stream_state(
    device: &Device,
    gate_btn: Button,
    gate_pressed: &AtomicBool,
    gate_epoch: &AtomicU64,
    left_pressed: &AtomicBool,
    force: bool,
) {
    if !device.is_connected() {
        return;
    }
    if force || !device.button_stream_state().unwrap_or(true) {
        let _ = device.enable_button_stream();
        if let Ok(state) = device.button_state(gate_btn) {
            let prev = gate_pressed.swap(state, Ordering::Relaxed);
            if prev != state {
                gate_epoch.fetch_add(1, Ordering::Relaxed);
            }
        }
        if let Ok(left) = device.button_state(Button::Left) {
            left_pressed.store(left, Ordering::Relaxed);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_button_watcher(
    device: Arc<Device>,
    gate_btn: Button,
    gate_pressed: Arc<AtomicBool>,
    gate_epoch: Arc<AtomicU64>,
    left_pressed: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    btn_rx: Receiver<ButtonMask>,
    conn_rx: Receiver<ConnectionState>,
) {
    thread::spawn(move || {
        let mut last_health = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            if let Ok(mask) = btn_rx.recv_timeout(Duration::from_millis(25)) {
                let held = mask.is_pressed(gate_btn);
                let prev = gate_pressed.swap(held, Ordering::Relaxed);
                if prev != held {
                    gate_epoch.fetch_add(1, Ordering::Relaxed);
                }
                left_pressed.store(mask.left(), Ordering::Relaxed);
            }
            while let Ok(state) = conn_rx.try_recv() {
                match state {
                    ConnectionState::Connected => {
                        sync_stream_state(&device, gate_btn, &gate_pressed, &gate_epoch, &left_pressed, true);
                        last_health = Instant::now();
                    }
                    _ => {
                        if gate_pressed.swap(false, Ordering::Relaxed) {
                            gate_epoch.fetch_add(1, Ordering::Relaxed);
                        }
                        left_pressed.store(false, Ordering::Relaxed);
                    }
                }
            }
            if last_health.elapsed() >= Duration::from_secs(2) {
                sync_stream_state(&device, gate_btn, &gate_pressed, &gate_epoch, &left_pressed, false);
                last_health = Instant::now();
            }
        }
    });
}

fn parse_button(name: &str) -> Button {
    match name.trim().to_ascii_lowercase().as_str() {
        "left" => Button::Left,
        "middle" => Button::Middle,
        "side1" | "x1" => Button::Side1,
        "side2" | "x2" => Button::Side2,
        _ => Button::Right,
    }
}
