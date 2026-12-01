//! 6 Mbaud Medius (MAKCU replacement firmware) USB HID controller with event-driven button gate.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use medius::{
    Blanket, Button, CatchFilter, Class, Device, DeviceKind, Direction, EmitPace, Input,
    InputStream, LOCK_SCALE_PASS, StreamCloser, Usage, find_medius,
};

use crate::config::MakcuConfig;

/// Thread-safe handle to the Medius serial bridge on PC2.
pub struct MakcuBridge {
    device: Arc<Device>,
    port_name: String,
    summary: String,
    gate_pressed: Arc<AtomicBool>,
    gate_epoch: Arc<AtomicU64>,
    left_pressed: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    sent_dx: Arc<AtomicI32>,
    sent_dy: Arc<AtomicI32>,
    _watcher_stop: Arc<AtomicBool>,
    _closer: Option<StreamCloser>,
}

impl MakcuBridge {
    /// Connects to a Medius-flashed MAKCU box, configures optional passthrough scale/poll rate,
    /// and subscribes to native mouse button events.
    pub fn connect(cfg: &MakcuConfig) -> Result<Self, String> {
        let port_name = resolve_port_path(&cfg.port)?;
        let dev = Arc::new(
            Device::open(&port_name).map_err(|e| format!("Medius open {port_name} failed: {e}"))?,
        );

        let gate_btn = parse_button(&cfg.gate_button);
        let mouse_scale = cfg.mouse_scale.clamp(1, 255);
        let force_poll_hz = cfg.force_poll_hz.min(1000);

        if force_poll_hz > 0 {
            apply_forced_poll_rate(&dev, force_poll_hz)?;
        }

        if mouse_scale != LOCK_SCALE_PASS {
            dev.scale_all(Blanket::Aim, Direction::Both, mouse_scale)
                .map_err(|e| format!("Medius mouse_scale ({mouse_scale}%) failed: {e}"))?;
        } else {
            let _ = dev.unlock_all(Blanket::Aim, Direction::Both);
        }

        let summary = build_summary(&dev, mouse_scale);

        let stream = dev
            .input_events([CatchFilter::watch_class(Class::Button)])
            .map_err(|e| format!("Medius button catch failed: {e}"))?;
        let closer = stream.closer();

        let gate_pressed = Arc::new(AtomicBool::new(false));
        let gate_epoch = Arc::new(AtomicU64::new(0));
        let left_pressed = Arc::new(AtomicBool::new(false));
        let connected = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));

        spawn_button_watcher(
            Arc::clone(&dev),
            gate_btn,
            Arc::clone(&gate_pressed),
            Arc::clone(&gate_epoch),
            Arc::clone(&left_pressed),
            Arc::clone(&connected),
            Arc::clone(&stop),
            stream,
        );

        Ok(Self {
            device: dev,
            port_name,
            summary,
            gate_pressed,
            gate_epoch,
            left_pressed,
            connected,
            sent_dx: Arc::new(AtomicI32::new(0)),
            sent_dy: Arc::new(AtomicI32::new(0)),
            _watcher_stop: stop,
            _closer: Some(closer),
        })
    }

    pub fn port_name(&self) -> &str {
        &self.port_name
    }

    pub fn summary(&self) -> &str {
        &self.summary
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::Relaxed)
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

    /// Emits a fire-and-forget relative HID movement `(dx, dy)` over Medius 6 Mbaud serial.
    pub fn move_xy(&self, dx: i32, dy: i32) {
        if dx == 0 && dy == 0 {
            return;
        }
        let cx = dx.clamp(-32767, 32767) as i16;
        let cy = dy.clamp(-32767, 32767) as i16;
        if self.device.move_rel(cx, cy).is_ok() {
            self.sent_dx.fetch_add(i32::from(cx), Ordering::Relaxed);
            self.sent_dy.fetch_add(i32::from(cy), Ordering::Relaxed);
        } else {
            self.connected.store(false, Ordering::Relaxed);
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
        if let Some(closer) = self._closer.take() {
            closer.close();
        }
        let _ = self.device.reset();
    }
}

fn resolve_port_path(port_cfg: &str) -> Result<String, String> {
    if !port_cfg.eq_ignore_ascii_case("auto") && !port_cfg.trim().is_empty() {
        return Ok(port_cfg.trim().to_owned());
    }
    let boxes = Device::list();
    if let Some(mouse_box) = boxes
        .iter()
        .find(|b| b.device.as_ref().is_some_and(|d| d.kind == DeviceKind::Mouse))
        .or_else(|| boxes.first())
    {
        return Ok(mouse_box.port.path.clone());
    }
    if let Some(port) = find_medius().into_iter().next() {
        return Ok(port.path);
    }
    Err("no Medius device found (check USB2 CH343 connection)".to_owned())
}

fn apply_forced_poll_rate(dev: &Device, force_poll_hz: u16) -> Result<(), String> {
    let imp = dev
        .query_imperfect()
        .map_err(|e| format!("Medius query_imperfect failed: {e}"))?;
    let emit = dev
        .query_emit_pace()
        .map_err(|e| format!("Medius query_emit_pace failed: {e}"))?;

    let mut recloned = false;
    if !imp.allowed {
        dev.allow_imperfect_clones(true)
            .map_err(|e| format!("Medius allow_imperfect_clones failed: {e}"))?;
        recloned = true;
    }
    let pace = match emit.mode {
        EmitPace::Fixed(h) if h < force_poll_hz => EmitPace::Interval,
        other => other,
    };
    if emit.force_hz != Some(force_poll_hz) || pace != emit.mode {
        dev.set_emit_pace(pace, Some(force_poll_hz))
            .map_err(|e| format!("Medius set_emit_pace(force_hz={force_poll_hz}) failed: {e}"))?;
        recloned = true;
    }

    if recloned {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            thread::sleep(Duration::from_millis(150));
            if let Ok(h) = dev.query_health()
                && h.clone_configured
            {
                break;
            }
        }
    }
    Ok(())
}

fn build_summary(dev: &Device, mouse_scale: i16) -> String {
    let ver_str = dev
        .query_version()
        .map_or_else(|_| "fw ?".to_owned(), |v| v.to_string());
    let clone_str = match dev.device_info() {
        Ok(info) if info.is_cloned() => format!("{info}"),
        _ => "uncloned".to_owned(),
    };
    let rate_str = match dev.query_rate() {
        Ok(r) if r.poll_period_us > 0 => {
            let clone_hz = (1_000_000.0 / f64::from(r.poll_period_us)).round() as u32;
            match r.native_hz() {
                Some(nhz) => format!("poll {clone_hz}Hz (native {nhz:.0}Hz)"),
                None => format!("poll {clone_hz}Hz"),
            }
        }
        _ => "poll ?".to_owned(),
    };
    format!("Medius {ver_str}, {clone_str}, {rate_str}, scale {mouse_scale}%")
}

#[allow(clippy::too_many_arguments)]
fn spawn_button_watcher(
    device: Arc<Device>,
    gate_btn: Button,
    gate_pressed: Arc<AtomicBool>,
    gate_epoch: Arc<AtomicU64>,
    left_pressed: Arc<AtomicBool>,
    connected: Arc<AtomicBool>,
    stop: Arc<AtomicBool>,
    stream: InputStream,
) {
    let gate_usage = Usage::from(gate_btn);
    let left_usage = Usage::from(Button::LEFT);
    thread::spawn(move || {
        let mut last_health = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            if let Some(ev) = stream.recv_timeout(Duration::from_millis(25)) {
                match ev.input {
                    Input::Press(u) => {
                        if u == gate_usage && !gate_pressed.swap(true, Ordering::Relaxed) {
                            gate_epoch.fetch_add(1, Ordering::Relaxed);
                        }
                        if u == left_usage {
                            left_pressed.store(true, Ordering::Relaxed);
                        }
                    }
                    Input::Release(u) => {
                        if u == gate_usage && gate_pressed.swap(false, Ordering::Relaxed) {
                            gate_epoch.fetch_add(1, Ordering::Relaxed);
                        }
                        if u == left_usage {
                            left_pressed.store(false, Ordering::Relaxed);
                        }
                    }
                    Input::Motion { .. } => {}
                }
            }

            if !stream.is_connected() {
                connected.store(false, Ordering::Relaxed);
                clear_buttons(&gate_pressed, &gate_epoch, &left_pressed);
                break;
            }

            if last_health.elapsed() >= Duration::from_secs(1) {
                let ok = device
                    .query_health()
                    .is_ok_and(|h| h.link_up && h.clone_configured && h.mouse_attached);
                connected.store(ok, Ordering::Relaxed);
                if !ok {
                    clear_buttons(&gate_pressed, &gate_epoch, &left_pressed);
                }
                last_health = Instant::now();
            }
        }
    });
}

fn clear_buttons(gate_pressed: &AtomicBool, gate_epoch: &AtomicU64, left_pressed: &AtomicBool) {
    if gate_pressed.swap(false, Ordering::Relaxed) {
        gate_epoch.fetch_add(1, Ordering::Relaxed);
    }
    left_pressed.store(false, Ordering::Relaxed);
}

fn parse_button(name: &str) -> Button {
    match name.trim().to_ascii_lowercase().as_str() {
        "left" => Button::LEFT,
        "middle" => Button::MIDDLE,
        "side1" | "x1" => Button::SIDE1,
        "side2" | "x2" => Button::SIDE2,
        _ => Button::RIGHT,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_button_variants() {
        assert_eq!(parse_button("left"), Button::LEFT);
        assert_eq!(parse_button("LEFT"), Button::LEFT);
        assert_eq!(parse_button(" middle "), Button::MIDDLE);
        assert_eq!(parse_button("side1"), Button::SIDE1);
        assert_eq!(parse_button("X1"), Button::SIDE1);
        assert_eq!(parse_button("side2"), Button::SIDE2);
        assert_eq!(parse_button("x2"), Button::SIDE2);
        assert_eq!(parse_button("right"), Button::RIGHT);
        assert_eq!(parse_button("unknown"), Button::RIGHT);
    }
}
