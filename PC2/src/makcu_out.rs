//! 6 Mbaud Medius (MAKCU replacement firmware) USB HID controller with event-driven button gate.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use medius::{
    Blanket, Button, CatchFilter, Class, Device, DeviceKind, Direction, EmitPace, Input,
    InputStream, LOCK_SCALE_PASS, StreamCloser, Usage, find_medius,
};

use crate::config::MakcuConfig;

#[derive(Clone, Copy, Debug, Default)]
pub struct SentCounts {
    x: i64,
    y: i64,
}

impl SentCounts {
    #[cfg(test)]
    pub(crate) fn from_xy(x: i32, y: i32) -> Self {
        Self { x: i64::from(x), y: i64::from(y) }
    }

    pub fn since(self, earlier: Self) -> (i32, i32) {
        ((self.x - earlier.x) as i32, (self.y - earlier.y) as i32)
    }
}

struct SentHistory {
    total: SentCounts,
    moves: VecDeque<(Instant, SentCounts)>,
}

impl SentHistory {
    fn record(&mut self, at: Instant, dx: i16, dy: i16) {
        self.total.x += i64::from(dx);
        self.total.y += i64::from(dy);
        self.moves.push_back((at, self.total));
        // Retain one older entry as the baseline for the one-second history window.
        while self
            .moves
            .get(1)
            .is_some_and(|(time, _)| at.duration_since(*time) > Duration::from_secs(1))
        {
            self.moves.pop_front();
        }
    }

    fn at(&self, time: Instant) -> SentCounts {
        let end = self.moves.partition_point(|(at, _)| *at <= time);
        if end == 0 {
            SentCounts::default()
        } else {
            self.moves[end - 1].1
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct GateState {
    pub epoch: u64,
    pub opened_at: Option<Instant>,
}

impl GateState {
    fn set(&mut self, pressed: bool) {
        if pressed != self.opened_at.is_some() {
            self.epoch = self.epoch.wrapping_add(1);
            self.opened_at = pressed.then(Instant::now);
        }
    }
}

/// Thread-safe handle to the Medius serial bridge on PC2.
pub struct MakcuBridge {
    device: Arc<Device>,
    port_name: String,
    summary: String,
    gate: Arc<Mutex<GateState>>,
    firing_since: Arc<Mutex<Option<Instant>>>,
    connected: Arc<AtomicBool>,
    sent: Mutex<SentHistory>,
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

        let gate = Arc::new(Mutex::new(GateState::default()));
        let firing_since = Arc::new(Mutex::new(None));
        let connected = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));

        spawn_button_watcher(
            Arc::clone(&dev),
            gate_btn,
            Arc::clone(&gate),
            Arc::clone(&firing_since),
            Arc::clone(&connected),
            Arc::clone(&stop),
            stream,
        );

        Ok(Self {
            device: dev,
            port_name,
            summary,
            gate,
            firing_since,
            connected,
            sent: Mutex::new(SentHistory {
                total: SentCounts::default(),
                moves: VecDeque::with_capacity(1024),
            }),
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

    pub fn gate(&self) -> GateState {
        *self.gate.lock().unwrap()
    }

    /// True while left mouse button (firing/spraying) is physically pressed on the passthrough mouse.
    #[inline]
    pub fn is_firing(&self) -> bool {
        self.firing_started_at().is_some()
    }

    pub fn firing_started_at(&self) -> Option<Instant> {
        *self.firing_since.lock().unwrap()
    }

    pub fn firing_at_capture(&self, sampled_at: Instant) -> bool {
        self.firing_started_at().is_some_and(|pressed_at| sampled_at >= pressed_at)
    }

    /// Queues relative motion for the next mouse report, even while the physical mouse is still.
    pub fn move_xy(&self, epoch: u64, dx: i32, dy: i32) -> (i32, i32) {
        if dx == 0 && dy == 0 {
            return (0, 0);
        }
        let gate = self.gate();
        if gate.epoch != epoch || gate.opened_at.is_none() || !self.is_connected() {
            return (0, 0);
        }
        let cx = dx.clamp(-32767, 32767) as i16;
        let cy = dy.clamp(-32767, 32767) as i16;
        match self.device.move_rel_now(cx, cy) {
            Ok(()) => {
                self.sent.lock().unwrap().record(Instant::now(), cx, cy);
                (i32::from(cx), i32::from(cy))
            }
            Err(e) => {
                if self.connected.swap(false, Ordering::Relaxed) {
                    eprintln!("Medius move failed: {e}");
                }
                (0, 0)
            }
        }
    }

    pub fn sent_at(&self, time: Instant) -> SentCounts {
        self.sent.lock().unwrap().at(time)
    }

    pub fn sent_total(&self) -> SentCounts {
        self.sent.lock().unwrap().total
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
    gate: Arc<Mutex<GateState>>,
    firing_since: Arc<Mutex<Option<Instant>>>,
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
                        if u == gate_usage {
                            gate.lock().unwrap().set(true);
                        }
                        if u == left_usage {
                            firing_since.lock().unwrap().get_or_insert_with(Instant::now);
                        }
                    }
                    Input::Release(u) => {
                        if u == gate_usage {
                            gate.lock().unwrap().set(false);
                        }
                        if u == left_usage {
                            *firing_since.lock().unwrap() = None;
                        }
                    }
                    Input::Motion { .. } => {}
                }
            }

            if !stream.is_connected() {
                connected.store(false, Ordering::Relaxed);
                clear_buttons(&gate, &firing_since);
                break;
            }

            if last_health.elapsed() >= Duration::from_secs(1) {
                let ok = device
                    .query_health()
                    .is_ok_and(|h| h.link_up && h.clone_configured && h.mouse_attached);
                connected.store(ok, Ordering::Relaxed);
                if !ok {
                    clear_buttons(&gate, &firing_since);
                }
                last_health = Instant::now();
            }
        }
    });
}

fn clear_buttons(gate: &Mutex<GateState>, firing_since: &Mutex<Option<Instant>>) {
    gate.lock().unwrap().set(false);
    *firing_since.lock().unwrap() = None;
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
    fn frame_motion_uses_only_counts_sent_by_frame_time() {
        let now = Instant::now();
        let mut sent = SentHistory {
            total: SentCounts::default(),
            moves: VecDeque::new(),
        };
        sent.record(now + Duration::from_millis(2), 9, -6);
        sent.record(now + Duration::from_millis(8), -3, 4);
        let first = sent.at(now + Duration::from_millis(1));
        let second = sent.at(now + Duration::from_millis(5));
        assert_eq!(second.since(first), (9, -6));
        assert_eq!(sent.total.since(second), (-3, 4));

        sent.record(now + Duration::from_secs(2), 2, 2);
        assert_eq!(sent.at(now + Duration::from_millis(1950)).since(first), (6, -2));
    }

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
