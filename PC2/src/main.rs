//! PC2 Inference & Control Host (Windows & Ubuntu Linux):
//! 3 pipelined RAM-only threads optimized for laptop iGPU + multi-hour uptime:
//! 1) UDP RX thread: non-blocking latest-frame-wins JPEG/XOR-FEC decode into swap buffer
//! 2) Vision thread: LUT/integer conditioning -> GPU YOLO26 -> stateless target selection
//! 3) 1 kHz Control thread: inter-frame predicted ABCurves planning -> 4 Mbaud MAKCU HID

mod classify;
mod config;
mod curve;
mod diag;
mod grade;
mod interframe;
mod makcu_out;
mod net;
mod types;

use std::io::IsTerminal;
#[cfg(windows)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use classify::{Detector, FrameDetections, select_target};
use config::Config;
use curve::{CurveSession, ObservationTarget};
use diag::{StaticInfo, Telemetry};
use grade::GradeWorkspace;
use interframe::{CameraReference, FrameKinematics, PatchTemplate};
use makcu_out::{MakcuBridge, SentCounts};
use net::{ReceivedMeta, UdpFrameReceiver};
use types::Point;

#[cfg(windows)]
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
#[cfg(windows)]
use windows::Win32::System::Console::SetConsoleCtrlHandler;
#[cfg(windows)]
use windows::Win32::System::Power::{ES_CONTINUOUS, ES_SYSTEM_REQUIRED, SetThreadExecutionState};
#[cfg(windows)]
use windows::core::BOOL;

static RUNNING: AtomicBool = AtomicBool::new(true);
const MAX_OBSERVATION_AGE: Duration = Duration::from_millis(240);
const MAX_TRAJECTORY_AGE: Duration = Duration::from_millis(310);
const MAX_TRAJECTORY_WITHOUT_UPDATE: Duration = Duration::from_millis(180);
// Account for serial -> Medius USB HID -> game engine render lag before DXGI present.
const VISUAL_HID_LAG: Duration = Duration::from_millis(5);

#[inline]
fn visual_sent_at(makcu: &MakcuBridge, sampled_at: Instant) -> SentCounts {
    let visual_at = sampled_at.checked_sub(VISUAL_HID_LAG).unwrap_or(sampled_at);
    makcu.sent_at(visual_at)
}

#[cfg(windows)]
unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> BOOL {
    RUNNING.store(false, Ordering::SeqCst);
    BOOL(1)
}

#[cfg(unix)]
extern "C" fn sig_handler(_sig: libc::c_int) {
    RUNNING.store(false, Ordering::SeqCst);
}

fn install_signal_handler() {
    #[cfg(windows)]
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), true);
    }
    #[cfg(unix)]
    unsafe {
        let handler = sig_handler as *const () as libc::sighandler_t;
        libc::signal(libc::SIGINT, handler);
        libc::signal(libc::SIGTERM, handler);
    }
}

#[cfg(not(windows))]
fn set_low_timer_slack() {
    #[cfg(target_os = "linux")]
    unsafe {
        let _ = libc::prctl(libc::PR_SET_TIMERSLACK, 1, 0, 0, 0);
    }
}

fn keep_thread_awake() {
    #[cfg(windows)]
    unsafe {
        SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
    }
    #[cfg(not(windows))]
    set_low_timer_slack();
}

/// Ensures crisp ~1 ms wakeups (and keeps Windows laptops awake) while `pc2_controller` is open.
struct LaptopRuntimeGuard;

impl LaptopRuntimeGuard {
    fn enter() -> Self {
        #[cfg(windows)]
        unsafe {
            timeBeginPeriod(1);
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);
        }
        #[cfg(not(windows))]
        set_low_timer_slack();
        Self
    }
}

impl Drop for LaptopRuntimeGuard {
    fn drop(&mut self) {
        #[cfg(windows)]
        unsafe {
            SetThreadExecutionState(ES_CONTINUOUS);
            timeEndPeriod(1);
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SharedSnapshot {
    frame_seq: u64,
    sampled_at: Instant,
    sent_at_sample: SentCounts,
    target: Option<ObservationTarget>,
    invalidate: bool,
}

#[derive(Clone, Copy)]
struct TrackingSeed {
    track_id: u64,
    source: SharedSnapshot,
    template: PatchTemplate,
    camera: CameraReference,
    target: ObservationTarget,
}

#[derive(Clone, Copy)]
struct TrackedFrame {
    sampled_at: Instant,
    sent_at_sample: SentCounts,
    center: Point,
    camera: CameraReference,
    target: ObservationTarget,
}

impl TrackingSeed {
    fn follow(
        &self,
        rgb: &[u8],
        side: usize,
        sampled_at: Instant,
        sent: SentCounts,
        previous: Option<TrackedFrame>,
        firing_since: Option<Instant>,
    ) -> Option<TrackedFrame> {
        let age = sampled_at.checked_duration_since(self.source.sampled_at)?;
        let previous = previous.filter(|frame| {
            let gap = sampled_at.saturating_duration_since(frame.sampled_at);
            frame.sampled_at >= self.source.sampled_at
                && (Duration::from_millis(8)..=Duration::from_millis(50)).contains(&gap)
        });
        let max_age_ms = if previous.is_some() { 240 } else { 180 };
        if age.is_zero() || age > Duration::from_millis(max_age_ms) {
            return None;
        }
        let previous = previous.unwrap_or(TrackedFrame {
            sampled_at: self.source.sampled_at,
            sent_at_sample: self.source.sent_at_sample,
            center: self.template.center,
            camera: self.camera,
            target: self.target,
        });
        let dt = sampled_at.duration_since(previous.sampled_at).as_secs_f32().max(0.008);
        let (dx, dy) = sent.since(previous.sent_at_sample);
        let commanded_pan = Point::new(-dx as f32 / self.target.counts_per_px.x, -dy as f32 / self.target.counts_per_px.y);
        let center = self.template.center;
        let last_center = previous.center;
        let velocity = previous.target.velocity_px_s;
        let firing_since = firing_since.filter(|&started| started <= sampled_at);
        let firing_dt = firing_since.map_or(0.0, |started| {
            sampled_at.duration_since(started.max(previous.sampled_at)).as_secs_f32()
        });
        let mut recoil = firing_since.filter(|&started| started <= previous.sampled_at)
            .map_or(0.0, |_| previous.target.firing_drift_px_s);
        let predicted_pan = Point::new(commanded_pan.x, commanded_pan.y + recoil * firing_dt);
        let camera_radius = (7.0 + 125.0 * dt).min(28.0).round() as i32;
        let measured_pan = previous.camera.displacement(rgb, side, predicted_pan, camera_radius);
        if firing_dt >= 0.008 && let Some(measured) = measured_pan {
            let drift = ((measured.y - commanded_pan.y) / firing_dt).clamp(-320.0, 320.0);
            recoil = if recoil * drift < 0.0 { 0.0 } else { 0.55 * recoil + 0.45 * drift };
        }
        let pan = measured_pan.unwrap_or(predicted_pan);
        let predicted = Point::new(last_center.x + pan.x + velocity.x * dt,
            last_center.y + pan.y + velocity.y * dt);
        let radius = (8.0 + 180.0 * dt).min(36.0).round() as i32;
        let point = self.template.match_near(rgb, side, predicted, radius)?;
        let shift = Point::new(point.x - center.x.round(), point.y - center.y.round());
        let error_px = Point::new(self.target.error_px.x + shift.x, self.target.error_px.y + shift.y);
        let vx = (point.x - last_center.x - pan.x) / dt;
        let vy = (point.y - last_center.y - pan.y) / dt;
        Some(TrackedFrame {
            sampled_at,
            sent_at_sample: sent,
            center: point,
            camera: CameraReference::new(rgb, side, point),
            target: ObservationTarget {
                error_px,
                velocity_px_s: Point::new(vx.clamp(-450.0, 450.0), vy.clamp(-450.0, 450.0)),
                firing_drift_px_s: recoil,
                ..self.target
            }
        })
    }
}

#[derive(Default)]
struct SharedVision {
    revision: u64,
    latest: Option<SharedSnapshot>,
    seed: Option<TrackingSeed>,
    last_match: Option<TrackedFrame>,
}

impl SharedVision {
    fn publish(&mut self, mut result: SharedSnapshot) -> SharedSnapshot {
        self.revision = self.revision.wrapping_add(1);
        result.frame_seq = self.revision;
        self.latest = Some(result);
        result
    }

    fn publish_detection(&mut self, mut source: SharedSnapshot, template: Option<(u64, PatchTemplate, CameraReference)>) {
        self.revision = self.revision.wrapping_add(1);
        source.frame_seq = self.revision;
        let seed = template.zip(source.target).map(|((track_id, template, camera), target)| {
            TrackingSeed { track_id, source, template, camera, target }
        });
        let same_track = seed
            .zip(self.seed)
            .is_some_and(|(a, b)| a.track_id == b.track_id);
        if !same_track {
            self.last_match = None;
        }
        if !same_track || self.latest.is_none_or(|found| found.sampled_at <= source.sampled_at) {
            self.latest = Some(source);
        }
        self.seed = seed;
    }

    fn has_recent_match_for(&self, track_id: u64, missed_at: Instant, now: Instant) -> bool {
        self.seed.is_some_and(|seed| seed.track_id == track_id)
            && self.last_match.is_some_and(|matched| {
                matched.sampled_at > missed_at
                    && now.saturating_duration_since(matched.sampled_at) <= Duration::from_millis(50)
            })
    }

    fn publish_tracking(&mut self, seed: TrackingSeed, result: TrackedFrame) -> bool {
        if self.seed.is_some_and(|current| current.source.frame_seq == seed.source.frame_seq)
            && self.latest.is_none_or(|current| current.sampled_at < result.sampled_at)
        {
            self.last_match = Some(result);
            self.publish(SharedSnapshot {
                frame_seq: 0,
                sampled_at: result.sampled_at,
                sent_at_sample: result.sent_at_sample,
                target: Some(result.target),
                invalidate: false,
            });
            return true;
        }
        false
    }
}

#[derive(Default)]
struct ControlFrames {
    gate_opened_at: Option<Instant>,
    last_seq: Option<u64>,
    last_target_times: Option<(Instant, Instant)>,
    missed_frames: u8,
}

enum ControlUpdate {
    Keep,
    Observe(ObservationTarget, SentCounts, Duration),
    Clear,
}

impl ControlFrames {
    fn update(&mut self, snapshot: Option<SharedSnapshot>, now: Instant) -> ControlUpdate {
        if let Some(snap) = snapshot
            && self.last_seq != Some(snap.frame_seq)
            && self.gate_opened_at.is_none_or(|at| snap.sampled_at >= at)
        {
            self.last_seq = Some(snap.frame_seq);
            let age = now.saturating_duration_since(snap.sampled_at);
            if age <= MAX_OBSERVATION_AGE {
                if snap.invalidate {
                    self.last_target_times = None;
                    self.missed_frames = 0;
                    return ControlUpdate::Clear;
                }
                if let Some(target) = snap.target {
                    if self.last_target_times.is_some_and(|(at, _)| snap.sampled_at < at) {
                        return ControlUpdate::Keep;
                    }
                    self.last_target_times = Some((snap.sampled_at, now));
                    self.missed_frames = 0;
                    return ControlUpdate::Observe(target, snap.sent_at_sample, age);
                }
                self.missed_frames = self.missed_frames.saturating_add(1);
            }
        }

        // A new result can arrive late because of inference. Only expire a held
        // trajectory when fresh results keep missing or no usable result arrives.
        if self.last_target_times.is_some_and(|(sampled_at, received_at)| {
            self.missed_frames >= 3
                || now.saturating_duration_since(sampled_at) > MAX_TRAJECTORY_AGE
                || now.saturating_duration_since(received_at) > MAX_TRAJECTORY_WITHOUT_UPDATE
        }) {
            self.last_target_times = None;
            return ControlUpdate::Clear;
        }
        ControlUpdate::Keep
    }
}

/// Disables target tracking for `duration` whenever any `"kill"` box is detected.
#[derive(Default)]
struct KillCooldown {
    disabled_until: Option<Instant>,
}

impl KillCooldown {
    fn is_active(&mut self, dets: &FrameDetections, now: Instant, duration: Duration) -> bool {
        if !dets.kill_markers.is_empty() && !duration.is_zero() {
            self.disabled_until = Some(now + duration);
        }
        if let Some(until) = self.disabled_until {
            if now < until {
                return true;
            }
            self.disabled_until = None;
        }
        false
    }
}

fn next_control_tick(scheduled: Instant, now: Instant, period: Duration) -> Instant {
    let next = scheduled + period;
    if next > now { next } else { now + period }
}

#[cfg(test)]
mod control_frame_tests {
    use super::*;

    #[test]
    fn rejects_frames_sampled_before_the_current_gate_press() {
        let opened_at = Instant::now();
        let now = opened_at + Duration::from_millis(45);
        let mut frames = ControlFrames { gate_opened_at: Some(opened_at), ..ControlFrames::default() };
        let old = SharedSnapshot {
            frame_seq: 1,
            sampled_at: opened_at - Duration::from_millis(1),
            sent_at_sample: SentCounts::default(),
            invalidate: false,
            target: Some(ObservationTarget {
                error_px: Point::new(75.0, -20.0),
                counts_per_px: Point::new(2.0, 2.0),
                full_width: 2560,
                velocity_px_s: Point::default(),
                firing_drift_px_s: 0.0,
            }),
        };
        assert!(matches!(frames.update(Some(old), now), ControlUpdate::Keep));
        let current = SharedSnapshot { frame_seq: 2, sampled_at: opened_at + Duration::from_millis(4), ..old };
        assert!(matches!(frames.update(Some(current), now), ControlUpdate::Observe(..)));
        let mut reopened = ControlFrames { gate_opened_at: Some(now), ..ControlFrames::default() };
        assert!(matches!(reopened.update(Some(current), now), ControlUpdate::Keep));
    }

    #[test]
    fn minor_scheduler_oversleep_does_not_accumulate() {
        let start = Instant::now();
        let period = Duration::from_millis(1);
        let oversleep = Duration::from_micros(50);
        let mut deadline = start;
        for tick in 1..=1000 {
            deadline = next_control_tick(deadline, deadline + oversleep, period);
            assert_eq!(deadline, start + period * tick);
        }
        let stalled_until = deadline + period * 5;
        assert_eq!(next_control_tick(deadline, stalled_until, period), stalled_until + period);
    }

    #[test]
    fn rejects_a_stale_result_and_clears_a_stalled_track() {
        let mut frames = ControlFrames::default();
        let now = Instant::now();
        let snapshot = SharedSnapshot {
            frame_seq: 1,
            sampled_at: now - Duration::from_millis(241),
            sent_at_sample: SentCounts::default(),
            invalidate: false,
            target: Some(ObservationTarget {
                error_px: Point::new(100.0, 0.0),
                counts_per_px: Point::new(1.5, 1.5),
                full_width: 2560,
                velocity_px_s: Point::default(),
                firing_drift_px_s: 0.0,
            }),
        };
        assert!(matches!(frames.update(Some(snapshot), now), ControlUpdate::Keep));
        let new_snapshot = SharedSnapshot {
            frame_seq: 2,
            sampled_at: now - Duration::from_millis(200),
            ..snapshot
        };
        assert!(matches!(frames.update(Some(new_snapshot), now), ControlUpdate::Observe(..)));
        let mut explicit_loss = ControlFrames::default();
        assert!(matches!(explicit_loss.update(Some(new_snapshot), now), ControlUpdate::Observe(..)));
        let decoy = SharedSnapshot { frame_seq: 3, target: None, invalidate: true, ..new_snapshot };
        assert!(matches!(explicit_loss.update(Some(decoy), now), ControlUpdate::Clear));
        assert!(matches!(explicit_loss.update(Some(decoy), now), ControlUpdate::Keep));
        assert!(matches!(
            frames.update(Some(new_snapshot), now + Duration::from_millis(109)),
            ControlUpdate::Keep
        ));
        assert!(matches!(
            frames.update(Some(new_snapshot), now + Duration::from_millis(111)),
            ControlUpdate::Clear
        ));
    }

    #[test]
    fn kill_box_disables_tracking_for_1000ms_and_refreshes_while_visible() {
        use crate::types::Rect;

        let t0 = Instant::now();
        let duration = Duration::from_millis(1000);
        let mut cooldown = KillCooldown::default();
        let clean = FrameDetections::default();
        let with_kill = FrameDetections {
            kill_markers: vec![Rect { x: 118.0, y: 118.0, w: 20.0, h: 20.0 }],
            ..FrameDetections::default()
        };

        assert!(!cooldown.is_active(&clean, t0, duration));
        assert!(cooldown.is_active(&with_kill, t0, duration));
        assert!(cooldown.is_active(&clean, t0 + Duration::from_millis(999), duration));
        assert!(cooldown.is_active(&with_kill, t0 + Duration::from_millis(600), duration));
        assert!(cooldown.is_active(&clean, t0 + Duration::from_millis(1599), duration));
        assert!(!cooldown.is_active(&clean, t0 + Duration::from_millis(1600), duration));
        assert!(!cooldown.is_active(&with_kill, t0 + Duration::from_millis(1700), Duration::ZERO));
    }

    #[test]
    fn kill_invalidation_clears_seed_last_match_and_active_control() {
        use crate::types::Rect;

        let side = 256usize;
        let mut rgb = vec![0u8; side * side * 3];
        for y in 0..side {
            for x in 0..side {
                let v = if ((x / 4) ^ (y / 4)) & 1 == 0 { 220 } else { 30 };
                let idx = (y * side + x) * 3;
                rgb[idx] = v;
                rgb[idx + 1] = v;
                rgb[idx + 2] = v;
            }
        }
        let head = Rect { x: 118.0, y: 118.0, w: 20.0, h: 20.0 };
        let template = PatchTemplate::new(&rgb, side, head).expect("textured patch");
        let camera = CameraReference::new(&rgb, side, template.center);
        let t0 = Instant::now();
        let target = ObservationTarget {
            error_px: Point::new(24.0, -10.0),
            counts_per_px: Point::new(1.15, 1.15),
            full_width: 2560,
            velocity_px_s: Point::default(),
            firing_drift_px_s: 0.0,
        };
        let initial = SharedSnapshot {
            frame_seq: 0,
            sampled_at: t0,
            sent_at_sample: SentCounts::default(),
            target: Some(target),
            invalidate: false,
        };

        let mut vision = SharedVision::default();
        vision.publish_detection(initial, Some((1, template, camera)));
        let seed = vision.seed.expect("active tracking seed");
        assert!(vision.publish_tracking(
            seed,
            TrackedFrame {
                sampled_at: t0 + Duration::from_millis(20),
                sent_at_sample: SentCounts::default(),
                center: template.center,
                camera,
                target,
            },
        ));
        assert!(vision.has_recent_match_for(1, t0 + Duration::from_millis(10), t0 + Duration::from_millis(30)));

        let mut frames = ControlFrames::default();
        assert!(matches!(
            frames.update(vision.latest, t0 + Duration::from_millis(25)),
            ControlUpdate::Observe(..)
        ));

        // Kill detection forces an invalidating publish regardless of recent interframe match.
        let kill_snap = SharedSnapshot {
            frame_seq: 0,
            sampled_at: t0 + Duration::from_millis(15),
            sent_at_sample: SentCounts::default(),
            target: None,
            invalidate: true,
        };
        vision.publish_detection(kill_snap, None);
        assert!(vision.seed.is_none());
        assert!(vision.last_match.is_none());
        assert!(matches!(
            frames.update(vision.latest, t0 + Duration::from_millis(35)),
            ControlUpdate::Clear
        ));
    }
}

/// Double-buffered slot decoupling UDP/JPEG decode from GPU ONNX execution.
struct LatestFrameMailbox {
    state: Mutex<MailboxInner>,
    ready: Condvar,
}

struct MailboxInner {
    frame: Vec<u8>,
    meta: ReceivedMeta,
    has_new: bool,
}

impl LatestFrameMailbox {
    fn new(raw_bytes: usize) -> Self {
        Self {
            state: Mutex::new(MailboxInner {
                frame: vec![0u8; raw_bytes],
                meta: ReceivedMeta::default(),
                has_new: false,
            }),
            ready: Condvar::new(),
        }
    }

    /// Swaps `buf` cleanly into the mailbox with zero allocations; returns `true` if an unread frame was overwritten.
    fn publish_swap(&self, buf: &mut Vec<u8>, meta: ReceivedMeta) -> bool {
        if let Ok(mut g) = self.state.lock() {
            let overwrote = g.has_new;
            std::mem::swap(&mut g.frame, buf);
            g.meta = meta;
            g.has_new = true;
            self.ready.notify_one();
            overwrote
        } else {
            false
        }
    }

    /// Waits briefly for a new frame and swaps it into `dst_buf` with zero copying.
    fn take_swap(&self, dst_buf: &mut Vec<u8>, timeout: Duration) -> Option<ReceivedMeta> {
        let mut g = self.state.lock().ok()?;
        if !g.has_new {
            let (guard, _) = self.ready.wait_timeout(g, timeout).ok()?;
            g = guard;
        }
        if !g.has_new {
            return None;
        }
        std::mem::swap(&mut g.frame, dst_buf);
        let meta = g.meta;
        g.has_new = false;
        Some(meta)
    }
}

#[cfg(windows)]
fn ensure_abcurves_dll_env(cfg: &Config, cfg_path: Option<&std::path::Path>) {
    if std::env::var_os("ABCURVES_LIBRARY").is_some() {
        return;
    }
    let candidates = [
        cfg.resolve_path("abcurves.dll", cfg_path),
        cfg.resolve_path("vendor/abcurves/abcurves.dll", cfg_path),
        PathBuf::from("abcurves.dll"),
        PathBuf::from("vendor/abcurves/abcurves.dll"),
    ];
    for c in candidates {
        if c.exists() {
            unsafe { std::env::set_var("ABCURVES_LIBRARY", &c) };
            break;
        }
    }
}

#[cfg(not(windows))]
fn ensure_abcurves_dll_env(_cfg: &Config, _cfg_path: Option<&std::path::Path>) {}

#[cfg(test)]
fn replay_asset_dir() -> std::path::PathBuf {
    match std::env::var_os("PC2_REPLAY_ASSET_DIR") {
        Some(path) => path.into(),
        None => std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")),
    }
}

fn fatal_exit(msg: &str) -> ! {
    eprintln!("error: {msg}");
    #[cfg(windows)]
    thread::sleep(Duration::from_secs(3));
    std::process::exit(1);
}

fn handle_cli_args() -> bool {
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "-h" | "--help" => {
                println!(
                    "pc2_controller {}\n\nUsage: pc2_controller [--help | --version]\nConfig: pc2.toml",
                    env!("CARGO_PKG_VERSION")
                );
                return false;
            }
            "-V" | "--version" => {
                println!("pc2_controller {}", env!("CARGO_PKG_VERSION"));
                return false;
            }
            other => fatal_exit(&format!("unknown option: {other} (try --help)")),
        }
    }
    true
}

fn main() {
    if !handle_cli_args() {
        return;
    }
    let (cfg, cfg_path) = Config::load();
    install_signal_handler();
    let _runtime_guard = LaptopRuntimeGuard::enter();
    ensure_abcurves_dll_env(&cfg, cfg_path.as_deref());

    let model_path = cfg.resolve_path(&cfg.detection.model_path, cfg_path.as_deref());
    let mut detector = match Detector::open(&model_path, cfg.network.side as usize, &cfg.detection, &cfg.conditioning) {
        Ok(d) => d,
        Err(e) => fatal_exit(&format!("detector init failed: {e}")),
    };

    let ab_model = match CurveSession::load_model(cfg.curve.commitment_ms, cfg_path.as_deref()) {
        Ok(m) => m,
        Err(e) => fatal_exit(&format!("abcurves init failed: {e}")),
    };

    let mut receiver = match UdpFrameReceiver::bind(&cfg.network.listen_addr, cfg.network.side) {
        Ok(r) => r,
        Err(e) => fatal_exit(&format!("udp bind {} failed: {e}", cfg.network.listen_addr)),
    };

    let mut last_makcu_err = None;
    let makcu = loop {
        if !RUNNING.load(Ordering::Relaxed) {
            return;
        }
        match MakcuBridge::connect(&cfg.makcu) {
            Ok(m) => break Arc::new(m),
            Err(e) => {
                let msg = e.to_string();
                if last_makcu_err.as_deref() != Some(msg.as_str()) {
                    eprintln!("waiting for makcu: {msg}");
                    last_makcu_err = Some(msg);
                }
                thread::sleep(Duration::from_secs(2));
            }
        }
    };

    let telemetry = Arc::new(Telemetry::new());
    let static_info = StaticInfo {
        ep_backend: detector.backend_name(),
        model_name: format!("{}px", detector.model_side()),
        side: cfg.network.side,
        listen_addr: cfg.network.listen_addr.clone(),
        makcu_port: makcu.port_name().to_owned(),
        gate_button: cfg.makcu.gate_button.clone(),
    };

    let live_tty = cfg.diagnostics.enabled && std::io::stdout().is_terminal();
    if !live_tty {
        println!(
            "pc2 ready · {} ({}px) · {} · {} [{}]",
            detector.backend_name(),
            detector.model_side(),
            cfg.network.listen_addr,
            makcu.port_name(),
            cfg.makcu.gate_button
        );
    }

    let side = cfg.network.side as usize;
    let raw_bytes = side * side * 3;
    let mailbox = Arc::new(LatestFrameMailbox::new(raw_bytes));
    let shared = Arc::new(Mutex::new(SharedVision::default()));

    let diag_thread = diag::spawn_dashboard(
        Arc::clone(&telemetry),
        static_info,
        &RUNNING,
        cfg.diagnostics.enabled,
        cfg.diagnostics.refresh_ms,
    );

    // Thread 1: Dedicated UDP receive & JPEG decode (overlaps cleanly with iGPU inference).
    let ctrl_pace = receiver.pace_feedback();
    let rx_mailbox = Arc::clone(&mailbox);
    let rx_telemetry = Arc::clone(&telemetry);
    let rx_shared = Arc::clone(&shared);
    let rx_makcu = Arc::clone(&makcu);
    let rx_thread = thread::spawn(move || {
        let mut rx_buf = vec![0u8; raw_bytes];
        while RUNNING.load(Ordering::Relaxed) {
            match receiver.recv_latest(&mut rx_buf) {
                Ok(Some(meta)) => {
                    let gate = rx_makcu.gate();
                    if let Some(opened_at) = gate.opened_at {
                        let tracking = rx_shared.lock().ok().and_then(|vision| vision.seed.map(|seed| (seed, vision.last_match)));
                        if let Some((seed, previous)) = tracking && seed.source.sampled_at >= opened_at {
                            let sampled_at = meta.estimated_sample_time();
                            let sent_at_sample = visual_sent_at(&rx_makcu, sampled_at);
                            if let Some(result) = seed.follow(&rx_buf, side, sampled_at, sent_at_sample,
                                previous, rx_makcu.firing_started_at())
                                && let Ok(mut vision) = rx_shared.lock()
                                && vision.publish_tracking(seed, result)
                            {
                                rx_telemetry.record_interframe();
                            }
                        }
                    }
                    let overwrote = rx_mailbox.publish_swap(&mut rx_buf, meta);
                    rx_telemetry.record_rx(&meta, receiver.drain_counters(), overwrote);
                }
                Ok(None) => rx_telemetry.record_net_counters(receiver.drain_counters()),
                Err(e) => {
                    eprintln!("UDP recv error: {e}");
                    thread::sleep(Duration::from_millis(50));
                }
            }
        }
    });

    // Thread 2: 1 kHz ABCurves planner + MAKCU serial HID emitter.
    let ctrl_shared = Arc::clone(&shared);
    let ctrl_makcu = Arc::clone(&makcu);
    let ctrl_telemetry = Arc::clone(&telemetry);
    let ctrl_cfg = cfg.curve.clone();
    let control_thread = thread::spawn(move || {
        keep_thread_awake();
        #[cfg(not(windows))]
        unsafe {
            libc::prctl(libc::PR_SET_TIMERSLACK, 1, 0, 0, 0);
        }
        let seed = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(7, |d| (d.as_nanos() as u64) | 1);
        let mut planner = match CurveSession::create_planner(&ab_model, seed) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("ABCurves planner creation failed: {e}");
                RUNNING.store(false, Ordering::SeqCst);
                return;
            }
        };
        let mut curve = match CurveSession::new(&mut planner, ctrl_cfg) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("ABCurves segment controller failed: {e}");
                RUNNING.store(false, Ordering::SeqCst);
                return;
            }
        };

        let tick = Duration::from_micros(1000);
        let spin_guard = Duration::from_micros(65);
        let mut next_tick = Instant::now();
        let mut frames = ControlFrames::default();
        let mut was_gated = false;
        let mut active_gate_epoch = ctrl_makcu.gate().epoch;
        let mut awaiting_move_from = None;

        while RUNNING.load(Ordering::Relaxed) {
            if ctrl_makcu.gate().opened_at.is_none() {
                if was_gated {
                    curve.reset();
                    was_gated = false;
                    frames = ControlFrames::default();
                    awaiting_move_from = None;
                }
                ctrl_pace.sync(false, Instant::now());
                ctrl_telemetry.record_control_idle(ctrl_makcu.is_firing(), ctrl_makcu.is_connected());
                thread::sleep(Duration::from_millis(4));
                next_tick = Instant::now() + tick;
                continue;
            }

            let now = Instant::now();
            if now < next_tick {
                let rem = next_tick - now;
                if rem > spin_guard {
                    thread::sleep(rem - spin_guard);
                }
                while Instant::now() < next_tick {
                    std::hint::spin_loop();
                }
            }
            next_tick = next_control_tick(next_tick, Instant::now(), tick);

            let gate = ctrl_makcu.gate();
            let Some(opened_at) = gate.opened_at else {
                continue;
            };
            ctrl_pace.sync(true, Instant::now());
            if !was_gated || gate.epoch != active_gate_epoch {
                curve.reset();
                was_gated = true;
                active_gate_epoch = gate.epoch;
                frames = ControlFrames { gate_opened_at: Some(opened_at), ..ControlFrames::default() };
                awaiting_move_from = None;
            }

            let snapshot = ctrl_shared.lock().ok().and_then(|g| g.latest);
            let now = Instant::now();
            let firing = ctrl_makcu.is_firing();
            if !firing && curve.stop_recoil() {
                // Replan using the last valid observation with recoil removed.
                frames.last_seq = None;
                awaiting_move_from = None;
            }
            match frames.update(snapshot, now) {
                ControlUpdate::Observe(mut target, sent_at_sample, age) => {
                    let movement = ctrl_makcu.sent_total().since(sent_at_sample);
                    if !firing {
                        target.firing_drift_px_s = 0.0;
                    }
                    if let Err(e) = curve.observe_frame(target, movement, age.as_micros() as i64) {
                        eprintln!("ABCurves observe reset ({e})");
                        curve.reset();
                        awaiting_move_from = None;
                    } else {
                        awaiting_move_from = Some(now - age);
                    }
                }
                ControlUpdate::Clear => {
                    curve.unavailable();
                    awaiting_move_from = None;
                }
                ControlUpdate::Keep => {}
            }

            match curve.step_1ms() {
                Ok((dx, dy)) => {
                    let (dx, dy) = ctrl_makcu.move_xy(active_gate_epoch, dx, dy);
                    if (dx != 0 || dy != 0) && let Some(sampled_at) = awaiting_move_from.take() {
                        ctrl_telemetry.record_move_age(sampled_at.elapsed());
                    }
                    ctrl_telemetry.record_control_tick(
                        firing,
                        ctrl_makcu.is_connected(),
                        dx,
                        dy,
                    );
                }
                Err(e) => {
                    eprintln!("ABCurves step reset ({e})");
                    curve.reset();
                    awaiting_move_from = None;
                    ctrl_telemetry.record_control_tick(
                        firing,
                        ctrl_makcu.is_connected(),
                        0,
                        0,
                    );
                }
            }
        }
    });

    // Main Thread: RAM conditioning -> GPU YOLO26 -> stateless target selection.
    let mut rgb = vec![0u8; raw_bytes];
    let mut grade_ws = GradeWorkspace::new(side);
    let mut kinematics = FrameKinematics::new(cfg.targeting.counts_per_px);
    let kill_disable = Duration::from_millis(u64::from(cfg.targeting.kill_disable_ms));
    let mut kill_cooldown = KillCooldown::default();
    let mut track_id = 0u64;
    let mut track_active = false;

    while RUNNING.load(Ordering::Relaxed) {
        let Some(meta) = mailbox.take_swap(&mut rgb, Duration::from_millis(50)) else {
            continue;
        };
        let sampled_at = meta.estimated_sample_time();
        let sent_at_sample = visual_sent_at(&makcu, sampled_at);

        if let Err(e) =
            detector.prepare_conditioned(&rgb, side, &cfg.conditioning, &mut grade_ws)
        {
            eprintln!("error: frame prep: {e}");
            continue;
        }

        let t1 = Instant::now();
        let dets = match detector.run_prepared() {
            Ok(d) => d,
            Err(e) => {
                eprintln!("error: inference: {e}");
                continue;
            }
        };
        let i_us = t1.elapsed().as_micros().min(u32::MAX as u128) as u32;

        let kill_disabled = kill_cooldown.is_active(&dets, Instant::now(), kill_disable);
        let selection = (!kill_disabled)
            .then(|| select_target(cfg.network.side, &cfg.targeting, &cfg.detection, &dets))
            .flatten();
        let gate_open = makcu.gate().opened_at.is_some();
        let (cpp, velocity_px_s) = kinematics.update(
            &rgb,
            side,
            sampled_at,
            sent_at_sample,
            selection.map(|sel| sel.error_px),
            makcu.is_firing(),
            gate_open && !kill_disabled,
        );
        let target = selection.map(|sel| ObservationTarget {
            error_px: sel.error_px,
            counts_per_px: cpp,
            full_width: meta.full_width,
            velocity_px_s,
            firing_drift_px_s: 0.0,
        });
        if selection.is_some() && !track_active {
            track_id = track_id.wrapping_add(1).max(1);
            track_active = true;
        }
        let template = selection
            .filter(|_| i_us >= 35_000)
            .and_then(|sel| {
                let template = PatchTemplate::new(&rgb, side, sel.head?)?;
                let camera = CameraReference::new(&rgb, side, template.center);
                Some((track_id, template, camera))
            });
        let snap = SharedSnapshot {
            frame_seq: 0,
            sampled_at,
            sent_at_sample,
            target,
            invalidate: kill_disabled,
        };
        let reserved_track = (!kill_disabled && selection.is_none() && track_active).then_some(track_id);
        if let Ok(mut guard) = shared.lock()
            && !reserved_track.is_some_and(|id| guard.has_recent_match_for(id, sampled_at, Instant::now()))
        {
            guard.publish_detection(snap, template);
            if selection.is_none() {
                track_active = false;
            }
        }

        let frame_age_us = sampled_at.elapsed().as_micros().min(u32::MAX as u128) as u32;
        telemetry.record_vision(
            i_us,
            frame_age_us,
            selection.map(|_| track_id),
            selection.map_or(Point::default(), |s| s.error_px),
        );
    }

    let _ = rx_thread.join();
    let _ = control_thread.join();
    let _ = diag_thread.join();
    if !live_tty {
        println!("pc2 stopped");
    }
}
