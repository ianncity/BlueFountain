//! Lightweight display helper with automatic local-network discovery.

mod display;
mod config;
mod net;

use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use display::{CaptureStatus, DxgiCapture};
use config::Config;
use net::{FrameMeta, UdpFrameSender, discover_peer_once};
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Console::SetConsoleCtrlHandler;
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
use windows::core::BOOL;

static RUNNING: AtomicBool = AtomicBool::new(true);

unsafe extern "system" fn ctrl_handler(_ctrl_type: u32) -> BOOL {
    RUNNING.store(false, Ordering::SeqCst);
    BOOL(1)
}

struct TimerPeriodGuard;

impl TimerPeriodGuard {
    fn new() -> Self {
        unsafe { timeBeginPeriod(1) };
        Self
    }
}

impl Drop for TimerPeriodGuard {
    fn drop(&mut self) {
        unsafe { timeEndPeriod(1) };
    }
}

fn resolve_peer_target(cfg: &Config) -> Option<SocketAddr> {
    if !cfg.peer_addr.eq_ignore_ascii_case("auto") {
        match cfg.peer_addr.parse::<SocketAddr>() {
            Ok(addr) => return Some(addr),
            Err(e) => {
                eprintln!("Invalid peer address '{}': {e}", cfg.peer_addr);
                std::process::exit(1);
            }
        }
    }

    println!("Looking for display host (port {})...", cfg.port);
    while RUNNING.load(Ordering::Relaxed) {
        if let Some(addr) = discover_peer_once(cfg.port, Duration::from_millis(500)) {
            return Some(addr);
        }
    }
    None
}

fn sleep_interruptible(total: Duration) {
    let start = Instant::now();
    while RUNNING.load(Ordering::Relaxed) {
        let elapsed = start.elapsed();
        if elapsed >= total {
            break;
        }
        std::thread::sleep((total - elapsed).min(Duration::from_millis(40)));
    }
}

fn main() {
    let cfg = Config::load();
    unsafe {
        let _ = SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), true);
    }
    let _timer_guard = TimerPeriodGuard::new();

    let Some(peer_addr) = resolve_peer_target(&cfg) else {
        return;
    };

    let raw_bytes = (cfg.side * cfg.side * 3) as usize;
    let mut sender = match UdpFrameSender::connect_addr(peer_addr, raw_bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("Unable to connect to display host at {peer_addr}: {e}");
            std::process::exit(1);
        }
    };

    let mut capturer = loop {
        if !RUNNING.load(Ordering::Relaxed) {
            return;
        }
        match DxgiCapture::new(cfg.display, cfg.side) {
            Ok(c) => break c,
            Err(e) => {
                eprintln!("Display init waiting ({e}); retrying in 1s...");
                sleep_interruptible(Duration::from_secs(1));
            }
        }
    };

    let mut rgb_buf = vec![0u8; raw_bytes];
    let (fw, fh) = capturer.full_dimensions();
    println!(
        "Display helper ready | {}x{} source, {}x{} @ {} Hz",
        fw,
        fh,
        cfg.side,
        cfg.side,
        cfg.target_fps
    );

    let frame_period = Duration::from_secs_f64(1.0 / cfg.target_fps as f64);
    let epoch = Instant::now();
    let mut seq = 0u64;
    let mut next_tick = Instant::now();
    let mut last_send = Instant::now();

    while RUNNING.load(Ordering::Relaxed) {
        let now = Instant::now();
        if now < next_tick {
            std::thread::sleep(next_tick - now);
        }
        next_tick += frame_period;
        if Instant::now() > next_tick + frame_period {
            next_tick = Instant::now() + frame_period;
        }

        let wait_ms = ((frame_period.as_millis() as u32) / 2).clamp(2, 16);
        match capturer.capture_center(wait_ms, &mut rgb_buf) {
            Ok(CaptureStatus::Updated) => {}
            Ok(CaptureStatus::Unchanged) => {
                if seq == 0 || last_send.elapsed() < Duration::from_millis(100) {
                    continue;
                }
            }
            Err(e) => {
                eprintln!("Display reset ({e}); recovering...");
                sleep_interruptible(Duration::from_millis(250));
                continue;
            }
        }

        seq = seq.wrapping_add(1);
        let (full_width, full_height) = capturer.full_dimensions();
        let meta = FrameMeta {
            seq,
            timestamp_us: epoch.elapsed().as_micros() as u64,
            full_width,
            full_height,
            side: cfg.side as u16,
        };
        if let Err(e) = sender.send_frame(meta, &rgb_buf, cfg.quality) {
            eprintln!("Network send error: {e}");
        } else {
            last_send = Instant::now();
        }
    }
}
