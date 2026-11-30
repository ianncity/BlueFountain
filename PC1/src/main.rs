//! PC1 discrete RAM-only center-crop UDP frame sender.

mod capture;
mod config;
mod net;

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use capture::{CaptureStatus, DxgiCapture};
use config::Config;
use net::{FrameMeta, UdpFrameSender};
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Console::SetConsoleCtrlHandler;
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

fn main() {
    let cfg = Config::load();
    unsafe {
        let _ = SetConsoleCtrlHandler(Some(ctrl_handler), true);
    }
    let _timer_guard = TimerPeriodGuard::new();

    let raw_bytes = (cfg.side * cfg.side * 3) as usize;
    let mut rgb_buf = vec![0u8; raw_bytes];

    let mut sender = match UdpFrameSender::connect(&cfg.pc2_addr, raw_bytes) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("failed to open UDP socket to {}: {e}", cfg.pc2_addr);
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
                eprintln!("DXGI init waiting ({e}); retrying in 1s...");
                std::thread::sleep(Duration::from_secs(1));
            }
        }
    };

    let (fw, fh) = capturer.full_dimensions();
    println!(
        "PC1 sender active -> {} | {}x{} crop {}x{} @ {} Hz (RAM-only)",
        cfg.pc2_addr, fw, fh, cfg.side, cfg.side, cfg.target_fps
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
                // Keepalive at ~10 Hz when screen is static so PC2 tracks link health cleanly.
                if seq == 0 || last_send.elapsed() < Duration::from_millis(100) {
                    continue;
                }
            }
            Err(e) => {
                eprintln!("DXGI reset ({e}); recovering...");
                std::thread::sleep(Duration::from_millis(250));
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
        if let Err(e) = sender.send_frame(meta, &rgb_buf) {
            eprintln!("UDP send error: {e}");
        } else {
            last_send = Instant::now();
        }
    }
}
