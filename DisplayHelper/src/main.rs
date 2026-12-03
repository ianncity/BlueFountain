#![cfg_attr(all(not(debug_assertions), not(test)), windows_subsystem = "windows")]
//! Lightweight display helper with automatic local-network discovery.

mod display;
mod config;
mod log;
mod net;

use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use display::{CaptureStatus, DxgiCapture};
use config::Config;
use net::{FrameMeta, UdpFrameSender, discover_peer_once};
use windows::Win32::Media::{timeBeginPeriod, timeEndPeriod};
use windows::Win32::System::Console::SetConsoleCtrlHandler;
use windows::Win32::System::Registry::{
    HKEY_CURRENT_USER, KEY_SET_VALUE, REG_OPTION_NON_VOLATILE, REG_SZ, RegCloseKey,
    RegCreateKeyExW, RegSetValueExW,
};
use windows::Win32::UI::HiDpi::{DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2, SetProcessDpiAwarenessContext};
use windows::core::{BOOL, HSTRING, PCWSTR};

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
                log::line(format_args!("Invalid peer address '{}': {e}", cfg.peer_addr));
                std::process::exit(1);
            }
        }
    }

    log::line(format_args!(
        "Looking for display host (port {})...",
        cfg.port
    ));
    while RUNNING.load(Ordering::Relaxed) {
        if stop_requested() {
            return None;
        }
        if let Some(addr) = discover_peer_once(cfg.port, Duration::from_millis(500)) {
            return Some(addr);
        }
    }
    None
}

/// Candidate locations for the stop sentinel (executable directory, then CWD).
fn stop_paths() -> Vec<PathBuf> {
    static PATHS: OnceLock<Vec<PathBuf>> = OnceLock::new();
    PATHS
        .get_or_init(|| {
            let mut out = Vec::with_capacity(2);
            if let Ok(exe) = std::env::current_exe()
                && let Some(dir) = exe.parent()
            {
                out.push(dir.join("display_helper.stop"));
            }
            out.push(PathBuf::from("display_helper.stop"));
            out
        })
        .clone()
}

/// True when `--stop` was requested; consumes any sentinel so it fires once.
fn stop_requested() -> bool {
    let mut found = false;
    for path in stop_paths() {
        if path.exists() && std::fs::remove_file(&path).is_ok() {
            found = true;
        }
    }
    found
}

/// Creates the stop sentinel for a running instance; falls back to CWD if the
/// executable directory is not writable.
fn request_stop() {
    for path in stop_paths() {
        if std::fs::write(&path, b"stop").is_ok() {
            return;
        }
    }
}

fn sleep_interruptible(total: Duration) {
    let start = Instant::now();
    while RUNNING.load(Ordering::Relaxed) {
        if stop_requested() {
            RUNNING.store(false, Ordering::SeqCst);
            return;
        }
        let elapsed = start.elapsed();
        if elapsed >= total {
            break;
        }
        std::thread::sleep((total - elapsed).min(Duration::from_millis(40)));
    }
}

fn startup_command_for(exe: &std::path::Path) -> String {
    format!("\"{}\"", exe.display())
}

fn register_startup() {
    let Ok(exe) = std::env::current_exe() else {
        return;
    };
    let subkey = HSTRING::from("Software\\Microsoft\\Windows\\CurrentVersion\\Run");
    let value_name = HSTRING::from("DisplayHelper");
    let cmd = startup_command_for(&exe);
    let wide: Vec<u16> = cmd.encode_utf16().chain(std::iter::once(0)).collect();
    let byte_len = wide.len() * std::mem::size_of::<u16>();
    let bytes = unsafe { std::slice::from_raw_parts(wide.as_ptr().cast::<u8>(), byte_len) };

    unsafe {
        let mut hkey = Default::default();
        if RegCreateKeyExW(
            HKEY_CURRENT_USER,
            PCWSTR(subkey.as_ptr()),
            Some(0),
            None,
            REG_OPTION_NON_VOLATILE,
            KEY_SET_VALUE,
            None,
            &mut hkey,
            None,
        )
        .is_ok()
        {
            let _ = RegSetValueExW(hkey, PCWSTR(value_name.as_ptr()), Some(0), REG_SZ, Some(bytes));
            let _ = RegCloseKey(hkey);
        }
    }
}

fn main() {
    if std::env::args().any(|arg| arg == "--stop") {
        request_stop();
        return;
    }
    register_startup();

    let cfg = Config::load();
    log::init(cfg.log);
    // Consume any stale sentinel left by a `--stop` that found no running instance.
    let _ = stop_requested();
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
            log::line(format_args!("Unable to connect to display host at {peer_addr}: {e}"));
            std::process::exit(1);
        }
    };
    let rate_hint = sender.spawn_rate_listener(&RUNNING).ok();

    let mut capturer = loop {
        if !RUNNING.load(Ordering::Relaxed) {
            return;
        }
        match DxgiCapture::new(cfg.display, cfg.side) {
            Ok(c) => break c,
            Err(e) => {
                log::line(format_args!("Display init waiting ({e}); retrying in 1s..."));
                sleep_interruptible(Duration::from_secs(1));
            }
        }
    };

    let mut rgb_buf = vec![0u8; raw_bytes];
    let (fw, fh) = capturer.full_dimensions();
    log::line(format_args!(
        "Display helper ready | {}x{} source, {}x{} @ {}/{} Hz",
        fw,
        fh,
        cfg.side,
        cfg.side,
        cfg.idle_fps,
        cfg.target_fps
    ));

    let epoch = Instant::now();
    let mut seq = 0u64;
    let mut next_tick = Instant::now();
    let mut last_send = Instant::now();
    let mut was_high = false;

    while RUNNING.load(Ordering::Relaxed) {
        if stop_requested() {
            break;
        }
        let now = Instant::now();
        let high = rate_hint.as_ref().is_some_and(|h| h.is_high(now));
        let fps = if high { cfg.target_fps } else { cfg.idle_fps };
        let frame_period = Duration::from_secs_f64(1.0 / fps as f64);

        if high != was_high {
            next_tick = if seq == 0 {
                now
            } else if high {
                (last_send + frame_period).min(next_tick)
            } else {
                last_send + frame_period
            };
            was_high = high;
        }
        if now < next_tick {
            std::thread::park_timeout((next_tick - now).min(Duration::from_millis(100)));
            continue;
        }
        next_tick += frame_period;
        if Instant::now() > next_tick + frame_period {
            next_tick = Instant::now() + frame_period;
        }

        let wait_ms = if seq == 0 { 16 } else { 4 };
        let sampled_at = match capturer.capture_center(wait_ms, &mut rgb_buf) {
            Ok(CaptureStatus::Updated(time)) => time,
            Ok(CaptureStatus::Unchanged) => {
                if seq == 0 {
                    continue;
                }
                Instant::now()
            }
            Err(e) => {
                log::line(format_args!("Display reset ({e}); recovering..."));
                sleep_interruptible(Duration::from_millis(250));
                continue;
            }
        };

        seq = seq.wrapping_add(1);
        let (full_width, full_height) = capturer.full_dimensions();
        let meta = FrameMeta {
            seq,
            timestamp_us: sampled_at.saturating_duration_since(epoch).as_micros() as u64,
            full_width,
            full_height,
            side: cfg.side as u16,
        };
        if let Err(e) = sender.send_frame(meta, &rgb_buf, cfg.quality, sampled_at) {
            log::line(format_args!("Network send error: {e}"));
        } else {
            last_send = Instant::now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::startup_command_for;
    use std::path::Path;

    #[test]
    fn startup_command_quotes_executable_path() {
        let cmd = startup_command_for(Path::new(r"C:\Program Files\DisplayHelper\display_helper.exe"));
        assert_eq!(cmd, r#""C:\Program Files\DisplayHelper\display_helper.exe""#);
    }
}
