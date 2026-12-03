//! PC2-local live terminal diagnostics (host & process CPU/RAM, RX FPS/Mbps, YOLO26 model FPS,
//! MAKCU/control telemetry). Runs strictly on PC2 with lock-free atomics.

use std::io::{IsTerminal, Write};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use crate::net::{NetCounters, ReceivedMeta};
use crate::types::Point;

#[derive(Clone, Debug)]
pub struct StaticInfo {
    pub ep_backend: &'static str,
    pub model_name: String,
    pub side: u32,
    pub listen_addr: String,
    pub makcu_port: String,
    pub gate_button: String,
}

/// Lock-free atomic metrics updated by RX, Vision, and 1 kHz Control threads.
pub struct Telemetry {
    started_at: Instant,
    rx_frames: AtomicU64,
    rx_bytes: AtomicU64,
    rx_incomplete_drops: AtomicU64,
    rx_decode_errors: AtomicU64,
    rx_queue_drops: AtomicU64,
    src_width: AtomicU32,
    src_height: AtomicU32,

    infer_frames: AtomicU64,
    interframe_updates: AtomicU32,
    last_infer_us: AtomicU32,
    peak_infer_us: AtomicU32,
    last_frame_age_us: AtomicU32,
    peak_frame_age_us: AtomicU32,
    track_id: AtomicU32,
    err_x_tenths: AtomicI32,
    err_y_tenths: AtomicI32,

    ctrl_ticks: AtomicU64,
    ctrl_dx_accum: AtomicI64,
    ctrl_dy_accum: AtomicI64,
    last_move_age_us: AtomicU32,
    gate_held: AtomicBool,
    firing: AtomicBool,
    makcu_ok: AtomicBool,
}

impl Telemetry {
    pub fn new() -> Self {
        Self {
            started_at: Instant::now(),
            rx_frames: AtomicU64::new(0),
            rx_bytes: AtomicU64::new(0),
            rx_incomplete_drops: AtomicU64::new(0),
            rx_decode_errors: AtomicU64::new(0),
            rx_queue_drops: AtomicU64::new(0),
            src_width: AtomicU32::new(0),
            src_height: AtomicU32::new(0),
            infer_frames: AtomicU64::new(0),
            interframe_updates: AtomicU32::new(0),
            last_infer_us: AtomicU32::new(0),
            peak_infer_us: AtomicU32::new(0),
            last_frame_age_us: AtomicU32::new(0),
            peak_frame_age_us: AtomicU32::new(0),
            track_id: AtomicU32::new(0),
            err_x_tenths: AtomicI32::new(0),
            err_y_tenths: AtomicI32::new(0),
            ctrl_ticks: AtomicU64::new(0),
            ctrl_dx_accum: AtomicI64::new(0),
            ctrl_dy_accum: AtomicI64::new(0),
            last_move_age_us: AtomicU32::new(0),
            gate_held: AtomicBool::new(false),
            firing: AtomicBool::new(false),
            makcu_ok: AtomicBool::new(true),
        }
    }

    pub fn record_net_counters(&self, c: NetCounters) {
        if c.incomplete_drops > 0 {
            self.rx_incomplete_drops
                .fetch_add(c.incomplete_drops, Ordering::Relaxed);
        }
        if c.decode_errors > 0 {
            self.rx_decode_errors
                .fetch_add(c.decode_errors, Ordering::Relaxed);
        }
    }

    pub fn record_rx(&self, meta: &ReceivedMeta, counters: NetCounters, queue_dropped: bool) {
        self.record_net_counters(counters);
        self.rx_frames.fetch_add(1, Ordering::Relaxed);
        self.rx_bytes
            .fetch_add(meta.payload_bytes as u64, Ordering::Relaxed);
        if queue_dropped {
            self.rx_queue_drops.fetch_add(1, Ordering::Relaxed);
        }
        self.src_width
            .store(meta.full_width as u32, Ordering::Relaxed);
        self.src_height
            .store(meta.full_height as u32, Ordering::Relaxed);
    }

    pub fn record_vision(
        &self,
        infer_us: u32,
        frame_age_us: u32,
        track_id: Option<u64>,
        err_px: Point,
    ) {
        self.infer_frames.fetch_add(1, Ordering::Relaxed);
        self.last_infer_us.store(infer_us, Ordering::Relaxed);
        self.peak_infer_us.fetch_max(infer_us, Ordering::Relaxed);
        self.last_frame_age_us.store(frame_age_us, Ordering::Relaxed);
        self.peak_frame_age_us
            .fetch_max(frame_age_us, Ordering::Relaxed);
        self.track_id
            .store(track_id.unwrap_or(0) as u32, Ordering::Relaxed);
        self.err_x_tenths
            .store((err_px.x * 10.0).round() as i32, Ordering::Relaxed);
        self.err_y_tenths
            .store((err_px.y * 10.0).round() as i32, Ordering::Relaxed);
    }

    pub fn record_control_tick(&self, firing: bool, connected: bool, dx: i32, dy: i32) {
        self.ctrl_ticks.fetch_add(1, Ordering::Relaxed);
        self.gate_held.store(true, Ordering::Relaxed);
        self.firing.store(firing, Ordering::Relaxed);
        self.makcu_ok.store(connected, Ordering::Relaxed);
        if dx != 0 {
            self.ctrl_dx_accum.fetch_add(dx as i64, Ordering::Relaxed);
        }
        if dy != 0 {
            self.ctrl_dy_accum.fetch_add(dy as i64, Ordering::Relaxed);
        }
    }

    pub fn record_control_idle(&self, firing: bool, connected: bool) {
        self.gate_held.store(false, Ordering::Relaxed);
        self.firing.store(firing, Ordering::Relaxed);
        self.makcu_ok.store(connected, Ordering::Relaxed);
    }

    pub fn record_interframe(&self) {
        self.interframe_updates.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_move_age(&self, age: Duration) {
        self.last_move_age_us.store(age.as_micros().clamp(1, u32::MAX as u128) as u32, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct HostSample {
    #[cfg_attr(not(test), allow(dead_code))]
    pub host_cpu_pct: f64,
    pub proc_cpu_pct: f64,
    #[allow(dead_code)]
    pub host_ram_used_mib: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub host_ram_total_mib: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub proc_rss_mib: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub cores: usize,
}

#[cfg(windows)]
mod platform {
    use std::mem::{size_of, zeroed};
    use windows::Win32::Foundation::FILETIME;
    use windows::Win32::System::Console::{
        ENABLE_VIRTUAL_TERMINAL_PROCESSING, GetConsoleMode, GetStdHandle, STD_OUTPUT_HANDLE,
        SetConsoleMode,
    };
    use windows::Win32::System::ProcessStatus::{GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    use windows::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes, GetSystemTimes};

    #[inline]
    fn ft_to_u64(ft: FILETIME) -> u64 {
        ((ft.dwHighDateTime as u64) << 32) | (ft.dwLowDateTime as u64)
    }

    pub fn enable_ansi_vt() -> bool {
        unsafe {
            let Ok(handle) = GetStdHandle(STD_OUTPUT_HANDLE) else {
                return false;
            };
            let mut mode = Default::default();
            if GetConsoleMode(handle, &mut mode).is_err() {
                return false;
            }
            SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING).is_ok()
        }
    }

    pub struct CpuTickState {
        prev_sys_idle: u64,
        prev_sys_total: u64,
        prev_proc_busy: u64,
        primed: bool,
    }

    impl CpuTickState {
        pub fn new() -> Self {
            let mut s = Self {
                prev_sys_idle: 0,
                prev_sys_total: 0,
                prev_proc_busy: 0,
                primed: false,
            };
            let _ = s.sample_cpu();
            s
        }

        pub fn sample_cpu(&mut self) -> (f64, f64) {
            unsafe {
                let mut idle: FILETIME = zeroed();
                let mut kernel: FILETIME = zeroed();
                let mut user: FILETIME = zeroed();
                if GetSystemTimes(Some(&mut idle), Some(&mut kernel), Some(&mut user)).is_err() {
                    return (0.0, 0.0);
                }
                let sys_idle = ft_to_u64(idle);
                let sys_total = ft_to_u64(kernel).saturating_add(ft_to_u64(user));

                let mut c: FILETIME = zeroed();
                let mut e: FILETIME = zeroed();
                let mut pk: FILETIME = zeroed();
                let mut pu: FILETIME = zeroed();
                let proc_busy = if GetProcessTimes(
                    GetCurrentProcess(),
                    &mut c,
                    &mut e,
                    &mut pk,
                    &mut pu,
                )
                .is_ok()
                {
                    ft_to_u64(pk).saturating_add(ft_to_u64(pu))
                } else {
                    self.prev_proc_busy
                };

                if !self.primed {
                    self.prev_sys_idle = sys_idle;
                    self.prev_sys_total = sys_total;
                    self.prev_proc_busy = proc_busy;
                    self.primed = true;
                    return (0.0, 0.0);
                }

                let d_total = sys_total.saturating_sub(self.prev_sys_total);
                let d_idle = sys_idle.saturating_sub(self.prev_sys_idle);
                let d_proc = proc_busy.saturating_sub(self.prev_proc_busy);
                self.prev_sys_idle = sys_idle;
                self.prev_sys_total = sys_total;
                self.prev_proc_busy = proc_busy;

                if d_total == 0 {
                    return (0.0, 0.0);
                }
                let host_pct = (d_total.saturating_sub(d_idle) as f64 / d_total as f64) * 100.0;
                let proc_pct = (d_proc as f64 / d_total as f64) * 100.0;
                (host_pct.clamp(0.0, 100.0), proc_pct.clamp(0.0, 100.0))
            }
        }
    }

    pub fn sample_mem() -> (f64, f64, f64) {
        const MIB: f64 = 1024.0 * 1024.0;
        unsafe {
            let mut ms: MEMORYSTATUSEX = zeroed();
            ms.dwLength = size_of::<MEMORYSTATUSEX>() as u32;
            let (used_mib, total_mib) = if GlobalMemoryStatusEx(&mut ms).is_ok() {
                let total = ms.ullTotalPhys as f64 / MIB;
                let avail = ms.ullAvailPhys as f64 / MIB;
                ((total - avail).max(0.0), total)
            } else {
                (0.0, 0.0)
            };

            let mut pmc: PROCESS_MEMORY_COUNTERS = zeroed();
            pmc.cb = size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
            let rss_mib = if GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb).is_ok() {
                pmc.WorkingSetSize as f64 / MIB
            } else {
                0.0
            };
            (used_mib, total_mib, rss_mib)
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use std::fs;

    pub fn enable_ansi_vt() -> bool {
        true
    }

    fn read_proc_stat() -> Option<(u64, u64)> {
        let raw = fs::read_to_string("/proc/stat").ok()?;
        let line = raw.lines().next()?;
        let mut vals = line
            .split_whitespace()
            .skip(1)
            .take(8)
            .filter_map(|t| t.parse::<u64>().ok());
        let user = vals.next().unwrap_or(0);
        let nice = vals.next().unwrap_or(0);
        let sys = vals.next().unwrap_or(0);
        let idle = vals.next().unwrap_or(0);
        let iowait = vals.next().unwrap_or(0);
        let irq = vals.next().unwrap_or(0);
        let softirq = vals.next().unwrap_or(0);
        let steal = vals.next().unwrap_or(0);
        let idle_all = idle.saturating_add(iowait);
        let total = user
            .saturating_add(nice)
            .saturating_add(sys)
            .saturating_add(idle_all)
            .saturating_add(irq)
            .saturating_add(softirq)
            .saturating_add(steal);
        Some((idle_all, total))
    }

    fn read_self_cpu_ticks() -> Option<u64> {
        let raw = fs::read_to_string("/proc/self/stat").ok()?;
        let rparen = raw.rfind(')')?;
        let after = raw.get(rparen + 2..)?;
        let mut fields = after.split_whitespace();
        let utime: u64 = fields.nth(11)?.parse().ok()?;
        let stime: u64 = fields.next()?.parse().ok()?;
        Some(utime.saturating_add(stime))
    }

    fn read_kib_field(path: &str, key: &str) -> Option<f64> {
        let raw = fs::read_to_string(path).ok()?;
        for line in raw.lines() {
            if let Some(rest) = line.strip_prefix(key) {
                let kib = rest.split_whitespace().next()?.parse::<f64>().ok()?;
                return Some(kib / 1024.0);
            }
        }
        None
    }

    pub struct CpuTickState {
        prev_sys_idle: u64,
        prev_sys_total: u64,
        prev_proc_ticks: u64,
        primed: bool,
    }

    impl CpuTickState {
        pub fn new() -> Self {
            let mut s = Self {
                prev_sys_idle: 0,
                prev_sys_total: 0,
                prev_proc_ticks: 0,
                primed: false,
            };
            let _ = s.sample_cpu();
            s
        }

        pub fn sample_cpu(&mut self) -> (f64, f64) {
            let Some((sys_idle, sys_total)) = read_proc_stat() else {
                return (0.0, 0.0);
            };
            let proc_ticks = read_self_cpu_ticks().unwrap_or(self.prev_proc_ticks);
            if !self.primed {
                self.prev_sys_idle = sys_idle;
                self.prev_sys_total = sys_total;
                self.prev_proc_ticks = proc_ticks;
                self.primed = true;
                return (0.0, 0.0);
            }
            let d_total = sys_total.saturating_sub(self.prev_sys_total);
            let d_idle = sys_idle.saturating_sub(self.prev_sys_idle);
            let d_proc = proc_ticks.saturating_sub(self.prev_proc_ticks);
            self.prev_sys_idle = sys_idle;
            self.prev_sys_total = sys_total;
            self.prev_proc_ticks = proc_ticks;

            if d_total == 0 {
                return (0.0, 0.0);
            }
            let host_pct = (d_total.saturating_sub(d_idle) as f64 / d_total as f64) * 100.0;
            let proc_pct = (d_proc as f64 / d_total as f64) * 100.0;
            (host_pct.clamp(0.0, 100.0), proc_pct.clamp(0.0, 100.0))
        }
    }

    pub fn sample_mem() -> (f64, f64, f64) {
        let total_mib = read_kib_field("/proc/meminfo", "MemTotal:").unwrap_or(0.0);
        let avail_mib = read_kib_field("/proc/meminfo", "MemAvailable:").unwrap_or(total_mib);
        let rss_mib = read_kib_field("/proc/self/status", "VmRSS:").unwrap_or(0.0);
        ((total_mib - avail_mib).max(0.0), total_mib, rss_mib)
    }
}

pub struct SystemSampler {
    cpu: platform::CpuTickState,
    cores: usize,
}

impl SystemSampler {
    pub fn new() -> Self {
        let cores = thread::available_parallelism().map_or(1, |n| n.get());
        Self {
            cpu: platform::CpuTickState::new(),
            cores,
        }
    }

    pub fn sample(&mut self) -> HostSample {
        let (host_cpu_pct, proc_cpu_pct) = self.cpu.sample_cpu();
        let (host_ram_used_mib, host_ram_total_mib, proc_rss_mib) = platform::sample_mem();
        HostSample {
            host_cpu_pct,
            proc_cpu_pct,
            host_ram_used_mib,
            host_ram_total_mib,
            proc_rss_mib,
            cores: self.cores,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct WindowMetrics {
    pub uptime_s: u64,
    pub rx_fps: f64,
    pub rx_mbps: f64,
    pub src_w: u32,
    pub src_h: u32,
    pub net_drops: u64,
    pub queue_drops: u64,
    pub model_fps: f64,
    pub interframe_hz: f64,
    pub infer_ms: f64,
    pub peak_infer_ms: f64,
    pub frame_age_ms: f64,
    #[cfg_attr(not(test), allow(dead_code))]
    pub peak_frame_age_ms: f64,
    pub track_id: u32,
    pub err_x_px: f32,
    pub err_y_px: f32,
    pub ctrl_hz: f64,
    pub ctrl_dx: i64,
    pub ctrl_dy: i64,
    pub move_age_ms: Option<f64>,
    pub gate_held: bool,
    pub firing: bool,
    pub makcu_ok: bool,
}

pub struct TelemetryWindow {
    last_at: Instant,
    prev_rx_frames: u64,
    prev_rx_bytes: u64,
    prev_infer_frames: u64,
    prev_ctrl_ticks: u64,
    prev_dx: i64,
    prev_dy: i64,
}

impl TelemetryWindow {
    pub fn new(t: &Telemetry) -> Self {
        Self {
            last_at: Instant::now(),
            prev_rx_frames: t.rx_frames.load(Ordering::Relaxed),
            prev_rx_bytes: t.rx_bytes.load(Ordering::Relaxed),
            prev_infer_frames: t.infer_frames.load(Ordering::Relaxed),
            prev_ctrl_ticks: t.ctrl_ticks.load(Ordering::Relaxed),
            prev_dx: t.ctrl_dx_accum.load(Ordering::Relaxed),
            prev_dy: t.ctrl_dy_accum.load(Ordering::Relaxed),
        }
    }

    pub fn snapshot(&mut self, t: &Telemetry, now: Instant) -> WindowMetrics {
        let dt = now.duration_since(self.last_at).as_secs_f64().max(0.05);
        self.last_at = now;

        let rx_frames = t.rx_frames.load(Ordering::Relaxed);
        let rx_bytes = t.rx_bytes.load(Ordering::Relaxed);
        let infer_frames = t.infer_frames.load(Ordering::Relaxed);
        let ctrl_ticks = t.ctrl_ticks.load(Ordering::Relaxed);
        let cur_dx = t.ctrl_dx_accum.load(Ordering::Relaxed);
        let cur_dy = t.ctrl_dy_accum.load(Ordering::Relaxed);

        let d_rx = rx_frames.saturating_sub(self.prev_rx_frames);
        let d_bytes = rx_bytes.saturating_sub(self.prev_rx_bytes);
        let d_infer = infer_frames.saturating_sub(self.prev_infer_frames);
        let d_ctrl = ctrl_ticks.saturating_sub(self.prev_ctrl_ticks);
        let d_dx = cur_dx.saturating_sub(self.prev_dx);
        let d_dy = cur_dy.saturating_sub(self.prev_dy);

        self.prev_rx_frames = rx_frames;
        self.prev_rx_bytes = rx_bytes;
        self.prev_infer_frames = infer_frames;
        self.prev_ctrl_ticks = ctrl_ticks;
        self.prev_dx = cur_dx;
        self.prev_dy = cur_dy;

        let peak_infer_us = t.peak_infer_us.swap(0, Ordering::Relaxed);

        WindowMetrics {
            uptime_s: now.saturating_duration_since(t.started_at).as_secs(),
            rx_fps: d_rx as f64 / dt,
            rx_mbps: (d_bytes as f64 * 8.0) / (dt * 1_000_000.0),
            src_w: t.src_width.load(Ordering::Relaxed),
            src_h: t.src_height.load(Ordering::Relaxed),
            net_drops: t
                .rx_incomplete_drops
                .load(Ordering::Relaxed)
                .saturating_add(t.rx_decode_errors.load(Ordering::Relaxed)),
            queue_drops: t.rx_queue_drops.load(Ordering::Relaxed),
            model_fps: d_infer as f64 / dt,
            interframe_hz: f64::from(t.interframe_updates.swap(0, Ordering::Relaxed)) / dt,
            infer_ms: t.last_infer_us.load(Ordering::Relaxed) as f64 / 1000.0,
            peak_infer_ms: peak_infer_us as f64 / 1000.0,
            frame_age_ms: t.last_frame_age_us.load(Ordering::Relaxed) as f64 / 1000.0,
            peak_frame_age_ms: t.peak_frame_age_us.swap(0, Ordering::Relaxed) as f64 / 1000.0,
            track_id: t.track_id.load(Ordering::Relaxed),
            err_x_px: t.err_x_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            err_y_px: t.err_y_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            ctrl_hz: d_ctrl as f64 / dt,
            ctrl_dx: d_dx,
            ctrl_dy: d_dy,
            move_age_ms: match t.last_move_age_us.swap(0, Ordering::Relaxed) {
                0 => None,
                us => Some(f64::from(us) / 1000.0),
            },
            gate_held: t.gate_held.load(Ordering::Relaxed),
            firing: t.firing.load(Ordering::Relaxed),
            makcu_ok: t.makcu_ok.load(Ordering::Relaxed),
        }
    }
}

fn format_uptime(secs: u64) -> String {
    let h = secs / 3600;
    let m = (secs % 3600) / 60;
    let s = secs % 60;
    format!("{h:02}:{m:02}:{s:02}")
}

fn format_panel(info: &StaticInfo, host: &HostSample, m: &WindowMetrics, ansi: bool) -> String {
    let up = format_uptime(m.uptime_s);
    let drops = m.net_drops.saturating_add(m.queue_drops);

    let (b, dim, grn, ylw, red, cyn, rst) = if ansi {
        ("\x1b[1m", "\x1b[2m", "\x1b[32m", "\x1b[33m", "\x1b[31m", "\x1b[36m", "\x1b[0m")
    } else {
        ("", "", "", "", "", "", "")
    };
    let dot = if !m.makcu_ok {
        format!("{red}●{rst}")
    } else if m.rx_fps > 0.0 {
        format!("{grn}●{rst}")
    } else {
        format!("{ylw}●{rst}")
    };

    let mut rx_line = if m.rx_fps > 0.0 {
        let res = if m.src_w > 0 && m.src_h > 0 {
            format!("{}x{}->{}", m.src_w, m.src_h, info.side)
        } else {
            format!("{}px", info.side)
        };
        format!(
            "{dim}rx{rst}      {grn}LIVE{rst}  {b}{rfps:5.1}{rst} fps {dim}·{rst} {mbps:4.1} Mb/s {dim}·{rst} {res}",
            rfps = m.rx_fps,
            mbps = m.rx_mbps,
        )
    } else {
        format!("{dim}rx{rst}      {ylw}WAIT{rst}  {dim}{}{rst}", info.listen_addr)
    };
    if drops > 0 {
        rx_line.push_str(&format!(" {dim}·{rst} {red}drop {}/{}{rst}", m.net_drops, m.queue_drops));
    }

    let mut vis_line = format!(
        "{dim}vision{rst}  {mfps:5.1} fps {dim}·{rst} {ims:4.1}ms {dim}(pk {pms:.1}){rst} {dim}·{rst} {age:4.1}ms age",
        mfps = m.model_fps,
        ims = m.infer_ms,
        pms = m.peak_infer_ms,
        age = m.frame_age_ms,
    );
    if let Some(move_ms) = m.move_age_ms {
        vis_line.push_str(&format!(" {dim}->{rst} {move_ms:.1}ms move"));
    }
    if m.interframe_hz >= 0.5 {
        vis_line.push_str(&format!(" {dim}· if {:.0}Hz{rst}", m.interframe_hz));
    }

    let tgt = if m.track_id > 0 {
        format!("{cyn}({:+.1},{:+.1})px{rst}", m.err_x_px, m.err_y_px)
    } else {
        format!("{dim}idle{rst}")
    };
    let gate = if m.gate_held {
        format!("{grn}ON{rst}")
    } else {
        format!("{dim}OFF{rst}")
    };
    let mut trk_line = format!("{dim}track{rst}   {tgt} {dim}·{rst} gate {gate}");
    if m.firing {
        trk_line.push_str(&format!(" {dim}·{rst} {ylw}FIRE{rst}"));
    }
    if !m.makcu_ok {
        trk_line.push_str(&format!(" {dim}·{rst} {red}makcu LOST{rst}"));
    } else {
        trk_line.push_str(&format!(
            " {dim}·{rst} ctrl {chz:4.0} Hz {dim}({dx:+},{dy:+}){rst}",
            chz = m.ctrl_hz,
            dx = m.ctrl_dx,
            dy = m.ctrl_dy,
        ));
    }
    trk_line.push_str(&format!(" {dim}· cpu {:.0}%{rst}", host.proc_cpu_pct));

    format!(
        "{dot} {b}pc2{rst}  {ep} {dim}·{rst} {model}  {dim}·{rst}  {listen}  {dim}·{rst}  {port} [{btn}]  {dim}·  {up}{rst}\n\
         {rx_line}\n\
         {vis_line}\n\
         {trk_line}\n",
        ep = info.ep_backend,
        model = info.model_name,
        listen = info.listen_addr,
        port = info.makcu_port,
        btn = info.gate_button,
    )
}

#[cfg(test)]
pub fn render_panel(info: &StaticInfo, host: &HostSample, m: &WindowMetrics) -> String {
    format_panel(info, host, m, false)
}

pub fn render_oneline(info: &StaticInfo, _host: &HostSample, m: &WindowMetrics) -> String {
    let tgt = if m.track_id > 0 {
        format!("({:+.1},{:+.1})px", m.err_x_px, m.err_y_px)
    } else {
        "idle".to_owned()
    };
    format!(
        "pc2 | {} ({}) | rx {:.1}fps {:.1}Mbps | vis {:.1}fps {:.1}ms age {:.1}ms | tgt {} | gate {} | makcu {}",
        info.ep_backend,
        info.model_name,
        m.rx_fps,
        m.rx_mbps,
        m.model_fps,
        m.infer_ms,
        m.frame_age_ms,
        tgt,
        if m.gate_held { "ON" } else { "OFF" },
        if m.makcu_ok { "OK" } else { "LOST" },
    )
}

struct CursorGuard(bool);

impl CursorGuard {
    fn enter(tty: bool) -> Self {
        if tty {
            let mut out = std::io::stdout().lock();
            let _ = write!(out, "\x1b[?25l\x1b[2J\x1b[H");
            let _ = out.flush();
        }
        Self(tty)
    }
}

impl Drop for CursorGuard {
    fn drop(&mut self) {
        if self.0 {
            let mut out = std::io::stdout().lock();
            let _ = write!(out, "\x1b[?25h\n");
            let _ = out.flush();
        }
    }
}

fn draw_tty(out: &mut impl Write, info: &StaticInfo, host: &HostSample, m: &WindowMetrics) {
    let panel = format_panel(info, host, m, true);
    let _ = write!(out, "\x1b[H");
    for line in panel.lines() {
        let _ = write!(out, "{line}\x1b[K\n");
    }
    let _ = write!(out, "\x1b[J");
    let _ = out.flush();
}

/// Spawns PC2-local terminal diagnostics thread rendering a concise status HUD.
pub fn spawn_dashboard(
    telemetry: Arc<Telemetry>,
    info: StaticInfo,
    running: &'static AtomicBool,
    enabled: bool,
    refresh_ms: u64,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        let mut sampler = SystemSampler::new();
        let mut window = TelemetryWindow::new(&telemetry);
        let tty = enabled && std::io::stdout().is_terminal() && platform::enable_ansi_vt();
        let interval = if tty {
            Duration::from_millis(refresh_ms)
        } else {
            Duration::from_millis(refresh_ms.max(5000))
        };
        let _cursor = CursorGuard::enter(tty);
        if tty && enabled {
            let m = window.snapshot(&telemetry, Instant::now());
            let host = sampler.sample();
            let mut out = std::io::stdout().lock();
            draw_tty(&mut out, &info, &host, &m);
        }

        while running.load(Ordering::Relaxed) {
            thread::sleep(interval);
            if !running.load(Ordering::Relaxed) {
                break;
            }
            if !enabled {
                continue;
            }
            let now = Instant::now();
            let m = window.snapshot(&telemetry, now);
            let host = sampler.sample();

            let mut out = std::io::stdout().lock();
            if tty {
                draw_tty(&mut out, &info, &host, &m);
            } else {
                let line = render_oneline(&info, &host, &m);
                let _ = writeln!(out, "{line}");
                let _ = out.flush();
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_sampler_reports_valid_ram_and_bounded_cpu() {
        let mut sampler = SystemSampler::new();
        thread::sleep(Duration::from_millis(30));
        let sample = sampler.sample();
        assert!(sample.cores >= 1);
        assert!(
            sample.host_ram_total_mib > 64.0,
            "expected valid total RAM, got {} MiB",
            sample.host_ram_total_mib
        );
        assert!(
            sample.proc_rss_mib > 0.5,
            "expected nonzero process RSS, got {} MiB",
            sample.proc_rss_mib
        );
        assert!((0.0..=100.0).contains(&sample.host_cpu_pct));
        assert!((0.0..=100.0).contains(&sample.proc_cpu_pct));
    }

    #[test]
    fn telemetry_window_computes_model_fps_and_bandwidth() {
        let t = Telemetry::new();
        let mut w = TelemetryWindow::new(&t);

        for seq in 1..=30 {
            let meta = ReceivedMeta {
                seq,
                payload_bytes: 75_000,
                decode_us: 1500,
                full_width: 2560,
                full_height: 1440,
                side: 256,
                ..ReceivedMeta::default()
            };
            t.record_rx(&meta, NetCounters::default(), false);
            t.record_vision(
                7200,
                52_000 - seq as u32 * 1000,
                Some(seq),
                Point::new(-4.5, 2.0),
            );
        }

        t.record_move_age(Duration::from_micros(35_500));
        let after = w.last_at + Duration::from_secs(1);
        let m = w.snapshot(&t, after);
        assert!((m.rx_fps - 30.0).abs() < 0.01);
        assert!((m.model_fps - 30.0).abs() < 0.01);
        assert!((m.rx_mbps - 18.0).abs() < 0.01);
        assert!((m.infer_ms - 7.2).abs() < 0.01);
        assert!((m.peak_infer_ms - 7.2).abs() < 0.01);
        assert_eq!(m.frame_age_ms, 22.0);
        assert_eq!(m.peak_frame_age_ms, 51.0);
        assert_eq!(m.move_age_ms, Some(35.5));
        assert_eq!(w.snapshot(&t, after + Duration::from_secs(1)).move_age_ms, None);

        let info = StaticInfo {
            ep_backend: "DirectML",
            model_name: "256px".to_owned(),
            side: 256,
            listen_addr: "0.0.0.0:29736".to_owned(),
            makcu_port: "COM4".to_owned(),
            gate_button: "right".to_owned(),
        };
        let host = HostSample {
            host_cpu_pct: 32.5,
            proc_cpu_pct: 12.0,
            host_ram_used_mib: 6144.0,
            host_ram_total_mib: 16384.0,
            proc_rss_mib: 185.5,
            cores: 8,
        };
        let panel = render_panel(&info, &host, &m);
        assert!(!panel.contains("==="));
        assert!(panel.contains("rx      LIVE   30.0 fps · 18.0 Mb/s · 2560x1440->256"));
        assert!(panel.contains("vision   30.0 fps ·  7.2ms (pk 7.2) · 22.0ms age -> 35.5ms move"));
        assert!(panel.contains("track   (-4.5,+2.0)px · gate OFF"));
    }
}
