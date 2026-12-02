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
    pub os_arch: &'static str,
    pub ep_backend: &'static str,
    pub probe_note: String,
    pub listen_addr: String,
    pub model_name: String,
    pub side: u32,
    pub commitment_ms: u32,
    pub makcu_port: String,
    pub gate_button: String,
}

impl StaticInfo {
    pub fn os_label() -> &'static str {
        #[cfg(windows)]
        {
            "Windows x64"
        }
        #[cfg(target_os = "linux")]
        {
            "Ubuntu/Linux x86_64"
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        {
            std::env::consts::OS
        }
    }
}

/// Lock-free atomic metrics updated by RX, Vision, and 1 kHz Control threads.
pub struct Telemetry {
    started_at: Instant,
    rx_frames: AtomicU64,
    rx_bytes: AtomicU64,
    rx_fec_recovered: AtomicU64,
    rx_incomplete_drops: AtomicU64,
    rx_decode_errors: AtomicU64,
    rx_queue_drops: AtomicU64,
    rx_discoveries: AtomicU64,
    last_seq: AtomicU64,
    last_decode_us: AtomicU32,
    last_payload_bytes: AtomicU32,
    src_width: AtomicU32,
    src_height: AtomicU32,

    infer_frames: AtomicU64,
    interframe_updates: AtomicU32,
    frames_with_target: AtomicU64,
    last_grade_us: AtomicU32,
    last_infer_us: AtomicU32,
    last_loop_us: AtomicU32,
    last_frame_age_us: AtomicU32,
    peak_frame_age_us: AtomicU32,
    peak_infer_us: AtomicU32,
    bodies: AtomicU32,
    heads: AtomicU32,
    track_id: AtomicU32,
    conf_x100: AtomicU32,
    err_x_tenths: AtomicI32,
    err_y_tenths: AtomicI32,
    cpp_x_milli: AtomicU32,
    cpp_y_milli: AtomicU32,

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
            rx_fec_recovered: AtomicU64::new(0),
            rx_incomplete_drops: AtomicU64::new(0),
            rx_decode_errors: AtomicU64::new(0),
            rx_queue_drops: AtomicU64::new(0),
            rx_discoveries: AtomicU64::new(0),
            last_seq: AtomicU64::new(0),
            last_decode_us: AtomicU32::new(0),
            last_payload_bytes: AtomicU32::new(0),
            src_width: AtomicU32::new(0),
            src_height: AtomicU32::new(0),
            infer_frames: AtomicU64::new(0),
            interframe_updates: AtomicU32::new(0),
            frames_with_target: AtomicU64::new(0),
            last_grade_us: AtomicU32::new(0),
            last_infer_us: AtomicU32::new(0),
            last_loop_us: AtomicU32::new(0),
            last_frame_age_us: AtomicU32::new(0),
            peak_frame_age_us: AtomicU32::new(0),
            peak_infer_us: AtomicU32::new(0),
            bodies: AtomicU32::new(0),
            heads: AtomicU32::new(0),
            track_id: AtomicU32::new(0),
            conf_x100: AtomicU32::new(0),
            err_x_tenths: AtomicI32::new(0),
            err_y_tenths: AtomicI32::new(0),
            cpp_x_milli: AtomicU32::new(0),
            cpp_y_milli: AtomicU32::new(0),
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
        if c.discoveries > 0 {
            self.rx_discoveries.fetch_add(c.discoveries, Ordering::Relaxed);
        }
        if c.fec_recovered > 0 {
            self.rx_fec_recovered
                .fetch_add(c.fec_recovered, Ordering::Relaxed);
        }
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
        self.last_seq.store(meta.seq, Ordering::Relaxed);
        self.last_decode_us.store(meta.decode_us, Ordering::Relaxed);
        self.last_payload_bytes
            .store(meta.payload_bytes, Ordering::Relaxed);
        self.src_width
            .store(meta.full_width as u32, Ordering::Relaxed);
        self.src_height
            .store(meta.full_height as u32, Ordering::Relaxed);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record_vision(
        &self,
        grade_us: u32,
        infer_us: u32,
        loop_us: u32,
        frame_age_us: u32,
        conf: f32,
        bodies: usize,
        heads: usize,
        track_id: Option<u64>,
        err_px: Point,
        cpp: Point,
    ) {
        self.infer_frames.fetch_add(1, Ordering::Relaxed);
        if track_id.is_some() {
            self.frames_with_target.fetch_add(1, Ordering::Relaxed);
        }
        self.last_grade_us.store(grade_us, Ordering::Relaxed);
        self.last_infer_us.store(infer_us, Ordering::Relaxed);
        self.last_loop_us.store(loop_us, Ordering::Relaxed);
        self.last_frame_age_us.store(frame_age_us, Ordering::Relaxed);
        self.peak_frame_age_us.fetch_max(frame_age_us, Ordering::Relaxed);
        self.peak_infer_us.fetch_max(infer_us, Ordering::Relaxed);
        self.bodies.store(bodies as u32, Ordering::Relaxed);
        self.heads.store(heads as u32, Ordering::Relaxed);
        self.track_id
            .store(track_id.unwrap_or(0) as u32, Ordering::Relaxed);
        self.conf_x100
            .store((conf * 100.0).round().clamp(0.0, 999.0) as u32, Ordering::Relaxed);
        self.err_x_tenths
            .store((err_px.x * 10.0).round() as i32, Ordering::Relaxed);
        self.err_y_tenths
            .store((err_px.y * 10.0).round() as i32, Ordering::Relaxed);
        self.cpp_x_milli
            .store((cpp.x * 1000.0).round().clamp(0.0, 99_999.0) as u32, Ordering::Relaxed);
        self.cpp_y_milli
            .store((cpp.y * 1000.0).round().clamp(0.0, 99_999.0) as u32, Ordering::Relaxed);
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
    pub host_cpu_pct: f64,
    pub proc_cpu_pct: f64,
    pub host_ram_used_mib: f64,
    pub host_ram_total_mib: f64,
    pub proc_rss_mib: f64,
    pub cores: usize,
}

impl HostSample {
    pub fn host_ram_pct(&self) -> f64 {
        if self.host_ram_total_mib > 0.0 {
            (self.host_ram_used_mib / self.host_ram_total_mib * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        }
    }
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
    pub decode_ms: f64,
    pub src_w: u32,
    pub src_h: u32,
    pub fec_total: u64,
    pub net_drops: u64,
    pub queue_drops: u64,
    pub discoveries: u64,
    pub model_fps: f64,
    pub interframe_hz: f64,
    pub infer_ms: f64,
    pub peak_infer_ms: f64,
    pub grade_ms: f64,
    pub loop_ms: f64,
    pub frame_age_ms: f64,
    pub peak_frame_age_ms: f64,
    pub conf: f32,
    pub bodies: u32,
    pub heads: u32,
    pub track_id: u32,
    pub err_x_px: f32,
    pub err_y_px: f32,
    pub cpp_x: f32,
    pub cpp_y: f32,
    pub hit_pct: f64,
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
    prev_target_frames: u64,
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
            prev_target_frames: t.frames_with_target.load(Ordering::Relaxed),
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
        let target_frames = t.frames_with_target.load(Ordering::Relaxed);
        let ctrl_ticks = t.ctrl_ticks.load(Ordering::Relaxed);
        let cur_dx = t.ctrl_dx_accum.load(Ordering::Relaxed);
        let cur_dy = t.ctrl_dy_accum.load(Ordering::Relaxed);

        let d_rx = rx_frames.saturating_sub(self.prev_rx_frames);
        let d_bytes = rx_bytes.saturating_sub(self.prev_rx_bytes);
        let d_infer = infer_frames.saturating_sub(self.prev_infer_frames);
        let d_tgt = target_frames.saturating_sub(self.prev_target_frames);
        let d_ctrl = ctrl_ticks.saturating_sub(self.prev_ctrl_ticks);
        let d_dx = cur_dx.saturating_sub(self.prev_dx);
        let d_dy = cur_dy.saturating_sub(self.prev_dy);

        self.prev_rx_frames = rx_frames;
        self.prev_rx_bytes = rx_bytes;
        self.prev_infer_frames = infer_frames;
        self.prev_target_frames = target_frames;
        self.prev_ctrl_ticks = ctrl_ticks;
        self.prev_dx = cur_dx;
        self.prev_dy = cur_dy;

        let peak_infer_us = t.peak_infer_us.swap(0, Ordering::Relaxed);

        WindowMetrics {
            uptime_s: now.saturating_duration_since(t.started_at).as_secs(),
            rx_fps: d_rx as f64 / dt,
            rx_mbps: (d_bytes as f64 * 8.0) / (dt * 1_000_000.0),
            decode_ms: t.last_decode_us.load(Ordering::Relaxed) as f64 / 1000.0,
            src_w: t.src_width.load(Ordering::Relaxed),
            src_h: t.src_height.load(Ordering::Relaxed),
            fec_total: t.rx_fec_recovered.load(Ordering::Relaxed),
            net_drops: t
                .rx_incomplete_drops
                .load(Ordering::Relaxed)
                .saturating_add(t.rx_decode_errors.load(Ordering::Relaxed)),
            queue_drops: t.rx_queue_drops.load(Ordering::Relaxed),
            discoveries: t.rx_discoveries.load(Ordering::Relaxed),
            model_fps: d_infer as f64 / dt,
            interframe_hz: f64::from(t.interframe_updates.swap(0, Ordering::Relaxed)) / dt,
            infer_ms: t.last_infer_us.load(Ordering::Relaxed) as f64 / 1000.0,
            peak_infer_ms: peak_infer_us as f64 / 1000.0,
            grade_ms: t.last_grade_us.load(Ordering::Relaxed) as f64 / 1000.0,
            loop_ms: t.last_loop_us.load(Ordering::Relaxed) as f64 / 1000.0,
            frame_age_ms: t.last_frame_age_us.load(Ordering::Relaxed) as f64 / 1000.0,
            peak_frame_age_ms: t.peak_frame_age_us.swap(0, Ordering::Relaxed) as f64 / 1000.0,
            conf: t.conf_x100.load(Ordering::Relaxed) as f32 / 100.0,
            bodies: t.bodies.load(Ordering::Relaxed),
            heads: t.heads.load(Ordering::Relaxed),
            track_id: t.track_id.load(Ordering::Relaxed),
            err_x_px: t.err_x_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            err_y_px: t.err_y_tenths.load(Ordering::Relaxed) as f32 / 10.0,
            cpp_x: t.cpp_x_milli.load(Ordering::Relaxed) as f32 / 1000.0,
            cpp_y: t.cpp_y_milli.load(Ordering::Relaxed) as f32 / 1000.0,
            hit_pct: if d_infer > 0 {
                (d_tgt as f64 / d_infer as f64) * 100.0
            } else {
                0.0
            },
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

pub fn render_panel(info: &StaticInfo, host: &HostSample, m: &WindowMetrics) -> String {
    let used_gib = host.host_ram_used_mib / 1024.0;
    let total_gib = host.host_ram_total_mib / 1024.0;
    let rx_state = if m.rx_fps > 0.0 { "LIVE" } else { "WAIT" };
    let res_str = if m.src_w > 0 && m.src_h > 0 {
        format!("{}x{}->{}", m.src_w, m.src_h, info.side)
    } else {
        format!("waiting->{}", info.side)
    };
    let tgt_str = if m.track_id > 0 {
        format!("#{} ({:+.1},{:+.1})px", m.track_id, m.err_x_px, m.err_y_px)
    } else {
        "none".to_owned()
    };
    let makcu_state = if m.makcu_ok { "OK" } else { "RECONNECTING" };
    let gate_state = if m.gate_held { "ON " } else { "OFF" };
    let fire_state = if m.firing { "YES" } else { "no " };
    let up = format_uptime(m.uptime_s);
    let move_age = m.move_age_ms.map_or_else(|| "--".to_owned(), |ms| format!("{ms:.1}ms"));

    format!(
        "=== PC2 Diagnostics ===  Up {up}  [{os} | {ep}]\n\
         -----------------------------------------------------------------------------\n\
         System : CPU {hcpu:5.1}% (PC2 {pcpu:5.1}%, {cores}T) | RAM {used:.2}/{tot:.2} GiB ({rpct:4.1}%) | RSS {rss:.1} MiB\n\
         Stream : {rx_state} {rfps:5.1} fps | {mbps:5.2} Mbps | Dec {dec:4.1}ms | {res_str} | FEC {fec} Drop {nd}/{qd} | BFD1 {disc}\n\
         Model  : {mfps:5.1} fps | Infer {ims:5.1}ms (pk {pms:5.1}) | Grade {gms:4.1}ms | Loop {lms:5.1}ms | Conf {conf:.2}\n\
         Frame  : Est. capture to result {age:5.1}ms (pk {peak_age:5.1}) | Before vision {before_vision:4.1}ms | To next move write {move_age}\n\
         Track  : {tgt_str} | Bodies {bodies} Heads {heads} | CPP ({cx:.2},{cy:.2}) | Hit {hit:3.0}% | Interframe {interframe:.1} Hz\n\
         MAKCU  : {makcu_state} ({port}) | Gate {gate_state} ({btn}) | Fire {fire_state} | Ctrl {chz:4.0} Hz d({dx:+},{dy:+})\n\
         Probe  : {probe}\n\
         -----------------------------------------------------------------------------\n\
         Listen : {listen} | Model: {model} | Curve: {ms}ms | Ctrl+C to stop\n",
        os = info.os_arch,
        ep = info.ep_backend,
        probe = info.probe_note,
        hcpu = host.host_cpu_pct,
        pcpu = host.proc_cpu_pct,
        cores = host.cores,
        used = used_gib,
        tot = total_gib,
        rpct = host.host_ram_pct(),
        rss = host.proc_rss_mib,
        rfps = m.rx_fps,
        mbps = m.rx_mbps,
        dec = m.decode_ms,
        fec = m.fec_total,
        nd = m.net_drops,
        qd = m.queue_drops,
        disc = m.discoveries,
        mfps = m.model_fps,
        ims = m.infer_ms,
        pms = m.peak_infer_ms,
        gms = m.grade_ms,
        lms = m.loop_ms,
        age = m.frame_age_ms,
        peak_age = m.peak_frame_age_ms,
        before_vision = (m.frame_age_ms - m.loop_ms).max(0.0),
        conf = m.conf,
        bodies = m.bodies,
        heads = m.heads,
        cx = m.cpp_x,
        cy = m.cpp_y,
        hit = m.hit_pct,
        interframe = m.interframe_hz,
        port = info.makcu_port,
        btn = info.gate_button,
        chz = m.ctrl_hz,
        dx = m.ctrl_dx,
        dy = m.ctrl_dy,
        listen = info.listen_addr,
        model = info.model_name,
        ms = info.commitment_ms,
    )
}

pub fn render_oneline(info: &StaticInfo, host: &HostSample, m: &WindowMetrics) -> String {
    let tgt_str = if m.track_id > 0 {
        format!("#{}", m.track_id)
    } else {
        "-".to_owned()
    };
    format!(
        "Stats | CPU {:.1}% (PC2 {:.1}%) | RAM {:.2}/{:.2} GiB (RSS {:.1} MiB) | RX {:.1} fps {:.2} Mbps | Model {:.1} fps ({:.1}ms {}) | frame age {:.1}ms (pk {:.1}) | bodies {} tgt {} | cpp ({:.2},{:.2}) | gate {} | makcu {}",
        host.host_cpu_pct,
        host.proc_cpu_pct,
        host.host_ram_used_mib / 1024.0,
        host.host_ram_total_mib / 1024.0,
        host.proc_rss_mib,
        m.rx_fps,
        m.rx_mbps,
        m.model_fps,
        m.infer_ms,
        info.ep_backend,
        m.frame_age_ms,
        m.peak_frame_age_ms,
        m.bodies,
        tgt_str,
        m.cpp_x,
        m.cpp_y,
        if m.gate_held { "ON" } else { "OFF" },
        if m.makcu_ok { "OK" } else { "RECONNECTING" },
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

/// Spawns PC2-local terminal diagnostics thread rendering host/process CPU, RAM, and FPS telemetry.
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

        while running.load(Ordering::Relaxed) {
            thread::sleep(interval);
            if !running.load(Ordering::Relaxed) {
                break;
            }
            let now = Instant::now();
            let m = window.snapshot(&telemetry, now);
            let host = sampler.sample();

            if !enabled {
                continue;
            }

            let mut out = std::io::stdout().lock();
            if tty {
                let panel = render_panel(&info, &host, &m);
                let _ = write!(out, "\x1b[H");
                for line in panel.lines() {
                    let _ = write!(out, "{line}\x1b[K\n");
                }
                let _ = write!(out, "\x1b[J");
            } else {
                let line = render_oneline(&info, &host, &m);
                let _ = writeln!(out, "{line}");
            }
            let _ = out.flush();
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
                side: 736,
                ..ReceivedMeta::default()
            };
            t.record_rx(&meta, NetCounters::default(), false);
            t.record_vision(
                3100, 7200, 10_500, 52_000 - seq as u32 * 1000, 0.32, 2, 1,
                Some(seq), Point::new(-4.5, 2.0), Point::new(1.5, 1.5),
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
        assert!((m.hit_pct - 100.0).abs() < 0.01);

        let info = StaticInfo {
            os_arch: "TestOS",
            ep_backend: "DirectML",
            probe_note: "DirectML (test)".to_owned(),
            listen_addr: "0.0.0.0:29736".to_owned(),
            model_name: "model/detector.onnx".to_owned(),
            side: 736,
            commitment_ms: 16,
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
        assert!(panel.contains("CPU  32.5% (PC2  12.0%, 8T)"));
        assert!(panel.contains("Model  :  30.0 fps | Infer   7.2ms"));
        assert!(panel.contains("To next move write 35.5ms"));
    }
}
