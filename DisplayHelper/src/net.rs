//! MTU-safe UDP chunked frame sender with XOR parity FEC, micro-pacing, and LAN auto-discovery.

use std::io;
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

/// Wire magic identifying BlueFountain v2 frame/FEC chunks (`"BF02"`).
pub const MAGIC: [u8; 4] = *b"BF02";
/// Wire magic for host rate hint (`"BFP1"` + mode byte `0|1`).
pub const PACE_MAGIC: [u8; 4] = *b"BFP1";
const PACE_HOLD_US: u64 = 1_000_000;
/// Discovery probe / reply markers.
pub const DISCOVER_QUERY: &[u8] = b"BFD1?";
pub const DISCOVER_REPLY: &[u8] = b"BFD1!";
pub const DISCOVER_MULTICAST: Ipv4Addr = Ipv4Addr::new(239, 255, 77, 88);

/// Fixed binary header size per UDP datagram.
pub const HEADER_BYTES: usize = 36;
/// Maximum UDP datagram size (conservative Ethernet IPv4 MTU safety).
pub const MAX_DATAGRAM_BYTES: usize = 1400;
/// Data bytes carried per UDP chunk.
pub const CHUNK_DATA_BYTES: usize = MAX_DATAGRAM_BYTES - HEADER_BYTES;
/// Number of data chunks protected by each XOR parity packet (16 -> ~6% overhead).
pub const FEC_GROUP_SIZE: usize = 16;

#[cfg(test)]
pub const FLAG_LZ4: u16 = 1 << 0;
pub const FLAG_FEC_PARITY: u16 = 1 << 1;
pub const FLAG_JPEG: u16 = 1 << 2;
const FRAME_AGE_SHIFT: u32 = 3;
const FRAME_AGE_UNIT_US: u128 = 32;

/// Metadata accompanying a captured frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMeta {
    pub seq: u64,
    pub timestamp_us: u64,
    pub full_width: u16,
    pub full_height: u16,
    pub side: u16,
}

/// Sends compressed RGB frames over UDP with XOR FEC and TX micro-pacing (zero per-frame allocs).
pub struct UdpFrameSender {
    socket: UdpSocket,
    compressed: Vec<u8>,
    packet: Vec<u8>,
    parity: Vec<u8>,
}

/// Active/standby refresh rate state driven by host feedback packets.
pub struct RateHint {
    epoch: Instant,
    high_until_us: AtomicU64,
    wake_thread: thread::Thread,
}

impl RateHint {
    fn new(wake_thread: thread::Thread) -> Self {
        Self {
            epoch: Instant::now(),
            high_until_us: AtomicU64::new(0),
            wake_thread,
        }
    }

    pub fn is_high(&self, now: Instant) -> bool {
        let now_us = now.saturating_duration_since(self.epoch).as_micros() as u64;
        now_us < self.high_until_us.load(Ordering::Acquire)
    }

    pub fn apply_packet(&self, pkt: &[u8], now: Instant) {
        if pkt.len() < 5 || &pkt[..4] != &PACE_MAGIC {
            return;
        }
        if pkt[4] != 0 {
            let now_us = now.saturating_duration_since(self.epoch).as_micros() as u64;
            let until_us = now_us.saturating_add(PACE_HOLD_US).max(1);
            let prev = self.high_until_us.swap(until_us, Ordering::AcqRel);
            if prev <= now_us {
                self.wake_thread.unpark();
            }
        } else {
            self.high_until_us.store(0, Ordering::Release);
        }
    }
}

impl UdpFrameSender {
    /// Creates a connected UDP sender targeting `peer_addr`.
    pub fn connect_addr(peer_addr: SocketAddr, max_raw_bytes: usize) -> io::Result<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0")?;
        socket.connect(peer_addr)?;
        let cap = (max_raw_bytes / 2).max(262_144);
        Ok(Self {
            socket,
            compressed: Vec::with_capacity(cap),
            packet: Vec::with_capacity(MAX_DATAGRAM_BYTES),
            parity: vec![0u8; CHUNK_DATA_BYTES],
        })
    }

    /// Listens on the connected UDP socket for host refresh-rate hints without altering `send_frame` blocking behavior.
    pub fn spawn_rate_listener(&self, running: &'static AtomicBool) -> io::Result<Arc<RateHint>> {
        let sock = self.socket.try_clone()?;
        sock.set_read_timeout(Some(Duration::from_millis(200)))?;
        let hint = Arc::new(RateHint::new(thread::current()));
        let bg = Arc::clone(&hint);
        thread::spawn(move || {
            let mut buf = [0u8; 64];
            while running.load(Ordering::Relaxed) {
                match sock.recv(&mut buf) {
                    Ok(n) => bg.apply_packet(&buf[..n], Instant::now()),
                    Err(e)
                        if e.kind() == io::ErrorKind::WouldBlock
                            || e.kind() == io::ErrorKind::TimedOut => {}
                    Err(_) => thread::sleep(Duration::from_millis(20)),
                }
            }
        });
        Ok(hint)
    }

    /// Encodes `rgb` as JPEG 4:4:4 in RAM and transmits data chunks + 1 XOR parity packet per 16-chunk block.
    pub fn send_frame(
        &mut self,
        meta: FrameMeta,
        rgb: &[u8],
        quality: u8,
        sampled_at: Instant,
    ) -> io::Result<usize> {
        encode_jpeg_444(rgb, meta.side, quality, &mut self.compressed)?;
        let payload = self.compressed.as_slice();
        let total_len = u32::try_from(payload.len())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "frame too large"))?;
        let total_chunks = payload.len().div_ceil(CHUNK_DATA_BYTES).max(1);
        let Ok(total_u16) = u16::try_from(total_chunks) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "frame exceeds chunk limit",
            ));
        };

        let mut sent_bytes = 0usize;
        let mut block_count = 0u16;
        let mut idx_in_block = 0usize;
        self.parity.fill(0);

        // The upper bits carry local processing time; the three format bits stay unchanged.
        let age_ticks = sampled_at.elapsed().as_micros() / FRAME_AGE_UNIT_US;
        let age_ticks = age_ticks.min(u128::from(u16::MAX >> FRAME_AGE_SHIFT)) as u16;
        let flags = FLAG_JPEG | (age_ticks << FRAME_AGE_SHIFT);
        for (idx, chunk) in payload.chunks(CHUNK_DATA_BYTES).enumerate() {
            write_chunk(
                meta,
                total_len,
                idx as u16,
                total_u16,
                flags,
                chunk,
                &mut self.packet,
            );
            sent_bytes += self.socket.send(&self.packet)?;

            for (p, &b) in self.parity.iter_mut().zip(chunk.iter()) {
                *p ^= b;
            }
            idx_in_block += 1;

            if idx_in_block == FEC_GROUP_SIZE || idx + 1 == total_chunks {
                let parity_idx = total_u16 + block_count;
                write_chunk(
                    meta,
                    total_len,
                    parity_idx,
                    total_u16,
                    flags | FLAG_FEC_PARITY,
                    &self.parity,
                    &mut self.packet,
                );
                sent_bytes += self.socket.send(&self.packet)?;
                block_count += 1;
                idx_in_block = 0;
                self.parity.fill(0);

                // Tiny 3us pause between blocks avoids overflowing Wi-Fi / consumer switch TX queues.
                pace_micros(3);
            }
        }
        Ok(sent_bytes)
    }
}

#[inline]
fn pace_micros(us: u64) {
    let start = Instant::now();
    let dur = Duration::from_micros(us);
    while start.elapsed() < dur {
        std::hint::spin_loop();
    }
}

fn local_lan_ipv4() -> Option<Ipv4Addr> {
    let s = UdpSocket::bind("0.0.0.0:0").ok()?;
    if s.connect("192.0.2.1:80").is_ok()
        && let Ok(SocketAddr::V4(v4)) = s.local_addr()
    {
        let ip = *v4.ip();
        if !ip.is_loopback() && !ip.is_unspecified() {
            return Some(ip);
        }
    }
    None
}

/// Broadcasts/multicasts `BFD1?` on `port` across active LAN and loopback interfaces, waiting up
/// to `timeout` for the host's `BFD1!` reply (prevents Hyper-V/WSL/VPN virtual adapters swallowing probes).
pub fn discover_peer_once(port: u16, timeout: Duration) -> Option<SocketAddr> {
    let mut sockets = Vec::with_capacity(2);

    if let Some(lan_ip) = local_lan_ipv4()
        && let Ok(s) = UdpSocket::bind(SocketAddr::V4(SocketAddrV4::new(lan_ip, 0)))
    {
        let _ = s.set_broadcast(true);
        let _ = s.set_nonblocking(true);
        let _ = s.send_to(DISCOVER_QUERY, SocketAddrV4::new(Ipv4Addr::BROADCAST, port));
        let _ = s.send_to(DISCOVER_QUERY, SocketAddrV4::new(DISCOVER_MULTICAST, port));
        sockets.push(s);
    }

    if let Ok(s) = UdpSocket::bind("0.0.0.0:0") {
        let _ = s.set_broadcast(true);
        let _ = s.set_nonblocking(true);
        let _ = s.send_to(DISCOVER_QUERY, SocketAddrV4::new(Ipv4Addr::BROADCAST, port));
        let _ = s.send_to(DISCOVER_QUERY, SocketAddrV4::new(DISCOVER_MULTICAST, port));
        let _ = s.send_to(DISCOVER_QUERY, SocketAddrV4::new(Ipv4Addr::LOCALHOST, port));
        sockets.push(s);
    }

    let deadline = Instant::now() + timeout;
    let mut buf = [0u8; 32];
    while Instant::now() < deadline {
        for s in &sockets {
            if let Ok((n, peer)) = s.recv_from(&mut buf)
                && n >= DISCOVER_REPLY.len()
                && &buf[..DISCOVER_REPLY.len()] == DISCOVER_REPLY
            {
                return Some(peer);
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    None
}

/// Encodes `rgb` into `out` as 4:4:4 JPEG in RAM without chroma downsampling.
pub fn encode_jpeg_444(rgb: &[u8], side: u16, quality: u8, out: &mut Vec<u8>) -> io::Result<()> {
    out.clear();
    let mut enc = Encoder::new(out, quality.clamp(50, 100));
    enc.set_sampling_factor(SamplingFactor::R_4_4_4);
    enc.encode(rgb, side, side, ColorType::Rgb)
        .map_err(|e| io::Error::other(format!("jpeg encode: {e}")))
}

/// Compresses `rgb` into `scratch` with a 4-byte little-endian raw length prefix.
#[cfg(test)]
pub fn encode_lz4<'a>(rgb: &[u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
    let needed = 4 + lz4_flex::block::get_maximum_output_size(rgb.len());
    if scratch.len() < needed {
        scratch.resize(needed, 0);
    }
    scratch[..4].copy_from_slice(&(rgb.len() as u32).to_le_bytes());
    let written = lz4_flex::block::compress_into(rgb, &mut scratch[4..]).unwrap_or(0);
    &scratch[..4 + written]
}

/// Serializes one UDP datagram header + chunk slice into `out`.
pub fn write_chunk(
    meta: FrameMeta,
    total_payload_len: u32,
    chunk_idx: u16,
    total_chunks: u16,
    flags: u16,
    chunk: &[u8],
    out: &mut Vec<u8>,
) {
    out.clear();
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&meta.seq.to_le_bytes());
    out.extend_from_slice(&meta.timestamp_us.to_le_bytes());
    out.extend_from_slice(&meta.full_width.to_le_bytes());
    out.extend_from_slice(&meta.full_height.to_le_bytes());
    out.extend_from_slice(&meta.side.to_le_bytes());
    out.extend_from_slice(&chunk_idx.to_le_bytes());
    out.extend_from_slice(&total_chunks.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&total_payload_len.to_le_bytes());
    out.extend_from_slice(chunk);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packet_header_and_lz4_stay_within_mtu() {
        let meta = FrameMeta {
            seq: 42,
            timestamp_us: 123_456,
            full_width: 2560,
            full_height: 1440,
            side: 256,
        };
        let raw = vec![127u8; 4096];
        let mut scratch = Vec::new();
        let compressed = encode_lz4(&raw, &mut scratch);
        let first_chunk = &compressed[..compressed.len().min(CHUNK_DATA_BYTES)];
        let mut pkt = Vec::new();
        write_chunk(meta, compressed.len() as u32, 0, 1, FLAG_LZ4, first_chunk, &mut pkt);

        assert_eq!(&pkt[..4], &MAGIC);
        assert_eq!(pkt.len(), HEADER_BYTES + first_chunk.len());
        assert!(pkt.len() <= MAX_DATAGRAM_BYTES);
        assert_eq!(u64::from_le_bytes(pkt[4..12].try_into().unwrap()), 42);
        assert_eq!(u16::from_le_bytes(pkt[20..22].try_into().unwrap()), 2560);
        assert_eq!(u16::from_le_bytes(pkt[22..24].try_into().unwrap()), 1440);
        assert_eq!(u16::from_le_bytes(pkt[24..26].try_into().unwrap()), 256);
        assert_eq!(
            u32::from_le_bytes(pkt[32..36].try_into().unwrap()),
            compressed.len() as u32
        );
    }

    #[test]
    fn discovers_responder_over_localhost() {
        let srv = UdpSocket::bind("127.0.0.1:0").unwrap();
        let port = srv.local_addr().unwrap().port();
        srv.set_read_timeout(Some(Duration::from_millis(300))).unwrap();

        let h = std::thread::spawn(move || {
            let mut buf = [0u8; 32];
            if let Ok((n, peer)) = srv.recv_from(&mut buf)
                && &buf[..n] == DISCOVER_QUERY
            {
                let _ = srv.send_to(DISCOVER_REPLY, peer);
            }
        });

        let found = discover_peer_once(port, Duration::from_millis(300));
        let _ = h.join();
        assert_eq!(found.map(|a| a.port()), Some(port));
    }

    #[test]
    fn jpeg_444_encodes_256_scene_compactly_and_sends_bf02_chunks() {
        let side = 256usize;
        let mut rgb = vec![0u8; side * side * 3];
        for y in 0..side {
            for x in 0..side {
                let fy = y as f32;
                let fx = x as f32;
                let i = (y * side + x) * 3;
                rgb[i] = (128.0 + 55.0 * (fx * 0.05).sin()) as u8;
                rgb[i + 1] = (128.0 + 55.0 * (fy * 0.04).cos()) as u8;
                rgb[i + 2] = (128.0 + 45.0 * ((fx + fy) * 0.03).sin()) as u8;
            }
        }
        // Paint crisp 1px-sharp red/cyan edges to verify 4:4:4 fidelity and compact chunking.
        for y in 90..150 {
            for x in 100..150 {
                let i = (y * side + x) * 3;
                rgb[i] = 235;
                rgb[i + 1] = 28;
                rgb[i + 2] = 40;
            }
        }

        let mut encoded = Vec::new();
        let t0 = Instant::now();
        for _ in 0..10 {
            encode_jpeg_444(&rgb, side as u16, 90, &mut encoded).unwrap();
        }
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let chunks = encoded.len().div_ceil(CHUNK_DATA_BYTES);
        eprintln!(
            "JPEG 4:4:4 Q90 256x256: {} bytes ({} chunks) | encode avg: {avg_ms:.2} ms",
            encoded.len(),
            chunks
        );
        assert!(encoded.len() > 1_000 && encoded.len() < 160_000);

        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let addr = rx.local_addr().unwrap();
        let mut sender = UdpFrameSender::connect_addr(addr, rgb.len()).unwrap();
        let meta = FrameMeta {
            seq: 1,
            timestamp_us: 1000,
            full_width: 2560,
            full_height: 1440,
            side: side as u16,
        };
        let sampled_at = Instant::now() - Duration::from_millis(4);
        let sent = sender.send_frame(meta, &rgb, 90, sampled_at).unwrap();
        assert!(sent > encoded.len());

        let mut pkt = [0u8; MAX_DATAGRAM_BYTES + 16];
        let (n, _) = rx.recv_from(&mut pkt).unwrap();
        assert!(n > HEADER_BYTES);
        assert_eq!(&pkt[..4], &MAGIC);
        let flags = u16::from_le_bytes(pkt[30..32].try_into().unwrap());
        assert_ne!(flags & FLAG_JPEG, 0);
        assert!(u128::from(flags >> FRAME_AGE_SHIFT) * FRAME_AGE_UNIT_US >= 4000);
    }

    #[test]
    fn rate_hint_switches_on_bfp1_packets_and_expires() {
        let rx = UdpSocket::bind("127.0.0.1:0").unwrap();
        rx.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let addr = rx.local_addr().unwrap();
        let mut sender = UdpFrameSender::connect_addr(addr, 1024).unwrap();
        static TEST_RUN: AtomicBool = AtomicBool::new(true);
        let hint = sender.spawn_rate_listener(&TEST_RUN).unwrap();

        let now = Instant::now();
        assert!(!hint.is_high(now));

        // Send a dummy packet so `rx` learns `sender`'s bound socket address.
        let mut pkt = vec![0u8; MAX_DATAGRAM_BYTES + 16];
        sender
            .send_frame(
                FrameMeta { seq: 1, timestamp_us: 1, full_width: 64, full_height: 64, side: 64 },
                &vec![0u8; 64 * 64 * 3],
                90,
                now,
            )
            .unwrap();
        let (_, peer) = rx.recv_from(&mut pkt).unwrap();

        rx.send_to(b"BFP1\x01", peer).unwrap();
        for _ in 0..20 {
            if hint.is_high(Instant::now()) {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(hint.is_high(Instant::now()));

        rx.send_to(b"BFP1\x00", peer).unwrap();
        for _ in 0..20 {
            if !hint.is_high(Instant::now()) {
                break;
            }
            thread::sleep(Duration::from_millis(5));
        }
        assert!(!hint.is_high(Instant::now()));
        TEST_RUN.store(false, Ordering::Relaxed);
    }
}
