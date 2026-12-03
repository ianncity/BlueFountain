//! UDP chunked latest-frame-wins receiver with XOR block FEC recovery + LAN discovery (`BFD1?`/`BFD1!`).

use std::io;
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
#[cfg(unix)]
use std::os::fd::AsRawFd;
#[cfg(windows)]
use std::os::windows::io::AsRawSocket;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows::Win32::Networking::WinSock::{SOCKET, SOL_SOCKET, SO_RCVBUF, setsockopt};
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

pub const MAGIC: [u8; 4] = *b"BF02";
pub const PACE_MAGIC: [u8; 4] = *b"BFP1";
pub const DISCOVER_QUERY: &[u8] = b"BFD1?";
pub const DISCOVER_REPLY: &[u8] = b"BFD1!";
pub const DISCOVER_MULTICAST: Ipv4Addr = Ipv4Addr::new(239, 255, 77, 88);
const PACE_REFRESH_INTERVAL: Duration = Duration::from_millis(250);

pub const HEADER_BYTES: usize = 36;
pub const MAX_DATAGRAM_BYTES: usize = 1400;
pub const CHUNK_DATA_BYTES: usize = MAX_DATAGRAM_BYTES - HEADER_BYTES;
pub const FEC_GROUP_SIZE: usize = 16;

pub const FLAG_LZ4: u16 = 1 << 0;
pub const FLAG_FEC_PARITY: u16 = 1 << 1;
pub const FLAG_JPEG: u16 = 1 << 2;
const FRAME_AGE_SHIFT: u32 = 3;
const FRAME_AGE_UNIT_US: u64 = 32;

const SLOTS: usize = 4;
const MAX_CHUNKS: usize = 4096;
const MAX_DRAIN_PACKETS: usize = 2048;
const MAX_FEC_BLOCKS: usize = MAX_CHUNKS / FEC_GROUP_SIZE + 1;

/// Metadata extracted from a completed network frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReceivedMeta {
    pub seq: u64,
    pub sender_ts_us: u64,
    pub receipt_at: Option<Instant>,
    pub sender_age_us: u32,
    pub full_width: u16,
    pub full_height: u16,
    pub side: u16,
    pub payload_bytes: u32,
    pub decode_us: u32,
    pub fec_recovered: u16,
}

impl ReceivedMeta {
    pub fn estimated_sample_time(&self) -> Instant {
        self.receipt_at
            .expect("completed frame must carry a receive time")
            - Duration::from_micros(u64::from(self.sender_age_us))
    }
}

/// Cumulative diagnostic events captured inside [`UdpFrameReceiver`] for `pc2_controller`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NetCounters {
    pub discoveries: u64,
    pub fec_recovered: u64,
    pub incomplete_drops: u64,
    pub decode_errors: u64,
}

#[derive(Clone, Copy)]
struct ChunkHeader {
    seq: u64,
    timestamp_us: u64,
    full_width: u16,
    full_height: u16,
    side: u16,
    chunk_idx: u16,
    total_chunks: u16,
    flags: u16,
    total_payload_len: u32,
}

struct FrameSlot {
    seq: u64,
    timestamp_us: u64,
    full_width: u16,
    full_height: u16,
    side: u16,
    total_chunks: u16,
    flags: u16,
    total_payload_len: usize,
    received_data_chunks: u16,
    fec_recovered: u16,
    last_touch: u64,
    first_rx_at: Instant,
    payload: Vec<u8>,
    present: Vec<u8>,
    parity_buf: Vec<u8>,
    parity_present: Vec<u8>,
}

impl FrameSlot {
    fn with_capacity(max_compressed_bytes: usize) -> Self {
        let aligned = max_compressed_bytes + CHUNK_DATA_BYTES;
        Self {
            seq: 0,
            timestamp_us: 0,
            full_width: 0,
            full_height: 0,
            side: 0,
            total_chunks: 0,
            flags: 0,
            total_payload_len: 0,
            received_data_chunks: 0,
            fec_recovered: 0,
            last_touch: 0,
            first_rx_at: Instant::now(),
            payload: vec![0u8; aligned],
            present: vec![0u8; MAX_CHUNKS],
            parity_buf: vec![0u8; MAX_FEC_BLOCKS * CHUNK_DATA_BYTES],
            parity_present: vec![0u8; MAX_FEC_BLOCKS],
        }
    }

    fn reset(&mut self, hdr: ChunkHeader, touch: u64, now: Instant) {
        let blocks = (hdr.total_chunks as usize).div_ceil(FEC_GROUP_SIZE);
        self.seq = hdr.seq;
        self.timestamp_us = hdr.timestamp_us;
        self.full_width = hdr.full_width;
        self.full_height = hdr.full_height;
        self.side = hdr.side;
        self.total_chunks = hdr.total_chunks;
        self.flags = hdr.flags & !FLAG_FEC_PARITY;
        self.total_payload_len = hdr.total_payload_len as usize;
        self.received_data_chunks = 0;
        self.fec_recovered = 0;
        self.last_touch = touch;
        self.first_rx_at = now;
        self.present[..hdr.total_chunks as usize].fill(0);
        self.parity_present[..blocks].fill(0);
    }

    #[inline]
    fn max_chunks(&self) -> usize {
        (self.payload.len() / CHUNK_DATA_BYTES).min(MAX_CHUNKS)
    }

    /// Attempts XOR single-packet recovery for block `block_idx` when exactly one data chunk
    /// is missing and parity is present. Returns `true` if a missing data chunk was recovered.
    fn try_recover_block(&mut self, block_idx: usize) -> bool {
        if self.parity_present[block_idx] == 0 {
            return false;
        }
        let start = block_idx * FEC_GROUP_SIZE;
        let end = ((block_idx + 1) * FEC_GROUP_SIZE).min(self.total_chunks as usize);
        let mut missing_idx = None;
        for c in start..end {
            if self.present[c] == 0 {
                if missing_idx.is_some() {
                    return false; // 2+ missing in this block -> cannot recover with 1 parity
                }
                missing_idx = Some(c);
            }
        }
        let Some(miss) = missing_idx else {
            return false;
        };

        let parity_off = block_idx * CHUNK_DATA_BYTES;
        let dst_off = miss * CHUNK_DATA_BYTES;
        if dst_off + CHUNK_DATA_BYTES > self.payload.len()
            || parity_off + CHUNK_DATA_BYTES > self.parity_buf.len()
        {
            return false;
        }
        self.payload[dst_off..dst_off + CHUNK_DATA_BYTES]
            .copy_from_slice(&self.parity_buf[parity_off..parity_off + CHUNK_DATA_BYTES]);

        for c in start..end {
            if c == miss {
                continue;
            }
            let src_off = c * CHUNK_DATA_BYTES;
            if src_off + CHUNK_DATA_BYTES > self.payload.len() {
                return false;
            }
            for j in 0..CHUNK_DATA_BYTES {
                self.payload[dst_off + j] ^= self.payload[src_off + j];
            }
        }
        self.present[miss] = 1;
        self.received_data_chunks += 1;
        self.fec_recovered = self.fec_recovered.saturating_add(1);
        true
    }
}

/// Sends tiny `"BFP1"` active/standby rate hints back to the latest frame sender over UDP.
pub struct PaceFeedback {
    socket: UdpSocket,
    peer: Mutex<Option<SocketAddr>>,
    last_sent: Mutex<Option<(bool, Instant)>>,
}

impl PaceFeedback {
    fn new(socket: UdpSocket) -> Self {
        Self {
            socket,
            peer: Mutex::new(None),
            last_sent: Mutex::new(None),
        }
    }

    fn note_peer(&self, addr: SocketAddr) {
        let mut peer = self.peer.lock().unwrap();
        if *peer != Some(addr) {
            *peer = Some(addr);
            *self.last_sent.lock().unwrap() = None;
        }
    }

    /// Notifies the sender immediately on active/standby transitions and periodically while active.
    pub fn sync(&self, active: bool, now: Instant) {
        let Some(peer) = *self.peer.lock().unwrap() else {
            return;
        };
        let mut last = self.last_sent.lock().unwrap();
        let due = match *last {
            Some((was_active, at)) => {
                was_active != active
                    || (active && now.saturating_duration_since(at) >= PACE_REFRESH_INTERVAL)
            }
            None => active,
        };
        if !due {
            return;
        }
        let pkt = [PACE_MAGIC[0], PACE_MAGIC[1], PACE_MAGIC[2], PACE_MAGIC[3], u8::from(active)];
        if self.socket.send_to(&pkt, peer).is_ok() {
            *last = Some((active, now));
        }
    }
}

/// Reassembles UDP datagrams into the newest complete RGB frame in pre-allocated RAM.
pub struct UdpFrameReceiver {
    socket: UdpSocket,
    expected_side: u16,
    slots: Vec<FrameSlot>,
    pkt_buf: Vec<u8>,
    best_completed_seq: u64,
    last_completed_at: Option<Instant>,
    restart_low_seq_streak: u32,
    touch_counter: u64,
    counters: NetCounters,
    pace: Arc<PaceFeedback>,
}

impl UdpFrameReceiver {
    /// Binds `listen_addr` with a 4 MiB OS receive buffer and joins LAN discovery multicast.
    pub fn bind(listen_addr: &str, side: u32) -> io::Result<Self> {
        let socket = UdpSocket::bind(listen_addr)?;
        set_recv_buffer_size(&socket, 4 * 1024 * 1024);
        let _ = socket.join_multicast_v4(&DISCOVER_MULTICAST, &Ipv4Addr::UNSPECIFIED);
        socket.set_read_timeout(Some(Duration::from_millis(20)))?;
        let pace_socket = socket.try_clone()?;
        let raw_cap = (side * side * 3) as usize + 65_536;
        let slots = (0..SLOTS).map(|_| FrameSlot::with_capacity(raw_cap)).collect();
        Ok(Self {
            socket,
            expected_side: side as u16,
            slots,
            pkt_buf: vec![0u8; MAX_DATAGRAM_BYTES + 64],
            best_completed_seq: 0,
            last_completed_at: None,
            restart_low_seq_streak: 0,
            touch_counter: 0,
            counters: NetCounters::default(),
            pace: Arc::new(PaceFeedback::new(pace_socket)),
        })
    }

    pub fn pace_feedback(&self) -> Arc<PaceFeedback> {
        Arc::clone(&self.pace)
    }

    /// Returns and resets network diagnostic counters (`discoveries`, `fec`, `drops`, `decode_errors`).
    pub fn drain_counters(&mut self) -> NetCounters {
        std::mem::take(&mut self.counters)
    }

    #[cfg(test)]
    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.socket.local_addr()
    }

    /// Blocks briefly for at least one packet, answers LAN discovery pings (`BFD1?`),
    /// then drains the socket so `rgb_out` holds the latest complete frame received in RAM.
    pub fn recv_latest(&mut self, rgb_out: &mut [u8]) -> io::Result<Option<ReceivedMeta>> {
        let (n, peer) = match self.socket.recv_from(&mut self.pkt_buf) {
            Ok(v) => v,
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock
                    || e.kind() == io::ErrorKind::TimedOut =>
            {
                return Ok(None);
            }
            Err(e) => return Err(e),
        };

        self.handle_datagram(n, peer);

        self.socket.set_nonblocking(true)?;
        let mut drain_res = Ok(());
        for _ in 0..MAX_DRAIN_PACKETS {
            match self.socket.recv_from(&mut self.pkt_buf) {
                Ok((m, p)) => self.handle_datagram(m, p),
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) => {
                    drain_res = Err(e);
                    break;
                }
            }
        }
        self.socket.set_nonblocking(false)?;
        drain_res?;

        Ok(self.decode_latest(rgb_out))
    }

    fn handle_datagram(&mut self, len: usize, peer: SocketAddr) {
        if len >= DISCOVER_QUERY.len() && &self.pkt_buf[..DISCOVER_QUERY.len()] == DISCOVER_QUERY {
            let _ = self.socket.send_to(DISCOVER_REPLY, peer);
            self.counters.discoveries = self.counters.discoveries.saturating_add(1);
            return;
        }
        if self.assemble_packet(len).is_some() {
            self.pace.note_peer(peer);
        }
    }

    #[cfg(test)]
    pub fn ingest_packet(&mut self, len: usize, rgb_out: &mut [u8]) -> Option<ReceivedMeta> {
        self.assemble_packet(len)?;
        self.decode_latest(rgb_out)
    }

    fn assemble_packet(&mut self, len: usize) -> Option<()> {
        let hdr = parse_header(&self.pkt_buf[..len])?;
        let max_slot_chunks = self.slots.first().map_or(0, FrameSlot::max_chunks);
        let total_chunks = hdr.total_chunks as usize;
        let total_len = hdr.total_payload_len as usize;
        let blocks = total_chunks.div_ceil(FEC_GROUP_SIZE);
        if hdr.side != self.expected_side
            || total_chunks == 0
            || total_chunks > max_slot_chunks
            || blocks > MAX_FEC_BLOCKS
            || total_len == 0
            || total_len > total_chunks * CHUNK_DATA_BYTES
        {
            return None;
        }

        let now = Instant::now();
        if hdr.seq <= self.best_completed_seq {
            let idle_reset = self
                .last_completed_at
                .is_some_and(|t| now.saturating_duration_since(t) >= Duration::from_millis(1000));
            let small_seq_restart = if hdr.seq > 0 && hdr.seq <= 64 && self.best_completed_seq > 128 {
                self.restart_low_seq_streak = self.restart_low_seq_streak.saturating_add(1);
                self.restart_low_seq_streak >= 3
            } else {
                false
            };
            if idle_reset || small_seq_restart {
                self.best_completed_seq = 0;
                self.last_completed_at = None;
                self.restart_low_seq_streak = 0;
                for s in &mut self.slots {
                    s.seq = 0;
                    s.received_data_chunks = 0;
                }
            } else {
                return None;
            }
        } else {
            self.restart_low_seq_streak = 0;
        }

        let is_parity = (hdr.flags & FLAG_FEC_PARITY) != 0;
        let data = &self.pkt_buf[HEADER_BYTES..len];

        self.touch_counter = self.touch_counter.wrapping_add(1);
        let touch = self.touch_counter;

        let slot_idx = if let Some(i) = self.slots.iter().position(|s| s.seq == hdr.seq) {
            let existing = &self.slots[i];
            if existing.total_chunks != hdr.total_chunks
                || existing.total_payload_len != total_len
                || existing.side != hdr.side
                || existing.flags != (hdr.flags & !FLAG_FEC_PARITY)
            {
                return None;
            }
            i
        } else {
            let best_evict = (0..self.slots.len())
                .filter(|&i| self.slots[i].seq == 0 || self.slots[i].seq != self.best_completed_seq)
                .min_by_key(|&i| (self.slots[i].seq, self.slots[i].last_touch))
                .expect("only the newest completed frame can be reserved");
            let evicted = &self.slots[best_evict];
            if evicted.seq != 0 && evicted.received_data_chunks < evicted.total_chunks {
                self.counters.incomplete_drops = self.counters.incomplete_drops.saturating_add(1);
            }
            self.slots[best_evict].reset(hdr, touch, now);
            best_evict
        };

        let slot = &mut self.slots[slot_idx];
        if slot.total_payload_len > slot.payload.len() {
            return None;
        }
        slot.last_touch = touch;

        if is_parity {
            let block_idx = hdr.chunk_idx.checked_sub(hdr.total_chunks)? as usize;
            if block_idx >= blocks || data.len() != CHUNK_DATA_BYTES {
                return None;
            }
            if slot.parity_present[block_idx] == 0 {
                let p_off = block_idx * CHUNK_DATA_BYTES;
                slot.parity_buf[p_off..p_off + CHUNK_DATA_BYTES].copy_from_slice(data);
                slot.parity_present[block_idx] = 1;
            }
            slot.try_recover_block(block_idx);
        } else {
            if hdr.chunk_idx >= hdr.total_chunks {
                return None;
            }
            if hdr.chunk_idx + 1 < hdr.total_chunks && data.len() != CHUNK_DATA_BYTES {
                return None;
            }
            let offset = hdr.chunk_idx as usize * CHUNK_DATA_BYTES;
            let end = offset + data.len();
            if end > slot.total_payload_len || offset + CHUNK_DATA_BYTES > slot.payload.len() {
                return None;
            }
            if slot.present[hdr.chunk_idx as usize] == 0 {
                // Zero-pad any final partial chunk tail in slot buffer so XOR parity stays exact!
                if data.len() < CHUNK_DATA_BYTES {
                    slot.payload[offset..offset + CHUNK_DATA_BYTES].fill(0);
                }
                slot.payload[offset..end].copy_from_slice(data);
                slot.present[hdr.chunk_idx as usize] = 1;
                slot.received_data_chunks += 1;
            }
            let block_idx = hdr.chunk_idx as usize / FEC_GROUP_SIZE;
            slot.try_recover_block(block_idx);
        }

        if slot.received_data_chunks < slot.total_chunks {
            return None;
        }

        self.best_completed_seq = slot.seq;
        self.last_completed_at = Some(now);
        Some(())
    }

    fn decode_latest(&mut self, rgb_out: &mut [u8]) -> Option<ReceivedMeta> {
        let slot = self.slots.iter_mut().find(|s| {
            s.seq != 0 && s.seq == self.best_completed_seq && s.received_data_chunks == s.total_chunks
        })?;
        let encoded = &slot.payload[..slot.total_payload_len];
        let dec_t0 = Instant::now();
        let ok = if (slot.flags & FLAG_JPEG) != 0 {
            decode_jpeg_into(encoded, slot.side, rgb_out)
        } else if (slot.flags & FLAG_LZ4) != 0 {
            decode_lz4_into(encoded, rgb_out)
        } else if encoded.len() == rgb_out.len() {
            rgb_out.copy_from_slice(encoded);
            true
        } else {
            false
        };
        let decode_us = dec_t0.elapsed().as_micros().min(u32::MAX as u128) as u32;

        let meta = if ok {
            self.counters.fec_recovered = self
                .counters
                .fec_recovered
                .saturating_add(slot.fec_recovered as u64);
            Some(ReceivedMeta {
                seq: slot.seq,
                sender_ts_us: slot.timestamp_us,
                receipt_at: Some(slot.first_rx_at),
                sender_age_us: (u64::from(slot.flags >> FRAME_AGE_SHIFT) * FRAME_AGE_UNIT_US) as u32,
                full_width: slot.full_width,
                full_height: slot.full_height,
                side: slot.side,
                payload_bytes: slot.total_payload_len.min(u32::MAX as usize) as u32,
                decode_us,
                fec_recovered: slot.fec_recovered,
            })
        } else {
            self.counters.decode_errors = self.counters.decode_errors.saturating_add(1);
            None
        };
        slot.seq = 0;
        slot.received_data_chunks = 0;
        meta
    }
}

fn parse_header(pkt: &[u8]) -> Option<ChunkHeader> {
    if pkt.len() < HEADER_BYTES || pkt[..4] != MAGIC {
        return None;
    }
    Some(ChunkHeader {
        seq: u64::from_le_bytes(pkt[4..12].try_into().ok()?),
        timestamp_us: u64::from_le_bytes(pkt[12..20].try_into().ok()?),
        full_width: u16::from_le_bytes(pkt[20..22].try_into().ok()?),
        full_height: u16::from_le_bytes(pkt[22..24].try_into().ok()?),
        side: u16::from_le_bytes(pkt[24..26].try_into().ok()?),
        chunk_idx: u16::from_le_bytes(pkt[26..28].try_into().ok()?),
        total_chunks: u16::from_le_bytes(pkt[28..30].try_into().ok()?),
        flags: u16::from_le_bytes(pkt[30..32].try_into().ok()?),
        total_payload_len: u32::from_le_bytes(pkt[32..36].try_into().ok()?),
    })
}

pub(crate) fn decode_jpeg_into(src: &[u8], expected_side: u16, dst: &mut [u8]) -> bool {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(src), options);
    if decoder.decode_headers().is_err() {
        return false;
    }
    let Some(info) = decoder.info() else {
        return false;
    };
    if info.width != expected_side || info.height != expected_side {
        return false;
    }
    if decoder.output_buffer_size() != Some(dst.len()) {
        return false;
    }
    decoder.decode_into(dst).is_ok()
}

fn decode_lz4_into(src: &[u8], dst: &mut [u8]) -> bool {
    if src.len() < 4 {
        return false;
    }
    let raw_len = u32::from_le_bytes([src[0], src[1], src[2], src[3]]) as usize;
    if raw_len != dst.len() {
        return false;
    }
    lz4_flex::block::decompress_into(&src[4..], dst).is_ok_and(|n| n == raw_len)
}

fn set_recv_buffer_size(socket: &UdpSocket, bytes: i32) {
    #[cfg(windows)]
    {
        let raw = SOCKET(socket.as_raw_socket() as usize);
        let val = bytes.to_ne_bytes();
        unsafe {
            let _ = setsockopt(raw, SOL_SOCKET, SO_RCVBUF, Some(&val));
        }
    }
    #[cfg(unix)]
    unsafe {
        let _ = libc::setsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            &bytes as *const i32 as *const libc::c_void,
            std::mem::size_of::<i32>() as libc::socklen_t,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_pkt(
        seq: u64,
        side: u16,
        total_len: u32,
        chunk_idx: u16,
        total_chunks: u16,
        flags: u16,
        data: &[u8],
    ) -> Vec<u8> {
        let mut p = Vec::with_capacity(HEADER_BYTES + data.len());
        p.extend_from_slice(&MAGIC);
        p.extend_from_slice(&seq.to_le_bytes());
        p.extend_from_slice(&999u64.to_le_bytes());
        p.extend_from_slice(&2560u16.to_le_bytes());
        p.extend_from_slice(&1440u16.to_le_bytes());
        p.extend_from_slice(&side.to_le_bytes());
        p.extend_from_slice(&chunk_idx.to_le_bytes());
        p.extend_from_slice(&total_chunks.to_le_bytes());
        p.extend_from_slice(&flags.to_le_bytes());
        p.extend_from_slice(&total_len.to_le_bytes());
        p.extend_from_slice(data);
        p
    }

    fn sample_rgb(len: usize) -> Vec<u8> {
        let mut seed = 1234567u32;
        (0..len)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 16) as u8
            })
            .collect()
    }

    #[test]
    fn reassembles_out_of_order_chunks_and_drops_older_frames() {
        let side = 64u32;
        let raw_len = (side * side * 3) as usize;
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side).unwrap();
        let src = sample_rgb(raw_len);
        let mut out = vec![0u8; raw_len];

        let mut payload = Vec::new();
        payload.extend_from_slice(&(raw_len as u32).to_le_bytes());
        payload.extend_from_slice(&lz4_flex::block::compress(&src));

        let chunks: Vec<&[u8]> = payload.chunks(CHUNK_DATA_BYTES).collect();
        let total = chunks.len() as u16;
        assert!(total >= 2);

        let mut completed = None;
        for idx in (0..chunks.len()).rev() {
            let pkt = build_pkt(10, side as u16, payload.len() as u32, idx as u16, total, FLAG_LZ4, chunks[idx]);
            rx.pkt_buf[..pkt.len()].copy_from_slice(&pkt);
            if let Some(m) = rx.ingest_packet(pkt.len(), &mut out) {
                completed = Some(m);
            }
        }

        let meta = completed.expect("frame 10 should complete");
        assert_eq!(meta.seq, 10);
        assert_eq!(out, src);

        let stale = build_pkt(9, side as u16, 10, 0, 1, FLAG_LZ4, &[0]);
        rx.pkt_buf[..stale.len()].copy_from_slice(&stale);
        assert!(rx.ingest_packet(stale.len(), &mut out).is_none());
    }

    #[test]
    fn buffered_frames_only_decode_the_newest_complete_frame() {
        let side = 64u32;
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side).unwrap();
        let src = sample_rgb((side * side * 3) as usize);
        let mut out = vec![0; src.len()];
        let sender = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = rx.local_addr().unwrap();

        // The obsolete frame has a complete but deliberately invalid JPEG payload.
        // A decode attempt would increment decode_errors.
        let obsolete = build_pkt(10, side as u16, 4, 0, 1, FLAG_JPEG, &[0; 4]);
        sender.send_to(&obsolete, addr).unwrap();
        let chunks: Vec<_> = src.chunks(CHUNK_DATA_BYTES).collect();
        for (idx, bytes) in chunks.iter().enumerate() {
            let packet = build_pkt(
                11, side as u16, src.len() as u32, idx as u16, chunks.len() as u16, 0, bytes,
            );
            sender.send_to(&packet, addr).unwrap();
        }
        assert_eq!(rx.recv_latest(&mut out).unwrap().unwrap().seq, 11);
        assert_eq!(rx.drain_counters().decode_errors, 0);
        assert_eq!(out, src);
    }

    #[test]
    fn recorded_head_supplies_fresh_control_updates_between_detector_results() {
        use crate::curve::ObservationTarget;
        use crate::interframe::{CameraReference, PatchTemplate};
        use crate::makcu_out::SentCounts;
        use crate::types::{Point, Rect};
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot, SharedVision, TrackingSeed};

        const SIDE: usize = 256;
        let mut rgb = vec![0; SIDE * SIDE * 3];
        let jpeg = include_bytes!("../tests/fixtures/player.jpg");
        assert!(decode_jpeg_into(jpeg, SIDE as u16, &mut rgb));
        let head = Rect { x: 188.0, y: 69.0, w: 40.0, h: 32.0 };
        let template = PatchTemplate::new(&rgb, SIDE, head).unwrap();
        let start = Instant::now();
        let mut vision = SharedVision::default();
        let sent = SentCounts::default();
        let target = ObservationTarget {
            error_px: Point::new(80.0, -43.0),
            counts_per_px: Point::new(2.0, 2.0),
            full_width: 2560,
            velocity_px_s: Point::default(),
            firing_drift_px_s: 0.0,
        };
        let source = vision.publish(SharedSnapshot {
            frame_seq: 0, sampled_at: start, sent_at_sample: sent, target: Some(target),
            invalidate: false,
        });
        let seed = TrackingSeed { track_id: 1, source, template, camera: CameraReference::default(), target };
        vision.seed = Some(seed);
        let mut frames = ControlFrames::default();
        for (frame_ms, dx, dy) in [(132, -13, 8), (165, -5, 3)] {
            let mut shifted = vec![0; rgb.len()];
            for y in 40..130 {
                for x in 150..240 {
                    let from = (y * SIDE + x) * 3;
                    let to = (((y as i32 + dy) as usize) * SIDE + (x as i32 + dx) as usize) * 3;
                    shifted[to..to + 3].copy_from_slice(&rgb[from..from + 3]);
                }
            }
            let sampled_at = start + Duration::from_millis(frame_ms);
            let traced = seed.follow(&shifted, SIDE, sampled_at, sent, vision.last_match, None).expect("reacquire recorded head");
            assert!(traced.target.error_px.dist(Point::new(80.0 + dx as f32, -43.0 + dy as f32)) <= 1.0);
            assert_eq!(traced.target.velocity_px_s.x.is_sign_positive(), frame_ms == 165);
            assert!(vision.publish_tracking(seed, traced));
            let received_at = sampled_at + Duration::from_millis(8);
            let update = frames.update(vision.latest, received_at);
            assert!(matches!(update, ControlUpdate::Observe(_, _, age) if age == Duration::from_millis(8)));
            assert!(matches!(frames.update(Some(source), received_at), ControlUpdate::Keep));
        }
        let continued = start + Duration::from_millis(198);
        assert!(seed.follow(&rgb, SIDE, continued, sent, vision.last_match, None).is_some());
        assert!(seed.follow(&rgb, SIDE, continued, sent, None, None).is_none());
        let expired = start + Duration::from_millis(241);
        assert!(seed.follow(&rgb, SIDE, expired, sent, vision.last_match, None).is_none());
        let fresh = start + Duration::from_millis(145);
        assert!(seed.follow(&vec![128; rgb.len()], SIDE, fresh, sent, vision.last_match, None).is_none());

        let mut ambiguous = vec![128; rgb.len()];
        for y in 68..=102 {
            let src = (y * SIDE + 191) * 3;
            for x in [169, 213] {
                let dst = (y * SIDE + x) * 3;
                ambiguous[dst..dst + 105].copy_from_slice(&rgb[src..src + 105]);
            }
        }
        assert!(template.match_near(&ambiguous, SIDE, head.center(), 30).is_none());

        let previous_match = vision.last_match.unwrap();
        let new_detection = SharedSnapshot { sampled_at: start + Duration::from_millis(83), ..source };
        let now = previous_match.sampled_at + Duration::from_millis(25);
        assert!(vision.has_recent_match_for(1, new_detection.sampled_at, now));
        assert!(!vision.has_recent_match_for(2, new_detection.sampled_at, now));
        assert!(!vision.has_recent_match_for(1, now, now));
        assert!(!vision.has_recent_match_for(1, new_detection.sampled_at, now + Duration::from_millis(30)));
        vision.publish_detection(new_detection, Some((1, template, CameraReference::default())));
        assert_eq!(vision.latest.unwrap().sampled_at, previous_match.sampled_at);
        assert_eq!(vision.last_match.unwrap().sampled_at, previous_match.sampled_at);
        assert!(!vision.publish_tracking(seed, previous_match));
        vision.publish_detection(new_detection, Some((2, template, CameraReference::default())));
        assert!(vision.last_match.is_none());
        assert!(!vision.publish_tracking(seed, previous_match));
    }

    #[test]
    fn interframe_match_resolves_fractional_motion_on_recorded_texture() {
        use crate::interframe::PatchTemplate;
        use crate::types::{Point, Rect};

        const SIDE: usize = 256;
        let mut rgb = vec![0; SIDE * SIDE * 3];
        assert!(decode_jpeg_into(include_bytes!("../tests/fixtures/player.jpg"), SIDE as u16, &mut rgb));
        let template = PatchTemplate::new(&rgb, SIDE, Rect {
            x: 188.0, y: 69.0, w: 40.0, h: 32.0,
        }).unwrap();
        let mut shifted = vec![0; rgb.len()];
        // Translate the recorded patch 3.5px right and 2.5px up.
        for y in 50..115 {
            for x in 170..245 {
                let at = ((y + 2) * SIDE + x - 4) * 3;
                let below = at + SIDE * 3;
                let out = (y * SIDE + x) * 3;
                for ch in 0..3 {
                    let sum = u16::from(rgb[at + ch]) + u16::from(rgb[at + 3 + ch])
                        + u16::from(rgb[below + ch]) + u16::from(rgb[below + 3 + ch]);
                    shifted[out + ch] = ((sum + 2) / 4) as u8;
                }
            }
        }
        let expected = Point::new(211.5, 82.5);
        let found = template.match_near(&shifted, SIDE, expected, 6).unwrap();
        let error = found.dist(expected);
        eprintln!("Fractional match error {error:.3}px");
        assert!(error < 0.40, "expected {expected:?}, found {found:?}");
    }

    #[test]
    fn background_pan_does_not_become_target_velocity_during_fire() {
        use crate::curve::ObservationTarget;
        use crate::interframe::{CameraReference, PatchTemplate};
        use crate::makcu_out::SentCounts;
        use crate::types::{Point, Rect};
        use crate::{SharedSnapshot, TrackingSeed};

        const SIDE: usize = 256;
        let mut rgb = vec![0; SIDE * SIDE * 3];
        let fixture = include_bytes!("../tests/fixtures/player.jpg");
        assert!(decode_jpeg_into(fixture, SIDE as u16, &mut rgb));
        let head = Rect { x: 188.0, y: 69.0, w: 40.0, h: 32.0 };
        let template = PatchTemplate::new(&rgb, SIDE, head).unwrap();
        let camera = CameraReference::new(&rgb, SIDE, template.center);
        let start = Instant::now();
        let target = ObservationTarget {
            error_px: Point::new(80.0, -43.0),
            counts_per_px: Point::new(2.0, 2.0),
            full_width: 2560,
            velocity_px_s: Point::default(),
            firing_drift_px_s: 180.0,
        };
        let source = SharedSnapshot {
            frame_seq: 1, sampled_at: start, sent_at_sample: SentCounts::default(), target: Some(target),
            invalidate: false,
        };
        let seed = TrackingSeed { track_id: 1, source, template, camera, target };
        let mut shifted = vec![0; rgb.len()];
        for y in 0..SIDE - 8 {
            let src = (y * SIDE + 8) * 3;
            let dst = (y + 8) * SIDE * 3;
            let width = (SIDE - 8) * 3;
            shifted[dst..dst + width].copy_from_slice(&rgb[src..src + width]);
        }

        let at = start + Duration::from_millis(33);
        let sent = SentCounts::from_xy(4, 0);
        let tracked = seed.follow(&shifted, SIDE, at, sent, None, Some(start)).unwrap();
        assert!(tracked.target.error_px.dist(Point::new(72.0, -35.0)) <= 1.0);
        assert!(tracked.target.velocity_px_s.dist(Point::default()) < 20.0, "{:?}", tracked.target);
        assert!(tracked.target.firing_drift_px_s > 190.0, "{:?}", tracked.target);

        let released_at = at + Duration::from_millis(33);
        let released = seed.follow(&shifted, SIDE, released_at, sent, Some(tracked), None).unwrap();
        assert_eq!(released.target.firing_drift_px_s, 0.0);
        assert!(released.target.velocity_px_s.dist(Point::default()) < 20.0, "{:?}", released.target);
    }

    #[test]
    #[ignore = "loads the bundled ABCurves model for closed-loop replay"]
    fn interframe_updates_reduce_error_with_12fps_inference() {
        use crate::config::Config;
        use crate::curve::{CurveSession, ObservationTarget};
        use crate::interframe::{CameraReference, PatchTemplate};
        use crate::makcu_out::SentCounts;
        use crate::types::{Point, Rect};
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot, SharedVision};

        const SIDE: usize = 256;
        const DETECTOR_PERIOD: usize = 83;
        const DETECTOR_DELAY: usize = 120;
        const INPUT_PERIOD: usize = 33;
        const INPUT_DELAY: usize = 8;
        const CPP: f32 = 2.0;
        let cfg = Config::default();
        let root = crate::replay_asset_dir();
        crate::ensure_abcurves_dll_env(&cfg, Some(&root.join("pc2.toml")));
        let model = CurveSession::load_model(cfg.curve.commitment_ms, None).unwrap();
        let mut capture = vec![0; SIDE * SIDE * 3];
        let jpeg = include_bytes!("../tests/fixtures/player.jpg");
        assert!(decode_jpeg_into(jpeg, SIDE as u16, &mut capture));
        let world = |ms: usize| {
            let phase = ms % 1200;
            let travel = phase.min(1200 - phase) as f32;
            Point::new(95.0 - 0.125 * travel, -30.0 + 0.060 * travel)
        };
        let relative = |ms, (x, y)| {
            let point = world(ms);
            Point::new(point.x - x as f32 / CPP, point.y - y as f32 / CPP)
        };
        let render = |rgb: &mut [u8], error: Point| {
            rgb.fill(60);
            let cx = (SIDE as f32 / 2.0 + error.x).round() as usize;
            let cy = (SIDE as f32 / 2.0 + error.y).round() as usize;
            for row in 0..48 {
                let src = ((85 - 24 + row) * SIDE + 208 - 24) * 3;
                let dst = ((cy - 24 + row) * SIDE + cx - 24) * 3;
                rgb[dst..dst + 144].copy_from_slice(&capture[src..src + 144]);
            }
            Rect { x: cx as f32 - 20.0, y: cy as f32 - 16.0, w: 40.0, h: 32.0 }
        };

        for seed in [7, 19, 23] {
            let simulate = |interframe: bool| {
                let mut planner = CurveSession::create_planner(&model, seed).unwrap();
                let mut curve = CurveSession::new(&mut planner, cfg.curve.clone()).unwrap();
                let mut vision = SharedVision::default();
                let mut frames = ControlFrames::default();
                let mut rgb = vec![0; capture.len()];
                let mut history = [(0, 0); 2000];
                let mut output = (0, 0);
                let mut errors = Vec::new();
                let mut interframe_observations = 0;
                let start = Instant::now();
                let time = |ms| start + Duration::from_millis(ms as u64);
                for ms in 0..history.len() {
                    history[ms] = output;
                    if ms >= DETECTOR_DELAY && (ms - DETECTOR_DELAY) % DETECTOR_PERIOD == 0 {
                        let sampled = ms - DETECTOR_DELAY;
                        let (x, y) = history[sampled];
                        let error_px = relative(sampled, (x, y));
                        let previous = world(sampled.saturating_sub(DETECTOR_PERIOD));
                        let current = world(sampled);
                        let velocity_px_s = Point::new(
                            (current.x - previous.x) * (1000.0 / DETECTOR_PERIOD as f32),
                            (current.y - previous.y) * (1000.0 / DETECTOR_PERIOD as f32),
                        );
                        let template = interframe.then(|| {
                            let head = render(&mut rgb, error_px);
                            (1, PatchTemplate::new(&rgb, SIDE, head).unwrap(), CameraReference::new(&rgb, SIDE, head.center()))
                        });
                        vision.publish_detection(SharedSnapshot {
                            frame_seq: 0,
                            sampled_at: time(sampled),
                            sent_at_sample: SentCounts::from_xy(x, y),
                            invalidate: false,
                            target: Some(ObservationTarget {
                                error_px,
                                counts_per_px: Point::new(CPP, CPP),
                                full_width: 2560,
                                velocity_px_s,
                                firing_drift_px_s: 0.0,
                            }),
                        }, template);
                    }
                    if ms >= INPUT_DELAY && (ms - INPUT_DELAY) % INPUT_PERIOD == 0
                        && let Some(seed) = vision.seed
                    {
                        let sampled = ms - INPUT_DELAY;
                        let (x, y) = history[sampled];
                        render(&mut rgb, relative(sampled, (x, y)));
                        let sent_at_sample = SentCounts::from_xy(x, y);
                        if let Some(result) = seed.follow(&rgb, SIDE, time(sampled), sent_at_sample, vision.last_match, None)
                            && vision.publish_tracking(seed, result)
                        {
                            interframe_observations += 1;
                        }
                    }
                    match frames.update(vision.latest, time(ms)) {
                        ControlUpdate::Observe(target, at_capture, age) => {
                            let since = SentCounts::from_xy(output.0, output.1).since(at_capture);
                            curve.observe_frame(target, since, age.as_micros() as i64).unwrap();
                        }
                        ControlUpdate::Clear => curve.unavailable(),
                        ControlUpdate::Keep => {}
                    }
                    let (dx, dy) = curve.step_1ms().unwrap();
                    output.0 += dx;
                    output.1 += dy;
                    if ms >= 650 {
                        errors.push(relative(ms, output).dist(Point::default()));
                    }
                }
                errors.sort_by(f32::total_cmp);
                (errors[errors.len() * 95 / 100], interframe_observations)
            };
            let (detector_only, _) = simulate(false);
            let (with_interframe, observations) = simulate(true);
            eprintln!("seed {seed}: p95 {detector_only:.1}px -> {with_interframe:.1}px with {observations} fresh visual updates");
            assert!(observations >= 54, "only {observations} fresh visual updates");
            assert!(with_interframe < detector_only * 0.75);
            assert!(with_interframe <= 14.0, "p95 tracking error is {with_interframe:.1}px");
        }
    }

    #[test]
    #[ignore = "loads bundled ABCurves model and replays textured pan/HID-lag scenarios"]
    fn e2e_competent_aim_suite() {
        use crate::config::Config;
        use crate::curve::{CurveSession, ObservationTarget};
        use crate::interframe::FrameKinematics;
        use crate::makcu_out::SentCounts;
        use crate::types::Point;
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot};

        const SIDE: usize = 256;
        const DELAY_MS: usize = 18;
        const HID_LAG_MS: usize = 6;
        const FRAME_MS: usize = 33;
        const TOTAL_MS: usize = 2200;

        let cfg = Config::default();
        let root = crate::replay_asset_dir();
        crate::ensure_abcurves_dll_env(&cfg, Some(&root.join("pc2.toml")));
        let model = CurveSession::load_model(cfg.curve.commitment_ms, None).unwrap();

        let mut capture = vec![0u8; SIDE * SIDE * 3];
        let mut decoder = JpegDecoder::new(ZCursor::new(include_bytes!("../tests/fixtures/player.jpg").as_slice()));
        decoder.decode_into(&mut capture).unwrap();

        let scene_side = 512usize;
        let mut bg = vec![0u8; scene_side * scene_side * 3];
        for y in 0..scene_side {
            let ty = y % SIDE;
            for x in 0..scene_side {
                let tx = x % SIDE;
                let s = (ty * SIDE + tx) * 3;
                let d = (y * scene_side + x) * 3;
                bg[d..d + 3].copy_from_slice(&capture[s..s + 3]);
            }
        }
        let render_scene = |rgb: &mut [u8], cam: Point, err_px: Point| {
            let ox = ((scene_side as f32 * 0.5 - SIDE as f32 * 0.5 + cam.x).round() as isize)
                .clamp(0, (scene_side - SIDE) as isize) as usize;
            let oy = ((scene_side as f32 * 0.5 - SIDE as f32 * 0.5 + cam.y).round() as isize)
                .clamp(0, (scene_side - SIDE) as isize) as usize;
            for r in 0..SIDE {
                let s = ((oy + r) * scene_side + ox) * 3;
                rgb[r * SIDE * 3..(r + 1) * SIDE * 3].copy_from_slice(&bg[s..s + SIDE * 3]);
            }
            let cx = (SIDE as f32 * 0.5 + err_px.x).round() as isize;
            let cy = (SIDE as f32 * 0.5 + err_px.y).round() as isize;
            for row in 0..48isize {
                let dy = cy - 24 + row;
                if !(0..SIDE as isize).contains(&dy) {
                    continue;
                }
                for col in 0..48isize {
                    let dx = cx - 24 + col;
                    if !(0..SIDE as isize).contains(&dx) {
                        continue;
                    }
                    let src = ((85 - 24 + row as usize) * SIDE + (208 - 24 + col as usize)) * 3;
                    let dst = (dy as usize * SIDE + dx as usize) * 3;
                    rgb[dst..dst + 3].copy_from_slice(&capture[src..src + 3]);
                }
            }
        };

        for &(name, true_cpp, jitter, moving) in &[
            ("e2e_sit_exact_hidlag", 1.15f32, 2.0f32, false),
            ("e2e_sit_live_box_jitter", 1.15f32, 3.2f32, false),
            ("e2e_sit_fast_cpp0.65", 0.65f32, 1.8f32, false),
            ("e2e_sit_slow_cpp2.00", 2.00f32, 1.8f32, false),
            ("e2e_move_stop_reverse", 1.15f32, 1.8f32, true),
        ] {
            let mut planner = CurveSession::create_planner(&model, 19).unwrap();
            let mut curve = CurveSession::new(&mut planner, cfg.curve.clone()).unwrap();
            let mut kinematics = FrameKinematics::new(cfg.targeting.counts_per_px);
            let mut frames = ControlFrames::default();
            let mut rgb = vec![0u8; SIDE * SIDE * 3];
            let mut latest_snap = None;
            let mut cam_hist = vec![Point::default(); TOTAL_MS];
            let mut sent_hist = vec![(0i32, 0i32); TOTAL_MS];
            let mut cam = Point::default();
            let mut sent = (0i32, 0i32);
            let mut errs = Vec::new();
            let mut flips = 0usize;
            let mut prev_sx = 0i32;
            let start = Instant::now();
            let target_at = |ms: usize| -> Point {
                if !moving {
                    Point::new(36.0, -12.0)
                } else if ms < 450 {
                    Point::new(28.0, -10.0)
                } else if ms < 1050 {
                    let t = (ms - 450) as f32 * 0.001;
                    Point::new(28.0 + 130.0 * t, -10.0 - 20.0 * t)
                } else if ms < 1500 {
                    Point::new(106.0, -22.0)
                } else {
                    let t = (ms - 1500) as f32 * 0.001;
                    Point::new(106.0 - 140.0 * t, -22.0 + 25.0 * t)
                }
            };

            for ms in 0..TOTAL_MS {
                cam_hist[ms] = cam;
                sent_hist[ms] = sent;
                let now = start + Duration::from_millis(ms as u64);
                if ms >= DELAY_MS && (ms - DELAY_MS) % FRAME_MS == 0 {
                    let cap = ms - DELAY_MS;
                    let cam_c = cam_hist[cap];
                    let tw = target_at(cap);
                    let true_err = Point::new(tw.x - cam_c.x, tw.y - cam_c.y);
                    render_scene(&mut rgb, cam_c, true_err);
                    let n = [0.0f32, 1.0, -0.8, 0.5, -1.0, 0.7][cap / FRAME_MS % 6] * jitter;
                    let obs_err = Point::new(true_err.x + n, true_err.y - n * 0.7);
                    let vis_ms = cap.saturating_sub(5);
                    let vis_sent = SentCounts::from_xy(sent_hist[vis_ms].0, sent_hist[vis_ms].1);
                    let (cpp, vel) = kinematics.update(
                        &rgb,
                        SIDE,
                        start + Duration::from_millis(cap as u64),
                        vis_sent,
                        Some(obs_err),
                        false,
                        true,
                    );
                    latest_snap = Some(SharedSnapshot {
                        frame_seq: (ms / FRAME_MS) as u64 + 1,
                        sampled_at: start + Duration::from_millis(cap as u64),
                        sent_at_sample: vis_sent,
                        target: Some(ObservationTarget {
                            error_px: obs_err,
                            counts_per_px: cpp,
                            full_width: 2560,
                            velocity_px_s: vel,
                            firing_drift_px_s: 0.0,
                        }),
                        invalidate: false,
                    });
                }
                match frames.update(latest_snap, now) {
                    ControlUpdate::Observe(t, s, age) => {
                        let since = SentCounts::from_xy(sent.0, sent.1).since(s);
                        curve.observe_frame(t, since, age.as_micros() as i64).unwrap();
                    }
                    ControlUpdate::Clear => curve.unavailable(),
                    ControlUpdate::Keep => {}
                }
                let (dx, dy) = curve.step_1ms().unwrap();
                sent.0 += dx;
                sent.1 += dy;
                let lag_counts = if ms >= HID_LAG_MS {
                    let vm = ms - HID_LAG_MS;
                    (sent_hist[vm].0 - sent_hist[vm.saturating_sub(1)].0,
                     sent_hist[vm].1 - sent_hist[vm.saturating_sub(1)].1)
                } else {
                    (0, 0)
                };
                cam.x += lag_counts.0 as f32 / true_cpp;
                cam.y += lag_counts.1 as f32 / true_cpp;
                if ms >= 400 {
                    errs.push(target_at(ms).dist(cam));
                    let sx = dx.signum();
                    if sx != 0 && prev_sx != 0 && sx != prev_sx {
                        flips += 1;
                    }
                    if sx != 0 {
                        prev_sx = sx;
                    }
                }
            }
            let rms = (errs.iter().map(|v| v * v).sum::<f32>() / errs.len() as f32).sqrt();
            errs.sort_by(f32::total_cmp);
            let p95 = errs[errs.len() * 95 / 100];
            let max = *errs.last().unwrap();
            let final_cpp = kinematics.counts_per_px();
            eprintln!(
                "{name:22}: rms={rms:5.2}px p95={p95:5.2}px max={max:5.2}px flips={flips:2} cpp=({:.2},{:.2})",
                final_cpp.x, final_cpp.y
            );
            if !moving {
                let rms_limit = if jitter > 2.5 { 2.6 } else { 2.2 };
                assert!(rms <= rms_limit, "{name}: sitting RMS too high ({rms:.2}px)");
                assert!(p95 <= 4.5, "{name}: sitting p95 too high ({p95:.2}px)");
                let max_flips = if jitter > 2.5 { 2 } else { 4 };
                assert!(flips <= max_flips, "{name}: excessive reversals ({flips})");
            } else {
                assert!(rms <= 5.5, "{name}: moving/stop/reverse RMS too high ({rms:.2}px)");
                assert!(p95 <= 9.5, "{name}: moving/stop/reverse p95 too high ({p95:.2}px)");
            }
        }
    }

    fn replay_detector_side() -> usize {
        let Ok(value) = std::env::var("PC2_REPLAY_MODEL_SIDE") else {
            return 256;
        };
        let side = value.parse().expect("PC2_REPLAY_MODEL_SIDE must be 256");
        assert_eq!(side, 256, "unsupported replay model side {side}");
        side
    }

    #[test]
    #[ignore = "loads bundled ONNX and ABCurves models and replays recorded JPEG frames"]
    fn recorded_frames_reach_abcurves_only_for_living_targets() {
        use crate::classify::{Detector, select_target};
        use crate::config::Config;
        use crate::curve::{CurveSession, ObservationTarget};
        use crate::grade::GradeWorkspace;
        use crate::makcu_out::SentCounts;
        use crate::types::Point;
        use crate::{ControlFrames, ControlUpdate, SharedSnapshot};

        const SIDE: usize = 256;
        let mut cfg = Config::default();
        cfg.targeting.counts_per_px = [2.0, 2.0];
        cfg.targeting.max_acquire_px = 128.0;
        let root = crate::replay_asset_dir();
        crate::ensure_abcurves_dll_env(&cfg, Some(&root.join("pc2.toml")));
        let model = CurveSession::load_model(cfg.curve.commitment_ms, None).unwrap();
        // Centers are the annotated head centers in the 256px center crops.
        let recordings = [
            (include_bytes!("../tests/fixtures/player.jpg").as_slice(), Point::new(208.0, 85.0)),
            (include_bytes!("../tests/fixtures/small-head.jpg").as_slice(), Point::new(195.0, 97.0)),
        ];
        let model_side = replay_detector_side();
        let fp32 = format!("detector_{model_side}.onnx");
        let models = vec![fp32.as_str()];
        for name in models {
            let mut detector = Detector::open(&root.join("model").join(name), SIDE, &cfg.detection, &cfg.conditioning).unwrap();
            assert_eq!(detector.model_side(), model_side);
            let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", SIDE as u32).unwrap();
            let mut rgb = vec![0; SIDE * SIDE * 3];
            let mut workspace = GradeWorkspace::new(SIDE);
            for (index, (jpeg, expected)) in recordings.iter().enumerate() {
                let sequence = index as u64 + 1;
                let num_chunks = jpeg.len().div_ceil(CHUNK_DATA_BYTES) as u16;
                let mut received = None;
                for (chunk_index, bytes) in jpeg.chunks(CHUNK_DATA_BYTES).enumerate() {
                    let packet = build_pkt(sequence, SIDE as u16, jpeg.len() as u32,
                        chunk_index as u16, num_chunks, FLAG_JPEG, bytes);
                    rx.pkt_buf[..packet.len()].copy_from_slice(&packet);
                    received = rx.ingest_packet(packet.len(), &mut rgb).or(received);
                }
                let meta = received.expect("recorded frame should reassemble and decode");
                detector.prepare_conditioned(&rgb, SIDE, &cfg.conditioning, &mut workspace).unwrap();
                let detections = detector.run_prepared().unwrap();
                let head_error = detections.bodies.iter().filter_map(|b| b.head)
                    .map(|b| b.center().dist(*expected)).min_by(f32::total_cmp);
                assert!(head_error.is_some_and(|e| e < 9.0), "{name} frame {sequence}, head error {head_error:?}");
                eprintln!("{name} frame {sequence}: head error {:.2}px", head_error.unwrap());

                let observed = select_target(SIDE as u32, &cfg.targeting, &cfg.detection, &detections)
                    .map(|sel| ObservationTarget {
                        error_px: sel.error_px,
                        counts_per_px: Point::new(cfg.targeting.counts_per_px[0], cfg.targeting.counts_per_px[1]),
                        full_width: meta.full_width,
                        velocity_px_s: Point::default(),
                        firing_drift_px_s: 0.0,
                    });
                assert!(observed.is_some(), "{name} frame {sequence}");
                let mut planner = CurveSession::create_planner(&model, 7).unwrap();
                let mut curve = CurveSession::new(&mut planner, cfg.curve.clone()).unwrap();
                let sampled_at = meta.estimated_sample_time();
                let mut frames = ControlFrames::default();
                let snapshot = SharedSnapshot {
                    frame_seq: meta.seq,
                    sampled_at,
                    sent_at_sample: SentCounts::default(),
                    target: observed,
                    invalidate: false,
                };
                // Simulate a result delivered 50ms after capture, with no hardware output.
                if let ControlUpdate::Observe(target, _, age) =
                    frames.update(Some(snapshot), sampled_at + Duration::from_millis(50))
                {
                    curve.observe_frame(target, (0, 0), age.as_micros() as i64).unwrap();
                }
                let mut total = (0, 0);
                for _ in 0..120 {
                    let (dx, dy) = curve.step_1ms().unwrap();
                    total.0 += dx;
                    total.1 += dy;
                }
                assert!(total.0 > 5, "{name} frame {sequence} should move right: {total:?}");
            }
        }
    }

    #[test]
    #[ignore = "replays recorded frames in real time to measure the host's PC2 latency"]
    fn realtime_30hz_replay_measures_vision_and_first_motion() {
        use crate::LatestFrameMailbox;
        use crate::classify::{Detector, select_target};
        use crate::config::Config;
        use crate::curve::{CurveSession, ObservationTarget};
        use crate::grade::GradeWorkspace;
        use crate::types::Point;
        use std::thread;

        const SIDE: usize = 256;
        const FRAMES: u64 = 60;
        const FRAME_PERIOD: Duration = Duration::from_micros(33_333);
        let mut cfg = Config::default();
        cfg.targeting.max_acquire_px = 128.0;
        let root = crate::replay_asset_dir();
        crate::ensure_abcurves_dll_env(&cfg, Some(&root.join("pc2.toml")));
        let model_side = replay_detector_side();
        let mut detector = Detector::open(&root.join(format!("model/detector_{model_side}.onnx")), SIDE,
            &cfg.detection, &cfg.conditioning).unwrap();
        assert_eq!(detector.model_side(), model_side);
        let model = CurveSession::load_model(cfg.curve.commitment_ms, None).unwrap();
        let mut planner = CurveSession::create_planner(&model, 7).unwrap();
        let mut curve = CurveSession::new(&mut planner, cfg.curve.clone()).unwrap();
        let mut grade = GradeWorkspace::new(SIDE);
        let mailbox = LatestFrameMailbox::new(SIDE * SIDE * 3);
        let fixtures = [
            include_bytes!("../tests/fixtures/player.jpg").as_slice(),
            include_bytes!("../tests/fixtures/small-head.jpg").as_slice(),
        ];
        let mut timings = Vec::new();
        let mut prep_timings = Vec::new();
        let mut inference_timings = Vec::new();
        let mut initial_motion = None;

        thread::scope(|scope| {
            let producer = scope.spawn(|| {
                let mut decoded = vec![0; SIDE * SIDE * 3];
                let start = Instant::now();
                for seq in 1..=FRAMES {
                    let due = start + FRAME_PERIOD * (seq - 1) as u32;
                    thread::sleep(due.saturating_duration_since(Instant::now()));
                    let sampled_at = Instant::now();
                    let fixture = fixtures[(seq as usize - 1) % fixtures.len()];
                    assert!(decode_jpeg_into(fixture, SIDE as u16, &mut decoded));
                    mailbox.publish_swap(&mut decoded, ReceivedMeta {
                        seq, receipt_at: Some(sampled_at), side: SIDE as u16,
                        sender_ts_us: FRAME_PERIOD.as_micros() as u64 * seq,
                        full_width: 2560, full_height: 1440, ..ReceivedMeta::default()
                    });
                }
            });
            let mut frame = vec![0; SIDE * SIDE * 3];
            let mut last_seq = 0;
            while let Some(meta) = mailbox.take_swap(&mut frame, Duration::from_millis(500)) {
                assert!(meta.seq > last_seq);
                last_seq = meta.seq;
                let sampled_at = meta.estimated_sample_time();
                let prep_start = Instant::now();
                detector.prepare_conditioned(&frame, SIDE, &cfg.conditioning, &mut grade).unwrap();
                prep_timings.push(prep_start.elapsed());
                let inference_start = Instant::now();
                let detections = detector.run_prepared().unwrap();
                inference_timings.push(inference_start.elapsed());
                let sel = select_target(SIDE as u32, &cfg.targeting, &cfg.detection, &detections)
                    .expect("recorded player should remain trackable");
                timings.push(sampled_at.elapsed());
                if initial_motion.is_none() {
                    let submitted_at = Instant::now();
                    let frame_age = submitted_at.saturating_duration_since(sampled_at);
                    let target = ObservationTarget {
                        error_px: sel.error_px,
                        counts_per_px: Point::new(cfg.targeting.counts_per_px[0], cfg.targeting.counts_per_px[1]),
                        full_width: meta.full_width,
                        velocity_px_s: Point::default(),
                        firing_drift_px_s: 0.0,
                    };
                    curve.observe_frame(target, (0, 0), frame_age.as_micros() as i64).unwrap();
                    let tick = (0..250).find(|_| curve.step_1ms().unwrap() != (0, 0))
                        .expect("a target should produce a nonzero ABCurves report");
                    initial_motion = Some(frame_age + submitted_at.elapsed().max(Duration::from_millis(tick)));
                }
                if meta.seq == FRAMES {
                    break;
                }
            }
            producer.join().unwrap();
            assert_eq!(last_seq, FRAMES);
        });

        let first_motion = initial_motion.expect("a target should produce a nonzero ABCurves report");
        let p95 = |samples: &mut [Duration]| {
            samples.sort_unstable();
            samples[(samples.len() * 95).div_ceil(100) - 1]
        };
        let vision_p95 = p95(&mut timings);
        let ms = |duration: Duration| duration.as_secs_f64() * 1000.0;
        eprintln!("Selected {} | {} | processed {}/{FRAMES} frames, capture-to-vision p95 {:.2} ms, projected first software report {:.2} ms",
            detector.backend_name(), detector.probe_note(), timings.len(), ms(vision_p95), ms(first_motion));
        eprintln!("Stage p95: conditioning {:.2} ms, inference + postprocess {:.2} ms",
            ms(p95(&mut prep_timings)), ms(p95(&mut inference_timings)));
        if std::env::var_os("PC2_REPLAY_ENFORCE_BUDGET").is_some() {
            assert_eq!(timings.len() as u64, FRAMES, "30 Hz input lost frames");
            assert!(vision_p95 <= Duration::from_millis(50), "vision p95 was {vision_p95:?}");
            assert!(first_motion <= Duration::from_millis(50), "first motion was {first_motion:?}");
        }
    }

    #[test]
    fn xor_fec_recovers_dropped_last_chunk_without_retransmit() {
        let side = 64u32;
        let raw_len = (side * side * 3) as usize;
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side).unwrap();
        // High-entropy data so LZ4 produces >= 2 chunks
        let src = sample_rgb(raw_len);
        let mut out = vec![0u8; raw_len];

        let mut payload = Vec::new();
        payload.extend_from_slice(&(raw_len as u32).to_le_bytes());
        payload.extend_from_slice(&lz4_flex::block::compress(&src));

        let chunks: Vec<&[u8]> = payload.chunks(CHUNK_DATA_BYTES).collect();
        let total = chunks.len() as u16;
        assert!(total >= 2 && (total as usize) <= FEC_GROUP_SIZE);

        let mut parity = vec![0u8; CHUNK_DATA_BYTES];
        for c in &chunks {
            for (p, &b) in parity.iter_mut().zip(c.iter()) {
                *p ^= b;
            }
        }

        // Send all data chunks EXCEPT the very last chunk (`total - 1` is dropped!)
        for idx in 0..(chunks.len() - 1) {
            let pkt = build_pkt(1, side as u16, payload.len() as u32, idx as u16, total, FLAG_LZ4, chunks[idx]);
            rx.pkt_buf[..pkt.len()].copy_from_slice(&pkt);
            assert!(rx.ingest_packet(pkt.len(), &mut out).is_none());
        }

        // Now send the XOR parity packet -> must reconstruct the missing tail chunk cleanly!
        let p_pkt = build_pkt(
            1,
            side as u16,
            payload.len() as u32,
            total,
            total,
            FLAG_LZ4 | FLAG_FEC_PARITY,
            &parity,
        );
        rx.pkt_buf[..p_pkt.len()].copy_from_slice(&p_pkt);
        let recovered = rx
            .ingest_packet(p_pkt.len(), &mut out)
            .expect("XOR FEC parity must recover dropped tail chunk");
        assert_eq!(recovered.seq, 1);
        assert_eq!(out, src);
    }

    #[test]
    fn responds_to_lan_discovery_probe() {
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", 64).unwrap();
        let listen = rx.local_addr().unwrap();
        let mut dummy = vec![0u8; 64 * 64 * 3];

        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client
            .set_read_timeout(Some(Duration::from_millis(200)))
            .unwrap();
        client.send_to(DISCOVER_QUERY, listen).unwrap();

        assert!(rx.recv_latest(&mut dummy).unwrap().is_none());
        let mut reply = [0u8; 16];
        let (n, peer) = client.recv_from(&mut reply).unwrap();
        assert_eq!(&reply[..n], DISCOVER_REPLY);
        assert_eq!(peer.port(), listen.port());
    }

    #[test]
    fn corrupt_oversized_chunks_never_panic_and_stream_restart_recovers() {
        let side = 64u32;
        let raw_len = (side * side * 3) as usize;
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side).unwrap();
        let mut out = vec![0u8; raw_len];

        // 1. Corrupt oversized total_chunks header must be safely rejected with zero panic.
        let bad = build_pkt(1, side as u16, 100, 100, 4096, FLAG_LZ4 | FLAG_FEC_PARITY, &[0u8; CHUNK_DATA_BYTES]);
        rx.pkt_buf[..bad.len()].copy_from_slice(&bad);
        assert!(rx.ingest_packet(bad.len(), &mut out).is_none());

        // 2. Simulate high seq frame completed, then PC1 restarts at seq=1..4 -> must re-lock cleanly.
        let src = sample_rgb(raw_len);
        let mut payload = Vec::new();
        payload.extend_from_slice(&(raw_len as u32).to_le_bytes());
        payload.extend_from_slice(&lz4_flex::block::compress(&src));
        let chunks: Vec<&[u8]> = payload.chunks(CHUNK_DATA_BYTES).collect();
        let total = chunks.len() as u16;

        for (i, c) in chunks.iter().enumerate() {
            let p = build_pkt(5000, side as u16, payload.len() as u32, i as u16, total, FLAG_LZ4, c);
            rx.pkt_buf[..p.len()].copy_from_slice(&p);
            let _ = rx.ingest_packet(p.len(), &mut out);
        }
        assert_eq!(rx.best_completed_seq, 5000);

        let mut recovered_after_restart = None;
        for new_seq in 1..=5u64 {
            for (i, c) in chunks.iter().enumerate() {
                let p = build_pkt(new_seq, side as u16, payload.len() as u32, i as u16, total, FLAG_LZ4, c);
                rx.pkt_buf[..p.len()].copy_from_slice(&p);
                if let Some(m) = rx.ingest_packet(p.len(), &mut out) {
                    recovered_after_restart = Some(m.seq);
                }
            }
        }
        assert!(recovered_after_restart.is_some(), "restarted PC1 stream must recover cleanly");
    }

    fn make_textured_scene_rgb(side: usize, shift_x: i32) -> Vec<u8> {
        let mut buf = vec![0u8; side * side * 3];
        for y in 0..side {
            let fy = y as f32;
            for x in 0..side {
                let sx = (x as i32 - shift_x).rem_euclid(side as i32) as f32;
                let i = (y * side + x) * 3;
                buf[i] = (128.0 + 55.0 * (sx * 0.051 + fy * 0.029).sin()) as u8;
                buf[i + 1] = (128.0 + 50.0 * (sx * 0.023 - fy * 0.047).cos()) as u8;
                buf[i + 2] = (128.0 + 40.0 * (sx * 0.037 + fy * 0.019).cos()) as u8;
            }
        }
        // Crisp crimson edge feature to test 4:4:4 chroma preservation across JPEG + grade pipeline.
        let bx = (120 + shift_x).clamp(20, side as i32 - 60) as usize;
        for y in 90..150 {
            for x in bx..bx + 40 {
                let i = (y * side + x) * 3;
                buf[i] = 225;
                buf[i + 1] = 35;
                buf[i + 2] = 45;
            }
        }
        buf
    }

    #[test]
    fn jpeg_444_fec_recovers_decodes_and_survives_full_postprocessing() {
        use jpeg_encoder::{ColorType, Encoder, SamplingFactor};

        let side = 256usize;
        let encode_j444 = |src: &[u8]| -> Vec<u8> {
            let mut jpg = Vec::new();
            let mut enc = Encoder::new(&mut jpg, 90);
            enc.set_sampling_factor(SamplingFactor::R_4_4_4);
            enc.encode(src, side as u16, side as u16, ColorType::Rgb)
                .unwrap();
            jpg
        };

        let src0 = make_textured_scene_rgb(side, 0);
        let src1 = make_textured_scene_rgb(side, -32);
        let jpg0 = encode_j444(&src0);
        let jpg1 = encode_j444(&src1);

        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side as u32).unwrap();
        let mut decoded0 = vec![0u8; side * side * 3];
        let mut decoded1 = vec![0u8; side * side * 3];

        // Benchmark decode speed across 10 passes of 256x256 JPEG 4:4:4.
        let t0 = Instant::now();
        for _ in 0..10 {
            assert!(decode_jpeg_into(&jpg0, side as u16, &mut decoded0));
        }
        let decode_avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        eprintln!(
            "PC2 zune-jpeg 4:4:4 Q90 256x256 ({} bytes) decode avg: {decode_avg_ms:.2} ms",
            jpg0.len()
        );

        // Stream frame 1 with a dropped chunk inside block 0 -> XOR FEC must recover & decode cleanly.
        let chunks: Vec<&[u8]> = jpg1.chunks(CHUNK_DATA_BYTES).collect();
        let frame_flags = FLAG_JPEG | (375 << FRAME_AGE_SHIFT);
        let total = chunks.len() as u16;
        let mut meta = None;
        for (bi, grp) in chunks.chunks(FEC_GROUP_SIZE).enumerate() {
            let mut parity = vec![0u8; CHUNK_DATA_BYTES];
            for c in grp {
                for (p, &b) in parity.iter_mut().zip(c.iter()) {
                    *p ^= b;
                }
            }
            for (ci, c) in grp.iter().enumerate() {
                let global_idx = bi * FEC_GROUP_SIZE + ci;
                if global_idx == 2 {
                    continue; // drop packet 2 intentionally
                }
                let pkt = build_pkt(2, side as u16, jpg1.len() as u32, global_idx as u16, total, frame_flags, c);
                rx.pkt_buf[..pkt.len()].copy_from_slice(&pkt);
                meta = rx.ingest_packet(pkt.len(), &mut decoded1).or(meta);
            }
            let p_pkt = build_pkt(
                2,
                side as u16,
                jpg1.len() as u32,
                total + bi as u16,
                total,
                frame_flags | FLAG_FEC_PARITY,
                &parity,
            );
            rx.pkt_buf[..p_pkt.len()].copy_from_slice(&p_pkt);
            meta = rx.ingest_packet(p_pkt.len(), &mut decoded1).or(meta);
        }
        let meta = meta.expect("JPEG FEC frame must complete");
        assert_eq!(meta.seq, 2);
        assert_eq!(meta.sender_age_us, 12_000);
        assert_eq!(meta.receipt_at.unwrap() - meta.estimated_sample_time(), Duration::from_millis(12));

        // Verify full chroma preservation + PC2 post-processing (grade + stateless target selection).
        let center_px = ((120 * side + (120 - 32 + 20)) * 3) as usize;
        assert!(
            decoded1[center_px] > 190 && decoded1[center_px + 1] < 80,
            "4:4:4 JPEG must keep crisp red chroma edge, got {:?}",
            &decoded1[center_px..center_px + 3]
        );

        let mut ws = crate::grade::GradeWorkspace::new(side);
        let cond = crate::config::ConditioningConfig::default();
        crate::grade::apply(&mut decoded0, side, &cond, &mut ws);
        crate::grade::apply(&mut decoded1, side, &cond, &mut ws);

        let target_cfg = crate::config::TargetingConfig::default();
        let det_cfg = crate::config::DetectionConfig::default();
        let d0 = crate::classify::FrameDetections::default();
        assert!(crate::classify::select_target(side as u32, &target_cfg, &det_cfg, &d0).is_none());
        let d1 = crate::classify::FrameDetections {
            bodies: vec![crate::classify::BodyCandidate {
                bounds: crate::types::Rect {
                    x: 100.0,
                    y: 83.0,
                    w: 40.0,
                    h: 90.0,
                },
                head: None,
                torso: None,
                legs_count: 0,
                legs: [crate::types::Rect::default(); 2],
                score: 0.9,
            }],
            ..Default::default()
        };
        let out = crate::classify::select_target(side as u32, &target_cfg, &det_cfg, &d1);
        assert!(out.is_some(), "graded decoded JPEG frame must select target cleanly");
    }

    #[test]
    fn pace_feedback_tracks_bf02_sender_and_emits_bfp1_hints() {
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", 256).unwrap();
        let pace = rx.pace_feedback();
        let rx_addr = rx.local_addr().unwrap();

        let peer_sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer_sock.set_read_timeout(Some(Duration::from_millis(200))).unwrap();
        let pkt = build_pkt(1, 256, 128, 0, 1, FLAG_JPEG, b"abc");
        peer_sock.send_to(&pkt, rx_addr).unwrap();

        let mut rgb = vec![0u8; 256 * 256 * 3];
        let _ = rx.recv_latest(&mut rgb);

        let now = Instant::now();
        pace.sync(true, now);
        let mut reply = [0u8; 16];
        let (n, _) = peer_sock.recv_from(&mut reply).unwrap();
        assert_eq!(&reply[..n], b"BFP1\x01");

        pace.sync(false, now + Duration::from_millis(5));
        let (n, _) = peer_sock.recv_from(&mut reply).unwrap();
        assert_eq!(&reply[..n], b"BFP1\x00");
    }
}
