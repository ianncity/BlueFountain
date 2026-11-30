//! UDP chunked latest-frame-wins receiver matching PC1's `BF01` wire format.

use std::io;
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::os::windows::io::AsRawSocket;
use std::time::{Duration, Instant};

use windows::Win32::Networking::WinSock::{SOCKET, SOL_SOCKET, SO_RCVBUF, setsockopt};

pub const MAGIC: [u8; 4] = *b"BF01";
pub const DISCOVER_QUERY: &[u8] = b"BFD1?";
pub const DISCOVER_REPLY: &[u8] = b"BFD1!";
pub const DISCOVER_MULTICAST: Ipv4Addr = Ipv4Addr::new(239, 255, 77, 88);
pub const HEADER_BYTES: usize = 32;
pub const MAX_DATAGRAM_BYTES: usize = 1400;
pub const CHUNK_DATA_BYTES: usize = MAX_DATAGRAM_BYTES - HEADER_BYTES;
pub const FLAG_LZ4: u16 = 1;

const SLOTS: usize = 4;
const MAX_CHUNKS: usize = 4096;

/// Metadata extracted from a completed network frame.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReceivedMeta {
    pub seq: u64,
    pub sender_ts_us: u64,
    pub receipt_at: Option<Instant>,
    pub full_width: u16,
    pub full_height: u16,
    pub side: u16,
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
}

struct FrameSlot {
    seq: u64,
    timestamp_us: u64,
    full_width: u16,
    full_height: u16,
    side: u16,
    total_chunks: u16,
    flags: u16,
    received_chunks: u16,
    last_touch: u64,
    first_rx_at: Instant,
    payload: Vec<u8>,
    present: Vec<u8>,
}

impl FrameSlot {
    fn with_capacity(max_compressed_bytes: usize) -> Self {
        Self {
            seq: 0,
            timestamp_us: 0,
            full_width: 0,
            full_height: 0,
            side: 0,
            total_chunks: 0,
            flags: 0,
            received_chunks: 0,
            last_touch: 0,
            first_rx_at: Instant::now(),
            payload: vec![0u8; max_compressed_bytes],
            present: vec![0u8; MAX_CHUNKS],
        }
    }

    fn reset(&mut self, hdr: ChunkHeader, touch: u64, now: Instant) {
        self.seq = hdr.seq;
        self.timestamp_us = hdr.timestamp_us;
        self.full_width = hdr.full_width;
        self.full_height = hdr.full_height;
        self.side = hdr.side;
        self.total_chunks = hdr.total_chunks;
        self.flags = hdr.flags;
        self.received_chunks = 0;
        self.last_touch = touch;
        self.first_rx_at = now;
        self.present[..hdr.total_chunks as usize].fill(0);
    }
}

/// Reassembles UDP datagrams into the newest complete RGB frame in pre-allocated RAM.
pub struct UdpFrameReceiver {
    socket: UdpSocket,
    expected_side: u16,
    slots: Vec<FrameSlot>,
    pkt_buf: Vec<u8>,
    best_completed_seq: u64,
    touch_counter: u64,
}

impl UdpFrameReceiver {
    /// Binds `listen_addr` with a 4 MiB OS receive buffer and joins LAN discovery multicast.
    pub fn bind(listen_addr: &str, side: u32) -> io::Result<Self> {
        let socket = UdpSocket::bind(listen_addr)?;
        set_recv_buffer_size(&socket, 4 * 1024 * 1024);
        let _ = socket.join_multicast_v4(&DISCOVER_MULTICAST, &Ipv4Addr::UNSPECIFIED);
        socket.set_read_timeout(Some(Duration::from_millis(20)))?;
        let raw_cap = (side * side * 3) as usize + 65_536;
        let slots = (0..SLOTS).map(|_| FrameSlot::with_capacity(raw_cap)).collect();
        Ok(Self {
            socket,
            expected_side: side as u16,
            slots,
            pkt_buf: vec![0u8; MAX_DATAGRAM_BYTES + 64],
            best_completed_seq: 0,
            touch_counter: 0,
        })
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

        let mut latest = self.handle_datagram(n, peer, rgb_out);

        // Drain any already-queued packets non-blockingly so we never lag behind.
        self.socket.set_nonblocking(true)?;
        let drain_res = loop {
            match self.socket.recv_from(&mut self.pkt_buf) {
                Ok((m, p)) => {
                    if let Some(meta) = self.handle_datagram(m, p, rgb_out) {
                        latest = Some(meta);
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        let _ = self.socket.set_nonblocking(false);
        let _ = self.socket.set_read_timeout(Some(Duration::from_millis(20)));
        drain_res?;

        Ok(latest)
    }

    fn handle_datagram(
        &mut self,
        len: usize,
        peer: SocketAddr,
        rgb_out: &mut [u8],
    ) -> Option<ReceivedMeta> {
        if len >= DISCOVER_QUERY.len() && &self.pkt_buf[..DISCOVER_QUERY.len()] == DISCOVER_QUERY {
            let _ = self.socket.send_to(DISCOVER_REPLY, peer);
            return None;
        }
        self.ingest_packet(len, rgb_out)
    }

    /// Feeds one raw UDP packet into the reassembler, decoding into `rgb_out` if it completes
    /// a newer frame than already decoded. Exposed for deterministic unit testing.
    pub fn ingest_packet(&mut self, len: usize, rgb_out: &mut [u8]) -> Option<ReceivedMeta> {
        let hdr = parse_header(&self.pkt_buf[..len])?;
        if hdr.side != self.expected_side
            || hdr.total_chunks == 0
            || hdr.total_chunks as usize > MAX_CHUNKS
            || hdr.chunk_idx >= hdr.total_chunks
            || hdr.seq <= self.best_completed_seq
        {
            return None;
        }

        let data = &self.pkt_buf[HEADER_BYTES..len];
        let offset = hdr.chunk_idx as usize * CHUNK_DATA_BYTES;
        if hdr.chunk_idx + 1 < hdr.total_chunks && data.len() != CHUNK_DATA_BYTES {
            return None;
        }

        self.touch_counter = self.touch_counter.wrapping_add(1);
        let touch = self.touch_counter;
        let now = Instant::now();

        let slot_idx = if let Some(i) = self.slots.iter().position(|s| s.seq == hdr.seq) {
            i
        } else {
            let best_evict = (0..self.slots.len())
                .min_by_key(|&i| (self.slots[i].seq, self.slots[i].last_touch))
                .unwrap_or(0);
            self.slots[best_evict].reset(hdr, touch, now);
            best_evict
        };

        let slot = &mut self.slots[slot_idx];
        let end = offset + data.len();
        if end > slot.payload.len() {
            return None;
        }

        if slot.present[hdr.chunk_idx as usize] == 0 {
            slot.payload[offset..end].copy_from_slice(data);
            slot.present[hdr.chunk_idx as usize] = 1;
            slot.received_chunks += 1;
        }
        slot.last_touch = touch;

        if slot.received_chunks < slot.total_chunks {
            return None;
        }

        let total_len = ((slot.total_chunks as usize - 1) * CHUNK_DATA_BYTES) + data.len();
        let encoded = &slot.payload[..total_len];
        let ok = if (slot.flags & FLAG_LZ4) != 0 {
            decode_lz4_into(encoded, rgb_out)
        } else if encoded.len() == rgb_out.len() {
            rgb_out.copy_from_slice(encoded);
            true
        } else {
            false
        };

        let meta = if ok {
            self.best_completed_seq = slot.seq;
            Some(ReceivedMeta {
                seq: slot.seq,
                sender_ts_us: slot.timestamp_us,
                receipt_at: Some(slot.first_rx_at),
                full_width: slot.full_width,
                full_height: slot.full_height,
                side: slot.side,
            })
        } else {
            None
        };
        slot.seq = 0;
        slot.received_chunks = 0;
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
    })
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
    let raw = SOCKET(socket.as_raw_socket() as usize);
    let val = bytes.to_ne_bytes();
    unsafe {
        let _ = setsockopt(raw, SOL_SOCKET, SO_RCVBUF, Some(&val));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reassembles_out_of_order_chunks_and_drops_older_frames() {
        let side = 64u32;
        let raw_len = (side * side * 3) as usize;
        let mut rx = UdpFrameReceiver::bind("127.0.0.1:0", side).unwrap();
        let src: Vec<u8> = (0..raw_len).map(|i| (i % 251) as u8).collect();
        let mut out = vec![0u8; raw_len];

        let mut payload = Vec::new();
        payload.extend_from_slice(&(raw_len as u32).to_le_bytes());
        payload.extend_from_slice(&lz4_flex::block::compress(&src));

        let chunks: Vec<&[u8]> = payload.chunks(CHUNK_DATA_BYTES).collect();
        let total = chunks.len() as u16;
        assert!(total >= 1);

        // Feed chunks in reverse order for seq 10
        let mut completed = None;
        for idx in (0..chunks.len()).rev() {
            rx.pkt_buf.clear();
            rx.pkt_buf.extend_from_slice(&MAGIC);
            rx.pkt_buf.extend_from_slice(&10u64.to_le_bytes());
            rx.pkt_buf.extend_from_slice(&999u64.to_le_bytes());
            rx.pkt_buf.extend_from_slice(&2560u16.to_le_bytes());
            rx.pkt_buf.extend_from_slice(&1440u16.to_le_bytes());
            rx.pkt_buf.extend_from_slice(&(side as u16).to_le_bytes());
            rx.pkt_buf.extend_from_slice(&(idx as u16).to_le_bytes());
            rx.pkt_buf.extend_from_slice(&total.to_le_bytes());
            rx.pkt_buf.extend_from_slice(&FLAG_LZ4.to_le_bytes());
            rx.pkt_buf.extend_from_slice(chunks[idx]);
            let len = rx.pkt_buf.len();
            if let Some(m) = rx.ingest_packet(len, &mut out) {
                completed = Some(m);
            }
        }

        let meta = completed.expect("frame 10 should complete");
        assert_eq!(meta.seq, 10);
        assert_eq!(meta.full_width, 2560);
        assert_eq!(meta.full_height, 1440);
        assert_eq!(out, src);

        // Older seq 9 must be rejected immediately
        rx.pkt_buf[4..12].copy_from_slice(&9u64.to_le_bytes());
        assert!(rx.ingest_packet(HEADER_BYTES + 1, &mut out).is_none());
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
}
