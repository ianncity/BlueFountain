//! MTU-safe UDP chunked frame sender with pre-allocated reusable buffers.

use std::io;
use std::net::UdpSocket;

/// Wire magic identifying BlueFountain v1 frame chunks (`"BF01"`).
pub const MAGIC: [u8; 4] = *b"BF01";
/// Fixed binary header size per UDP datagram.
pub const HEADER_BYTES: usize = 32;
/// Maximum UDP datagram payload size (conservative IPv4 Ethernet MTU safety).
pub const MAX_DATAGRAM_BYTES: usize = 1400;
/// Maximum frame bytes carried per UDP chunk.
pub const CHUNK_DATA_BYTES: usize = MAX_DATAGRAM_BYTES - HEADER_BYTES;
/// Flag bit indicating LZ4 size-prepended compression.
pub const FLAG_LZ4: u16 = 1;

/// Metadata accompanying a captured frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameMeta {
    pub seq: u64,
    pub timestamp_us: u64,
    pub full_width: u16,
    pub full_height: u16,
    pub side: u16,
}

/// Sends compressed RGB frames over UDP without per-frame heap allocations.
pub struct UdpFrameSender {
    socket: UdpSocket,
    compressed: Vec<u8>,
    packet: Vec<u8>,
}

impl UdpFrameSender {
    /// Creates a connected non-blocking-style UDP socket targeting `pc2_addr`.
    pub fn connect(pc2_addr: &str, max_raw_bytes: usize) -> io::Result<Self> {
        let socket = UdpSocket::bind("0.0.0.0:0")?;
        socket.connect(pc2_addr)?;
        let cap = lz4_flex::block::get_maximum_output_size(max_raw_bytes) + 4;
        Ok(Self {
            socket,
            compressed: Vec::with_capacity(cap),
            packet: Vec::with_capacity(MAX_DATAGRAM_BYTES),
        })
    }

    /// Compresses `rgb` in RAM and transmits it as MTU-safe UDP chunks.
    pub fn send_frame(&mut self, meta: FrameMeta, rgb: &[u8]) -> io::Result<usize> {
        let payload = encode_lz4(rgb, &mut self.compressed);
        let total_chunks = payload.len().div_ceil(CHUNK_DATA_BYTES).max(1);
        let Ok(total_u16) = u16::try_from(total_chunks) else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "frame exceeds chunk limit",
            ));
        };

        let mut sent_bytes = 0usize;
        for (idx, chunk) in payload.chunks(CHUNK_DATA_BYTES).enumerate() {
            write_chunk(meta, idx as u16, total_u16, FLAG_LZ4, chunk, &mut self.packet);
            sent_bytes += self.socket.send(&self.packet)?;
        }
        Ok(sent_bytes)
    }
}

/// Compresses `rgb` into `scratch` with a 4-byte little-endian raw length prefix.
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
            side: 736,
        };
        let raw = vec![127u8; 4096];
        let mut scratch = Vec::new();
        let compressed = encode_lz4(&raw, &mut scratch);
        let first_chunk = &compressed[..compressed.len().min(CHUNK_DATA_BYTES)];
        let mut pkt = Vec::new();
        write_chunk(meta, 0, 1, FLAG_LZ4, first_chunk, &mut pkt);

        assert_eq!(&pkt[..4], &MAGIC);
        assert_eq!(pkt.len(), HEADER_BYTES + first_chunk.len());
        assert!(pkt.len() <= MAX_DATAGRAM_BYTES);
        assert_eq!(u64::from_le_bytes(pkt[4..12].try_into().unwrap()), 42);
        assert_eq!(u16::from_le_bytes(pkt[20..22].try_into().unwrap()), 2560);
        assert_eq!(u16::from_le_bytes(pkt[22..24].try_into().unwrap()), 1440);
        assert_eq!(u16::from_le_bytes(pkt[24..26].try_into().unwrap()), 736);
    }
}
