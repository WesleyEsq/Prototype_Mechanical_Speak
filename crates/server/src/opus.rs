//! Progressive RFC 7845 Ogg Opus encoder and RFC 3533 Ogg page muxer/parser (`REQ-08`, `NFR-06`).
//!
//! Uses pure-Rust `mousiki` (BSD-3-Clause) so SBC cross-compilation needs no C toolchain or
//! system `libopus-dev` headers. Flushes 1 packet per Ogg page for the first 200 ms (10 x 20 ms)
//! to minimize time-to-first-chunk, then packs 2 packets per page (40 ms) in steady state, and
//! emits a lookahead-flushed `EOS` page with an exact trimmed RFC 7845 §4.5 granule position.

use mousiki::c_style_api::opus_encoder::{opus_encoder_ctl, OpusEncoderCtlRequest};
use mousiki::{Application, Bitrate, Channels, Encoder};

use crate::error::ServerError;

/// Default mono Opus VBR bitrate (32 kbps, per `doc/streaming-api.md` §3).
pub const DEFAULT_OPUS_BITRATE_BPS: i32 = 32_000;
/// Number of initial 20 ms packets flushed 1-per-page for low TTFC (`200 ms`).
const STARTUP_SINGLE_PACKET_PAGES: usize = 10;
/// Packets per Ogg page during steady-state streaming (`40 ms`).
const STEADY_PACKETS_PER_PAGE: usize = 2;
/// Fixed Opus granule step per 20 ms packet at the RFC 7845 48 kHz granule clock.
const PACKET_GRANULE_48K: u64 = 960;
/// Maximum encoded Opus packet buffer size (plenty for 20 ms @ 32 kbps VBR).
const MAX_OPUS_PACKET_BYTES: usize = 1500;
/// Vendor string placed in RFC 7845 `OpusTags`.
const OPUS_VENDOR: &[u8] = b"Mechanical_Speak";

const OGG_HEADER_BOS: u8 = 0x02;
const OGG_HEADER_EOS: u8 = 0x04;

/// Compile-time Ogg CRC32 lookup table (RFC 3533: polynomial `0x04C11DB7`, MSB-first, no reflect).
const OGG_CRC_TABLE: [u32; 256] = {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut r = (i as u32) << 24;
        let mut bit = 0;
        while bit < 8 {
            if (r & 0x8000_0000) != 0 {
                r = (r << 1) ^ 0x04C1_1DB7;
            } else {
                r <<= 1;
            }
            bit += 1;
        }
        table[i] = r;
        i += 1;
    }
    table
};

/// Computes the RFC 3533 Ogg CRC32 checksum (poly `0x04C11DB7`, init `0`, no final XOR).
#[must_use]
pub fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        let idx = (((crc >> 24) as u8) ^ byte) as usize;
        crc = (crc << 8) ^ OGG_CRC_TABLE[idx];
    }
    crc
}

/// Parsed Ogg page returned by [`parse_ogg_pages`] for framing and integrity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OggPage {
    pub header_type: u8,
    pub granule_position: u64,
    pub serial: u32,
    pub sequence: u32,
    pub packets: Vec<Vec<u8>>,
}

/// Parses a complete or partial sequence of Ogg pages, validating `OggS` magic, version,
/// lacing table bounds, and RFC 3533 CRC32 checksums.
pub fn parse_ogg_pages(data: &[u8]) -> Result<Vec<OggPage>, String> {
    let mut pages = Vec::new();
    let mut offset = 0usize;

    while offset < data.len() {
        if data.len() - offset < 27 {
            return Err(format!("truncated Ogg header at offset {offset}"));
        }
        if &data[offset..offset + 4] != b"OggS" {
            return Err(format!("missing OggS magic at offset {offset}"));
        }
        if data[offset + 4] != 0 {
            return Err(format!(
                "unsupported Ogg version {} at offset {offset}",
                data[offset + 4]
            ));
        }

        let header_type = data[offset + 5];
        let granule_position = u64::from_le_bytes(
            data[offset + 6..offset + 14]
                .try_into()
                .map_err(|_| "granule slice error".to_string())?,
        );
        let serial = u32::from_le_bytes(
            data[offset + 14..offset + 18]
                .try_into()
                .map_err(|_| "serial slice error".to_string())?,
        );
        let sequence = u32::from_le_bytes(
            data[offset + 18..offset + 22]
                .try_into()
                .map_err(|_| "sequence slice error".to_string())?,
        );
        let expected_crc = u32::from_le_bytes(
            data[offset + 22..offset + 26]
                .try_into()
                .map_err(|_| "crc slice error".to_string())?,
        );
        let num_segments = data[offset + 26] as usize;

        let table_start = offset + 27;
        let table_end = table_start + num_segments;
        if table_end > data.len() {
            return Err(format!("truncated Ogg segment table at offset {offset}"));
        }
        let lacing = &data[table_start..table_end];
        let body_len: usize = lacing.iter().map(|&b| b as usize).sum();
        let page_end = table_end + body_len;
        if page_end > data.len() {
            return Err(format!("truncated Ogg page body at offset {offset}"));
        }

        // Verify CRC32 over the page with the 4-byte checksum field zeroed.
        let mut crc_buf = data[offset..page_end].to_vec();
        crc_buf[22..26].fill(0);
        let actual_crc = ogg_crc32(&crc_buf);
        if actual_crc != expected_crc {
            return Err(format!(
                "CRC32 mismatch on page {sequence}: expected 0x{expected_crc:08x}, got 0x{actual_crc:08x}"
            ));
        }

        // Reconstruct packets from lacing segments.
        let mut packets = Vec::new();
        let mut current = Vec::new();
        let mut body_cursor = table_end;
        for &seg in lacing {
            let seg_len = seg as usize;
            current.extend_from_slice(&data[body_cursor..body_cursor + seg_len]);
            body_cursor += seg_len;
            if seg < 255 {
                packets.push(std::mem::take(&mut current));
            }
        }
        if !current.is_empty() {
            packets.push(current);
        }

        pages.push(OggPage {
            header_type,
            granule_position,
            serial,
            sequence,
            packets,
        });
        offset = page_end;
    }

    Ok(pages)
}

/// Progressive mono Ogg Opus encoder emitting low-latency RFC 7845 pages.
pub struct ProgressiveOggOpusEncoder {
    encoder: Encoder,
    sample_rate: u32,
    granule_scale: u64,
    frame_samples: usize,
    pre_skip: u16,
    serial: u32,
    sequence: u32,
    headers_emitted: bool,
    packets_encoded: usize,
    total_input_samples: u64,
    encoded_granule: u64,
    pending_pcm: Vec<f32>,
    pending_packets: Vec<Vec<u8>>,
    packet_scratch: Vec<u8>,
}

impl ProgressiveOggOpusEncoder {
    /// Creates a mono 32 kbps VBR Ogg Opus encoder for `24_000` or `48_000` Hz PCM.
    pub fn new(sample_rate: u32, serial: u32) -> Result<Self, ServerError> {
        if sample_rate != 24_000 && sample_rate != 48_000 {
            return Err(ServerError::Opus(format!(
                "unsupported Opus input sample_rate {sample_rate}; expected 24000 or 48000"
            )));
        }

        // Use `Application::LowDelay` (CELT-only): preserves metallic harmonic coloration across
        // 4.5-12 kHz without SILK resynthesis gain/bandwidth distortion and minimizes lookahead.
        let mut encoder = Encoder::builder(sample_rate, Channels::Mono, Application::LowDelay)
            .bitrate(Bitrate::Bits(DEFAULT_OPUS_BITRATE_BPS))
            .vbr(true)
            .build()
            .map_err(|e| ServerError::Opus(format!("encoder init failed: {e:?}")))?;

        let mut lookahead_samples: i32 = 0;
        opus_encoder_ctl(
            encoder.as_raw_mut(),
            OpusEncoderCtlRequest::GetLookahead(&mut lookahead_samples),
        )
        .map_err(|e| ServerError::Opus(format!("OPUS_GET_LOOKAHEAD failed: {e:?}")))?;

        let granule_scale = (48_000 / sample_rate) as u64;
        let pre_skip_u64 = (lookahead_samples.max(0) as u64).saturating_mul(granule_scale);
        let pre_skip = u16::try_from(pre_skip_u64)
            .map_err(|_| ServerError::Opus(format!("pre_skip overflow: {pre_skip_u64}")))?;

        let frame_samples = (sample_rate / 50) as usize;
        Ok(Self {
            encoder,
            sample_rate,
            granule_scale,
            frame_samples,
            pre_skip,
            serial,
            sequence: 0,
            headers_emitted: false,
            packets_encoded: 0,
            total_input_samples: 0,
            encoded_granule: 0,
            pending_pcm: Vec::with_capacity(frame_samples),
            pending_packets: Vec::with_capacity(STEADY_PACKETS_PER_PAGE + 1),
            packet_scratch: vec![0u8; MAX_OPUS_PACKET_BYTES],
        })
    }

    #[must_use]
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    #[must_use]
    pub fn pre_skip(&self) -> u16 {
        self.pre_skip
    }

    /// Emits Page 0 (`OpusHead`, `BOS`) and Page 1 (`OpusTags`) ready to flush to the wire.
    ///
    /// Calling more than once returns an empty buffer so headers cannot be duplicated.
    pub fn take_header_pages(&mut self) -> Vec<u8> {
        if self.headers_emitted {
            return Vec::new();
        }
        self.headers_emitted = true;

        let opus_head = build_opus_head(self.pre_skip, self.sample_rate);
        let opus_tags = build_opus_tags(OPUS_VENDOR);

        let mut out = Vec::with_capacity(128);
        let page0 = self.build_page(OGG_HEADER_BOS, 0, &[opus_head]);
        let page1 = self.build_page(0x00, 0, &[opus_tags]);
        out.extend_from_slice(&page0);
        out.extend_from_slice(&page1);
        out
    }

    /// Feeds mono `f32` PCM samples and returns any completed Ogg page(s) ready to flush.
    ///
    /// For the first 200 ms (10 x 20 ms frames), every encoded packet flushes immediately on its
    /// own Ogg page. Thereafter, 2 packets (40 ms) are packed per page.
    pub fn push_frame(&mut self, pcm: &[f32]) -> Result<Option<Vec<u8>>, ServerError> {
        if pcm.is_empty() {
            return Ok(None);
        }
        self.total_input_samples = self.total_input_samples.saturating_add(pcm.len() as u64);

        let mut out = Vec::new();

        // Fast path: aligned full 20 ms frame with no buffered remainder.
        if self.pending_pcm.is_empty() && pcm.len() == self.frame_samples {
            self.encode_full_frame(pcm)?;
            self.maybe_flush_page(&mut out);
        } else {
            self.pending_pcm.extend_from_slice(pcm);
            while self.pending_pcm.len() >= self.frame_samples {
                let frame: Vec<f32> = self.pending_pcm.drain(..self.frame_samples).collect();
                self.encode_full_frame(&frame)?;
                self.maybe_flush_page(&mut out);
            }
        }

        if out.is_empty() {
            Ok(None)
        } else {
            Ok(Some(out))
        }
    }

    /// Flushes any partial trailing PCM, feeds lookahead silence so the final speech tail exits
    /// the Opus encoder, and emits the terminating `EOS` Ogg page with exact RFC 7845 §4.5
    /// granule trimming (`pre_skip + total_input_samples * (48_000 / sample_rate)`).
    pub fn finish(mut self) -> Result<Vec<u8>, ServerError> {
        let mut out = Vec::new();
        if !self.headers_emitted {
            out.extend_from_slice(&self.take_header_pages());
        }

        // Encode any partial final PCM frame zero-padded to 20 ms.
        if !self.pending_pcm.is_empty() {
            let mut padded = std::mem::take(&mut self.pending_pcm);
            padded.resize(self.frame_samples, 0.0);
            self.encode_full_frame(&padded)?;
        }

        let target_eos_granule =
            (self.pre_skip as u64).saturating_add(self.total_input_samples * self.granule_scale);

        // Flush encoder lookahead: ensure total encoded 48 kHz samples cover `target_eos_granule`
        // (and emit at least one silent packet if the stream received zero samples).
        let silence = vec![0.0_f32; self.frame_samples];
        while self.encoded_granule < target_eos_granule || self.pending_packets.is_empty() {
            // If we already hold 2 packets and still need another packet to reach
            // `target_eos_granule`, flush the first 2 packets as a regular page so the final
            // EOS granule strictly lies inside the last packet's span (RFC 7845 §4.5).
            if self.pending_packets.len() >= STEADY_PACKETS_PER_PAGE {
                let packets = std::mem::take(&mut self.pending_packets);
                let page = self.build_page(0x00, self.encoded_granule, &packets);
                out.extend_from_slice(&page);
            }
            self.encode_full_frame(&silence)?;
        }

        // Emit the final EOS page with exact trimmed granule position.
        let packets = std::mem::take(&mut self.pending_packets);
        let eos_page = self.build_page(OGG_HEADER_EOS, target_eos_granule, &packets);
        out.extend_from_slice(&eos_page);
        Ok(out)
    }

    fn encode_full_frame(&mut self, frame: &[f32]) -> Result<(), ServerError> {
        let written = self
            .encoder
            .encode_float(frame, &mut self.packet_scratch)
            .map_err(|e| ServerError::Opus(format!("Opus encode failed: {e:?}")))?;
        self.pending_packets
            .push(self.packet_scratch[..written].to_vec());
        self.packets_encoded += 1;
        self.encoded_granule = self.encoded_granule.saturating_add(PACKET_GRANULE_48K);
        Ok(())
    }

    fn maybe_flush_page(&mut self, out: &mut Vec<u8>) {
        let target_packets = if self.packets_encoded <= STARTUP_SINGLE_PACKET_PAGES {
            1
        } else {
            STEADY_PACKETS_PER_PAGE
        };
        if self.pending_packets.len() >= target_packets {
            let packets = std::mem::take(&mut self.pending_packets);
            let page = self.build_page(0x00, self.encoded_granule, &packets);
            out.extend_from_slice(&page);
        }
    }

    fn build_page(&mut self, header_type: u8, granule_position: u64, packets: &[Vec<u8>]) -> Vec<u8> {
        let seq = self.sequence;
        self.sequence = self.sequence.wrapping_add(1);

        let mut lacing = Vec::with_capacity(packets.len() * 2);
        let mut body_len = 0usize;
        for pkt in packets {
            body_len += pkt.len();
            let mut rem = pkt.len();
            while rem >= 255 {
                lacing.push(255u8);
                rem -= 255;
            }
            lacing.push(rem as u8);
        }

        let mut page = Vec::with_capacity(27 + lacing.len() + body_len);
        page.extend_from_slice(b"OggS");
        page.push(0); // capture structure version
        page.push(header_type);
        page.extend_from_slice(&granule_position.to_le_bytes());
        page.extend_from_slice(&self.serial.to_le_bytes());
        page.extend_from_slice(&seq.to_le_bytes());
        page.extend_from_slice(&0u32.to_le_bytes()); // CRC placeholder
        page.push(lacing.len() as u8);
        page.extend_from_slice(&lacing);
        for pkt in packets {
            page.extend_from_slice(pkt);
        }

        let crc = ogg_crc32(&page);
        page[22..26].copy_from_slice(&crc.to_le_bytes());
        page
    }
}

fn build_opus_head(pre_skip: u16, input_sample_rate: u32) -> Vec<u8> {
    let mut head = Vec::with_capacity(19);
    head.extend_from_slice(b"OpusHead");
    head.push(1); // RFC 7845 version
    head.push(1); // mono channel count
    head.extend_from_slice(&pre_skip.to_le_bytes());
    head.extend_from_slice(&input_sample_rate.to_le_bytes());
    head.extend_from_slice(&0i16.to_le_bytes()); // output gain 0 dB
    head.push(0); // channel mapping family 0 (mono/stereo)
    head
}

fn build_opus_tags(vendor: &[u8]) -> Vec<u8> {
    let mut tags = Vec::with_capacity(16 + vendor.len());
    tags.extend_from_slice(b"OpusTags");
    tags.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    tags.extend_from_slice(vendor);
    tags.extend_from_slice(&0u32.to_le_bytes()); // 0 user comments
    tags
}
