//! Bounded in-memory ticket ring (`max 256`, `30 s` idempotent TTL) and completed-stream
//! LRU cache (`<= 32` entries, `<= 8 MiB` total) for `<audio>` streaming, replay, and scrubbing.

use std::collections::hash_map::RandomState;
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use ms_engine::{Language, ProsodyParams, VoiceModel};

/// Maximum concurrent active tickets in the in-memory ring (`doc/streaming-api.md` §2.3).
pub const MAX_TICKETS: usize = 256;
/// Idempotent ticket lifetime before expiry (`doc/streaming-api.md` §2.3).
pub const TICKET_TTL: Duration = Duration::from_secs(30);
/// Maximum cached completed Ogg Opus streams for replay / scrubbing / download.
pub const MAX_CACHE_ENTRIES: usize = 32;
/// Hard RAM cap for cached completed Ogg Opus streams (`8 MiB`, respecting `NFR-01`).
pub const MAX_CACHE_BYTES: usize = 8 * 1024 * 1024;
/// Maximum size of a single stream eligible for caching (`2 MiB`).
pub const MAX_SINGLE_CACHED_STREAM_BYTES: usize = 2 * 1024 * 1024;

/// Pre-validated synthesis job stored under a short-lived ticket.
#[derive(Debug, Clone)]
pub struct ValidatedSpeakJob {
    pub model: Arc<VoiceModel>,
    pub text: String,
    pub lang: Language,
    pub params: ProsodyParams,
}

struct TicketEntry {
    job: ValidatedSpeakJob,
    created_at: Instant,
}

struct TicketRing {
    order: VecDeque<String>,
    entries: HashMap<String, TicketEntry>,
}

struct AudioLru {
    /// Front = least recently used, Back = most recently used.
    order: VecDeque<String>,
    entries: HashMap<String, Bytes>,
    total_bytes: usize,
}

/// Thread-safe bounded ticket store and completed-stream LRU cache.
pub struct TicketStore {
    seed: u64,
    counter: AtomicU64,
    tickets: Mutex<TicketRing>,
    cache: Mutex<AudioLru>,
}

impl Default for TicketStore {
    fn default() -> Self {
        Self::new()
    }
}

impl TicketStore {
    #[must_use]
    pub fn new() -> Self {
        let mut hasher = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        hasher.write_u128(nanos);
        let seed = hasher.finish();

        Self {
            seed,
            counter: AtomicU64::new(1),
            tickets: Mutex::new(TicketRing {
                order: VecDeque::with_capacity(MAX_TICKETS),
                entries: HashMap::with_capacity(MAX_TICKETS),
            }),
            cache: Mutex::new(AudioLru {
                order: VecDeque::with_capacity(MAX_CACHE_ENTRIES),
                entries: HashMap::with_capacity(MAX_CACHE_ENTRIES),
                total_bytes: 0,
            }),
        }
    }

    /// Inserts a validated job into the bounded ring and returns its opaque hex ticket ID.
    pub fn insert_ticket(&self, job: ValidatedSpeakJob) -> String {
        let id = self.next_id();
        let now = Instant::now();

        if let Ok(mut ring) = self.tickets.lock() {
            purge_expired(&mut ring, now);
            while ring.entries.len() >= MAX_TICKETS {
                if let Some(oldest) = ring.order.pop_front() {
                    ring.entries.remove(&oldest);
                } else {
                    break;
                }
            }
            ring.order.push_back(id.clone());
            ring.entries.insert(
                id.clone(),
                TicketEntry {
                    job,
                    created_at: now,
                },
            );
        }

        id
    }

    /// Looks up a valid (unexpired) ticket idempotently within [`TICKET_TTL`].
    #[must_use]
    pub fn get_ticket(&self, id: &str) -> Option<ValidatedSpeakJob> {
        let now = Instant::now();
        let mut ring = self.tickets.lock().ok()?;
        purge_expired(&mut ring, now);
        ring.entries.get(id).map(|entry| entry.job.clone())
    }

    /// Retrieves a completed Ogg Opus stream from the LRU cache and refreshes its recency.
    #[must_use]
    pub fn get_cached_audio(&self, id: &str) -> Option<Bytes> {
        let mut lru = self.cache.lock().ok()?;
        let data = lru.entries.get(id)?.clone();
        if let Some(pos) = lru.order.iter().position(|k| k == id) {
            if let Some(key) = lru.order.remove(pos) {
                lru.order.push_back(key);
            }
        }
        Some(data)
    }

    /// Stores a completed Ogg Opus stream into the bounded LRU cache if within size limits.
    pub fn put_cached_audio(&self, id: String, audio: Bytes) {
        if audio.is_empty() || audio.len() > MAX_SINGLE_CACHED_STREAM_BYTES {
            return;
        }
        let Ok(mut lru) = self.cache.lock() else {
            return;
        };

        // Remove any prior copy for this key first.
        if let Some(prev) = lru.entries.remove(&id) {
            lru.total_bytes = lru.total_bytes.saturating_sub(prev.len());
            if let Some(pos) = lru.order.iter().position(|k| k == &id) {
                lru.order.remove(pos);
            }
        }

        while lru.entries.len() >= MAX_CACHE_ENTRIES
            || lru.total_bytes.saturating_add(audio.len()) > MAX_CACHE_BYTES
        {
            let Some(evicted_key) = lru.order.pop_front() else {
                break;
            };
            if let Some(evicted) = lru.entries.remove(&evicted_key) {
                lru.total_bytes = lru.total_bytes.saturating_sub(evicted.len());
            }
        }

        lru.total_bytes = lru.total_bytes.saturating_add(audio.len());
        lru.order.push_back(id.clone());
        lru.entries.insert(id, audio);
    }

    fn next_id(&self) -> String {
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        let a = splitmix64(self.seed ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let b = splitmix64(a ^ (seq << 17) ^ 0xBF58_476D_1CE4_E5B9);
        format!("{a:016x}{:08x}", (b & 0xFFFF_FFFF) as u32)
    }
}

fn purge_expired(ring: &mut TicketRing, now: Instant) {
    while let Some(front_id) = ring.order.front() {
        let expired = ring
            .entries
            .get(front_id)
            .map(|e| now.duration_since(e.created_at) > TICKET_TTL)
            .unwrap_or(true);
        if expired {
            if let Some(key) = ring.order.pop_front() {
                ring.entries.remove(&key);
            }
        } else {
            break;
        }
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}
