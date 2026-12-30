//! Bounded RAM cache for MoE experts with LRU eviction over unpinned slots.
//!
//! Each slot stores all tensors of one expert (gate, up, down) back to back.
//! Callers acquire a [`Lease`] covering one or more [`ExpertKey`]s for a decode
//! step or promotion; leased slots are pinned and can never be evicted or
//! reloaded until every covering [`Lease`] is dropped.

use crate::{Error, Result};
use std::collections::{HashMap, VecDeque};
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::ptr;
use std::sync::{Arc, Condvar, Mutex};

const INLINE_CAP: usize = 32;
const NONE: u32 = u32::MAX;

/// Identifies a single MoE expert across transformer layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u16,
    pub expert: u16,
}

/// Cumulative counters for [`RamTier`].
///
/// Counts are tracked per unique [`ExpertKey`] per successful [`RamTier::acquire`]
/// call:
/// - `hits`: unique keys satisfied from resident slots (including acquires that
///   waited on an in-flight load of the same key to complete).
/// - `misses`: unique keys loaded from [`SlotStore`] on successful acquires.
/// - `bytes_read`: sum of [`SlotStore::expert_bytes`] over all `misses`.
/// - `evictions`: resident unpinned entries evicted to make room for misses
///   (recorded when evicted from the cache, even if the subsequent load fails).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RamTierStats {
    pub hits: u64,
    pub misses: u64,
    pub bytes_read: u64,
    pub evictions: u64,
}

/// Cumulative timing of the tiered expert server, for profiling.
///
/// - `rings`: layer requests the GPU sent to the server.
/// - `serve_ns`: time from seeing a ring to acknowledging it (what the GPU waits on).
/// - `load_ns`: part of `serve_ns` spent reading experts from SSD.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierTiming {
    pub rings: u64,
    pub serve_ns: u64,
    pub load_ns: u64,
}

/// Backing storage for fixed-size RAM expert slots (e.g., pinned host memory).
pub trait SlotStore: Send + Sync + 'static {
    /// Returns a writable pointer to the start of `slot` (`0 <= slot < slots`).
    ///
    /// Distinct slot indices must refer to non-overlapping buffers, and each
    /// slot's pointer must remain valid for the lifetime of `self`.
    fn slot_ptr(&self, slot: usize) -> *mut u8;

    /// Loads every `(key, slot)` pair from backing storage into `slot_ptr(slot)`.
    ///
    /// Invoked without holding [`RamTier`]'s internal lock; may run concurrently
    /// across disjoint reserved slots.
    fn load(&self, jobs: &[(ExpertKey, usize)]) -> Result<()>;

    /// Number of bytes read from backing storage when loading `key`.
    fn expert_bytes(&self, key: ExpertKey) -> u64;
}

/// Fast bijective 64-bit hasher tailored to 4-byte [`ExpertKey`] values.
#[derive(Clone, Default)]
struct KeyBuildHasher;

struct KeyHasher(u64);

impl BuildHasher for KeyBuildHasher {
    type Hasher = KeyHasher;

    #[inline]
    fn build_hasher(&self) -> KeyHasher {
        KeyHasher(0)
    }
}

impl Hasher for KeyHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let x = (self.0 ^ 0x517c_c1b7_2722_0a95).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        x ^ (x >> 32)
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 << 8) | (b as u64);
        }
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.0 = (self.0 << 16) | (i as u64);
    }
}

#[derive(Clone, Copy, Debug)]
enum Entry {
    Resident(u32),
    Loading(u32),
}

struct SlotMeta {
    key: Option<ExpertKey>,
    pin_count: u32,
    in_lru: bool,
    prev: u32,
    next: u32,
}

impl SlotMeta {
    fn empty() -> Self {
        Self {
            key: None,
            pin_count: 0,
            in_lru: false,
            prev: NONE,
            next: NONE,
        }
    }
}

struct CacheState {
    map: HashMap<ExpertKey, Entry, KeyBuildHasher>,
    slots: Vec<SlotMeta>,
    free_list: Vec<u32>,
    lru_head: u32,
    lru_tail: u32,
    lru_len: usize,
    waiters: usize,
    next_cap_ticket: u64,
    cap_queue: VecDeque<u64>,
    stats: RamTierStats,
}

impl CacheState {
    fn new(capacity: usize) -> Self {
        let mut slots = Vec::with_capacity(capacity);
        let mut free_list = Vec::with_capacity(capacity);
        for i in 0..capacity {
            slots.push(SlotMeta::empty());
            // Push in reverse so slot 0 is handed out first.
            free_list.push((capacity - 1 - i) as u32);
        }
        Self {
            map: HashMap::with_capacity_and_hasher(capacity, KeyBuildHasher),
            slots,
            free_list,
            lru_head: NONE,
            lru_tail: NONE,
            lru_len: 0,
            waiters: 0,
            next_cap_ticket: 0,
            cap_queue: VecDeque::new(),
            stats: RamTierStats::default(),
        }
    }

    #[inline]
    fn lru_push_front(&mut self, slot: u32) {
        let old_head = self.lru_head;
        {
            let meta = &mut self.slots[slot as usize];
            debug_assert!(!meta.in_lru);
            meta.in_lru = true;
            meta.prev = NONE;
            meta.next = old_head;
        }
        if old_head != NONE {
            self.slots[old_head as usize].prev = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
        self.lru_len += 1;
    }

    #[inline]
    fn lru_remove(&mut self, slot: u32) {
        let (prev, next) = {
            let meta = &mut self.slots[slot as usize];
            debug_assert!(meta.in_lru);
            meta.in_lru = false;
            let prev = meta.prev;
            let next = meta.next;
            meta.prev = NONE;
            meta.next = NONE;
            (prev, next)
        };
        if prev != NONE {
            self.slots[prev as usize].next = next;
        } else {
            self.lru_head = next;
        }
        if next != NONE {
            self.slots[next as usize].prev = prev;
        } else {
            self.lru_tail = prev;
        }
        self.lru_len -= 1;
    }

    #[inline]
    fn lru_pop_back(&mut self) -> Option<u32> {
        let tail = self.lru_tail;
        if tail == NONE {
            return None;
        }
        self.lru_remove(tail);
        Some(tail)
    }

    #[inline]
    fn pin_resident(&mut self, slot: u32) {
        let meta = &mut self.slots[slot as usize];
        if meta.pin_count == 0 {
            debug_assert!(meta.in_lru);
            self.lru_remove(slot);
        }
        let meta = &mut self.slots[slot as usize];
        meta.pin_count = meta
            .pin_count
            .checked_add(1)
            .expect("RamTier slot pin_count overflow");
    }

    /// Decrements `pin_count` for `slot` and returns `true` if it became unpinned.
    #[inline]
    fn unpin_resident(&mut self, slot: u32) -> bool {
        let meta = &mut self.slots[slot as usize];
        debug_assert!(meta.pin_count > 0);
        meta.pin_count -= 1;
        if meta.pin_count == 0 {
            self.lru_push_front(slot);
            true
        } else {
            false
        }
    }

    fn alloc_slot_for_load(&mut self, key: ExpertKey) -> u32 {
        let slot = if let Some(free_slot) = self.free_list.pop() {
            free_slot
        } else {
            let victim = self
                .lru_pop_back()
                .expect("reclaimable slot check guarantees an unpinned LRU slot exists");
            let old_key = self.slots[victim as usize]
                .key
                .take()
                .expect("LRU slot must hold a resident key");
            let removed = self.map.remove(&old_key);
            debug_assert!(matches!(removed, Some(Entry::Resident(s)) if s == victim));
            self.stats.evictions += 1;
            victim
        };
        let meta = &mut self.slots[slot as usize];
        debug_assert_eq!(meta.pin_count, 0);
        debug_assert!(!meta.in_lru);
        meta.key = Some(key);
        meta.pin_count = 0;
        let prev = self.map.insert(key, Entry::Loading(slot));
        debug_assert!(prev.is_none());
        slot
    }
}

/// Type-erased handle held by [`Lease`] so it can unpin its slots on drop and
/// keep the underlying [`SlotStore`] alive without exposing a lifetime or `<S>`.
trait SlotReleaser: Send + Sync {
    fn release(&self, entries: &[LeaseEntry]);
}

struct TierInner<S: SlotStore> {
    store: S,
    capacity: usize,
    state: Mutex<CacheState>,
    cv: Condvar,
    /// Wall time spent inside `SlotStore::load` (SSD reads), in nanoseconds.
    load_ns: std::sync::atomic::AtomicU64,
}

impl<S: SlotStore> TierInner<S> {
    fn rollback_load(&self, pinned_hits: &[u32], loading_jobs: &[(ExpertKey, usize)]) {
        let should_notify = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            for &(key, slot_usize) in loading_jobs {
                let slot = slot_usize as u32;
                let removed = st.map.remove(&key);
                debug_assert!(matches!(removed, Some(Entry::Loading(s)) if s == slot));
                let meta = &mut st.slots[slot_usize];
                meta.key = None;
                meta.pin_count = 0;
                debug_assert!(!meta.in_lru);
                st.free_list.push(slot);
            }
            for &slot in pinned_hits {
                st.unpin_resident(slot);
            }
            st.waiters > 0
        };
        if should_notify {
            self.cv.notify_all();
        }
    }
}

impl<S: SlotStore> SlotReleaser for TierInner<S> {
    fn release(&self, entries: &[LeaseEntry]) {
        let should_notify = {
            let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
            let mut any_unpinned = false;
            for entry in entries {
                if st.unpin_resident(entry.slot) {
                    any_unpinned = true;
                }
            }
            any_unpinned && st.waiters > 0
        };
        if should_notify {
            self.cv.notify_all();
        }
    }
}

/// Ensures an error or panic during [`SlotStore::load`] never leaves keys marked
/// as loading, hits stuck pinned, or reserved slots leaked.
struct LoadGuard<'a, S: SlotStore> {
    inner: &'a TierInner<S>,
    pinned_hits: &'a [u32],
    loading_jobs: &'a [(ExpertKey, usize)],
    committed: bool,
}

impl<S: SlotStore> Drop for LoadGuard<'_, S> {
    fn drop(&mut self) {
        if !self.committed {
            self.inner.rollback_load(self.pinned_hits, self.loading_jobs);
        }
    }
}

/// Ensures a capacity-waiter ticket is removed from `cap_queue` (and remaining
/// waiters notified) if an `acquire` call unwinds before popping its ticket.
struct TicketGuard<'a, S: SlotStore> {
    inner: &'a TierInner<S>,
    ticket: Option<u64>,
}

impl<S: SlotStore> Drop for TicketGuard<'_, S> {
    fn drop(&mut self) {
        if let Some(t) = self.ticket.take() {
            let should_notify = {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pos) = st.cap_queue.iter().position(|&x| x == t) {
                    st.cap_queue.remove(pos);
                }
                st.waiters > 0
            };
            if should_notify {
                self.inner.cv.notify_all();
            }
        }
    }
}

#[derive(Clone, Copy)]
struct LeaseEntry {
    key: ExpertKey,
    slot: u32,
    ptr: *const u8,
}

// Inline storage avoids heap allocation on the <=32-key decode hot path.
#[allow(clippy::large_enum_variant)]
enum LeaseEntries {
    Inline {
        len: usize,
        buf: [LeaseEntry; INLINE_CAP],
    },
    Heap(Vec<LeaseEntry>),
}

impl LeaseEntries {
    #[inline]
    fn empty() -> Self {
        Self::Inline {
            len: 0,
            buf: [LeaseEntry {
                key: ExpertKey { layer: 0, expert: 0 },
                slot: NONE,
                ptr: ptr::null(),
            }; INLINE_CAP],
        }
    }

    #[inline]
    fn from_keys_and_slots(keys: &[ExpertKey], slots: &[u32]) -> Self {
        debug_assert_eq!(keys.len(), slots.len());
        if keys.len() <= INLINE_CAP {
            let mut buf = [LeaseEntry {
                key: ExpertKey { layer: 0, expert: 0 },
                slot: NONE,
                ptr: ptr::null(),
            }; INLINE_CAP];
            for i in 0..keys.len() {
                buf[i] = LeaseEntry {
                    key: keys[i],
                    slot: slots[i],
                    ptr: ptr::null(),
                };
            }
            Self::Inline {
                len: keys.len(),
                buf,
            }
        } else {
            let mut v = Vec::with_capacity(keys.len());
            for (&key, &slot) in keys.iter().zip(slots.iter()) {
                v.push(LeaseEntry {
                    key,
                    slot,
                    ptr: ptr::null(),
                });
            }
            Self::Heap(v)
        }
    }

    #[inline]
    fn as_slice(&self) -> &[LeaseEntry] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [LeaseEntry] {
        match self {
            Self::Inline { len, buf } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

/// Owned pin over one or more resident expert slots in a [`RamTier`].
///
/// Every slot covered by a live `Lease` is guaranteed to remain resident and
/// unmodified until the `Lease` is dropped. `Lease` is `'static + Send + Sync`
/// and keeps the backing [`SlotStore`] alive for its lifetime.
pub struct Lease {
    owner: Option<Arc<dyn SlotReleaser>>,
    entries: LeaseEntries,
}

// SAFETY: Every `LeaseEntry::ptr` points into a slot owned by `owner`'s
// `SlotStore`, which `owner: Arc<dyn SlotReleaser>` keeps alive until after
// `Lease::drop` unpins the slots. While this `Lease` is alive, each covered
// slot has `pin_count >= 1`, so `RamTier` guarantees no thread can evict,
// reload, or write to that slot. `Lease` only exposes `*const u8` (read-only
// access), so sending a `Lease` to another thread cannot cause data races or
// use-after-free.
unsafe impl Send for Lease {}

// SAFETY: `&Lease` exposes only immutable lookups (`Lease::ptr`) returning
// `*const u8` to slots whose `pin_count >= 1` prevents any concurrent writer
// in `RamTier`. `Lease` has no interior mutability on its entries, and `owner`
// is `Arc<dyn SlotReleaser>` (`Sync`), so sharing `&Lease` across threads for
// concurrent reads of the leased slots is data-race free.
unsafe impl Sync for Lease {}

impl Lease {
    /// Returns a read-only pointer to the resident slot backing `key`.
    ///
    /// # Panics
    /// Panics if `key` was not part of the [`RamTier::acquire`] call that
    /// created this lease.
    #[inline]
    pub fn ptr(&self, key: ExpertKey) -> *const u8 {
        let entries = self.entries.as_slice();
        match entries.binary_search_by_key(&key, |e| e.key) {
            Ok(idx) => entries[idx].ptr,
            Err(_) => panic!(
                "ExpertKey {{ layer: {}, expert: {} }} is not covered by this Lease",
                key.layer, key.expert
            ),
        }
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        if let Some(owner) = &self.owner {
            owner.release(self.entries.as_slice());
        }
    }
}

impl fmt::Debug for Lease {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Lease")
            .field("len", &self.entries.as_slice().len())
            .finish()
    }
}

enum UniqueKeys {
    Inline {
        len: usize,
        buf: [ExpertKey; INLINE_CAP],
    },
    Heap(Vec<ExpertKey>),
}

impl UniqueKeys {
    #[inline]
    fn from_slice(keys: &[ExpertKey]) -> Self {
        if keys.len() <= INLINE_CAP {
            let mut buf = [ExpertKey { layer: 0, expert: 0 }; INLINE_CAP];
            buf[..keys.len()].copy_from_slice(keys);
            let slice = &mut buf[..keys.len()];
            let strictly_sorted = slice.windows(2).all(|w| w[0] < w[1]);
            let len = if strictly_sorted {
                keys.len()
            } else {
                slice.sort_unstable();
                dedup_in_place(slice)
            };
            Self::Inline { len, buf }
        } else {
            let mut v = keys.to_vec();
            v.sort_unstable();
            v.dedup();
            Self::Heap(v)
        }
    }

    #[inline]
    fn as_slice(&self) -> &[ExpertKey] {
        match self {
            Self::Inline { len, buf } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }
}

#[inline]
fn dedup_in_place(sorted: &mut [ExpertKey]) -> usize {
    if sorted.is_empty() {
        return 0;
    }
    let mut write = 1usize;
    for read in 1..sorted.len() {
        if sorted[read] != sorted[write - 1] {
            sorted[write] = sorted[read];
            write += 1;
        }
    }
    write
}

enum SlotScratch {
    Inline([u32; INLINE_CAP]),
    Heap(Vec<u32>),
}

impl SlotScratch {
    #[inline]
    fn new(len: usize) -> Self {
        if len <= INLINE_CAP {
            Self::Inline([NONE; INLINE_CAP])
        } else {
            Self::Heap(vec![NONE; len])
        }
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [u32] {
        match self {
            Self::Inline(buf) => &mut buf[..len],
            Self::Heap(v) => &mut v[..len],
        }
    }
}

/// Bounded RAM cache over fixed-size expert slots with LRU eviction over
/// unpinned slots.
pub struct RamTier<S: SlotStore> {
    inner: Arc<TierInner<S>>,
}

impl<S: SlotStore> fmt::Debug for RamTier<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RamTier")
            .field("capacity", &self.inner.capacity)
            .field("stats", &self.stats())
            .finish()
    }
}

impl<S: SlotStore> RamTier<S> {
    /// Creates a new `RamTier` managing `slots` backing slots in `store`.
    ///
    /// Returns [`Error::Invalid`] if `slots < min_slots` or if `slots` exceeds
    /// the maximum indexable slot count (`u32::MAX - 1`).
    pub fn new(store: S, slots: usize, min_slots: usize) -> Result<Self> {
        if slots < min_slots {
            return Err(Error::Invalid(format!(
                "RamTier slots ({slots}) is smaller than min_slots ({min_slots})"
            )));
        }
        if slots >= NONE as usize {
            return Err(Error::Invalid(format!(
                "RamTier slots ({slots}) exceeds maximum supported capacity ({})",
                NONE as usize - 1
            )));
        }
        Ok(Self {
            inner: Arc::new(TierInner {
                store,
                capacity: slots,
                state: Mutex::new(CacheState::new(slots)),
                cv: Condvar::new(),
                load_ns: std::sync::atomic::AtomicU64::new(0),
            }),
        })
    }

    /// Acquires a [`Lease`] covering every key in `keys`, loading any missing
    /// experts via [`SlotStore::load`] without holding the cache lock.
    ///
    /// Duplicate keys in `keys` are deduplicated and loaded at most once.
    ///
    /// # Concurrency & Deadlock Contract
    /// - All slots required by a single `acquire` are reserved atomically
    ///   (all-or-nothing) while holding no slots during waits, so concurrent
    ///   `acquire` calls on different threads never deadlock with each other.
    /// - If another thread is currently loading one of `keys`, this call waits
    ///   without holding any slots. When that load succeeds, the waited key is
    ///   served as a cache hit; if it fails or panics, this call retries.
    /// - **FIFO fairness for capacity waits:** acquires that cannot fit right
    ///   away join a FIFO ticket queue so smaller concurrent acquires (both hits
    ///   and misses) queue behind them instead of starving large requests.
    ///   When no acquire is queued for capacity, uncontended acquires bypass
    ///   the queue with zero heap allocation. An acquire waiting solely on an
    ///   in-flight load (when enough capacity exists) does not enqueue, so
    ///   unrelated acquires can proceed concurrently.
    /// - Requesting more unique keys than the cache's total `slots` returns
    ///   [`Error::Invalid`] immediately instead of waiting.
    /// - **Re-entrancy restriction:** because queued capacity waiters block all
    ///   subsequent acquires until they are served, a thread that already holds
    ///   **any** [`Lease`] from this `RamTier` must not call `acquire` again
    ///   until it has dropped that [`Lease`]. Doing so can deadlock behind a
    ///   queued waiter that needs the slot held by the thread's first lease.
    pub fn acquire(&self, keys: &[ExpertKey]) -> Result<Lease> {
        if keys.is_empty() {
            return Ok(Lease {
                owner: None,
                entries: LeaseEntries::empty(),
            });
        }

        let unique = UniqueKeys::from_slice(keys);
        let ukeys = unique.as_slice();
        if ukeys.len() > self.inner.capacity {
            return Err(Error::Invalid(format!(
                "cannot acquire {} unique experts: RamTier capacity is {} slots",
                ukeys.len(),
                self.inner.capacity
            )));
        }

        let mut scratch = SlotScratch::new(ukeys.len());
        let slot_scratch = scratch.as_mut_slice(ukeys.len());
        let mut ticket_guard = TicketGuard {
            inner: &self.inner,
            ticket: None,
        };

        loop {
            let (pinned_hits, jobs, notify_after_unlock) = {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());

                // Fairness gate: when uncontended, `cap_queue.front()` is a single
                // `len == 0` check with zero allocation. If another waiter is ahead
                // of us, enqueue (once) and wait without holding any slots.
                if let Some(&front) = st.cap_queue.front() {
                    if ticket_guard.ticket != Some(front) {
                        if ticket_guard.ticket.is_none() {
                            let t = st.next_cap_ticket;
                            st.next_cap_ticket = t.wrapping_add(1);
                            st.cap_queue.push_back(t);
                            ticket_guard.ticket = Some(t);
                        }
                        st.waiters += 1;
                        let mut st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        st.waiters -= 1;
                        continue;
                    }
                }

                let mut has_loading = false;
                let mut unpinned_hits = 0usize;
                let mut absent_misses = 0usize;

                for (i, &k) in ukeys.iter().enumerate() {
                    match st.map.get(&k) {
                        Some(&Entry::Resident(slot)) => {
                            slot_scratch[i] = slot;
                            if st.slots[slot as usize].pin_count == 0 {
                                unpinned_hits += 1;
                            }
                        }
                        Some(&Entry::Loading(_)) => {
                            slot_scratch[i] = NONE;
                            has_loading = true;
                        }
                        None => {
                            slot_scratch[i] = NONE;
                            absent_misses += 1;
                        }
                    }
                }

                // All-hit fast path: pin directly without allocating or scanning.
                if !has_loading && absent_misses == 0 {
                    for &slot in slot_scratch.iter() {
                        st.pin_resident(slot);
                    }
                    st.stats.hits += ukeys.len() as u64;
                    let popped = if let Some(my_t) = ticket_guard.ticket.take() {
                        let front = st.cap_queue.pop_front();
                        debug_assert_eq!(front, Some(my_t));
                        true
                    } else {
                        false
                    };
                    let notify = popped && st.waiters > 0;
                    drop(st);
                    if notify {
                        self.inner.cv.notify_all();
                    }
                    return Ok(self.build_lease(ukeys, slot_scratch));
                }

                let reclaimable = st.free_list.len() + st.lru_len;
                let lacks_capacity = reclaimable < unpinned_hits + absent_misses;
                if lacks_capacity || has_loading {
                    // Only join the capacity queue when blocked on capacity (even if
                    // a key is also loading). If we already hold the front ticket,
                    // keep it across loading wakeups so new arrivals cannot starve us.
                    if lacks_capacity && ticket_guard.ticket.is_none() {
                        let t = st.next_cap_ticket;
                        st.next_cap_ticket = t.wrapping_add(1);
                        st.cap_queue.push_back(t);
                        ticket_guard.ticket = Some(t);
                    }
                    st.waiters += 1;
                    let mut st = self.inner.cv.wait(st).unwrap_or_else(|e| e.into_inner());
                    st.waiters -= 1;
                    continue;
                }

                let popped = if let Some(my_t) = ticket_guard.ticket.take() {
                    let front = st.cap_queue.pop_front();
                    debug_assert_eq!(front, Some(my_t));
                    true
                } else {
                    false
                };

                // Pin all hits first so none of them remain in the LRU list and
                // therefore none can be chosen as an eviction victim for misses.
                let mut pinned_hits = Vec::with_capacity(ukeys.len() - absent_misses);
                for &slot in slot_scratch.iter() {
                    if slot != NONE {
                        st.pin_resident(slot);
                        pinned_hits.push(slot);
                    }
                }

                let mut jobs = Vec::with_capacity(absent_misses);
                for (i, &k) in ukeys.iter().enumerate() {
                    if slot_scratch[i] == NONE {
                        let slot = st.alloc_slot_for_load(k);
                        slot_scratch[i] = slot;
                        jobs.push((k, slot as usize));
                    }
                }

                let notify = popped && st.waiters > 0;
                (pinned_hits, jobs, notify)
            };

            if notify_after_unlock {
                self.inner.cv.notify_all();
            }

            let mut guard = LoadGuard {
                inner: &self.inner,
                pinned_hits: &pinned_hits,
                loading_jobs: &jobs,
                committed: false,
            };

            let load_t0 = std::time::Instant::now();
            let load_result = self.inner.store.load(&jobs);
            self.inner.load_ns.fetch_add(
                load_t0.elapsed().as_nanos() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
            load_result?;

            let batch_bytes: u64 = jobs
                .iter()
                .map(|&(k, _)| self.inner.store.expert_bytes(k))
                .sum();

            let should_notify = {
                let mut st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                for &(k, slot_usize) in &jobs {
                    let slot = slot_usize as u32;
                    st.map.insert(k, Entry::Resident(slot));
                    let meta = &mut st.slots[slot_usize];
                    debug_assert_eq!(meta.key, Some(k));
                    debug_assert!(!meta.in_lru);
                    meta.pin_count = 1;
                }
                st.stats.hits += pinned_hits.len() as u64;
                st.stats.misses += jobs.len() as u64;
                st.stats.bytes_read += batch_bytes;
                guard.committed = true;
                st.waiters > 0
            };
            if should_notify {
                self.inner.cv.notify_all();
            }

            return Ok(self.build_lease(ukeys, slot_scratch));
        }
    }

    /// Returns `true` if `key` is currently resident in the cache.
    ///
    /// Returns `false` for keys that are absent or still being loaded.
    pub fn contains(&self, key: ExpertKey) -> bool {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        matches!(st.map.get(&key), Some(Entry::Resident(_)))
    }

    /// Cumulative wall time spent reading experts from the store, in nanoseconds.
    pub fn load_ns(&self) -> u64 {
        self.inner.load_ns.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Returns a snapshot of cumulative cache statistics.
    pub fn stats(&self) -> RamTierStats {
        let st = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        st.stats
    }

    #[inline]
    fn build_lease(&self, ukeys: &[ExpertKey], slots: &[u32]) -> Lease {
        let owner: Arc<dyn SlotReleaser> = Arc::clone(&self.inner) as Arc<dyn SlotReleaser>;
        // Construct `Lease` before invoking `store.slot_ptr` so a panic inside
        // `slot_ptr` still runs `Lease::drop` and unpins every slot.
        let mut lease = Lease {
            owner: Some(owner),
            entries: LeaseEntries::from_keys_and_slots(ukeys, slots),
        };
        for entry in lease.entries.as_mut_slice() {
            entry.ptr = self.inner.store.slot_ptr(entry.slot as usize);
        }
        lease
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Error, Result};
    use std::cell::UnsafeCell;
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier, Condvar, Mutex};
    use std::thread;
    use std::time::{Duration, Instant};

    const FAKE_SLOT_BYTES: usize = 64;

    type LoadHook = Arc<dyn Fn(&[(ExpertKey, usize)]) + Send + Sync>;

    /// Thread-safe fake backing store with disjoint slot buffers and programmable
    /// failures, panics, and synchronization hooks for concurrency tests.
    struct FakeStore {
        slots: usize,
        slot_bytes: usize,
        // `UnsafeCell` allows concurrent writes to disjoint slots during `load`
        // and concurrent reads from pinned slots without creating aliasing `&mut`.
        buf: Box<[UnsafeCell<u8>]>,
        load_calls: AtomicUsize,
        per_key_loads: Mutex<HashMap<ExpertKey, usize>>,
        fail_next: AtomicUsize,
        panic_next: AtomicBool,
        fail_on_key: Mutex<Option<ExpertKey>>,
        load_delay: Mutex<Option<Duration>>,
        on_load_enter: Mutex<Option<LoadHook>>,
    }

    // SAFETY: `RamTier` guarantees that `load` is only invoked for exclusively
    // reserved (`Loading`) slots and that no slot is read while being loaded or
    // written while pinned by any `Lease`. All other fields are synchronized.
    unsafe impl Send for FakeStore {}
    unsafe impl Sync for FakeStore {}

    impl FakeStore {
        fn new(slots: usize) -> Arc<Self> {
            Self::with_slot_bytes(slots, FAKE_SLOT_BYTES)
        }

        fn with_slot_bytes(slots: usize, slot_bytes: usize) -> Arc<Self> {
            let total = slots * slot_bytes;
            let mut vec = Vec::with_capacity(total);
            for _ in 0..total {
                vec.push(UnsafeCell::new(0));
            }
            Arc::new(Self {
                slots,
                slot_bytes,
                buf: vec.into_boxed_slice(),
                load_calls: AtomicUsize::new(0),
                per_key_loads: Mutex::new(HashMap::new()),
                fail_next: AtomicUsize::new(0),
                panic_next: AtomicBool::new(false),
                fail_on_key: Mutex::new(None),
                load_delay: Mutex::new(None),
                on_load_enter: Mutex::new(None),
            })
        }

        fn expected_bytes(key: ExpertKey, len: usize) -> Vec<u8> {
            let mut out = vec![0u8; len];
            let l = key.layer.to_le_bytes();
            let e = key.expert.to_le_bytes();
            for (i, b) in out.iter_mut().enumerate() {
                *b = match i % 4 {
                    0 => l[0],
                    1 => l[1],
                    2 => e[0],
                    _ => e[1] ^ ((i / 4) as u8),
                };
            }
            out
        }

        fn read_slot(ptr: *const u8, len: usize) -> Vec<u8> {
            // SAFETY: Caller holds a live `Lease` covering this slot, so the
            // backing memory is valid and immutable for `len` bytes.
            unsafe { std::slice::from_raw_parts(ptr, len).to_vec() }
        }

        fn load_calls(&self) -> usize {
            self.load_calls.load(Ordering::SeqCst)
        }

        fn loads_for(&self, key: ExpertKey) -> usize {
            *self
                .per_key_loads
                .lock()
                .unwrap()
                .get(&key)
                .unwrap_or(&0)
        }
    }

    impl SlotStore for Arc<FakeStore> {
        fn slot_ptr(&self, slot: usize) -> *mut u8 {
            assert!(
                slot < self.slots,
                "slot {slot} out of bounds ({})",
                self.slots
            );
            // SAFETY: `slot * self.slot_bytes` is within `self.buf`.
            unsafe { self.buf.as_ptr().add(slot * self.slot_bytes) as *mut u8 }
        }

        fn load(&self, jobs: &[(ExpertKey, usize)]) -> Result<()> {
            self.load_calls.fetch_add(1, Ordering::SeqCst);

            let hook = self.on_load_enter.lock().unwrap().clone();
            if let Some(hook) = hook {
                hook(jobs);
            }

            if let Some(delay) = *self.load_delay.lock().unwrap() {
                thread::sleep(delay);
            }

            if self.panic_next.swap(false, Ordering::SeqCst) {
                panic!("injected panic inside SlotStore::load");
            }

            let should_fail = self
                .fail_next
                .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |n| n.checked_sub(1))
                .is_ok();
            if should_fail {
                // Corrupt destination slots before failing to ensure failed
                // loads never expose partial/bad contents.
                for &(_, slot) in jobs {
                    let dst = self.slot_ptr(slot);
                    // SAFETY: `slot` is exclusively reserved for this load.
                    unsafe {
                        std::ptr::write_bytes(dst, 0xDE, self.slot_bytes);
                    }
                }
                return Err(Error::Backend("injected fake load failure".into()));
            }

            let fail_key = *self.fail_on_key.lock().unwrap();
            for &(key, slot) in jobs {
                if fail_key == Some(key) {
                    return Err(Error::Backend(format!("injected failure for {key:?}")));
                }
                let data = FakeStore::expected_bytes(key, self.slot_bytes);
                let dst = self.slot_ptr(slot);
                // SAFETY: `slot` is exclusively reserved for this load and
                // `data.len() == self.slot_bytes`.
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst, self.slot_bytes);
                }
            }

            let mut counts = self.per_key_loads.lock().unwrap();
            for &(key, _) in jobs {
                *counts.entry(key).or_insert(0) += 1;
            }
            Ok(())
        }

        fn expert_bytes(&self, _key: ExpertKey) -> u64 {
            self.slot_bytes as u64
        }
    }

    fn key(layer: u16, expert: u16) -> ExpertKey {
        ExpertKey { layer, expert }
    }

    fn wait_for_waiters<S: SlotStore>(tier: &RamTier<S>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if tier.inner.state.lock().unwrap().waiters >= expected {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for {expected} waiters"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    fn wait_for_cap_queue_len<S: SlotStore>(tier: &RamTier<S>, expected: usize) {
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            if tier.inner.state.lock().unwrap().cap_queue.len() >= expected {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for cap_queue len >= {expected}"
            );
            thread::sleep(Duration::from_millis(1));
        }
    }

    #[test]
    fn miss_then_hit() {
        let store = FakeStore::new(4);
        let tier = RamTier::new(Arc::clone(&store), 4, 1).unwrap();
        let k0 = key(0, 3);
        let k1 = key(1, 7);

        assert!(!tier.contains(k0));
        {
            let lease = tier.acquire(&[k0, k1]).unwrap();
            assert!(tier.contains(k0));
            assert!(tier.contains(k1));
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k0), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k0, FAKE_SLOT_BYTES)
            );
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k1), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k1, FAKE_SLOT_BYTES)
            );
        }
        assert_eq!(store.load_calls(), 1);
        assert_eq!(
            tier.stats(),
            RamTierStats {
                hits: 0,
                misses: 2,
                bytes_read: (2 * FAKE_SLOT_BYTES) as u64,
                evictions: 0,
            }
        );

        {
            let lease = tier.acquire(&[k0, k1]).unwrap();
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k0), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k0, FAKE_SLOT_BYTES)
            );
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k1), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k1, FAKE_SLOT_BYTES)
            );
        }
        assert_eq!(store.load_calls(), 1);
        assert_eq!(
            tier.stats(),
            RamTierStats {
                hits: 2,
                misses: 2,
                bytes_read: (2 * FAKE_SLOT_BYTES) as u64,
                evictions: 0,
            }
        );
    }

    #[test]
    fn duplicate_keys_load_once() {
        let store = FakeStore::new(2);
        let tier = RamTier::new(Arc::clone(&store), 2, 1).unwrap();
        let k = key(2, 5);

        let lease = tier.acquire(&[k, k, k]).unwrap();
        assert_eq!(store.load_calls(), 1);
        assert_eq!(store.loads_for(k), 1);
        assert_eq!(
            FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
        );
        assert_eq!(tier.stats().misses, 1);
        assert_eq!(tier.stats().hits, 0);
        drop(lease);

        let lease2 = tier.acquire(&[k, k]).unwrap();
        assert_eq!(store.load_calls(), 1);
        assert_eq!(
            FakeStore::read_slot(lease2.ptr(k), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
        );
        assert_eq!(tier.stats().hits, 1);
    }

    #[test]
    fn leased_slots_are_never_evicted() {
        let store = FakeStore::new(2);
        let tier = RamTier::new(Arc::clone(&store), 2, 1).unwrap();
        let k0 = key(0, 0);
        let k1 = key(0, 1);
        let k2 = key(0, 2);

        let pinned = tier.acquire(&[k0]).unwrap();
        let pinned_ptr = pinned.ptr(k0);

        let slot_for_k1 = {
            let l1 = tier.acquire(&[k1]).unwrap();
            let p = l1.ptr(k1);
            assert_ne!(p, pinned_ptr);
            p
        };

        let slot_for_k2 = {
            let l2 = tier.acquire(&[k2]).unwrap();
            let p = l2.ptr(k2);
            assert_eq!(p, slot_for_k1, "must reuse only the unpinned slot");
            assert_ne!(p, pinned_ptr);
            p
        };

        assert_eq!(slot_for_k2, slot_for_k1);
        assert!(tier.contains(k0));
        assert!(!tier.contains(k1));
        assert!(tier.contains(k2));
        assert_eq!(
            FakeStore::read_slot(pinned.ptr(k0), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k0, FAKE_SLOT_BYTES)
        );
        assert_eq!(tier.stats().evictions, 1);
    }

    #[test]
    fn too_small_is_refused() {
        let store = FakeStore::new(4);
        let err = match RamTier::new(store, 2, 4) {
            Ok(_) => panic!("expected Err when slots < min_slots"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("min_slots"),
            "error should name min_slots, got: {msg}"
        );
    }

    #[test]
    fn failed_load_leaves_no_entry() {
        let store = FakeStore::new(4);
        store.fail_next.store(1, Ordering::SeqCst);
        let tier = RamTier::new(Arc::clone(&store), 4, 1).unwrap();
        let k = key(3, 9);

        assert!(tier.acquire(&[k]).is_err());
        assert!(!tier.contains(k));
        assert_eq!(store.load_calls(), 1);
        assert_eq!(tier.stats().misses, 0);
        assert_eq!(tier.stats().bytes_read, 0);

        let lease = tier.acquire(&[k]).unwrap();
        assert!(tier.contains(k));
        assert_eq!(store.load_calls(), 2);
        assert_eq!(
            FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
        );
        assert_eq!(tier.stats().misses, 1);
        assert_eq!(tier.stats().bytes_read, FAKE_SLOT_BYTES as u64);
    }

    #[test]
    fn failed_batch_load_preserves_resident_and_clears_failed() {
        let store = FakeStore::new(3);
        let tier = RamTier::new(Arc::clone(&store), 3, 1).unwrap();
        let resident = key(0, 1);
        let bad_a = key(0, 2);
        let bad_b = key(0, 3);

        // Pre-populate `resident`.
        drop(tier.acquire(&[resident]).unwrap());
        assert!(tier.contains(resident));
        assert_eq!(store.loads_for(resident), 1);

        // Fail mid-batch on `bad_b` AFTER `bad_a`'s slot has already been written.
        *store.fail_on_key.lock().unwrap() = Some(bad_b);
        assert!(tier.acquire(&[resident, bad_a, bad_b]).is_err());
        *store.fail_on_key.lock().unwrap() = None;

        // `resident` stays valid and unpinned; neither failed key is resident.
        assert!(tier.contains(resident));
        assert!(!tier.contains(bad_a));
        assert!(!tier.contains(bad_b));

        // All 3 slots remain usable (none leaked): can acquire all 3 now, and
        // `resident` must NOT be reloaded.
        let lease = tier.acquire(&[resident, bad_a, bad_b]).unwrap();
        assert_eq!(store.loads_for(resident), 1);
        assert_eq!(store.loads_for(bad_a), 1);
        assert_eq!(store.loads_for(bad_b), 1);
        assert_eq!(
            FakeStore::read_slot(lease.ptr(resident), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(resident, FAKE_SLOT_BYTES)
        );
        assert_eq!(
            FakeStore::read_slot(lease.ptr(bad_a), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(bad_a, FAKE_SLOT_BYTES)
        );
        assert_eq!(
            FakeStore::read_slot(lease.ptr(bad_b), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(bad_b, FAKE_SLOT_BYTES)
        );
    }

    #[test]
    fn two_threads_same_key_load_once() {
        let store = FakeStore::new(4);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |_| {
                {
                    let mut g = entered.0.lock().unwrap();
                    *g = true;
                    entered.1.notify_all();
                }
                let mut r = release.0.lock().unwrap();
                while !*r {
                    r = release.1.wait(r).unwrap();
                }
            }));
        }

        let tier = Arc::new(RamTier::new(Arc::clone(&store), 4, 1).unwrap());
        let k = key(5, 11);

        let t1_tier = Arc::clone(&tier);
        let t1 = thread::spawn(move || {
            let lease = t1_tier.acquire(&[k]).unwrap();
            let bytes = FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES);
            (lease.ptr(k) as usize, bytes)
        });

        // Wait until t1 is inside `SlotStore::load`.
        {
            let mut g = entered.0.lock().unwrap();
            while !*g {
                g = entered.1.wait(g).unwrap();
            }
        }
        // Key being loaded must not report `contains == true`.
        assert!(!tier.contains(k));

        // Start t2 while t1 is loading the same key.
        let t2_tier = Arc::clone(&tier);
        let t2 = thread::spawn(move || {
            let lease = t2_tier.acquire(&[k]).unwrap();
            let bytes = FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES);
            (lease.ptr(k) as usize, bytes)
        });

        // Deterministically wait until t2 has entered `cv.wait` on `k`.
        wait_for_waiters(&tier, 1);
        {
            let mut r = release.0.lock().unwrap();
            *r = true;
            release.1.notify_all();
        }

        let (ptr1, bytes1) = t1.join().unwrap();
        let (ptr2, bytes2) = t2.join().unwrap();
        assert_eq!(ptr1, ptr2);
        assert_eq!(bytes1, FakeStore::expected_bytes(k, FAKE_SLOT_BYTES));
        assert_eq!(bytes2, FakeStore::expected_bytes(k, FAKE_SLOT_BYTES));
        assert_eq!(store.load_calls(), 1);
        assert_eq!(store.loads_for(k), 1);
        let stats = tier.stats();
        assert_eq!(stats.misses, 1);
        assert_eq!(stats.hits, 1);
    }

    #[test]
    fn waiter_retries_after_in_flight_load_fails() {
        let store = FakeStore::new(2);
        store.fail_next.store(1, Ordering::SeqCst);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let calls = AtomicUsize::new(0);
            *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |_| {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    {
                        let mut g = entered.0.lock().unwrap();
                        *g = true;
                        entered.1.notify_all();
                    }
                    let mut r = release.0.lock().unwrap();
                    while !*r {
                        r = release.1.wait(r).unwrap();
                    }
                }
            }));
        }

        let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
        let k = key(7, 2);

        let t1_tier = Arc::clone(&tier);
        let t1 = thread::spawn(move || t1_tier.acquire(&[k]).is_err());

        {
            let mut g = entered.0.lock().unwrap();
            while !*g {
                g = entered.1.wait(g).unwrap();
            }
        }

        let t2_tier = Arc::clone(&tier);
        let t2 = thread::spawn(move || {
            let lease = t2_tier.acquire(&[k]).unwrap();
            FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES)
        });

        wait_for_waiters(&tier, 1);
        {
            let mut r = release.0.lock().unwrap();
            *r = true;
            release.1.notify_all();
        }

        assert!(t1.join().unwrap(), "first loader should observe failure");
        let bytes = t2.join().unwrap();
        assert_eq!(bytes, FakeStore::expected_bytes(k, FAKE_SLOT_BYTES));
        assert_eq!(store.load_calls(), 2);
        assert!(tier.contains(k));
    }

    #[test]
    fn acquire_waits_for_lease_to_drop() {
        let store = FakeStore::new(2);
        let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());

        let lease = tier.acquire(&[key(0, 0), key(0, 1)]).unwrap();
        let acquired = Arc::new(AtomicBool::new(false));

        let t_tier = Arc::clone(&tier);
        let t_acq = Arc::clone(&acquired);
        let handle = thread::spawn(move || {
            let l2 = t_tier.acquire(&[key(0, 2)]).unwrap();
            t_acq.store(true, Ordering::SeqCst);
            FakeStore::read_slot(l2.ptr(key(0, 2)), FAKE_SLOT_BYTES)
        });

        wait_for_waiters(&tier, 1);
        assert!(
            !acquired.load(Ordering::SeqCst),
            "second acquire must wait while all slots are leased"
        );

        drop(lease);
        let bytes = handle.join().unwrap();
        assert!(acquired.load(Ordering::SeqCst));
        assert_eq!(bytes, FakeStore::expected_bytes(key(0, 2), FAKE_SLOT_BYTES));
    }

    #[test]
    fn concurrent_acquires_do_not_deadlock() {
        // Capacity 4; two threads repeatedly acquire disjoint batches of 3 keys
        // simultaneously. Taking slots one-by-one would deadlock at 2 + 2.
        let store = FakeStore::new(4);
        *store.load_delay.lock().unwrap() = Some(Duration::from_millis(1));
        let tier = Arc::new(RamTier::new(Arc::clone(&store), 4, 1).unwrap());
        let barrier = Arc::new(Barrier::new(2));

        let batch_a = [key(0, 0), key(0, 1), key(0, 2)];
        let batch_b = [key(1, 0), key(1, 1), key(1, 2)];

        let t1_tier = Arc::clone(&tier);
        let t1_bar = Arc::clone(&barrier);
        let t1 = thread::spawn(move || {
            for _ in 0..20 {
                t1_bar.wait();
                let lease = t1_tier.acquire(&batch_a).unwrap();
                for &k in &batch_a {
                    assert_eq!(
                        FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                        FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
                    );
                }
                thread::sleep(Duration::from_millis(1));
            }
        });

        let t2_tier = Arc::clone(&tier);
        let t2_bar = Arc::clone(&barrier);
        let t2 = thread::spawn(move || {
            for _ in 0..20 {
                t2_bar.wait();
                let lease = t2_tier.acquire(&batch_b).unwrap();
                for &k in &batch_b {
                    assert_eq!(
                        FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                        FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
                    );
                }
                thread::sleep(Duration::from_millis(1));
            }
        });

        t1.join().unwrap();
        t2.join().unwrap();
    }

    #[test]
    fn panic_in_load_cleans_up_keys_and_slots() {
        let store = FakeStore::new(2);
        let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
        let k0 = key(0, 0);
        let k1 = key(0, 1);

        // Pre-populate k0 so we also test unpinning hits on panic.
        drop(tier.acquire(&[k0]).unwrap());

        store.panic_next.store(true, Ordering::SeqCst);
        let t_tier = Arc::clone(&tier);
        let res = thread::spawn(move || {
            let _ = t_tier.acquire(&[k0, k1]);
        })
        .join();
        assert!(res.is_err(), "expected thread to panic inside load");

        // k1 must NOT stay marked as loading; k0 must still be resident and unpinned;
        // both slots must be available (no slot leak).
        assert!(tier.contains(k0));
        assert!(!tier.contains(k1));
        let lease = tier.acquire(&[key(1, 0), key(1, 1)]).unwrap();
        assert_eq!(
            FakeStore::read_slot(lease.ptr(key(1, 0)), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(key(1, 0), FAKE_SLOT_BYTES)
        );
        assert_eq!(
            FakeStore::read_slot(lease.ptr(key(1, 1)), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(key(1, 1), FAKE_SLOT_BYTES)
        );
        drop(lease);

        // k1 itself can now be acquired cleanly.
        let lease_k1 = tier.acquire(&[k1]).unwrap();
        assert_eq!(
            FakeStore::read_slot(lease_k1.ptr(k1), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k1, FAKE_SLOT_BYTES)
        );
    }

    #[test]
    fn more_unique_keys_than_slots_returns_error() {
        let store = FakeStore::new(2);
        let tier = RamTier::new(Arc::clone(&store), 2, 1).unwrap();

        // 3 unique keys > 2 slots: must return Err immediately, not wait.
        let err = tier.acquire(&[key(0, 0), key(0, 1), key(0, 2)]).unwrap_err();
        assert!(matches!(err, Error::Invalid(_)));

        // Duplicates collapsing to <= 2 unique keys must still succeed.
        let lease = tier
            .acquire(&[key(0, 0), key(0, 1), key(0, 0), key(0, 1)])
            .unwrap();
        assert_eq!(
            FakeStore::read_slot(lease.ptr(key(0, 0)), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(key(0, 0), FAKE_SLOT_BYTES)
        );
    }

    #[test]
    fn lru_evicts_least_recently_used_unpinned_slot() {
        let store = FakeStore::new(3);
        let tier = RamTier::new(Arc::clone(&store), 3, 1).unwrap();
        let a = key(0, 0);
        let b = key(0, 1);
        let c = key(0, 2);
        let d = key(0, 3);
        let e = key(0, 4);

        drop(tier.acquire(&[a]).unwrap());
        drop(tier.acquire(&[b]).unwrap());
        drop(tier.acquire(&[c]).unwrap());
        // Order (MRU -> LRU): [c, b, a]. Touch `a` -> [a, c, b].
        drop(tier.acquire(&[a]).unwrap());

        // Inserting `d` must evict `b` (the LRU entry).
        drop(tier.acquire(&[d]).unwrap());
        assert!(tier.contains(a));
        assert!(!tier.contains(b));
        assert!(tier.contains(c));
        assert!(tier.contains(d));

        // Now order is [d, a, c]. Pin `c` so it cannot be evicted; inserting `e`
        // must evict `a` (the LRU unpinned entry).
        let lease_c = tier.acquire(&[c]).unwrap();
        drop(tier.acquire(&[e]).unwrap());
        assert!(!tier.contains(a));
        assert!(tier.contains(c));
        assert!(tier.contains(d));
        assert!(tier.contains(e));
        drop(lease_c);
    }

    #[test]
    fn multithreaded_stress_checks_contents_under_lease() {
        let capacity = 6usize;
        let store = FakeStore::new(capacity);
        let tier = Arc::new(RamTier::new(Arc::clone(&store), capacity, 1).unwrap());
        let threads = 8usize;
        let iters = 300usize;

        thread::scope(|scope| {
            for tid in 0..threads {
                let tier = Arc::clone(&tier);
                scope.spawn(move || {
                    let mut rng = 0x9E37_79B9_7F4A_7C15u64
                        ^ (tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let mut next = || {
                        rng ^= rng << 13;
                        rng ^= rng >> 7;
                        rng ^= rng << 17;
                        rng
                    };
                    for _ in 0..iters {
                        let batch_len = (next() as usize % capacity) + 1;
                        let mut keys = Vec::with_capacity(batch_len);
                        for _ in 0..batch_len {
                            let layer = (next() % 3) as u16;
                            let expert = (next() % 8) as u16;
                            keys.push(key(layer, expert));
                        }
                        let lease = tier.acquire(&keys).unwrap();
                        // Verify every leased slot holds the exact expected bytes
                        // repeatedly while the lease is held.
                        for _ in 0..2 {
                            for &k in &keys {
                                assert_eq!(
                                    FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                                    FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
                                );
                            }
                            thread::yield_now();
                        }
                    }
                });
            }
        });

        // After all leases drop, we can acquire a full `capacity`-sized batch.
        let full: Vec<ExpertKey> = (0..capacity).map(|i| key(9, i as u16)).collect();
        let lease = tier.acquire(&full).unwrap();
        for &k in &full {
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
            );
        }
    }

    #[test]
    fn large_acquire_does_not_starve_under_continuous_small_acquires() {
        let capacity = 4usize;
        let store = FakeStore::new(capacity);
        let tier = Arc::new(RamTier::new(Arc::clone(&store), capacity, 1).unwrap());
        let stop = Arc::new(AtomicBool::new(false));
        let started = Arc::new(Barrier::new(5)); // 4 workers + main

        // Pre-populate one hot key so workers exercise both hit and miss paths.
        drop(tier.acquire(&[key(0, 0)]).unwrap());

        let mut workers = Vec::new();
        for wid in 0..4usize {
            let tier = Arc::clone(&tier);
            let stop = Arc::clone(&stop);
            let started = Arc::clone(&started);
            workers.push(thread::spawn(move || {
                started.wait();
                let mut step = wid;
                while !stop.load(Ordering::Relaxed) {
                    let k = if step % 2 == 0 {
                        key(0, 0) // hit path
                    } else {
                        key(0, 1 + (step % 5) as u16) // miss/eviction path
                    };
                    let lease = tier.acquire(&[k]).unwrap();
                    let _ = FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES);
                    thread::sleep(Duration::from_millis(2));
                    drop(lease);
                    step += 1;
                }
            }));
        }

        // Let workers get into steady state holding overlapping small leases.
        started.wait();
        thread::sleep(Duration::from_millis(5));

        let done = Arc::new((Mutex::new(false), Condvar::new()));
        let large_tier = Arc::clone(&tier);
        let large_done = Arc::clone(&done);
        let large_keys = [key(1, 0), key(1, 1), key(1, 2), key(1, 3)];
        let large_handle = thread::spawn(move || {
            let lease = large_tier.acquire(&large_keys).unwrap();
            for &k in &large_keys {
                assert_eq!(
                    FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                    FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
                );
            }
            drop(lease);
            let mut g = large_done.0.lock().unwrap();
            *g = true;
            large_done.1.notify_all();
        });

        let timeout = Duration::from_millis(400);
        let deadline = Instant::now() + timeout;
        let finished_in_time = {
            let mut g = done.0.lock().unwrap();
            while !*g {
                let rem = deadline.saturating_duration_since(Instant::now());
                if rem.is_zero() {
                    break;
                }
                let (ng, wait_res) = done.1.wait_timeout(g, rem).unwrap();
                g = ng;
                if wait_res.timed_out() {
                    break;
                }
            }
            *g
        };

        // Always stop and join workers before asserting so a failure never hangs.
        stop.store(true, Ordering::SeqCst);
        for w in workers {
            w.join().unwrap();
        }
        large_handle.join().unwrap();

        assert!(
            finished_in_time,
            "large acquire starved past {timeout:?} under continuous small acquires"
        );
    }

    #[test]
    fn loading_waiter_does_not_block_unrelated_acquires() {
        let store = FakeStore::new(4);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let k_loading = key(0, 0);
        let k_other = key(0, 1);

        {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |jobs| {
                if jobs.iter().any(|&(k, _)| k == k_loading) {
                    {
                        let mut g = entered.0.lock().unwrap();
                        *g = true;
                        entered.1.notify_all();
                    }
                    let mut r = release.0.lock().unwrap();
                    while !*r {
                        r = release.1.wait(r).unwrap();
                    }
                }
            }));
        }

        let tier = Arc::new(RamTier::new(Arc::clone(&store), 4, 1).unwrap());

        // t1 starts loading `k_loading` and pauses inside `load`.
        let t1_tier = Arc::clone(&tier);
        let t1 = thread::spawn(move || {
            let l = t1_tier.acquire(&[k_loading]).unwrap();
            FakeStore::read_slot(l.ptr(k_loading), FAKE_SLOT_BYTES)
        });
        {
            let mut g = entered.0.lock().unwrap();
            while !*g {
                g = entered.1.wait(g).unwrap();
            }
        }

        // t2 waits for `k_loading` (has enough capacity, blocked only on loading).
        let t2_tier = Arc::clone(&tier);
        let t2 = thread::spawn(move || {
            let l = t2_tier.acquire(&[k_loading]).unwrap();
            FakeStore::read_slot(l.ptr(k_loading), FAKE_SLOT_BYTES)
        });
        wait_for_waiters(&tier, 1);
        assert!(
            tier.inner.state.lock().unwrap().cap_queue.is_empty(),
            "loading-only waiter must not join cap_queue"
        );

        // t3 acquires an unrelated key while t1 is still inside `load` and t2 is waiting.
        let l3 = tier.acquire(&[k_other]).unwrap();
        assert_eq!(
            FakeStore::read_slot(l3.ptr(k_other), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(k_other, FAKE_SLOT_BYTES)
        );
        drop(l3);

        // Release t1 and verify both t1 and t2 complete cleanly.
        {
            let mut r = release.0.lock().unwrap();
            *r = true;
            release.1.notify_all();
        }
        assert_eq!(
            t1.join().unwrap(),
            FakeStore::expected_bytes(k_loading, FAKE_SLOT_BYTES)
        );
        assert_eq!(
            t2.join().unwrap(),
            FakeStore::expected_bytes(k_loading, FAKE_SLOT_BYTES)
        );
    }

    #[test]
    fn queued_waiters_unblock_after_front_load_error_panic_retry_and_drop() {
        // (A) Front queued waiter fails in `SlotStore::load` -> waiter behind it unblocks.
        {
            let store = FakeStore::new(2);
            let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
            let pin = tier.acquire(&[key(0, 0), key(0, 1)]).unwrap();

            let t_front = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || tier.acquire(&[key(1, 0), key(1, 1)]).is_err())
            };
            wait_for_cap_queue_len(&tier, 1);

            let t_behind = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let l = tier.acquire(&[key(2, 0)]).unwrap();
                    FakeStore::read_slot(l.ptr(key(2, 0)), FAKE_SLOT_BYTES)
                })
            };
            wait_for_cap_queue_len(&tier, 2);

            store.fail_next.store(1, Ordering::SeqCst);
            drop(pin);

            assert!(t_front.join().unwrap(), "front waiter must observe error");
            assert_eq!(
                t_behind.join().unwrap(),
                FakeStore::expected_bytes(key(2, 0), FAKE_SLOT_BYTES)
            );
            assert!(tier.inner.state.lock().unwrap().cap_queue.is_empty());
        }

        // (B) Front queued waiter panics in `SlotStore::load` -> waiter behind it unblocks.
        {
            let store = FakeStore::new(2);
            let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
            let pin = tier.acquire(&[key(0, 0), key(0, 1)]).unwrap();

            let t_front = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let _ = tier.acquire(&[key(3, 0), key(3, 1)]);
                })
            };
            wait_for_cap_queue_len(&tier, 1);

            let t_behind = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let l = tier.acquire(&[key(4, 0)]).unwrap();
                    FakeStore::read_slot(l.ptr(key(4, 0)), FAKE_SLOT_BYTES)
                })
            };
            wait_for_cap_queue_len(&tier, 2);

            store.panic_next.store(true, Ordering::SeqCst);
            drop(pin);

            assert!(t_front.join().is_err(), "front waiter must panic");
            assert_eq!(
                t_behind.join().unwrap(),
                FakeStore::expected_bytes(key(4, 0), FAKE_SLOT_BYTES)
            );
            assert!(tier.inner.state.lock().unwrap().cap_queue.is_empty());
        }

        // (C) Front queued waiter waits on an in-flight load that fails, retries and
        // succeeds -> waiter behind it unblocks and succeeds.
        {
            let store = FakeStore::new(2);
            store.fail_next.store(1, Ordering::SeqCst);
            let entered = Arc::new((Mutex::new(false), Condvar::new()));
            let release = Arc::new((Mutex::new(false), Condvar::new()));
            {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                let calls = AtomicUsize::new(0);
                *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |_| {
                    if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        {
                            let mut g = entered.0.lock().unwrap();
                            *g = true;
                            entered.1.notify_all();
                        }
                        let mut r = release.0.lock().unwrap();
                        while !*r {
                            r = release.1.wait(r).unwrap();
                        }
                    }
                }));
            }

            let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
            let t_loader = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || tier.acquire(&[key(5, 0), key(5, 1)]).is_err())
            };
            {
                let mut g = entered.0.lock().unwrap();
                while !*g {
                    g = entered.1.wait(g).unwrap();
                }
            }

            // `t_front` wants `key(5, 0)` (Loading) + `key(6, 0)` (Absent, 0 slots free):
            // lacks capacity so joins `cap_queue` at front.
            let t_front = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let l = tier.acquire(&[key(5, 0), key(6, 0)]).unwrap();
                    (
                        FakeStore::read_slot(l.ptr(key(5, 0)), FAKE_SLOT_BYTES),
                        FakeStore::read_slot(l.ptr(key(6, 0)), FAKE_SLOT_BYTES),
                    )
                })
            };
            wait_for_cap_queue_len(&tier, 1);

            let t_behind = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let l = tier.acquire(&[key(7, 0)]).unwrap();
                    FakeStore::read_slot(l.ptr(key(7, 0)), FAKE_SLOT_BYTES)
                })
            };
            wait_for_cap_queue_len(&tier, 2);

            {
                let mut r = release.0.lock().unwrap();
                *r = true;
                release.1.notify_all();
            }

            assert!(t_loader.join().unwrap(), "initial loader must fail");
            let (b5, b6) = t_front.join().unwrap();
            assert_eq!(b5, FakeStore::expected_bytes(key(5, 0), FAKE_SLOT_BYTES));
            assert_eq!(b6, FakeStore::expected_bytes(key(6, 0), FAKE_SLOT_BYTES));
            assert_eq!(
                t_behind.join().unwrap(),
                FakeStore::expected_bytes(key(7, 0), FAKE_SLOT_BYTES)
            );
            assert!(tier.inner.state.lock().unwrap().cap_queue.is_empty());
        }

        // (D) Dropping a `TicketGuard` directly removes the front ticket and unblocks
        // any waiter queued behind it.
        {
            let store = FakeStore::new(2);
            let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
            let ticket_guard = {
                let mut st = tier.inner.state.lock().unwrap();
                let t = st.next_cap_ticket;
                st.next_cap_ticket = t.wrapping_add(1);
                st.cap_queue.push_back(t);
                TicketGuard {
                    inner: &tier.inner,
                    ticket: Some(t),
                }
            };

            let t_behind = {
                let tier = Arc::clone(&tier);
                thread::spawn(move || {
                    let l = tier.acquire(&[key(8, 0)]).unwrap();
                    FakeStore::read_slot(l.ptr(key(8, 0)), FAKE_SLOT_BYTES)
                })
            };
            wait_for_cap_queue_len(&tier, 2);

            drop(ticket_guard);
            assert_eq!(
                t_behind.join().unwrap(),
                FakeStore::expected_bytes(key(8, 0), FAKE_SLOT_BYTES)
            );
            assert!(tier.inner.state.lock().unwrap().cap_queue.is_empty());
        }
    }

    #[test]
    fn lease_outlives_ram_tier_and_is_send_sync() {
        fn assert_send_sync<T: Send + Sync + 'static>() {}
        assert_send_sync::<Lease>();
        assert_send_sync::<RamTier<Arc<FakeStore>>>();

        let store = FakeStore::new(2);
        let tier = RamTier::new(Arc::clone(&store), 2, 1).unwrap();
        let k = key(4, 4);
        let lease = tier.acquire(&[k]).unwrap();
        drop(tier);

        let lease = Arc::new(lease);
        let l_clone = Arc::clone(&lease);
        let bytes = thread::spawn(move || FakeStore::read_slot(l_clone.ptr(k), FAKE_SLOT_BYTES))
            .join()
            .unwrap();
        assert_eq!(bytes, FakeStore::expected_bytes(k, FAKE_SLOT_BYTES));
    }

    #[test]
    fn disjoint_loads_run_concurrently_without_holding_lock() {
        // Two threads loading disjoint keys meet at a Barrier inside `SlotStore::load`.
        // This can only complete if the cache lock is NOT held during `load`.
        let store = FakeStore::new(4);
        let barrier = Arc::new(Barrier::new(2));
        {
            let barrier = Arc::clone(&barrier);
            *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |_| {
                barrier.wait();
            }));
        }
        let tier = Arc::new(RamTier::new(Arc::clone(&store), 4, 1).unwrap());

        let t1_tier = Arc::clone(&tier);
        let t1 = thread::spawn(move || {
            let l = t1_tier.acquire(&[key(0, 1)]).unwrap();
            FakeStore::read_slot(l.ptr(key(0, 1)), FAKE_SLOT_BYTES)
        });

        let t2_tier = Arc::clone(&tier);
        let t2 = thread::spawn(move || {
            let l = t2_tier.acquire(&[key(0, 2)]).unwrap();
            FakeStore::read_slot(l.ptr(key(0, 2)), FAKE_SLOT_BYTES)
        });

        assert_eq!(t1.join().unwrap(), FakeStore::expected_bytes(key(0, 1), FAKE_SLOT_BYTES));
        assert_eq!(t2.join().unwrap(), FakeStore::expected_bytes(key(0, 2), FAKE_SLOT_BYTES));
        assert_eq!(store.load_calls(), 2);
    }

    #[test]
    fn concurrent_waiter_recovers_after_loader_panics() {
        let store = FakeStore::new(2);
        store.panic_next.store(true, Ordering::SeqCst);
        let entered = Arc::new((Mutex::new(false), Condvar::new()));
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            let calls = AtomicUsize::new(0);
            *store.on_load_enter.lock().unwrap() = Some(Arc::new(move |_| {
                if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                    {
                        let mut g = entered.0.lock().unwrap();
                        *g = true;
                        entered.1.notify_all();
                    }
                    let mut r = release.0.lock().unwrap();
                    while !*r {
                        r = release.1.wait(r).unwrap();
                    }
                }
            }));
        }

        let tier = Arc::new(RamTier::new(Arc::clone(&store), 2, 1).unwrap());
        let k = key(8, 3);

        let t1_tier = Arc::clone(&tier);
        let t1 = thread::spawn(move || {
            let _ = t1_tier.acquire(&[k]);
        });

        {
            let mut g = entered.0.lock().unwrap();
            while !*g {
                g = entered.1.wait(g).unwrap();
            }
        }

        let t2_tier = Arc::clone(&tier);
        let t2 = thread::spawn(move || {
            let l = t2_tier.acquire(&[k]).unwrap();
            FakeStore::read_slot(l.ptr(k), FAKE_SLOT_BYTES)
        });

        wait_for_waiters(&tier, 1);
        {
            let mut r = release.0.lock().unwrap();
            *r = true;
            release.1.notify_all();
        }

        assert!(t1.join().is_err(), "first thread must panic");
        let bytes = t2.join().unwrap();
        assert_eq!(bytes, FakeStore::expected_bytes(k, FAKE_SLOT_BYTES));
        assert!(tier.contains(k));
        assert_eq!(store.load_calls(), 2);
    }

    #[test]
    fn heap_path_above_inline_cap_and_empty_acquire() {
        let count = INLINE_CAP + 16;
        let store = FakeStore::new(count);
        let tier = RamTier::new(Arc::clone(&store), count, 1).unwrap();

        // Empty acquire works without touching the store.
        let empty = tier.acquire(&[]).unwrap();
        drop(empty);
        assert_eq!(store.load_calls(), 0);

        // Unsorted batch with duplicates exceeding INLINE_CAP exercises heap paths.
        let mut keys: Vec<ExpertKey> = (0..count).rev().map(|i| key(1, i as u16)).collect();
        keys.push(key(1, 0));
        keys.push(key(1, (count - 1) as u16));

        let lease = tier.acquire(&keys).unwrap();
        for i in 0..count {
            let k = key(1, i as u16);
            assert_eq!(
                FakeStore::read_slot(lease.ptr(k), FAKE_SLOT_BYTES),
                FakeStore::expected_bytes(k, FAKE_SLOT_BYTES)
            );
        }
        assert_eq!(tier.stats().misses, count as u64);
        assert_eq!(tier.stats().bytes_read, (count * FAKE_SLOT_BYTES) as u64);
        drop(lease);

        // All-hit on > INLINE_CAP keys.
        let lease2 = tier.acquire(&keys).unwrap();
        assert_eq!(
            FakeStore::read_slot(lease2.ptr(key(1, 5)), FAKE_SLOT_BYTES),
            FakeStore::expected_bytes(key(1, 5), FAKE_SLOT_BYTES)
        );
        assert_eq!(tier.stats().hits, count as u64);
        assert_eq!(store.load_calls(), 1);
    }

    #[test]
    fn per_key_expert_bytes_accumulates_in_stats() {
        struct VariableSizeStore {
            inner: Arc<FakeStore>,
        }
        impl SlotStore for VariableSizeStore {
            fn slot_ptr(&self, slot: usize) -> *mut u8 {
                self.inner.slot_ptr(slot)
            }
            fn load(&self, jobs: &[(ExpertKey, usize)]) -> Result<()> {
                self.inner.load(jobs)
            }
            fn expert_bytes(&self, key: ExpertKey) -> u64 {
                1000 + (key.layer as u64) * 100 + (key.expert as u64)
            }
        }

        let store = VariableSizeStore {
            inner: FakeStore::new(4),
        };
        let tier = RamTier::new(store, 4, 1).unwrap();
        let k0 = key(0, 5); // 1005 bytes
        let k1 = key(2, 7); // 1207 bytes
        drop(tier.acquire(&[k0, k1]).unwrap());
        assert_eq!(tier.stats().bytes_read, 1005 + 1207);
        // Hits do not add to bytes_read.
        drop(tier.acquire(&[k0, k1]).unwrap());
        assert_eq!(tier.stats().bytes_read, 1005 + 1207);
    }

    #[test]
    #[should_panic(expected = "is not covered by this Lease")]
    fn lease_ptr_panics_for_unleased_key() {
        let store = FakeStore::new(2);
        let tier = RamTier::new(Arc::clone(&store), 2, 1).unwrap();
        let lease = tier.acquire(&[key(0, 0)]).unwrap();
        let _ = lease.ptr(key(0, 1));
    }

    #[test]
    #[ignore = "micro-benchmark for all-hit acquire latency (8,000 slots, 32 keys)"]
    fn bench_all_hit_8000_slots_32_keys() {
        const SLOTS: usize = 8_000;
        const KEYS: usize = 32;
        const BATCHES: usize = SLOTS / KEYS; // 250 distinct 32-key batches covering all 8,000 slots
        const WARMUP: usize = 2_000;
        const ITERS: usize = 50_000;

        let store = FakeStore::with_slot_bytes(SLOTS, 16);
        let tier = RamTier::new(Arc::clone(&store), SLOTS, 1).unwrap();

        // Populate all 8,000 slots so the hash table and LRU list are at full size.
        let mut all_keys = Vec::with_capacity(SLOTS);
        for id in 0..SLOTS {
            all_keys.push(key((id / 256) as u16, (id % 256) as u16));
        }
        for chunk in all_keys.chunks(KEYS) {
            drop(tier.acquire(chunk).unwrap());
        }

        // Build 250 unsorted 32-key probes spread across all 8,000 slots (realistic
        // decode pattern: each layer selects 32 experts in router-weight order).
        let mut probes: Vec<Vec<ExpertKey>> = Vec::with_capacity(BATCHES);
        for b in 0..BATCHES {
            let mut p = Vec::with_capacity(KEYS);
            for j in 0..KEYS {
                let id = (b * 97 + j * 251 + 13) % SLOTS;
                p.push(all_keys[id]);
            }
            probes.push(p);
        }

        for i in 0..WARMUP {
            let probe = &probes[i % BATCHES];
            let lease = tier.acquire(probe).unwrap();
            std::hint::black_box(lease.ptr(probe[0]));
        }

        // Measure realistic unsorted cycling across all 8,000 slots.
        let start = Instant::now();
        let mut sink = 0usize;
        for i in 0..ITERS {
            let probe = &probes[i % BATCHES];
            let lease = tier.acquire(probe).unwrap();
            for &k in probe {
                sink = sink.wrapping_add(lease.ptr(k) as usize);
            }
        }
        let elapsed_unsorted = start.elapsed();
        let ns_unsorted = elapsed_unsorted.as_nanos() as f64 / ITERS as f64;

        // Also measure pre-sorted probes cycling across all 8,000 slots.
        let mut sorted_probes = probes.clone();
        for p in &mut sorted_probes {
            p.sort_unstable();
            p.dedup();
        }
        let start_sorted = Instant::now();
        for i in 0..ITERS {
            let probe = &sorted_probes[i % BATCHES];
            let lease = tier.acquire(probe).unwrap();
            for &k in probe {
                sink = sink.wrapping_add(lease.ptr(k) as usize);
            }
        }
        let elapsed_sorted = start_sorted.elapsed();
        let ns_sorted = elapsed_sorted.as_nanos() as f64 / ITERS as f64;

        std::hint::black_box(sink);
        eprintln!(
            "expert_ram all-hit bench ({SLOTS} slots, {KEYS} keys, {ITERS} iters across {BATCHES} batches):\n  unsorted: {ns_unsorted:.1} ns/acquire ({:.3} us/acquire, total {:.2} ms)\n  sorted:   {ns_sorted:.1} ns/acquire ({:.3} us/acquire, total {:.2} ms)",
            ns_unsorted / 1e3,
            elapsed_unsorted.as_secs_f64() * 1e3,
            ns_sorted / 1e3,
            elapsed_sorted.as_secs_f64() * 1e3,
        );
        assert_eq!(tier.stats().misses, SLOTS as u64);
    }
}
