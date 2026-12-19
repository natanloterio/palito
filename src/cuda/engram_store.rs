//! Tiered `EngramBackingStore`: bounded 4-way set-associative row-level L1 cache + batched `io_uring` L3 NVMe streaming.
//!
//! Keeps host RSS strictly bounded by `l1_budget_bytes` (e.g. 4–8 GiB) while streaming
//! 110+ GB Engram tables directly into `PinnedHostStaging` buffers in a single batched
//! `io_uring_enter` submission per cold-miss storm.

use crate::{Error, Result};
use std::{
    fs::File,
    path::Path,
};

const L1_WAYS: usize = 4;

/// Telemetry returned by [`EngramBackingStore::gather_rows`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngramGatherStats {
    /// Number of requested rows satisfied directly from the row-level L1 cache.
    pub l1_hits: usize,
    /// Number of requested rows that missed L1 and were read from the backing file (L3).
    pub l3_misses: usize,
    /// Number of batched `io_uring_enter` submissions issued for this gather.
    pub io_uring_submits: usize,
    /// Number of rows read via the `pread` fallback path (non-Linux or `io_uring` unavailable).
    pub fallback_preads: usize,
    /// Number of short-read retries required to complete partial reads.
    pub short_read_retries: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CacheTag {
    bucket_id: u64,
    head_idx: u16,
    valid: u8,
    /// Exact 4-way LRU recency rank: `0` = MRU, `3` = LRU.
    rank: u8,
    _pad: u32,
}

const _: () = assert!(std::mem::size_of::<CacheTag>() == 16);

/// Storage format of rows in [`EngramBackingStore`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramRowFormat {
    /// Uncompressed FP16 (`u16`) rows (`row_bytes = row_elems * 2`).
    Fp16,
    /// GGML `IQ4_NL` (type 20) packed rows: 32 `f32` elements per 18-byte block
    /// (`row_bytes = (row_dim / 32) * 18`, e.g. `144` bytes for `row_dim = 256`).
    Iq4Nl { row_dim: usize },
}

/// 4-way set-associative open-addressed L1 row cache keyed by `(head_idx: u16, bucket_id: u64)`.
///
/// Memory footprint is strictly bounded by `l1_budget_bytes` (`tags + row_data <= l1_budget_bytes`).
struct RowL1Cache {
    row_bytes: usize,
    num_sets: usize,
    set_mask: usize,
    tags: Vec<CacheTag>,
    /// Flat row payload `[num_sets * L1_WAYS, row_bytes]` stored as raw little-endian bytes
    /// (FP16 `u16` bytes for [`EngramRowFormat::Fp16`] or packed `IQ4_NL` blocks for
    /// [`EngramRowFormat::Iq4Nl`]).
    data: Vec<u8>,
    allocated_bytes: usize,
}

impl RowL1Cache {
    fn new(row_bytes: usize, l1_budget_bytes: usize) -> Self {
        let bytes_per_slot = row_bytes + std::mem::size_of::<CacheTag>();
        let bytes_per_set = L1_WAYS.saturating_mul(bytes_per_slot);
        let max_sets = if bytes_per_set == 0 {
            0
        } else {
            l1_budget_bytes / bytes_per_set
        };
        let num_sets = if max_sets == 0 {
            0
        } else {
            // Largest power of two <= max_sets for fast bitmask open-addressed indexing.
            1usize << (usize::BITS - 1 - max_sets.leading_zeros())
        };
        let total_slots = num_sets * L1_WAYS;
        let tags = vec![CacheTag::default(); total_slots];
        let data = vec![0u8; total_slots * row_bytes];
        let allocated_bytes = total_slots * bytes_per_slot;
        debug_assert!(allocated_bytes <= l1_budget_bytes);

        Self {
            row_bytes,
            num_sets,
            set_mask: num_sets.saturating_sub(1),
            tags,
            data,
            allocated_bytes,
        }
    }

    #[inline]
    fn is_enabled(&self) -> bool {
        self.num_sets > 0
    }

    #[inline]
    fn allocated_bytes(&self) -> usize {
        self.allocated_bytes
    }

    #[inline]
    fn capacity_rows(&self) -> usize {
        self.num_sets * L1_WAYS
    }

    fn clear(&mut self) {
        for tag in &mut self.tags {
            tag.valid = 0;
            tag.rank = 0;
        }
    }

    /// Odd-multiplier Fibonacci hash: bijective mod `2^k` on `bucket_id` for fixed `head_idx`,
    /// eliminating accidental conflict evictions on sequential or strided bucket accesses.
    #[inline]
    fn set_index(&self, head_idx: u16, bucket_id: u64) -> usize {
        const C1: u64 = 0x9E37_79B9_7F4A_7C15;
        const C2: u64 = 0xBF58_476D_1CE4_E5B9;
        let h = bucket_id
            .wrapping_mul(C1)
            ^ (head_idx as u64).wrapping_mul(C2);
        (h as usize) & self.set_mask
    }

    #[inline]
    fn touch_way(&mut self, base: usize, hit_way: usize) {
        let old_rank = self.tags[base + hit_way].rank;
        if old_rank == 0 {
            return;
        }
        for w in 0..L1_WAYS {
            let tag = &mut self.tags[base + w];
            if tag.valid != 0 && tag.rank < old_rank {
                tag.rank += 1;
            }
        }
        self.tags[base + hit_way].rank = 0;
    }

    /// Probes L1 for `(head_idx, bucket_id)`. On hit, copies raw row bytes into `dst` and updates 4-way LRU.
    #[inline]
    fn lookup_into_bytes(&mut self, head_idx: u16, bucket_id: u64, dst: &mut [u8]) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let set_idx = self.set_index(head_idx, bucket_id);
        let base = set_idx * L1_WAYS;
        for w in 0..L1_WAYS {
            let tag = self.tags[base + w];
            if tag.valid != 0 && tag.head_idx == head_idx && tag.bucket_id == bucket_id {
                let slot = base + w;
                let start = slot * self.row_bytes;
                dst.copy_from_slice(&self.data[start..start + self.row_bytes]);
                self.touch_way(base, w);
                return true;
            }
        }
        false
    }

    /// Inserts or updates `(head_idx, bucket_id)` with raw row bytes `src` using exact 4-way LRU replacement.
    #[inline]
    fn insert_bytes(&mut self, head_idx: u16, bucket_id: u64, src: &[u8]) {
        if !self.is_enabled() {
            return;
        }
        let set_idx = self.set_index(head_idx, bucket_id);
        let base = set_idx * L1_WAYS;

        // 1. Check for existing entry (e.g. duplicate keys in the same miss batch).
        for w in 0..L1_WAYS {
            let tag = self.tags[base + w];
            if tag.valid != 0 && tag.head_idx == head_idx && tag.bucket_id == bucket_id {
                let slot = base + w;
                let start = slot * self.row_bytes;
                self.data[start..start + self.row_bytes].copy_from_slice(src);
                self.touch_way(base, w);
                return;
            }
        }

        // 2. Pick an empty way if available, else the LRU way (highest rank).
        let mut victim_way = 0usize;
        let mut found_empty = false;
        let mut max_rank = 0u8;
        for w in 0..L1_WAYS {
            let tag = self.tags[base + w];
            if tag.valid == 0 {
                victim_way = w;
                found_empty = true;
                break;
            }
            if tag.rank >= max_rank {
                max_rank = tag.rank;
                victim_way = w;
            }
        }

        // Age all other valid ways before installing the new MRU entry at rank 0.
        for w in 0..L1_WAYS {
            if w != victim_way {
                let tag = &mut self.tags[base + w];
                if tag.valid != 0 && (found_empty || tag.rank < max_rank) {
                    tag.rank = tag.rank.saturating_add(1);
                }
            }
        }

        let slot = base + victim_way;
        self.tags[slot] = CacheTag {
            bucket_id,
            head_idx,
            valid: 1,
            rank: 0,
            _pad: 0,
        };
        let start = slot * self.row_bytes;
        self.data[start..start + self.row_bytes].copy_from_slice(src);
    }
}

/// Pending L3 read request for a single missed row.
struct MissOp {
    req_idx: usize,
    head_idx: u16,
    bucket_id: u64,
    file_off: u64,
    buf_ptr: *mut u8,
    total_len: usize,
    done: usize,
}

#[cfg(all(
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
mod linux_uring {
    use super::MissOp;
    use crate::{Error, Result};
    use std::{
        ffi::c_void,
        ptr,
        sync::atomic::{AtomicU32, Ordering},
    };

    const SYS_IO_URING_SETUP: i64 = 425;
    const SYS_IO_URING_ENTER: i64 = 426;

    const IORING_OP_READ: u8 = 22;
    const IORING_ENTER_GETEVENTS: u32 = 1 << 0;
    const IORING_FEAT_SINGLE_MMAP: u32 = 1 << 0;

    const IORING_OFF_SQ_RING: i64 = 0;
    const IORING_OFF_CQ_RING: i64 = 0x0800_0000;
    const IORING_OFF_SQES: i64 = 0x1000_0000;

    const PROT_READ: i32 = 0x1;
    const PROT_WRITE: i32 = 0x2;
    const MAP_SHARED: i32 = 0x01;
    const MAP_POPULATE: i32 = 0x08000;
    const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

    const EINTR: i32 = 4;
    const EAGAIN: i32 = 11;
    const EBUSY: i32 = 16;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoSqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        flags: u32,
        dropped: u32,
        array: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoCqringOffsets {
        head: u32,
        tail: u32,
        ring_mask: u32,
        ring_entries: u32,
        overflow: u32,
        cqes: u32,
        flags: u32,
        resv1: u32,
        user_addr: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringParams {
        sq_entries: u32,
        cq_entries: u32,
        flags: u32,
        sq_thread_cpu: u32,
        sq_thread_idle: u32,
        features: u32,
        wq_fd: u32,
        resv: [u32; 3],
        sq_off: IoSqringOffsets,
        cq_off: IoCqringOffsets,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringSqe {
        opcode: u8,
        flags: u8,
        ioprio: u16,
        fd: i32,
        off: u64,
        addr: u64,
        len: u32,
        rw_flags: u32,
        user_data: u64,
        buf_index: u16,
        personality: u16,
        splice_fd_in: i32,
        pad2: [u64; 2],
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct IoUringCqe {
        user_data: u64,
        res: i32,
        flags: u32,
    }

    const _: () = assert!(std::mem::size_of::<IoUringSqe>() == 64);
    const _: () = assert!(std::mem::size_of::<IoUringCqe>() == 16);

    unsafe extern "C" {
        fn syscall(number: i64, ...) -> i64;
        fn mmap(
            addr: *mut c_void,
            length: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, length: usize) -> i32;
        fn close(fd: i32) -> i32;
    }

    pub(super) struct IoUringBatcher {
        ring_fd: i32,
        sq_ptr: *mut u8,
        sq_ring_size: usize,
        cq_ptr: *mut u8,
        cq_ring_size: usize,
        single_mmap: bool,
        sqes_ptr: *mut IoUringSqe,
        sqes_size: usize,
        sq_entries: u32,
        sq_head_off: usize,
        sq_tail_off: usize,
        sq_mask: u32,
        sq_array_off: usize,
        cq_head_off: usize,
        cq_tail_off: usize,
        cq_mask: u32,
        cq_cqes_off: usize,
        desynced: bool,
    }

    // SAFETY: `IoUringBatcher` owns its ring file descriptor and private mmap mappings;
    // all operations require `&mut self`, so no concurrent unsynchronized ring access occurs.
    unsafe impl Send for IoUringBatcher {}

    impl IoUringBatcher {
        /// Attempts to initialize an `io_uring` instance with `entries` SQ slots.
        /// Returns `None` if `io_uring` is disabled or unsupported in this kernel/sandbox.
        pub(super) fn try_new(entries: u32) -> Option<Self> {
            let mut params = IoUringParams::default();
            // SAFETY: `params` is a valid zero-initialized `io_uring_params` struct.
            let fd = unsafe {
                syscall(
                    SYS_IO_URING_SETUP,
                    entries as u64,
                    (&mut params as *mut IoUringParams) as u64,
                )
            };
            if fd < 0 {
                return None;
            }
            let ring_fd = fd as i32;

            let sq_ring_size = params.sq_off.array as usize
                + (params.sq_entries as usize) * std::mem::size_of::<u32>();
            let cq_ring_size = params.cq_off.cqes as usize
                + (params.cq_entries as usize) * std::mem::size_of::<IoUringCqe>();
            let single_mmap = (params.features & IORING_FEAT_SINGLE_MMAP) != 0;
            let sq_map_size = if single_mmap {
                sq_ring_size.max(cq_ring_size)
            } else {
                sq_ring_size
            };

            let sq_raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    sq_map_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQ_RING,
                )
            };
            if sq_raw == MAP_FAILED {
                unsafe {
                    close(ring_fd);
                }
                return None;
            }

            let cq_raw = if single_mmap {
                sq_raw
            } else {
                let raw = unsafe {
                    mmap(
                        ptr::null_mut(),
                        cq_ring_size,
                        PROT_READ | PROT_WRITE,
                        MAP_SHARED | MAP_POPULATE,
                        ring_fd,
                        IORING_OFF_CQ_RING,
                    )
                };
                if raw == MAP_FAILED {
                    unsafe {
                        munmap(sq_raw, sq_map_size);
                        close(ring_fd);
                    }
                    return None;
                }
                raw
            };

            let sqes_size = (params.sq_entries as usize) * std::mem::size_of::<IoUringSqe>();
            let sqes_raw = unsafe {
                mmap(
                    ptr::null_mut(),
                    sqes_size,
                    PROT_READ | PROT_WRITE,
                    MAP_SHARED | MAP_POPULATE,
                    ring_fd,
                    IORING_OFF_SQES,
                )
            };
            if sqes_raw == MAP_FAILED {
                unsafe {
                    if !single_mmap {
                        munmap(cq_raw, cq_ring_size);
                    }
                    munmap(sq_raw, sq_map_size);
                    close(ring_fd);
                }
                return None;
            }

            let sq_mask = unsafe {
                *(sq_raw.cast::<u8>().add(params.sq_off.ring_mask as usize) as *const u32)
            };
            let cq_mask = unsafe {
                *(cq_raw.cast::<u8>().add(params.cq_off.ring_mask as usize) as *const u32)
            };

            Some(Self {
                ring_fd,
                sq_ptr: sq_raw.cast::<u8>(),
                sq_ring_size: sq_map_size,
                cq_ptr: cq_raw.cast::<u8>(),
                cq_ring_size,
                single_mmap,
                sqes_ptr: sqes_raw.cast::<IoUringSqe>(),
                sqes_size,
                sq_entries: params.sq_entries,
                sq_head_off: params.sq_off.head as usize,
                sq_tail_off: params.sq_off.tail as usize,
                sq_mask,
                sq_array_off: params.sq_off.array as usize,
                cq_head_off: params.cq_off.head as usize,
                cq_tail_off: params.cq_off.tail as usize,
                cq_mask,
                cq_cqes_off: params.cq_off.cqes as usize,
                desynced: false,
            })
        }

        #[inline]
        pub(super) fn is_desynced(&self) -> bool {
            self.desynced
        }

        /// Submits all missed reads in as few batched `io_uring_enter` calls as possible
        /// (1 call whenever `ops.len() <= sq_entries` and no short reads occur) and retries
        /// partial reads until every requested byte is read or EOF/error occurs.
        ///
        /// Returns `(io_uring_submits, short_read_retries)`.
        pub(super) fn read_batch(
            &mut self,
            file_fd: i32,
            ops: &mut [MissOp],
        ) -> Result<(usize, usize)> {
            if self.desynced {
                return Err(Error::Backend(
                    "io_uring ring is desynchronized and cannot be reused".into(),
                ));
            }
            if ops.is_empty() {
                return Ok((0, 0));
            }

            let mut pending: Vec<usize> = (0..ops.len()).collect();
            let mut next_pending: Vec<usize> = Vec::new();
            let mut total_submits = 0usize;
            let mut short_read_retries = 0usize;
            let max_batch = (self.sq_entries as usize).max(1);

            while !pending.is_empty() {
                next_pending.clear();
                let mut cursor = 0usize;
                let mut first_err: Option<Error> = None;

                while cursor < pending.len() {
                    let chunk_end = (cursor + max_batch).min(pending.len());
                    let chunk = &pending[cursor..chunk_end];
                    let count = chunk.len() as u32;

                    // Fill SQEs for the entire chunk before a single batched `io_uring_enter`.
                    let sq_head_ptr = unsafe { &*(self.sq_ptr.add(self.sq_head_off) as *const AtomicU32) };
                    let sq_tail_ptr = unsafe { &*(self.sq_ptr.add(self.sq_tail_off) as *const AtomicU32) };
                    let sq_array = unsafe { self.sq_ptr.add(self.sq_array_off) as *mut u32 };
                    let mut sq_tail = sq_tail_ptr.load(Ordering::Relaxed);

                    for &op_idx in chunk {
                        let op = &ops[op_idx];
                        let remaining = op.total_len - op.done;
                        let slot = (sq_tail & self.sq_mask) as usize;
                        // SAFETY: `slot < sq_entries`, `op.buf_ptr.add(op.done)` is within the caller's slice.
                        unsafe {
                            let sqe = &mut *self.sqes_ptr.add(slot);
                            *sqe = IoUringSqe {
                                opcode: IORING_OP_READ,
                                flags: 0,
                                ioprio: 0,
                                fd: file_fd,
                                off: op.file_off + op.done as u64,
                                addr: op.buf_ptr.add(op.done) as u64,
                                len: remaining as u32,
                                rw_flags: 0,
                                user_data: op_idx as u64,
                                buf_index: 0,
                                personality: 0,
                                splice_fd_in: 0,
                                pad2: [0; 2],
                            };
                            *sq_array.add(slot) = slot as u32;
                        }
                        sq_tail = sq_tail.wrapping_add(1);
                    }
                    sq_tail_ptr.store(sq_tail, Ordering::Release);

                    let mut completed = 0u32;
                    let cq_head_ptr = unsafe { &*(self.cq_ptr.add(self.cq_head_off) as *const AtomicU32) };
                    let cq_tail_ptr = unsafe { &*(self.cq_ptr.add(self.cq_tail_off) as *const AtomicU32) };
                    let cqes = unsafe { self.cq_ptr.add(self.cq_cqes_off) as *const IoUringCqe };

                    while completed < count {
                        let sq_head = sq_head_ptr.load(Ordering::Acquire);
                        let to_submit = sq_tail.wrapping_sub(sq_head);
                        let min_complete = count - completed;

                        // SAFETY: valid `ring_fd` and kernel syscall ABI for `io_uring_enter`.
                        let ret = unsafe {
                            syscall(
                                SYS_IO_URING_ENTER,
                                self.ring_fd as u64,
                                to_submit as u64,
                                min_complete as u64,
                                IORING_ENTER_GETEVENTS as u64,
                                0u64, // sigset_t *sig
                                0u64, // size_t sigsz
                            )
                        };
                        if to_submit > 0 {
                            total_submits += 1;
                        }
                        if ret < 0 {
                            let err = std::io::Error::last_os_error();
                            if matches!(err.raw_os_error(), Some(EINTR | EAGAIN | EBUSY)) {
                                // Interrupted or transient ring pressure; drain available CQEs and retry.
                            } else {
                                // SQEs were already published to sq_tail; mark ring unusable so it is dropped.
                                self.desynced = true;
                                return Err(Error::Io(err));
                            }
                        }

                        // Drain all available CQEs.
                        let mut cq_head = cq_head_ptr.load(Ordering::Relaxed);
                        let cq_tail = cq_tail_ptr.load(Ordering::Acquire);
                        while cq_head != cq_tail {
                            let cqe = unsafe { *cqes.add((cq_head & self.cq_mask) as usize) };
                            cq_head = cq_head.wrapping_add(1);
                            completed += 1;

                            let op_idx = cqe.user_data as usize;
                            if cqe.res < 0 {
                                let errno = -cqe.res;
                                if errno == EAGAIN || errno == EINTR {
                                    short_read_retries += 1;
                                    next_pending.push(op_idx);
                                } else if first_err.is_none() {
                                    first_err = Some(Error::Io(std::io::Error::from_raw_os_error(
                                        errno,
                                    )));
                                }
                            } else if cqe.res == 0 {
                                if first_err.is_none() {
                                    first_err = Some(Error::Io(std::io::Error::new(
                                        std::io::ErrorKind::UnexpectedEof,
                                        format!(
                                            "unexpected EOF reading Engram row at offset {}",
                                            ops[op_idx].file_off + ops[op_idx].done as u64
                                        ),
                                    )));
                                }
                            } else {
                                let op = &mut ops[op_idx];
                                op.done += cqe.res as usize;
                                if op.done < op.total_len {
                                    short_read_retries += 1;
                                    next_pending.push(op_idx);
                                }
                            }
                        }
                        cq_head_ptr.store(cq_head, Ordering::Release);
                    }

                    cursor = chunk_end;
                    if first_err.is_some() {
                        break;
                    }
                }

                if let Some(err) = first_err {
                    return Err(err);
                }
                std::mem::swap(&mut pending, &mut next_pending);
            }

            Ok((total_submits, short_read_retries))
        }
    }

    impl Drop for IoUringBatcher {
        fn drop(&mut self) {
            unsafe {
                munmap(self.sqes_ptr.cast::<c_void>(), self.sqes_size);
                if !self.single_mmap {
                    munmap(self.cq_ptr.cast::<c_void>(), self.cq_ring_size);
                }
                munmap(self.sq_ptr.cast::<c_void>(), self.sq_ring_size);
                close(self.ring_fd);
            }
        }
    }
}

/// Completes a single positioned read in a retry loop, handling `EINTR` and short reads.
/// Returns the number of short-read retries performed.
#[cfg(unix)]
fn pread_exact_with_retry(file: &File, mut buf: &mut [u8], mut offset: u64) -> Result<usize> {
    use std::os::unix::fs::FileExt;
    let mut retries = 0usize;
    while !buf.is_empty() {
        match file.read_at(buf, offset) {
            Ok(0) => {
                return Err(Error::Io(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    format!("unexpected EOF reading Engram row at offset {offset}"),
                )));
            }
            Ok(n) => {
                if n < buf.len() {
                    retries += 1;
                }
                buf = &mut buf[n..];
                offset += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {
                retries += 1;
            }
            Err(e) => return Err(Error::Io(e)),
        }
    }
    Ok(retries)
}

#[cfg(not(unix))]
fn pread_exact_with_retry(file: &File, buf: &mut [u8], offset: u64) -> Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut cloned = file.try_clone()?;
    cloned.seek(SeekFrom::Start(offset))?;
    cloned.read_exact(buf)?;
    Ok(0)
}

/// Zero-stall tiered Engram backing store:
/// - **L1**: bounded 4-way set-associative open-addressed row cache in host RAM (`<= l1_budget_bytes`),
/// - **L3**: NVMe/disk backing file read via batched `io_uring` (`IORING_OP_READ`, fallback to parallel `pread`).
pub struct EngramBackingStore {
    file: File,
    file_len: u64,
    base_offset: u64,
    num_rows: Option<u64>,
    row_bytes: usize,
    row_elems: usize,
    n_heads: u16,
    format: EngramRowFormat,
    l1_budget_bytes: usize,
    l1: RowL1Cache,
    raw_scratch: Vec<u8>,
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64")
    ))]
    uring: Option<linux_uring::IoUringBatcher>,
}

impl EngramBackingStore {
    /// Opens an Engram binary backing file with fixed `row_bytes` (even, FP16 rows) and an
    /// L1 row cache strictly bounded by `l1_budget_bytes`.
    ///
    /// Maps each key `(head_idx, bucket_id)` to file offset `bucket_id * row_bytes` (single-head
    /// flat row table). For `[num_buckets, n_heads, head_dim]` multi-head tables, use
    /// [`Self::open_with_heads`].
    pub fn open(path: &Path, row_bytes: usize, l1_budget_bytes: usize) -> Result<Self> {
        Self::open_with_heads(path, row_bytes, 1, l1_budget_bytes)
    }

    /// Opens a multi-head `[num_buckets, n_heads, head_dim]` FP16 Engram backing file where
    /// each `(head_idx, bucket_id)` row has size `row_bytes = head_dim * 2` and resides at
    /// byte offset `(bucket_id * n_heads + head_idx) * row_bytes`.
    pub fn open_with_heads(
        path: &Path,
        row_bytes: usize,
        n_heads: u16,
        l1_budget_bytes: usize,
    ) -> Result<Self> {
        if row_bytes == 0 || !row_bytes.is_multiple_of(2) {
            return Err(Error::Invalid(format!(
                "EngramBackingStore requires non-zero even row_bytes (FP16), got {row_bytes}"
            )));
        }
        if n_heads == 0 {
            return Err(Error::Invalid(
                "EngramBackingStore requires n_heads >= 1".into(),
            ));
        }

        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let l1 = RowL1Cache::new(row_bytes, l1_budget_bytes);

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let uring = linux_uring::IoUringBatcher::try_new(256);

        Ok(Self {
            file,
            file_len,
            base_offset: 0,
            num_rows: None,
            row_bytes,
            row_elems: row_bytes / 2,
            n_heads,
            format: EngramRowFormat::Fp16,
            l1_budget_bytes,
            l1,
            raw_scratch: Vec::new(),
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            uring,
        })
    }

    /// Opens an `IQ4_NL` (GGUF type 20) Engram/PLE backing table inside `path` starting at
    /// 64-bit byte offset `base_offset` with `num_rows` rows of `row_dim` elements
    /// (`row_bytes = (row_dim / 32) * 18`).
    ///
    /// All offset arithmetic uses `u64` throughout so tables exceeding 4 GiB (e.g. DeepSeek-V4.1's
    /// 110.6 GB `per_layer_token_embd.weight`) stream without `u32`/`usize` truncation or full-table
    /// host RAM allocation.
    pub fn open_iq4_nl(
        path: &Path,
        base_offset: u64,
        num_rows: u64,
        row_dim: usize,
        l1_budget_bytes: usize,
    ) -> Result<Self> {
        let file = File::open(path)?;
        Self::from_file_iq4_nl(file, base_offset, num_rows, row_dim, l1_budget_bytes)
    }

    /// Constructs an `IQ4_NL` backing store from an already-opened [`File`] handle (e.g. cloned
    /// from `Storage::DeferredPacked`).
    pub fn from_file_iq4_nl(
        file: File,
        base_offset: u64,
        num_rows: u64,
        row_dim: usize,
        l1_budget_bytes: usize,
    ) -> Result<Self> {
        if row_dim == 0 || !row_dim.is_multiple_of(32) {
            return Err(Error::Invalid(format!(
                "EngramBackingStore IQ4_NL requires non-zero row_dim multiple of 32, got {row_dim}"
            )));
        }
        if num_rows == 0 {
            return Err(Error::Invalid(
                "EngramBackingStore IQ4_NL requires num_rows >= 1".into(),
            ));
        }
        let row_bytes = (row_dim / 32) * 18;
        let table_bytes = num_rows
            .checked_mul(row_bytes as u64)
            .ok_or_else(|| Error::Invalid("EngramBackingStore IQ4_NL table byte size overflow".into()))?;
        let table_end = base_offset
            .checked_add(table_bytes)
            .ok_or_else(|| Error::Invalid("EngramBackingStore IQ4_NL table end offset overflow".into()))?;
        let file_len = file.metadata()?.len();
        if table_end > file_len {
            return Err(Error::Invalid(format!(
                "EngramBackingStore IQ4_NL table [{base_offset}..{table_end}) exceeds file length {file_len}"
            )));
        }

        let l1 = RowL1Cache::new(row_bytes, l1_budget_bytes);

        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        let uring = linux_uring::IoUringBatcher::try_new(256);

        Ok(Self {
            file,
            file_len,
            base_offset,
            num_rows: Some(num_rows),
            row_bytes,
            row_elems: row_dim,
            n_heads: 1,
            format: EngramRowFormat::Iq4Nl { row_dim },
            l1_budget_bytes,
            l1,
            raw_scratch: Vec::new(),
            #[cfg(all(
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))]
            uring,
        })
    }

    #[inline]
    pub fn format(&self) -> EngramRowFormat {
        self.format
    }

    #[inline]
    pub fn base_offset(&self) -> u64 {
        self.base_offset
    }

    #[inline]
    pub fn num_rows(&self) -> Option<u64> {
        self.num_rows
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    #[inline]
    pub fn n_heads(&self) -> u16 {
        self.n_heads
    }

    #[inline]
    pub fn l1_budget_bytes(&self) -> usize {
        self.l1_budget_bytes
    }

    #[inline]
    pub fn l1_allocated_bytes(&self) -> usize {
        self.l1.allocated_bytes()
    }

    #[inline]
    pub fn l1_capacity_rows(&self) -> usize {
        self.l1.capacity_rows()
    }

    #[inline]
    pub fn uses_io_uring(&self) -> bool {
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            self.uring.is_some()
        }
        #[cfg(not(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        )))]
        {
            false
        }
    }

    pub fn clear_l1(&mut self) {
        self.l1.clear();
    }

    /// Computes the exact 64-bit byte offset in the backing file for `(head_idx, bucket_id)`.
    #[inline]
    pub fn row_file_offset(&self, head_idx: u16, bucket_id: u64) -> Result<u64> {
        let linear_row = if self.n_heads == 1 {
            bucket_id
        } else {
            if head_idx >= self.n_heads {
                return Err(Error::Invalid(format!(
                    "EngramBackingStore head_idx {head_idx} >= n_heads {}",
                    self.n_heads
                )));
            }
            bucket_id
                .checked_mul(self.n_heads as u64)
                .and_then(|v| v.checked_add(head_idx as u64))
                .ok_or_else(|| Error::Invalid("EngramBackingStore row index overflow".into()))?
        };
        if let Some(max_rows) = self.num_rows
            && linear_row >= max_rows
        {
            return Err(Error::Invalid(format!(
                "EngramBackingStore row {linear_row} >= num_rows {max_rows}"
            )));
        }
        let rel_off = linear_row
            .checked_mul(self.row_bytes as u64)
            .ok_or_else(|| Error::Invalid("EngramBackingStore file offset overflow".into()))?;
        let off = self
            .base_offset
            .checked_add(rel_off)
            .ok_or_else(|| Error::Invalid("EngramBackingStore base_offset + rel_off overflow".into()))?;
        let end = off
            .checked_add(self.row_bytes as u64)
            .ok_or_else(|| Error::Invalid("EngramBackingStore file end overflow".into()))?;
        if end > self.file_len {
            return Err(Error::Invalid(format!(
                "EngramBackingStore read [{off}..{end}) exceeds file length {}",
                self.file_len
            )));
        }
        Ok(off)
    }

    /// Shared raw-byte gather engine: probes L1, batches L3 misses via `io_uring` (or parallel
    /// `pread` fallback), and promotes fetched rows into L1.
    fn gather_raw_bytes(
        &mut self,
        keys: &[(u16, u64)],
        dst_raw: &mut [u8],
    ) -> Result<EngramGatherStats> {
        let expected_bytes = keys
            .len()
            .checked_mul(self.row_bytes)
            .ok_or_else(|| Error::Invalid("EngramBackingStore gather byte size overflow".into()))?;
        if dst_raw.len() != expected_bytes {
            return Err(Error::Invalid(format!(
                "EngramBackingStore dst_raw len {} != expected {} ({} keys * {} bytes)",
                dst_raw.len(),
                expected_bytes,
                keys.len(),
                self.row_bytes
            )));
        }
        if keys.is_empty() {
            return Ok(EngramGatherStats::default());
        }

        let mut stats = EngramGatherStats::default();
        let mut misses: Vec<MissOp> = Vec::new();
        let base_ptr = dst_raw.as_mut_ptr();

        // Pass 1: Probe 4-way set-associative L1 cache and collect all L3 misses.
        for (req_idx, &(head_idx, bucket_id)) in keys.iter().enumerate() {
            let dst_row = &mut dst_raw[req_idx * self.row_bytes..(req_idx + 1) * self.row_bytes];
            if self.l1.lookup_into_bytes(head_idx, bucket_id, dst_row) {
                stats.l1_hits += 1;
            } else {
                let file_off = self.row_file_offset(head_idx, bucket_id)?;
                // SAFETY: each `req_idx` maps to a strictly disjoint `[req_idx * row_bytes .. +row_bytes]`
                // subslice inside `dst_raw`, and all I/O completes before `gather_raw_bytes` returns.
                let buf_ptr = unsafe { base_ptr.add(req_idx * self.row_bytes) };
                misses.push(MissOp {
                    req_idx,
                    head_idx,
                    bucket_id,
                    file_off,
                    buf_ptr,
                    total_len: self.row_bytes,
                    done: 0,
                });
            }
        }

        if misses.is_empty() {
            return Ok(stats);
        }

        stats.l3_misses = misses.len();

        // Pass 2: Execute all L3 misses in one batched `io_uring_enter` call (or parallel `pread` fallback).
        let mut used_uring = false;
        #[cfg(all(
            target_os = "linux",
            any(target_arch = "x86_64", target_arch = "aarch64")
        ))]
        {
            use std::os::fd::AsRawFd;
            if let Some(uring) = &mut self.uring {
                match uring.read_batch(self.file.as_raw_fd(), &mut misses) {
                    Ok((submits, retries)) => {
                        stats.io_uring_submits = submits;
                        stats.short_read_retries = retries;
                        used_uring = true;
                    }
                    Err(err) => {
                        if uring.is_desynced() {
                            self.uring = None;
                        }
                        return Err(err);
                    }
                }
            }
        }

        if !used_uring {
            stats.fallback_preads = misses.len();
            #[cfg(unix)]
            {
                use rayon::prelude::*;
                let file = &self.file;
                // Wrap raw pointer in a `Send` wrapper; every `MissOp` targets a disjoint slice of `dst_raw`.
                struct SendBuf(*mut u8, usize, u64);
                unsafe impl Send for SendBuf {}
                let jobs: Vec<SendBuf> = misses
                    .iter()
                    .map(|m| SendBuf(m.buf_ptr, m.total_len, m.file_off))
                    .collect();
                let results: Vec<Result<usize>> = jobs
                    .into_par_iter()
                    .map(|job| {
                        let slice = unsafe { std::slice::from_raw_parts_mut(job.0, job.1) };
                        pread_exact_with_retry(file, slice, job.2)
                    })
                    .collect();
                for res in results {
                    stats.short_read_retries += res?;
                }
            }
            #[cfg(not(unix))]
            {
                for m in &misses {
                    let slice = unsafe { std::slice::from_raw_parts_mut(m.buf_ptr, m.total_len) };
                    stats.short_read_retries += pread_exact_with_retry(&self.file, slice, m.file_off)?;
                }
            }
        }

        // Pass 3: Populate L1 cache with newly fetched raw rows.
        for m in &misses {
            let row = &dst_raw[m.req_idx * self.row_bytes..(m.req_idx + 1) * self.row_bytes];
            self.l1.insert_bytes(m.head_idx, m.bucket_id, row);
        }

        Ok(stats)
    }

    /// Gathers `keys.len()` FP16 rows into `dst_fp16` (`dst_fp16.len() == keys.len() * (row_bytes / 2)`).
    ///
    /// L1 hits are copied immediately; all L1 misses are batched into a single `io_uring_enter`
    /// submission (with automatic short-read retry and `pread` fallback when `io_uring` is unavailable)
    /// and promoted into L1.
    pub fn gather_rows(
        &mut self,
        keys: &[(u16, u64)],
        dst_fp16: &mut [u16],
    ) -> Result<EngramGatherStats> {
        if self.format != EngramRowFormat::Fp16 {
            return Err(Error::Invalid(
                "EngramBackingStore::gather_rows requires EngramRowFormat::Fp16".into(),
            ));
        }
        let expected_elems = keys
            .len()
            .checked_mul(self.row_elems)
            .ok_or_else(|| Error::Invalid("EngramBackingStore gather size overflow".into()))?;
        if dst_fp16.len() != expected_elems {
            return Err(Error::Invalid(format!(
                "EngramBackingStore dst_fp16 len {} != expected {} ({} keys * {} elems)",
                dst_fp16.len(),
                expected_elems,
                keys.len(),
                self.row_elems
            )));
        }
        if keys.is_empty() {
            return Ok(EngramGatherStats::default());
        }

        // SAFETY: `u16` has no padding and `dst_fp16` is exclusively borrowed for the duration of this call.
        let dst_raw = unsafe {
            std::slice::from_raw_parts_mut(dst_fp16.as_mut_ptr().cast::<u8>(), dst_fp16.len() * 2)
        };
        let stats = self.gather_raw_bytes(keys, dst_raw)?;

        // Convert little-endian bytes to native `u16` on big-endian hosts.
        #[cfg(target_endian = "big")]
        for v in dst_fp16.iter_mut() {
            *v = u16::from_le(*v);
        }

        Ok(stats)
    }

    /// Gathers `row_ids.len()` packed `IQ4_NL` rows (using 64-bit byte offsets) via L1 + batched
    /// `io_uring`/`pread`, then dequantizes each row into `dst_f32` (`row_ids.len() * row_dim`).
    pub fn gather_iq4_nl_rows(
        &mut self,
        row_ids: &[u64],
        dst_f32: &mut [f32],
    ) -> Result<EngramGatherStats> {
        let EngramRowFormat::Iq4Nl { row_dim } = self.format else {
            return Err(Error::Invalid(
                "EngramBackingStore::gather_iq4_nl_rows requires EngramRowFormat::Iq4Nl".into(),
            ));
        };
        let expected_elems = row_ids
            .len()
            .checked_mul(row_dim)
            .ok_or_else(|| Error::Invalid("EngramBackingStore IQ4_NL gather size overflow".into()))?;
        if dst_f32.len() != expected_elems {
            return Err(Error::Invalid(format!(
                "EngramBackingStore dst_f32 len {} != expected {} ({} rows * {} elems)",
                dst_f32.len(),
                expected_elems,
                row_ids.len(),
                row_dim
            )));
        }
        if row_ids.is_empty() {
            return Ok(EngramGatherStats::default());
        }

        let needed_bytes = row_ids
            .len()
            .checked_mul(self.row_bytes)
            .ok_or_else(|| Error::Invalid("EngramBackingStore IQ4_NL scratch overflow".into()))?;
        if self.raw_scratch.len() < needed_bytes {
            self.raw_scratch.resize(needed_bytes, 0u8);
        }
        let mut raw_buf = std::mem::take(&mut self.raw_scratch);
        let keys: Vec<(u16, u64)> = row_ids.iter().map(|&r| (0u16, r)).collect();
        let gather_res = self.gather_raw_bytes(&keys, &mut raw_buf[..needed_bytes]);
        let row_bytes = self.row_bytes;

        let stats = match gather_res {
            Ok(s) => s,
            Err(e) => {
                self.raw_scratch = raw_buf;
                return Err(e);
            }
        };

        for (raw_row, out_row) in raw_buf[..needed_bytes]
            .chunks_exact(row_bytes)
            .zip(dst_f32.chunks_exact_mut(row_dim))
        {
            crate::kernels::dequant_iq4_nl_row(raw_row, out_row);
        }
        self.raw_scratch = raw_buf;

        if dst_f32.iter().any(|v| !v.is_finite()) {
            return Err(Error::Invalid(
                "EngramBackingStore: non-finite values decoded from IQ4_NL row".into(),
            ));
        }

        Ok(stats)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::path::PathBuf;

    fn make_temp_table(tag: &str, num_rows: usize, row_bytes: usize) -> PathBuf {
        let dir = std::env::temp_dir();
        let path = dir.join(format!(
            "palito_engram_store_{tag}_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let row_elems = row_bytes / 2;
        let mut f = std::fs::File::create(&path).expect("create temp engram file");
        let mut buf = Vec::with_capacity(num_rows * row_bytes);
        for r in 0..num_rows {
            for e in 0..row_elems {
                let val = ((r as u16).wrapping_mul(67)).wrapping_add(e as u16) ^ 0xA55A;
                buf.extend_from_slice(&val.to_le_bytes());
            }
        }
        f.write_all(&buf).expect("write temp engram rows");
        f.sync_all().expect("sync temp engram file");
        path
    }

    fn expected_val(linear_row: u64, elem_idx: usize) -> u16 {
        ((linear_row as u16).wrapping_mul(67)).wrapping_add(elem_idx as u16) ^ 0xA55A
    }

    #[test]
    fn l1_cache_hit_and_batched_miss_storm_48_rows() {
        let row_bytes = 128usize;
        let row_elems = row_bytes / 2;
        let path = make_temp_table("storm48", 1024, row_bytes);

        let mut store =
            EngramBackingStore::open(&path, row_bytes, 64 * 1024).expect("open EngramBackingStore");
        assert!(store.l1_allocated_bytes() <= 64 * 1024);

        // Gather 48 distinct cold rows in one call.
        let keys: Vec<(u16, u64)> = (0..48u64).map(|i| (0u16, (i * 19 + 7) % 1024)).collect();
        let mut dst = vec![0u16; keys.len() * row_elems];
        let stats_cold = store.gather_rows(&keys, &mut dst).expect("cold gather");
        eprintln!(
            "[engram_store] uses_io_uring={}, cold={stats_cold:?}, l1_alloc={}B/{}rows",
            store.uses_io_uring(),
            store.l1_allocated_bytes(),
            store.l1_capacity_rows()
        );

        assert_eq!(stats_cold.l1_hits, 0);
        assert_eq!(stats_cold.l3_misses, 48);
        if store.uses_io_uring() {
            assert_eq!(stats_cold.io_uring_submits, 1);
            assert_eq!(stats_cold.fallback_preads, 0);
        } else {
            assert_eq!(stats_cold.fallback_preads, 48);
        }

        for (i, &(_, row_id)) in keys.iter().enumerate() {
            let row = &dst[i * row_elems..(i + 1) * row_elems];
            for (e, &actual) in row.iter().enumerate() {
                assert_eq!(
                    actual,
                    expected_val(row_id, e),
                    "cold mismatch at key {i} row {row_id} elem {e}"
                );
            }
        }

        // Gather the same 48 rows again -> 100% L1 hits, 0 L3 misses.
        dst.fill(0);
        let stats_warm = store.gather_rows(&keys, &mut dst).expect("warm gather");
        assert_eq!(stats_warm.l1_hits, 48);
        assert_eq!(stats_warm.l3_misses, 0);
        assert_eq!(stats_warm.io_uring_submits, 0);

        for (i, &(_, row_id)) in keys.iter().enumerate() {
            let row = &dst[i * row_elems..(i + 1) * row_elems];
            for (e, &actual) in row.iter().enumerate() {
                assert_eq!(
                    actual,
                    expected_val(row_id, e),
                    "warm mismatch at key {i} row {row_id} elem {e}"
                );
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn l1_budget_strictly_bounded_and_4way_lru_eviction() {
        let row_bytes = 128usize;
        let row_elems = row_bytes / 2;
        let path = make_temp_table("lru4way", 64, row_bytes);

        // Budget large enough for exactly 1 set (4 ways * (128 + 16) = 576 bytes).
        let budget = 576usize;
        let mut store = EngramBackingStore::open(&path, row_bytes, budget).expect("open 1-set L1");
        assert_eq!(store.l1_capacity_rows(), 4);
        assert!(store.l1_allocated_bytes() <= budget);

        let mut dst = vec![0u16; row_elems];
        // Insert rows 0, 1, 2, 3 into the single 4-way set.
        for b in 0..4u64 {
            let s = store.gather_rows(&[(0, b)], &mut dst).expect("insert");
            assert_eq!(s.l1_hits, 0);
            assert_eq!(s.l3_misses, 1);
        }
        // Touch row 0 so row 1 becomes the LRU victim.
        let s = store.gather_rows(&[(0, 0)], &mut dst).expect("touch 0");
        assert_eq!(s.l1_hits, 1);

        // Insert row 4 -> must evict row 1 (LRU), keeping 0, 2, 3, 4.
        let s = store.gather_rows(&[(0, 4)], &mut dst).expect("insert 4");
        assert_eq!(s.l3_misses, 1);

        for &kept in &[0u64, 2, 3, 4] {
            let s = store.gather_rows(&[(0, kept)], &mut dst).expect("hit kept");
            assert_eq!(s.l1_hits, 1, "expected row {kept} to remain in L1");
            assert_eq!(dst[0], expected_val(kept, 0));
        }
        let s = store.gather_rows(&[(0, 1)], &mut dst).expect("miss evicted 1");
        assert_eq!(s.l3_misses, 1, "expected LRU row 1 to have been evicted");

        // Zero budget disables L1 cleanly without panicking.
        let mut no_l1 = EngramBackingStore::open(&path, row_bytes, 0).expect("open 0-budget L1");
        assert_eq!(no_l1.l1_allocated_bytes(), 0);
        assert_eq!(no_l1.l1_capacity_rows(), 0);
        let s1 = no_l1.gather_rows(&[(0, 5)], &mut dst).expect("no-l1 gather 1");
        let s2 = no_l1.gather_rows(&[(0, 5)], &mut dst).expect("no-l1 gather 2");
        assert_eq!(s1.l3_misses, 1);
        assert_eq!(s2.l3_misses, 1);
        assert_eq!(dst[0], expected_val(5, 0));

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn multi_head_layout_duplicates_and_oob_error() {
        let n_heads = 8u16;
        let num_buckets = 32usize;
        let row_bytes = 64usize;
        let row_elems = row_bytes / 2;
        let path = make_temp_table("multihead", num_buckets * n_heads as usize, row_bytes);

        let mut store = EngramBackingStore::open_with_heads(&path, row_bytes, n_heads, 16 * 1024)
            .expect("open multi-head");

        // Include duplicate keys in the same cold gather.
        let keys = vec![(0, 3), (7, 3), (0, 3), (2, 15), (7, 31)];
        let mut dst = vec![0u16; keys.len() * row_elems];
        let s1 = store.gather_rows(&keys, &mut dst).expect("cold multi-head");
        assert_eq!(s1.l3_misses, keys.len());
        for (i, &(h, b)) in keys.iter().enumerate() {
            let linear = b * n_heads as u64 + h as u64;
            let row = &dst[i * row_elems..(i + 1) * row_elems];
            for (e, &actual) in row.iter().enumerate() {
                assert_eq!(actual, expected_val(linear, e));
            }
        }

        // Second call hits L1 for every key including duplicates.
        let s2 = store.gather_rows(&keys, &mut dst).expect("warm multi-head");
        assert_eq!(s2.l1_hits, keys.len());
        assert_eq!(s2.l3_misses, 0);

        // Out-of-bounds bucket returns Error::Invalid without panicking.
        let mut small = vec![0u16; row_elems];
        let err = store.gather_rows(&[(0, num_buckets as u64)], &mut small);
        assert!(err.is_err());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn chunked_batch_exceeding_sq_entries_wraps_ring_cleanly() {
        let row_bytes = 64usize;
        let row_elems = row_bytes / 2;
        let num_rows = 320usize;
        let path = make_temp_table("wrap320", num_rows, row_bytes);

        let mut store =
            EngramBackingStore::open(&path, row_bytes, 64 * 1024).expect("open wrap320");
        let keys: Vec<(u16, u64)> = (0..num_rows as u64).map(|b| (0, b)).collect();
        let mut dst = vec![0u16; num_rows * row_elems];
        let stats = store.gather_rows(&keys, &mut dst).expect("gather 320 rows");
        assert_eq!(stats.l3_misses, num_rows);
        if store.uses_io_uring() {
            assert_eq!(stats.io_uring_submits, 2);
        }
        for b in 0..num_rows {
            let row = &dst[b * row_elems..(b + 1) * row_elems];
            for (e, &actual) in row.iter().enumerate() {
                assert_eq!(actual, expected_val(b as u64, e));
            }
        }

        let _ = std::fs::remove_file(&path);
    }
}
