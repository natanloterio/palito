//! Parallel `O_DIRECT` reader for loading MoE experts from SSD into host buffers.
//!
//! Supported on Linux only. On other operating systems the types remain available
//! so callers compile without target-specific `#[cfg]` gates, and [`ExpertReader::open`]
//! returns a clear "Linux only" [`crate::Error::Invalid`].

/// Default worker thread count used when `threads == 0` is passed to [`ExpertReader::open`].
pub const DEFAULT_THREADS: usize = 8;

/// Whether the parallel direct reader is supported on the current target OS.
pub const IS_SUPPORTED: bool = cfg!(target_os = "linux");

/// Error message returned on non-Linux targets.
pub const LINUX_ONLY_ERROR: &str = "parallel direct expert reader is supported on Linux only";

/// Byte range to read from one opened file in [`ExpertReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReadSpan {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{DEFAULT_THREADS, ReadSpan};
    use crate::{Error, Result};
    use std::alloc::{Layout, alloc_zeroed, dealloc};
    use std::collections::VecDeque;
    use std::fmt;
    use std::fs::{File, OpenOptions};
    use std::io::{self, ErrorKind};
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::path::{Path, PathBuf};
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::{Arc, Condvar, Mutex};
    use std::thread::{self, JoinHandle};

    const DIRECT_ALIGN: usize = 4096;
    const CHUNK_BYTES: usize = 1024 * 1024;
    const BOUNCE_BYTES: usize = CHUNK_BYTES + DIRECT_ALIGN;
    const EINVAL: i32 = 22;

    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0o200000;
    #[cfg(any(target_arch = "powerpc", target_arch = "powerpc64"))]
    const O_DIRECT: i32 = 0o400000;
    #[cfg(any(target_arch = "mips", target_arch = "mips64"))]
    const O_DIRECT: i32 = 0x8000;
    #[cfg(any(target_arch = "sparc", target_arch = "sparc64"))]
    const O_DIRECT: i32 = 0x100000;
    #[cfg(not(any(
        target_arch = "aarch64",
        target_arch = "arm",
        target_arch = "powerpc",
        target_arch = "powerpc64",
        target_arch = "mips",
        target_arch = "mips64",
        target_arch = "sparc",
        target_arch = "sparc64"
    )))]
    const O_DIRECT: i32 = 0o40000;

    fn is_direct_unsupported(err: &io::Error) -> bool {
        err.raw_os_error() == Some(EINVAL)
            || matches!(err.kind(), ErrorKind::InvalidInput | ErrorKind::Unsupported)
    }

    fn io_with_context(kind: ErrorKind, msg: String) -> Error {
        Error::Io(io::Error::new(kind, msg))
    }

    fn short_read_error(path: &Path, span_offset: u64, eof_offset: u64, span_end: u64) -> Error {
        io_with_context(
            ErrorKind::UnexpectedEof,
            format!(
                "unexpected EOF reading {} at offset {span_offset} (reached EOF at {eof_offset}, needed end {span_end})",
                path.display()
            ),
        )
    }

    pub(super) struct AlignedBuffer {
        ptr: NonNull<u8>,
        layout: Layout,
    }

    // SAFETY: `AlignedBuffer` uniquely owns its heap allocation and never shares
    // raw pointers across threads, identical to `Box<[u8]>`.
    unsafe impl Send for AlignedBuffer {}

    impl AlignedBuffer {
        fn new(size: usize, align: usize) -> Result<Self> {
            let layout = Layout::from_size_align(size, align).map_err(|e| {
                Error::Invalid(format!("invalid bounce buffer layout ({size}, {align}): {e}"))
            })?;
            if layout.size() == 0 {
                return Err(Error::Invalid("bounce buffer size must be non-zero".into()));
            }
            // SAFETY: `layout.size() > 0` and `layout` passed `Layout::from_size_align`.
            // `alloc_zeroed` initializes every byte so exposing `&mut [u8]` is sound.
            let raw = unsafe { alloc_zeroed(layout) };
            let ptr = NonNull::new(raw).ok_or_else(|| {
                io_with_context(
                    ErrorKind::OutOfMemory,
                    format!("failed to allocate {size}-byte aligned bounce buffer"),
                )
            })?;
            Ok(Self { ptr, layout })
        }

        fn as_mut_slice(&mut self) -> &mut [u8] {
            // SAFETY: `self.ptr` was allocated and zero-initialized with `self.layout`,
            // remains valid until `Drop`, and is uniquely borrowed via `&mut self`.
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.layout.size()) }
        }
    }

    impl Drop for AlignedBuffer {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` was allocated by the global allocator with `self.layout`
            // and has not been freed yet.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout) };
        }
    }

    pub(super) struct OpenFile {
        path: PathBuf,
        direct: Option<File>,
        buffered: File,
        direct_enabled: AtomicBool,
    }

    impl OpenFile {
        fn open(path: &Path, try_direct: bool) -> Result<Self> {
            if !try_direct {
                let buffered = OpenOptions::new().read(true).open(path).map_err(|err| {
                    io_with_context(err.kind(), format!("opening {}: {err}", path.display()))
                })?;
                return Ok(Self {
                    path: path.to_path_buf(),
                    direct: None,
                    buffered,
                    direct_enabled: AtomicBool::new(false),
                });
            }
            match OpenOptions::new()
                .read(true)
                .custom_flags(O_DIRECT)
                .open(path)
            {
                Ok(direct_file) => {
                    let buffered = OpenOptions::new().read(true).open(path).map_err(|e| {
                        io_with_context(
                            e.kind(),
                            format!("opening {} (buffered fallback): {e}", path.display()),
                        )
                    })?;
                    Ok(Self {
                        path: path.to_path_buf(),
                        direct: Some(direct_file),
                        buffered,
                        direct_enabled: AtomicBool::new(true),
                    })
                }
                Err(e) if is_direct_unsupported(&e) => {
                    let buffered = OpenOptions::new().read(true).open(path).map_err(|err| {
                        io_with_context(err.kind(), format!("opening {}: {err}", path.display()))
                    })?;
                    Ok(Self {
                        path: path.to_path_buf(),
                        direct: None,
                        buffered,
                        direct_enabled: AtomicBool::new(false),
                    })
                }
                Err(e) => Err(io_with_context(
                    e.kind(),
                    format!("opening {}: {e}", path.display()),
                )),
            }
        }

        fn is_direct(&self) -> bool {
            self.direct.is_some() && self.direct_enabled.load(Ordering::Acquire)
        }
    }

    #[derive(Debug)]
    pub(super) enum DirectReadFailure {
        FallbackToBuffered,
        OneShotBuffered,
        Error(Error),
    }

    pub(super) struct Piece {
        pub(super) file: usize,
        pub(super) span_offset: u64,
        pub(super) offset: u64,
        pub(super) dst: *mut u8,
        pub(super) len: usize,
    }

    // SAFETY: Each `Piece` points to a disjoint sub-slice carved via `split_at_mut`
    // from the caller's `&mut [(ReadSpan, &mut [u8])]` in `ExpertReader::read_many`.
    // `read_many` installs a `BatchWaitGuard` and does not return (on success, error,
    // or worker panic) until every `Piece` has finished executing and been dropped,
    // so no worker can dereference `dst` after the caller's borrows end.
    unsafe impl Send for Piece {}

    struct BatchInner {
        remaining: usize,
        first_error: Option<Error>,
    }

    struct BatchState {
        has_error: AtomicBool,
        inner: Mutex<BatchInner>,
        done: Condvar,
    }

    impl BatchState {
        fn new(total_pieces: usize) -> Self {
            Self {
                has_error: AtomicBool::new(false),
                inner: Mutex::new(BatchInner {
                    remaining: total_pieces,
                    first_error: None,
                }),
                done: Condvar::new(),
            }
        }

        fn complete_one(&self, result: Result<()>) {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(err) = result {
                if guard.first_error.is_none() {
                    guard.first_error = Some(err);
                    self.has_error.store(true, Ordering::Release);
                }
            }
            guard.remaining -= 1;
            if guard.remaining == 0 {
                self.done.notify_all();
            }
        }

        fn wait_all(&self) {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            while guard.remaining > 0 {
                guard = self.done.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
        }

        fn take_error(&self) -> Option<Error> {
            let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            guard.first_error.take()
        }
    }

    /// Ensures `read_many` cannot return or unwind while any worker can still
    /// touch the caller's borrowed destination buffers.
    struct BatchWaitGuard<'a>(&'a BatchState);

    impl Drop for BatchWaitGuard<'_> {
        fn drop(&mut self) {
            self.0.wait_all();
        }
    }

    struct WorkItem {
        batch: Arc<BatchState>,
        piece: Piece,
    }

    struct QueueState {
        items: VecDeque<WorkItem>,
        shutdown: bool,
    }

    struct SharedPool {
        files: Vec<OpenFile>,
        queue: Mutex<QueueState>,
        available: Condvar,
    }

    /// Parallel persistent-thread reader using Linux `O_DIRECT` with per-file
    /// buffered fallback.
    pub struct ExpertReader {
        shared: Arc<SharedPool>,
        workers: Vec<JoinHandle<()>>,
    }

    impl fmt::Debug for ExpertReader {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.debug_struct("ExpertReader")
                .field("files", &self.shared.files.len())
                .field("threads", &self.workers.len())
                .finish()
        }
    }

    impl ExpertReader {
        /// Opens `paths` and spawns `threads` persistent worker threads
        /// (defaults to [`DEFAULT_THREADS`] when `threads == 0`).
        pub fn open(paths: &[PathBuf], threads: usize) -> Result<Self> {
            Self::open_with_mode(paths, threads, true)
        }

        pub(super) fn open_with_mode(
            paths: &[PathBuf],
            threads: usize,
            try_direct: bool,
        ) -> Result<Self> {
            let thread_count = if threads == 0 {
                DEFAULT_THREADS
            } else {
                threads
            };

            let mut files = Vec::with_capacity(paths.len());
            for path in paths {
                files.push(OpenFile::open(path, try_direct)?);
            }

            let mut bounce_buffers = Vec::with_capacity(thread_count);
            for _ in 0..thread_count {
                bounce_buffers.push(AlignedBuffer::new(BOUNCE_BYTES, DIRECT_ALIGN)?);
            }

            let shared = Arc::new(SharedPool {
                files,
                queue: Mutex::new(QueueState {
                    items: VecDeque::new(),
                    shutdown: false,
                }),
                available: Condvar::new(),
            });

            let mut reader = Self {
                shared: Arc::clone(&shared),
                workers: Vec::with_capacity(thread_count),
            };

            for (idx, mut bounce) in bounce_buffers.into_iter().enumerate() {
                let pool = Arc::clone(&shared);
                let handle = thread::Builder::new()
                    .name(format!("palito-expert-io-{idx}"))
                    .spawn(move || worker_loop(&pool, &mut bounce))
                    .map_err(|e| {
                        io_with_context(
                            e.kind(),
                            format!("spawning expert_io worker {idx}: {e}"),
                        )
                    })?;
                reader.workers.push(handle);
            }

            Ok(reader)
        }

        /// Returns whether `file` is currently using `O_DIRECT`.
        pub fn is_direct(&self, file: usize) -> bool {
            self.shared
                .files
                .get(file)
                .is_some_and(OpenFile::is_direct)
        }

        /// Reads every `(span, dst)` job in parallel across the worker pool.
        ///
        /// Returns only after all dispatched reads finish; the first error wins.
        /// Concurrent calls on `&self` are isolated from one another.
        pub fn read_many(&self, jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
            for (idx, (span, buf)) in jobs.iter().enumerate() {
                if span.file >= self.shared.files.len() {
                    return Err(Error::Invalid(format!(
                        "job {idx}: unknown file index {} (reader has {} files)",
                        span.file,
                        self.shared.files.len()
                    )));
                }
                if span.len != buf.len() {
                    return Err(Error::Invalid(format!(
                        "job {idx}: span len {} does not match buffer len {}",
                        span.len,
                        buf.len()
                    )));
                }
                let end = span.offset.checked_add(span.len as u64).ok_or_else(|| {
                    Error::Invalid(format!(
                        "job {idx}: offset {} + len {} overflows u64",
                        span.offset, span.len
                    ))
                })?;
                if end > i64::MAX as u64 {
                    return Err(Error::Invalid(format!(
                        "job {idx}: span end {end} exceeds maximum file offset {}",
                        i64::MAX
                    )));
                }
            }

            let mut pieces = Vec::with_capacity(jobs.len());
            for (span, buf) in jobs.iter_mut() {
                if span.len == 0 {
                    continue;
                }
                if span.len <= CHUNK_BYTES {
                    pieces.push(Piece {
                        file: span.file,
                        span_offset: span.offset,
                        offset: span.offset,
                        dst: buf.as_mut_ptr(),
                        len: span.len,
                    });
                } else {
                    let mut rem: &mut [u8] = buf;
                    let mut cur_off = span.offset;
                    while !rem.is_empty() {
                        let next_boundary =
                            ((cur_off / CHUNK_BYTES as u64) + 1) * (CHUNK_BYTES as u64);
                        let to_boundary = (next_boundary - cur_off) as usize;
                        let take = rem.len().min(to_boundary);
                        let (head, tail) = rem.split_at_mut(take);
                        pieces.push(Piece {
                            file: span.file,
                            span_offset: span.offset,
                            offset: cur_off,
                            dst: head.as_mut_ptr(),
                            len: head.len(),
                        });
                        rem = tail;
                        cur_off += take as u64;
                    }
                }
            }

            if pieces.is_empty() {
                return Ok(());
            }

            let total_pieces = pieces.len();
            let batch = Arc::new(BatchState::new(total_pieces));
            let mut work_items = Vec::with_capacity(total_pieces);
            for piece in pieces {
                work_items.push(WorkItem {
                    batch: Arc::clone(&batch),
                    piece,
                });
            }

            let wait_guard;
            {
                let mut guard = self
                    .shared
                    .queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.items.reserve(total_pieces);
                wait_guard = BatchWaitGuard(&batch);
                guard.items.extend(work_items);
            }

            if total_pieces == 1 {
                self.shared.available.notify_one();
            } else {
                self.shared.available.notify_all();
            }

            drop(wait_guard);

            match batch.take_error() {
                Some(err) => Err(err),
                None => Ok(()),
            }
        }
    }

    impl Drop for ExpertReader {
        fn drop(&mut self) {
            {
                let mut guard = self
                    .shared
                    .queue
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                guard.shutdown = true;
            }
            self.shared.available.notify_all();
            for handle in self.workers.drain(..) {
                let _ = handle.join();
            }
        }
    }

    fn worker_loop(shared: &SharedPool, bounce: &mut AlignedBuffer) {
        loop {
            let item = {
                let mut guard = shared.queue.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(item) = guard.items.pop_front() {
                        break Some(item);
                    }
                    if guard.shutdown {
                        break None;
                    }
                    guard = shared
                        .available
                        .wait(guard)
                        .unwrap_or_else(|e| e.into_inner());
                }
            };
            let Some(item) = item else { break };
            execute_work_item(&shared.files, item, bounce);
        }
    }

    fn execute_work_item(files: &[OpenFile], item: WorkItem, bounce: &mut AlignedBuffer) {
        let WorkItem { batch, piece } = item;
        let result = if batch.has_error.load(Ordering::Acquire) {
            Ok(())
        } else {
            match catch_unwind(AssertUnwindSafe(|| {
                read_piece_with_bounce(&files[piece.file], &piece, bounce.as_mut_slice())
            })) {
                Ok(res) => res,
                Err(_) => Err(Error::Backend("expert_io worker thread panicked".into())),
            }
        };
        // `read_piece_with_bounce` has returned or unwound, so no reference to `piece.dst` exists.
        batch.complete_one(result);
    }

    pub(super) fn read_piece_with_bounce(
        file: &OpenFile,
        piece: &Piece,
        bounce: &mut [u8],
    ) -> Result<()> {
        // SAFETY: `piece.dst` points to `piece.len` writable bytes uniquely carved
        // from the caller's `&mut [u8]` slice in `read_many`. `read_many` is blocked
        // on `BatchState::wait_all` (enforced by `BatchWaitGuard`) until after this
        // function returns and `piece` is dropped, so the slice is valid and unaliased
        // for the entire duration of this call.
        let dst = unsafe { std::slice::from_raw_parts_mut(piece.dst, piece.len) };

        if file.direct_enabled.load(Ordering::Acquire) {
            if let Some(direct_file) = file.direct.as_ref() {
                match read_direct(
                    direct_file,
                    &file.path,
                    piece.span_offset,
                    piece.offset,
                    dst,
                    bounce,
                ) {
                    Ok(()) => return Ok(()),
                    Err(DirectReadFailure::Error(err)) => return Err(err),
                    Err(DirectReadFailure::OneShotBuffered) => {}
                    Err(DirectReadFailure::FallbackToBuffered) => {
                        file.direct_enabled.store(false, Ordering::Release);
                    }
                }
            }
        }

        read_buffered(&file.buffered, &file.path, piece.span_offset, piece.offset, dst)
    }

    pub(super) fn read_direct(
        file: &File,
        path: &Path,
        span_offset: u64,
        piece_offset: u64,
        dst: &mut [u8],
        bounce: &mut [u8],
    ) -> std::result::Result<(), DirectReadFailure> {
        let align_u64 = DIRECT_ALIGN as u64;
        let max_bounce = bounce.len() & !(DIRECT_ALIGN - 1);
        if max_bounce == 0 {
            return Err(DirectReadFailure::FallbackToBuffered);
        }

        let piece_end = piece_offset + dst.len() as u64;
        let mut copied_until = piece_offset;
        let mut cur_aligned_off = piece_offset & !(align_u64 - 1);
        let mut prev_eof_probe_until: Option<u64> = None;

        while copied_until < piece_end {
            let rem = piece_end - cur_aligned_off;
            let Some(aligned_rem) = rem.div_ceil(align_u64).checked_mul(align_u64) else {
                return Err(DirectReadFailure::OneShotBuffered);
            };
            let read_len = aligned_rem.min(max_bounce as u64) as usize;
            let Some(read_end) = cur_aligned_off.checked_add(read_len as u64) else {
                return Err(DirectReadFailure::OneShotBuffered);
            };
            if read_end > i64::MAX as u64 {
                return Err(DirectReadFailure::OneShotBuffered);
            }

            match file.read_at(&mut bounce[..read_len], cur_aligned_off) {
                Ok(0) => {
                    return Err(DirectReadFailure::Error(short_read_error(
                        path,
                        span_offset,
                        cur_aligned_off,
                        piece_end,
                    )));
                }
                Ok(n) => {
                    let n = n.min(read_len);
                    let got_end = cur_aligned_off + n as u64;
                    if got_end <= copied_until {
                        if prev_eof_probe_until.is_some_and(|prev| got_end <= prev) {
                            return Err(DirectReadFailure::Error(short_read_error(
                                path,
                                span_offset,
                                got_end,
                                piece_end,
                            )));
                        }
                        prev_eof_probe_until = Some(got_end);
                        continue;
                    }

                    let copy_end = got_end.min(piece_end);
                    let src_start = (copied_until - cur_aligned_off) as usize;
                    let src_end = (copy_end - cur_aligned_off) as usize;
                    let dst_start = (copied_until - piece_offset) as usize;
                    let dst_end = (copy_end - piece_offset) as usize;
                    dst[dst_start..dst_end].copy_from_slice(&bounce[src_start..src_end]);
                    copied_until = copy_end;

                    if copied_until < piece_end {
                        // Continue from the highest aligned offset <= `got_end` so
                        // every subsequent `O_DIRECT` read remains sector-aligned.
                        cur_aligned_off = got_end & !(align_u64 - 1);
                        prev_eof_probe_until = Some(got_end);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) if is_direct_unsupported(&e) => {
                    return Err(DirectReadFailure::FallbackToBuffered);
                }
                Err(e) => {
                    return Err(DirectReadFailure::Error(io_with_context(
                        e.kind(),
                        format!(
                            "direct reading {} at offset {cur_aligned_off}: {e}",
                            path.display()
                        ),
                    )));
                }
            }
        }

        Ok(())
    }

    fn read_buffered(
        file: &File,
        path: &Path,
        span_offset: u64,
        piece_offset: u64,
        dst: &mut [u8],
    ) -> Result<()> {
        let mut done = 0usize;
        let end = piece_offset + dst.len() as u64;
        while done < dst.len() {
            let cur_off = piece_offset + done as u64;
            match file.read_at(&mut dst[done..], cur_off) {
                Ok(0) => return Err(short_read_error(path, span_offset, cur_off, end)),
                Ok(n) => done += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(io_with_context(
                        e.kind(),
                        format!("reading {} at offset {cur_off}: {e}", path.display()),
                    ));
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn files_for_test(reader: &ExpertReader) -> &[OpenFile] {
        &reader.shared.files
    }

    #[cfg(test)]
    pub(super) fn open_buffered_only_for_test(
        paths: &[PathBuf],
        threads: usize,
    ) -> Result<ExpertReader> {
        ExpertReader::open_with_mode(paths, threads, false)
    }
}

#[cfg(not(target_os = "linux"))]
mod platform {
    use super::{LINUX_ONLY_ERROR, ReadSpan};
    use crate::{Error, Result};
    use std::path::PathBuf;

    /// Stub on non-Linux platforms; [`ExpertReader::open`] always returns a
    /// "Linux only" [`Error::Invalid`].
    #[derive(Debug)]
    pub struct ExpertReader {
        _private: (),
    }

    impl ExpertReader {
        pub fn open(_paths: &[PathBuf], _threads: usize) -> Result<Self> {
            Err(Error::Invalid(LINUX_ONLY_ERROR.into()))
        }

        pub fn is_direct(&self, _file: usize) -> bool {
            false
        }

        pub fn read_many(&self, _jobs: &mut [(ReadSpan, &mut [u8])]) -> Result<()> {
            Err(Error::Invalid(LINUX_ONLY_ERROR.into()))
        }
    }
}

pub use platform::ExpertReader;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::fs;
    use std::io::Write;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Instant;

    static NEXT_ID: AtomicUsize = AtomicUsize::new(0);

    struct TempFile {
        path: PathBuf,
    }

    impl TempFile {
        fn new_in(dir: &Path, tag: &str, data: &[u8]) -> Self {
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            let path = dir.join(format!(
                "palito-expert-io-{}-{}-{id}.bin",
                std::process::id(),
                tag
            ));
            let mut file = fs::File::create(&path).expect("create temp test file");
            file.write_all(data).expect("write temp test file");
            file.sync_all().expect("sync temp test file");
            Self { path }
        }

        fn path(&self) -> PathBuf {
            self.path.clone()
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.path);
        }
    }

    fn direct_temp_dir() -> PathBuf {
        let var_tmp = PathBuf::from("/var/tmp");
        if var_tmp.is_dir() {
            var_tmp
        } else {
            std::env::temp_dir()
        }
    }

    fn tmpfs_temp_dir() -> PathBuf {
        let shm = PathBuf::from("/dev/shm");
        if shm.is_dir() {
            shm
        } else {
            std::env::temp_dir()
        }
    }

    fn pattern_bytes(len: usize, seed: u8) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut state =
            0x9E37_79B9_7F4A_7C15u64 ^ (seed as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        for b in &mut out {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *b = (state & 0xFF) as u8;
        }
        out
    }

    #[test]
    fn reads_unaligned_spans() {
        let data = pattern_bytes(20_000 + 333, 1);
        let file = TempFile::new_in(&direct_temp_dir(), "unaligned", &data);
        let reference = fs::read(&file.path).unwrap();

        let reader = ExpertReader::open(&[file.path()], 4).unwrap();
        let mut b1 = vec![0u8; 100];
        let mut b2 = vec![0u8; 5_000];
        let mut b3 = vec![0u8; 8_200];
        let tail_off = (reference.len() - 1_234) as u64;
        let mut b4 = vec![0u8; 1_234];

        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![
            (ReadSpan { file: 0, offset: 1, len: b1.len() }, &mut b1),
            (ReadSpan { file: 0, offset: 4095, len: b2.len() }, &mut b2),
            (ReadSpan { file: 0, offset: 4097, len: b3.len() }, &mut b3),
            (ReadSpan { file: 0, offset: tail_off, len: b4.len() }, &mut b4),
        ];
        reader.read_many(&mut jobs).unwrap();

        assert_eq!(b1, reference[1..101]);
        assert_eq!(b2, reference[4095..4095 + 5_000]);
        assert_eq!(b3, reference[4097..4097 + 8_200]);
        assert_eq!(b4, reference[tail_off as usize..]);
    }

    #[test]
    fn reads_across_two_files() {
        let data_a = pattern_bytes(16_384 + 123, 2);
        let data_b = pattern_bytes(12_288 + 777, 3);
        let file_a = TempFile::new_in(&direct_temp_dir(), "two-a", &data_a);
        let file_b = TempFile::new_in(&direct_temp_dir(), "two-b", &data_b);

        let reader = ExpertReader::open(&[file_a.path(), file_b.path()], 4).unwrap();
        let mut out_a = vec![0u8; 4_500];
        let mut out_b = vec![0u8; 5_100];
        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![
            (ReadSpan { file: 0, offset: 3_000, len: out_a.len() }, &mut out_a),
            (ReadSpan { file: 1, offset: 7_000, len: out_b.len() }, &mut out_b),
        ];
        reader.read_many(&mut jobs).unwrap();

        assert_eq!(out_a, data_a[3_000..7_500]);
        assert_eq!(out_b, data_b[7_000..12_100]);
    }

    #[test]
    fn short_file_is_an_error() {
        let data = pattern_bytes(5_000, 4);
        let file = TempFile::new_in(&direct_temp_dir(), "short", &data);
        let reader = ExpertReader::open(&[file.path()], 2).unwrap();

        let mut buf = vec![0u8; 2_000];
        let offset = 4_000u64;
        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset, len: buf.len() },
            &mut buf,
        )];
        let err = reader.read_many(&mut jobs).unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains(&file.path.display().to_string()),
            "expected error to name file, got: {msg}"
        );
        assert!(
            msg.contains(&offset.to_string()),
            "expected error to name offset {offset}, got: {msg}"
        );
    }

    #[test]
    fn falls_back_without_o_direct() {
        let data = pattern_bytes(24_000 + 19, 5);
        let file = TempFile::new_in(&tmpfs_temp_dir(), "tmpfs", &data);
        let reader = ExpertReader::open(&[file.path()], 4).unwrap();

        let mut b1 = vec![0u8; 3_000];
        let mut b2 = vec![0u8; 10_000];
        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![
            (ReadSpan { file: 0, offset: 17, len: b1.len() }, &mut b1),
            (ReadSpan { file: 0, offset: 14_019, len: b2.len() }, &mut b2),
        ];
        reader.read_many(&mut jobs).unwrap();

        assert_eq!(b1, data[17..3_017]);
        assert_eq!(b2, data[14_019..24_019]);

        // Also explicitly verify the buffered-only path (as when O_DIRECT is refused at open).
        let buffered_only = platform::open_buffered_only_for_test(&[file.path()], 2).unwrap();
        assert!(!buffered_only.is_direct(0));
        let mut b3 = vec![0u8; 3_000];
        let mut b4 = vec![0u8; 10_000];
        let mut jobs2: Vec<(ReadSpan, &mut [u8])> = vec![
            (ReadSpan { file: 0, offset: 17, len: b3.len() }, &mut b3),
            (ReadSpan { file: 0, offset: 14_019, len: b4.len() }, &mut b4),
        ];
        buffered_only.read_many(&mut jobs2).unwrap();
        assert_eq!(b3, data[17..3_017]);
        assert_eq!(b4, data[14_019..24_019]);
    }

    #[test]
    fn falls_back_on_read_einval_for_that_file_only() {
        let data_a = pattern_bytes(16_384 + 91, 12);
        let data_b = pattern_bytes(16_384 + 47, 13);
        let file_a = TempFile::new_in(&direct_temp_dir(), "einval-a", &data_a);
        let file_b = TempFile::new_in(&direct_temp_dir(), "einval-b", &data_b);

        let reader = ExpertReader::open(&[file_a.path(), file_b.path()], 2).unwrap();
        if !reader.is_direct(0) {
            // Host filesystem for `/var/tmp` does not support O_DIRECT; skip read-time EINVAL check.
            return;
        }
        assert!(reader.is_direct(1));

        // Force a real kernel O_DIRECT EINVAL on file 0 using an intentionally misaligned bounce slice.
        let mut unaligned_storage = vec![0u8; 16_384];
        let misaligned = &mut unaligned_storage[1..1 + 8_192];
        assert_ne!(misaligned.as_ptr() as usize % 4096, 0);

        let mut dst = vec![0u8; 3_000];
        let piece = platform::Piece {
            file: 0,
            span_offset: 512,
            offset: 512,
            dst: dst.as_mut_ptr(),
            len: dst.len(),
        };
        let files = platform::files_for_test(&reader);
        platform::read_piece_with_bounce(&files[0], &piece, misaligned).unwrap();

        assert_eq!(dst, data_a[512..3_512]);
        assert!(!reader.is_direct(0), "file 0 must switch to buffered after EINVAL");
        assert!(reader.is_direct(1), "file 1 must remain O_DIRECT");
    }

    #[test]
    fn concurrent_calls_are_isolated() {
        let data = pattern_bytes(131_072 + 511, 6);
        let file = TempFile::new_in(&direct_temp_dir(), "concurrent", &data);
        let reader = Arc::new(ExpertReader::open(&[file.path()], 4).unwrap());

        std::thread::scope(|scope| {
            let mut good_handles = Vec::new();
            for tid in 0..4usize {
                let reader = Arc::clone(&reader);
                let data = &data;
                good_handles.push(scope.spawn(move || {
                    for iter in 0..16usize {
                        let off = ((tid * 17 + iter * 4_099) % (data.len() - 4_096)) as u64;
                        let mut buf = vec![0u8; 3_500];
                        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
                            ReadSpan { file: 0, offset: off, len: buf.len() },
                            &mut buf,
                        )];
                        reader
                            .read_many(&mut jobs)
                            .expect("good concurrent call must succeed");
                        assert_eq!(buf, data[off as usize..off as usize + 3_500]);
                    }
                }));
            }

            let err_reader = Arc::clone(&reader);
            let err_handle = scope.spawn(move || {
                for _ in 0..16 {
                    let mut buf = vec![0u8; 4_096];
                    let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
                        ReadSpan { file: 0, offset: 200_000, len: buf.len() },
                        &mut buf,
                    )];
                    assert!(err_reader.read_many(&mut jobs).is_err());
                }
            });

            for h in good_handles {
                h.join().unwrap();
            }
            err_handle.join().unwrap();
        });
    }

    #[test]
    fn truncated_file_after_open_is_an_error() {
        let data = pattern_bytes(32_768, 7);
        let file = TempFile::new_in(&direct_temp_dir(), "truncate", &data);
        let reader = ExpertReader::open(&[file.path()], 2).unwrap();

        let mut ok_buf = vec![0u8; 4_096];
        let mut ok_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 20_000, len: ok_buf.len() },
            &mut ok_buf,
        )];
        reader.read_many(&mut ok_jobs).unwrap();
        assert_eq!(ok_buf, data[20_000..24_096]);

        fs::OpenOptions::new()
            .write(true)
            .open(&file.path)
            .unwrap()
            .set_len(8_192)
            .unwrap();

        let mut fail_buf = vec![0u8; 4_096];
        let offset = 16_500u64;
        let mut fail_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset, len: fail_buf.len() },
            &mut fail_buf,
        )];
        let err = reader.read_many(&mut fail_jobs).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&file.path.display().to_string()), "got: {msg}");
        assert!(msg.contains(&format!("offset {offset}")), "got: {msg}");
        if reader.is_direct(0) {
            assert!(
                msg.contains("EOF at 16384"),
                "direct read Ok(0) at aligned offset 16384 should report EOF at 16384, got: {msg}"
            );
        }
    }

    #[test]
    fn usable_after_error() {
        let data = pattern_bytes(16_384, 8);
        let file = TempFile::new_in(&direct_temp_dir(), "recover", &data);
        let reader = ExpertReader::open(&[file.path()], 4).unwrap();

        let mut bad_buf = vec![0u8; 4_096];
        let mut bad_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 20_000, len: bad_buf.len() },
            &mut bad_buf,
        )];
        assert!(reader.read_many(&mut bad_jobs).is_err());

        let mut good_buf = vec![0u8; 5_000];
        let mut good_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 1_234, len: good_buf.len() },
            &mut good_buf,
        )];
        reader.read_many(&mut good_jobs).unwrap();
        assert_eq!(good_buf, data[1_234..6_234]);
    }

    #[test]
    fn drop_while_idle() {
        let data = pattern_bytes(4_096, 9);
        let file = TempFile::new_in(&direct_temp_dir(), "idle-drop", &data);
        let reader = ExpertReader::open(&[file.path()], 4).unwrap();
        drop(reader);
    }

    #[test]
    fn validates_jobs_before_reading() {
        let data = pattern_bytes(8_192, 10);
        let file = TempFile::new_in(&direct_temp_dir(), "validate", &data);
        let reader = ExpertReader::open(&[file.path()], 2).unwrap();

        let mut empty_jobs: Vec<(ReadSpan, &mut [u8])> = vec![];
        reader.read_many(&mut empty_jobs).unwrap();

        let mut zero_buf = vec![];
        let mut zero_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 123, len: 0 },
            &mut zero_buf,
        )];
        reader.read_many(&mut zero_jobs).unwrap();

        let mut buf = vec![0u8; 16];
        let mut bad_file: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 1, offset: 0, len: 16 },
            &mut buf,
        )];
        assert!(reader.read_many(&mut bad_file).is_err());

        let mut bad_len: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 0, len: 8 },
            &mut buf,
        )];
        assert!(reader.read_many(&mut bad_len).is_err());

        let mut bad_off: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: u64::MAX - 4, len: 16 },
            &mut buf,
        )];
        assert!(reader.read_many(&mut bad_off).is_err());
    }

    #[test]
    fn splits_large_span_across_threads() {
        let total = 3 * 1024 * 1024 + 512 * 1024 + 13_579;
        let data = pattern_bytes(total, 11);
        let file = TempFile::new_in(&direct_temp_dir(), "large-span", &data);
        let reader = ExpertReader::open(&[file.path()], 0).unwrap();

        let offset = 4_095u64;
        let len = total - offset as usize;
        let mut out = vec![0u8; len];
        let mut jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset, len },
            &mut out,
        )];
        reader.read_many(&mut jobs).unwrap();
        assert_eq!(out, data[offset as usize..]);

        // A large split span extending 1 byte past EOF names the file and the span's offset.
        let mut past_eof = vec![0u8; len + 1];
        let mut bad_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset, len: past_eof.len() },
            &mut past_eof,
        )];
        let err = reader.read_many(&mut bad_jobs).unwrap_err();
        let msg = err.to_string();
        assert!(msg.contains(&file.path.display().to_string()), "got: {msg}");
        assert!(msg.contains(&offset.to_string()), "got: {msg}");
    }

    #[test]
    fn handles_sub_page_and_exact_page_eof() {
        let sub_data = pattern_bytes(3_000, 14);
        let aligned_data = pattern_bytes(8_192, 15);
        let sub_file = TempFile::new_in(&direct_temp_dir(), "sub-page", &sub_data);
        let aligned_file = TempFile::new_in(&direct_temp_dir(), "aligned-eof", &aligned_data);

        let reader = ExpertReader::open(&[sub_file.path(), aligned_file.path()], 2).unwrap();

        let mut sub_out = vec![0u8; 2_999];
        let mut aligned_out = vec![0u8; 4_095];
        let mut ok_jobs: Vec<(ReadSpan, &mut [u8])> = vec![
            (ReadSpan { file: 0, offset: 1, len: sub_out.len() }, &mut sub_out),
            (ReadSpan { file: 1, offset: 4_097, len: aligned_out.len() }, &mut aligned_out),
        ];
        reader.read_many(&mut ok_jobs).unwrap();
        assert_eq!(sub_out, sub_data[1..]);
        assert_eq!(aligned_out, aligned_data[4_097..]);

        // 1 byte past EOF on sub-page file is an error naming file and offset.
        let mut sub_bad = vec![0u8; 3_000];
        let mut sub_bad_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 1, len: sub_bad.len() },
            &mut sub_bad,
        )];
        let err1 = reader.read_many(&mut sub_bad_jobs).unwrap_err().to_string();
        assert!(err1.contains(&sub_file.path.display().to_string()), "got: {err1}");
        assert!(err1.contains("offset 1"), "got: {err1}");

        // 1 byte past EOF on exact-page-aligned file is an error naming file and offset.
        let mut aligned_bad = vec![0u8; 4_096];
        let mut aligned_bad_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 1, offset: 4_097, len: aligned_bad.len() },
            &mut aligned_bad,
        )];
        let err2 = reader.read_many(&mut aligned_bad_jobs).unwrap_err().to_string();
        assert!(err2.contains(&aligned_file.path.display().to_string()), "got: {err2}");
        assert!(err2.contains("offset 4097"), "got: {err2}");
    }

    #[test]
    fn offset_near_i64_max_preserves_o_direct() {
        let data = pattern_bytes(8_192, 16);
        let file = TempFile::new_in(&direct_temp_dir(), "near-i64-max", &data);
        let reader = ExpertReader::open(&[file.path()], 2).unwrap();
        let was_direct = reader.is_direct(0);

        let mut buf = vec![0u8; 100];
        let near_max = (i64::MAX as u64) - 100;
        let mut bad_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: near_max, len: buf.len() },
            &mut buf,
        )];
        assert!(reader.read_many(&mut bad_jobs).is_err());
        assert_eq!(
            reader.is_direct(0),
            was_direct,
            "offset near i64::MAX must not disable O_DIRECT for the file"
        );

        let mut ok_buf = vec![0u8; 4_096];
        let mut ok_jobs: Vec<(ReadSpan, &mut [u8])> = vec![(
            ReadSpan { file: 0, offset: 123, len: ok_buf.len() },
            &mut ok_buf,
        )];
        reader.read_many(&mut ok_jobs).unwrap();
        assert_eq!(ok_buf, data[123..4_219]);
    }

    #[test]
    fn debug_format_omits_buffers_and_pointers() {
        let data = pattern_bytes(4_096, 17);
        let file = TempFile::new_in(&direct_temp_dir(), "debug-fmt", &data);
        let reader = ExpertReader::open(&[file.path()], 3).unwrap();
        let formatted = format!("{reader:?}");
        assert_eq!(formatted, "ExpertReader { files: 1, threads: 3 }");
        assert!(!formatted.contains("0x"));
    }

    #[test]
    #[ignore = "reads a multi-GB local model file via O_DIRECT; set PALITO_EXPERT_IO_BENCH_FILE"]
    fn bench_direct_throughput_1m_spans() {
        let path_str = std::env::var("PALITO_EXPERT_IO_BENCH_FILE").expect(
            "set PALITO_EXPERT_IO_BENCH_FILE to a multi-GB model file on an O_DIRECT-capable SSD",
        );
        let path = PathBuf::from(path_str);
        let file_len = fs::metadata(&path)
            .expect("stat PALITO_EXPERT_IO_BENCH_FILE")
            .len();
        let span_len = 1024 * 1024usize;
        assert!(
            file_len >= (span_len as u64) * 16,
            "bench file must be at least 16 MiB (got {file_len} bytes)"
        );

        let max_offset = file_len - span_len as u64;
        let batch_spans = 64usize;
        let batches = 16usize; // 1024 * 1 MiB = 1 GiB per thread config
        let total_bytes = (batch_spans * batches * span_len) as f64;

        let mut offsets = Vec::with_capacity(batch_spans * batches);
        let mut rng = 0xD1B5_4A32_D192_ED03u64;
        for _ in 0..(batch_spans * batches) {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            offsets.push(rng % (max_offset + 1));
        }

        let mut buffers: Vec<Vec<u8>> = (0..batch_spans).map(|_| vec![0u8; span_len]).collect();

        let mut run = |threads: usize| -> (f64, bool) {
            let reader = ExpertReader::open(std::slice::from_ref(&path), threads).unwrap();
            let direct = reader.is_direct(0);

            // Warm up worker threads (1 small batch).
            {
                let mut jobs: Vec<(ReadSpan, &mut [u8])> = buffers
                    .iter_mut()
                    .enumerate()
                    .map(|(i, b)| {
                        (
                            ReadSpan {
                                file: 0,
                                offset: offsets[i],
                                len: span_len,
                            },
                            b.as_mut_slice(),
                        )
                    })
                    .collect();
                reader.read_many(&mut jobs).unwrap();
            }

            let start = Instant::now();
            let mut checksum = 0u64;
            for batch_idx in 0..batches {
                let base = batch_idx * batch_spans;
                let mut jobs: Vec<(ReadSpan, &mut [u8])> = buffers
                    .iter_mut()
                    .enumerate()
                    .map(|(i, b)| {
                        (
                            ReadSpan {
                                file: 0,
                                offset: offsets[base + i],
                                len: span_len,
                            },
                            b.as_mut_slice(),
                        )
                    })
                    .collect();
                reader.read_many(&mut jobs).unwrap();
                for b in &buffers {
                    checksum = checksum.wrapping_add(b[0] as u64).wrapping_add(b[span_len - 1] as u64);
                }
            }
            let elapsed = start.elapsed();
            let gb_per_s = total_bytes / 1e9 / elapsed.as_secs_f64();
            eprintln!(
                "expert_io bench ({} threads, direct={direct}): {:.2} GB/s ({:.1} ms for {:.0} MiB, checksum={checksum})",
                threads,
                gb_per_s,
                elapsed.as_secs_f64() * 1e3,
                total_bytes / (1024.0 * 1024.0)
            );
            (gb_per_s, direct)
        };

        let (gbps_1, direct_1) = run(1);
        let (gbps_8, direct_8) = run(8);
        eprintln!(
            "expert_io bench summary ({}): 1t={gbps_1:.2} GB/s (direct={direct_1}), 8t={gbps_8:.2} GB/s (direct={direct_8})",
            path.display()
        );
        assert!(direct_1 && direct_8, "bench file must use O_DIRECT");
        assert!(
            gbps_8 >= 5.0,
            "expected >= 5.0 GB/s at 8 threads on 1 MiB spans, got {gbps_8:.2} GB/s"
        );
    }
}

#[cfg(all(test, not(target_os = "linux")))]
mod non_linux_tests {
    use super::*;

    #[test]
    fn reports_linux_only_error() {
        assert!(!IS_SUPPORTED);
        let err = ExpertReader::open(&[], DEFAULT_THREADS).unwrap_err();
        assert!(err.to_string().contains("Linux only"), "got: {err}");
    }
}
