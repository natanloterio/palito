#![allow(unsafe_op_in_unsafe_fn)]
//! GPU-to-CPU doorbell engine for cold MoE experts during decode and MTP verify.
//!
//! Experts absent from VRAM are mapped to a single zeroed VRAM buffer (`zero_slot`)
//! on the GPU and skipped in the `*_ptrs_z` compute kernels, avoiding scattered PCIe
//! zero-copy reads. `w4_bell_ring` posts the missing `(expert, tok_row, weight)` jobs
//! and input vectors into pinned host memory before the shared expert runs; a
//! persistent spin-thread pool deduplicates cold experts across verify rows, streams
//! each unique expert once sequentially from host RAM using exact IEEE-754 non-FMA
//! FP32 arithmetic matching `wave4.cu` (`fmad = false`), writes the weighted sum to
//! `h_y`, and releases `ack` so `w4_bell_add` adds the result back on the GPU.

use crate::cuda::split_memory::MappedHostBuffer;
use crate::cuda::{CudaContext, failure};
use super::cpu_int;
use crate::gguf::iq_tables::{IQ1S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, KSIGNS_IQ2XS};
use crate::Result;
use crate::expert_ram::{ExpertKey, Lease};
use half::f16;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering, fence};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

pub(super) const BELL_MAX_JOBS: usize = 64;
const MAX_FF: usize = 2048;
const MAX_WIDTH: usize = 4096;
const MAX_ROWS: usize = 4;

/// Shared device-mapped header written by `w4_bell_ring` and acknowledged by CPU.
/// Layout must match `struct W4BellHeader` in `src/cuda/wave4.cu`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct BellHeader {
    pub ring: u32,
    pub ack: u32,
    pub abort: u32,
    pub layer: i32,
    pub n_jobs: i32,
    pub rows: i32,
    pub e: [i32; BELL_MAX_JOBS],
    pub row: [i32; BELL_MAX_JOBS],
    pub w: [f32; BELL_MAX_JOBS],
}

#[derive(Clone, Copy)]
pub(super) struct TensorHostMeta {
    /// Address of expert 0; with an [`ExpertSource`], the tensor's offset in an expert's slot.
    pub base: usize,
    pub expert_bytes: usize,
    pub kind: i32,
    pub width: i32,
    pub rows: i32,
}

impl TensorHostMeta {
    pub const EMPTY: Self = Self {
        base: 0,
        expert_bytes: 0,
        kind: 0,
        width: 0,
        rows: 0,
    };
}

#[derive(Clone, Copy)]
pub(super) struct LayerHostMeta {
    pub tensors: [TensorHostMeta; 3],
    pub n_tensors: usize,
    #[allow(dead_code)]
    pub fused: bool,
    #[allow(dead_code)]
    pub n_expert: usize,
    pub width: usize,
    pub n_ff: usize,
}

/// Finds experts that do not have a fixed place in host memory (the SSD tier).
pub(super) trait ExpertSource: Send + Sync {
    /// Pins `experts` of `layer` in RAM, reading them from SSD if needed. `None` after an error,
    /// which the source keeps for the thread that runs the model.
    fn pin(&self, layer: usize, experts: &[u16]) -> Option<Lease>;
}

/// Statistics accumulated lock-free by the doorbell server thread.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct BellStats {
    pub rings: u64,
    pub jobs: u64,
    pub unique_experts: u64,
}

#[derive(Clone, Copy)]
struct Job {
    expert: usize,
    row: usize,
    weight: f32,
}

/// Shared state between the doorbell server thread and its spin workers.
struct WorkerShared {
    shutdown: AtomicBool,
    /// The server thread panicked: outputs since then are not valid.
    dead: AtomicBool,
    active: AtomicBool,
    parked: AtomicU32,
    epoch: AtomicU64,
    done: AtomicU64,
    n_workers: usize,
    // Current phase parameters (immutable while workers run for a generation).
    phase: AtomicU32, // 1 = gate_up, 2 = down
    n_tasks: AtomicU32,
    next_task: AtomicU32,
    layer_idx: AtomicU32,
    n_jobs: AtomicU32,
    n_runs: AtomicU32,
    width: AtomicU32,
    n_ff: AtomicU32,
    warps_gu: AtomicU32,
    warps_d: AtomicU32,
    rows_per_gu_task: AtomicU32,
    rows_per_d_task: AtomicU32,
    x_ptr: AtomicU64,
    y_ptr: AtomicU64,
    layers: Vec<LayerHostMeta>,
    // Preallocated scratch buffers (written only by the server thread between barriers,
    // or to disjoint slices by workers).
    jobs: std::cell::UnsafeCell<[Job; BELL_MAX_JOBS]>,
    by: std::cell::UnsafeCell<[usize; BELL_MAX_JOBS]>,
    run_start: std::cell::UnsafeCell<[usize; BELL_MAX_JOBS + 1]>,
    /// Host address of each unique expert's tensors for the current ring.
    run_tensors: std::cell::UnsafeCell<[[usize; 3]; BELL_MAX_JOBS]>,
    acts: std::cell::UnsafeCell<Vec<f32>>,       // [BELL_MAX_JOBS * MAX_FF]
    down_vals: std::cell::UnsafeCell<Vec<f32>>,  // [BELL_MAX_JOBS * MAX_WIDTH]
    /// Integer arithmetic, like the GPU's `q4e_few_moe_*`, where [`cpu_int::takes`] the experts;
    /// else the f32 kernels, which match the GPU's f32 ones bit for bit.
    int8: bool,
    /// The quantized `h_x` rows, and the quantized `acts` of every job.
    x_int: std::cell::UnsafeCell<cpu_int::IntInputs>,
    acts_int: std::cell::UnsafeCell<cpu_int::IntInputs>,
    threads: std::sync::Mutex<Vec<thread::Thread>>,
}

// SAFETY: `WorkerShared` synchronizes all mutable `UnsafeCell` accesses via the
// strict `gen` (Release) -> worker task execution -> `done` (AcqRel) barrier protocol.
unsafe impl Sync for WorkerShared {}
unsafe impl Send for WorkerShared {}

/// Handle owned by `Qwen4ExpCuda`. Must be dropped before `layers` and pinned buffers.
pub(super) struct CpuBell {
    pub header: MappedHostBuffer<BellHeader>,
    pub h_x: MappedHostBuffer<f32>,
    pub h_y: MappedHostBuffer<f32>,
    shared: Arc<WorkerShared>,
    server_thread: Option<thread::Thread>,
    server: Option<JoinHandle<()>>,
    workers: Vec<JoinHandle<()>>,
    rings: Arc<AtomicU64>,
    jobs_served: Arc<AtomicU64>,
    unique_served: Arc<AtomicU64>,
}

// Wrapper to pass raw pointers into the server thread safely (lifetime guaranteed by Drop).
struct RawPtr(usize);
unsafe impl Send for RawPtr {}

impl CpuBell {
    pub fn new(
        ctx: &Arc<CudaContext>,
        layers: Vec<LayerHostMeta>,
        width: usize,
        max_rows: usize,
        force_warps1: bool,
        int8: bool,
        source: Option<Arc<dyn ExpertSource>>,
    ) -> Result<Self> {
        let header = MappedHostBuffer::<BellHeader>::alloc_zeroed(ctx, 1)?;
        let buf_elems = max_rows.max(MAX_ROWS) * width;
        let h_x = MappedHostBuffer::<f32>::alloc_zeroed(ctx, buf_elems)?;
        let h_y = MappedHostBuffer::<f32>::alloc_zeroed(ctx, buf_elems)?;

        let n_total_threads = std::env::var("PALITO_BELL_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1 && n <= 32)
            .unwrap_or_else(default_bell_threads);
        let n_workers = n_total_threads.saturating_sub(1);

        let shared = Arc::new(WorkerShared {
            shutdown: AtomicBool::new(false),
            dead: AtomicBool::new(false),
            active: AtomicBool::new(false),
            parked: AtomicU32::new(0),
            epoch: AtomicU64::new(0),
            done: AtomicU64::new(0),
            n_workers,
            phase: AtomicU32::new(0),
            n_tasks: AtomicU32::new(0),
            next_task: AtomicU32::new(0),
            layer_idx: AtomicU32::new(0),
            n_jobs: AtomicU32::new(0),
            n_runs: AtomicU32::new(0),
            width: AtomicU32::new(width as u32),
            n_ff: AtomicU32::new(0),
            warps_gu: AtomicU32::new(1),
            warps_d: AtomicU32::new(1),
            rows_per_gu_task: AtomicU32::new(16),
            rows_per_d_task: AtomicU32::new(64),
            x_ptr: AtomicU64::new(h_x.as_slice().as_ptr() as u64),
            y_ptr: AtomicU64::new(h_y.as_slice().as_ptr() as u64),
            layers,
            jobs: std::cell::UnsafeCell::new([Job { expert: 0, row: 0, weight: 0.0 }; BELL_MAX_JOBS]),
            by: std::cell::UnsafeCell::new([0; BELL_MAX_JOBS]),
            run_start: std::cell::UnsafeCell::new([0; BELL_MAX_JOBS + 1]),
            run_tensors: std::cell::UnsafeCell::new([[0; 3]; BELL_MAX_JOBS]),
            acts: std::cell::UnsafeCell::new(vec![0.0; BELL_MAX_JOBS * MAX_FF]),
            down_vals: std::cell::UnsafeCell::new(vec![0.0; BELL_MAX_JOBS * width.max(MAX_WIDTH)]),
            int8,
            x_int: std::cell::UnsafeCell::new(cpu_int::IntInputs::new(MAX_ROWS, width)),
            acts_int: std::cell::UnsafeCell::new(cpu_int::IntInputs::new(BELL_MAX_JOBS, MAX_FF)),
            threads: std::sync::Mutex::new(Vec::with_capacity(n_workers)),
        });

        let pin_threads = std::env::var("PALITO_BELL_PIN").as_deref() != Ok("0");
        let cpu_ids = if pin_threads {
            crate::cpu::tmac::preferred_cpu_ids_for_pool(n_total_threads)
        } else {
            None
        };
        let mut workers = Vec::with_capacity(n_workers);
        for wi in 0..n_workers {
            let s = Arc::clone(&shared);
            let pin_cpu = cpu_ids.as_ref().and_then(|ids| ids.get(wi + 1).copied());
            let h = thread::Builder::new()
                .name("palito-bell-w".into())
                .spawn(move || {
                    if let Some(cpu) = pin_cpu {
                        crate::cpu::tmac::pin_current_thread_to_cpu(cpu);
                    }
                    worker_loop(s);
                })
                .map_err(failure)?;
            shared.threads.lock().expect("bell threads").push(h.thread().clone());
            workers.push(h);
        }

        let rings = Arc::new(AtomicU64::new(0));
        let jobs_served = Arc::new(AtomicU64::new(0));
        let unique_served = Arc::new(AtomicU64::new(0));

        let hdr_raw = RawPtr(header.as_slice().as_ptr() as usize);
        let x_raw = RawPtr(h_x.as_slice().as_ptr() as usize);
        let y_raw = RawPtr(h_y.as_slice().as_ptr() as usize);
        let s_srv = Arc::clone(&shared);
        let r_srv = Arc::clone(&rings);
        let j_srv = Arc::clone(&jobs_served);
        let u_srv = Arc::clone(&unique_served);
        let srv_pin_cpu = cpu_ids.as_ref().and_then(|ids| ids.first().copied());

        let server = thread::Builder::new()
            .name("palito-bell-srv".into())
            .spawn(move || {
                if let Some(cpu) = srv_pin_cpu {
                    crate::cpu::tmac::pin_current_thread_to_cpu(cpu);
                }
                server_loop(
                    hdr_raw,
                    x_raw,
                    y_raw,
                    s_srv,
                    force_warps1,
                    source,
                    r_srv,
                    j_srv,
                    u_srv,
                );
            })
            .map_err(failure)?;
        let server_thread = Some(server.thread().clone());

        Ok(Self {
            header,
            h_x,
            h_y,
            shared,
            server_thread,
            server: Some(server),
            workers,
            rings,
            jobs_served,
            unique_served,
        })
    }

    pub fn header_dptr(&self) -> u64 {
        self.header.device_ptr()
    }

    pub fn h_x_dptr(&self) -> u64 {
        self.h_x.device_ptr()
    }

    pub fn h_y_dptr(&self) -> u64 {
        self.h_y.device_ptr()
    }

    /// Ensures the doorbell server thread is awake and spinning before launching layers.
    #[inline]
    pub fn wake(&self) {
        if !self.shared.active.swap(true, Ordering::AcqRel)
            && let Some(t) = &self.server_thread
        {
            t.unpark();
        }
    }

    /// Whether the server thread exited unexpectedly. It never recovers.
    pub fn is_dead(&self) -> bool {
        self.shared.dead.load(Ordering::Acquire)
    }

    pub fn stats(&self) -> BellStats {
        BellStats {
            rings: self.rings.load(Ordering::Relaxed),
            jobs: self.jobs_served.load(Ordering::Relaxed),
            unique_experts: self.unique_served.load(Ordering::Relaxed),
        }
    }

    pub fn shutdown(&mut self) {
        if self.shared.shutdown.swap(true, Ordering::AcqRel) {
            return;
        }
        // Abort any GPU wait first so the stream cannot hang.
        let hdr = &mut self.header.as_mut_slice()[0];
        unsafe {
            let p = (&mut hdr.abort) as *mut u32;
            p.write_volatile(1);
        }
        fence(Ordering::Release);
        self.shared.active.store(true, Ordering::Release);
        if let Some(t) = &self.server_thread {
            t.unpark();
        }
        for t in self.shared.threads.lock().expect("bell threads").iter() {
            t.unpark();
        }
        if let Some(h) = self.server.take() {
            let _ = h.join();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

impl Drop for CpuBell {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop(shared: Arc<WorkerShared>) {
    let mut seen_gen = 0u64;
    let mut last_work = Instant::now();
    let mut spins = 0u32;
    loop {
        let g = shared.epoch.load(Ordering::Acquire);
        if g != seen_gen {
            seen_gen = g;
            run_phase_tasks(&shared);
            shared.done.fetch_add(1, Ordering::AcqRel);
            last_work = Instant::now();
            spins = 0;
            continue;
        }
        spins = spins.wrapping_add(1);
        if (spins & 63) == 0 && shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        if (spins & 4095) == 0
            && (!shared.active.load(Ordering::Acquire)
                || last_work.elapsed() > Duration::from_millis(50))
        {
            shared.parked.fetch_add(1, Ordering::SeqCst);
            if shared.epoch.load(Ordering::SeqCst) != seen_gen
                || shared.shutdown.load(Ordering::Acquire)
            {
                shared.parked.fetch_sub(1, Ordering::Release);
                continue;
            }
            thread::park_timeout(Duration::from_millis(5));
            shared.parked.fetch_sub(1, Ordering::Release);
            last_work = Instant::now();
            spins = 0;
        } else {
            std::hint::spin_loop();
        }
    }
}

fn dispatch_phase(shared: &WorkerShared, phase: u32, n_tasks: u32) {
    if n_tasks == 0 {
        return;
    }
    shared.phase.store(phase, Ordering::Relaxed);
    shared.n_tasks.store(n_tasks, Ordering::Relaxed);
    shared.next_task.store(0, Ordering::Relaxed);
    if shared.n_workers == 0 || n_tasks <= 1 {
        run_phase_tasks(shared);
        return;
    }
    shared.done.store(0, Ordering::Relaxed);
    let next_gen = shared.epoch.load(Ordering::Relaxed) + 1;
    shared.epoch.store(next_gen, Ordering::SeqCst);
    // Wake parked workers only when at least one worker actually parked.
    if shared.parked.load(Ordering::SeqCst) > 0
        && let Ok(ts) = shared.threads.try_lock()
    {
        for t in ts.iter() {
            t.unpark();
        }
    }
    run_phase_tasks(shared);
    let need = shared.n_workers as u64;
    while shared.done.load(Ordering::Acquire) < need {
        std::hint::spin_loop();
    }
}

/// If the doorbell thread panics, marks it dead and only then frees the waiting GPU, so whoever
/// sees the aborted step's output also sees [`CpuBell::is_dead`].
struct ServerExitGuard {
    hdr_ptr: *mut BellHeader,
    shared: Arc<WorkerShared>,
}

impl Drop for ServerExitGuard {
    fn drop(&mut self) {
        if !thread::panicking() {
            return;
        }
        self.shared.dead.store(true, Ordering::Release);
        fence(Ordering::Release);
        // SAFETY: the mapped header outlives this thread, which `CpuBell::shutdown` joins.
        unsafe { (&mut (*self.hdr_ptr).abort as *mut u32).write_volatile(1) };
    }
}

#[allow(clippy::too_many_arguments)]
fn server_loop(
    hdr_raw: RawPtr,
    x_raw: RawPtr,
    y_raw: RawPtr,
    shared: Arc<WorkerShared>,
    force_warps1: bool,
    source: Option<Arc<dyn ExpertSource>>,
    rings_stat: Arc<AtomicU64>,
    jobs_stat: Arc<AtomicU64>,
    unique_stat: Arc<AtomicU64>,
) {
    let hdr_ptr = hdr_raw.0 as *mut BellHeader;
    let x_ptr = x_raw.0 as *const f32;
    let y_ptr = y_raw.0 as *mut f32;
    let _exit_guard = ServerExitGuard { hdr_ptr, shared: Arc::clone(&shared) };
    let mut seen_ring = 0u32;
    let mut last_ring = Instant::now();
    let mut spins = 0u32;

    loop {
        let r = unsafe { (&(*hdr_ptr).ring as *const u32).read_volatile() };
        if r != seen_ring {
            fence(Ordering::Acquire);
            shared.active.store(true, Ordering::Release);
            seen_ring = r;
            last_ring = Instant::now();
            spins = 0;

            let (jobs_n, unique_n) = unsafe {
                serve_one_ring(hdr_ptr, x_ptr, y_ptr, &shared, force_warps1, source.as_deref())
            };
            fence(Ordering::Release);
            unsafe {
                (&mut (*hdr_ptr).ack as *mut u32).write_volatile(r);
            }
            rings_stat.fetch_add(1, Ordering::Relaxed);
            jobs_stat.fetch_add(jobs_n as u64, Ordering::Relaxed);
            unique_stat.fetch_add(unique_n as u64, Ordering::Relaxed);
            continue;
        }
        spins = spins.wrapping_add(1);
        if (spins & 63) == 0 && shared.shutdown.load(Ordering::Acquire) {
            return;
        }
        if (spins & 4095) == 0 && last_ring.elapsed() > Duration::from_millis(200) {
            shared.active.store(false, Ordering::Release);
            // Re-check ring after clearing active to avoid lost wakeups.
            let r2 = unsafe { (&(*hdr_ptr).ring as *const u32).read_volatile() };
            if r2 != seen_ring {
                shared.active.store(true, Ordering::Release);
                continue;
            }
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            // Bounded park so a wake() race can never deadlock the GPU stream.
            thread::park_timeout(Duration::from_millis(1));
            last_ring = Instant::now();
            spins = 0;
        } else {
            std::hint::spin_loop();
        }
    }
}

unsafe fn serve_one_ring(
    hdr_ptr: *const BellHeader,
    x_ptr: *const f32,
    y_ptr: *mut f32,
    shared: &WorkerShared,
    force_warps1: bool,
    source: Option<&dyn ExpertSource>,
) -> (usize, usize) {
    let hdr = &*hdr_ptr;
    let layer_idx = (hdr.layer as usize).min(shared.layers.len() - 1);
    let n_jobs = (hdr.n_jobs.max(0) as usize).min(BELL_MAX_JOBS);
    let rows = (hdr.rows.max(1) as usize).min(MAX_ROWS);
    let meta = &shared.layers[layer_idx];
    let width = meta.width;
    let n_ff = meta.n_ff;

    if n_jobs == 0 {
        let out = std::slice::from_raw_parts_mut(y_ptr, rows * width);
        out.fill(0.0);
        return (0, 0);
    }

    let jobs = &mut *shared.jobs.get();
    let by = &mut *shared.by.get();
    let run_start = &mut *shared.run_start.get();
    for j in 0..n_jobs {
        jobs[j] = Job {
            expert: hdr.e[j] as usize,
            row: (hdr.row[j] as usize).min(rows - 1),
            weight: hdr.w[j],
        };
        by[j] = j;
    }
    // Insertion sort `by[0..n_jobs]` by expert ID (stable, zero allocation).
    for i in 1..n_jobs {
        let key = by[i];
        let key_e = jobs[key].expert;
        let mut p = i;
        while p > 0 && jobs[by[p - 1]].expert > key_e {
            by[p] = by[p - 1];
            p -= 1;
        }
        by[p] = key;
    }
    let mut n_runs = 0usize;
    for i in 0..n_jobs {
        if i == 0 || jobs[by[i]].expert != jobs[by[i - 1]].expert {
            run_start[n_runs] = i;
            n_runs += 1;
        }
    }
    run_start[n_runs] = n_jobs;

    // Held until the outputs are written, so no slot is reused while workers read it.
    let mut lease = None;
    if let Some(source) = source {
        let mut experts = [0u16; BELL_MAX_JOBS];
        for (u, e) in experts[..n_runs].iter_mut().enumerate() {
            *e = jobs[by[run_start[u]]].expert as u16;
        }
        lease = source.pin(layer_idx, &experts[..n_runs]);
        if lease.is_none() {
            std::slice::from_raw_parts_mut(y_ptr, rows * width).fill(0.0);
            return (n_jobs, n_runs);
        }
    }
    let run_tensors = &mut *shared.run_tensors.get();
    for (u, tensors) in run_tensors[..n_runs].iter_mut().enumerate() {
        let expert = jobs[by[run_start[u]]].expert;
        let slot = lease.as_ref().map(|l| {
            l.ptr(ExpertKey { layer: layer_idx as u16, expert: expert as u16 }) as usize
        });
        for (addr, t) in tensors.iter_mut().zip(&meta.tensors[..meta.n_tensors]) {
            *addr = t.base + slot.unwrap_or(expert * t.expert_bytes);
        }
    }

    let gate_meta = &meta.tensors[0];
    let down_meta = &meta.tensors[meta.n_tensors - 1];
    let sel_u32 = (rows * 8) as u32; // matches gridDim.y in run_layer_ffn
    let warps_gu = if force_warps1 {
        crate::cuda::matvec_warps_per_row(gate_meta.kind, gate_meta.rows as u32, sel_u32, gate_meta.width as u32)
    } else {
        super::expert_cache::offload_warps_per_row(gate_meta.kind, gate_meta.rows as u32, sel_u32, gate_meta.width as u32)
    };
    let warps_d = if force_warps1 {
        crate::cuda::matvec_warps_per_row(down_meta.kind, down_meta.rows as u32, sel_u32, down_meta.width as u32)
    } else {
        super::expert_cache::offload_warps_per_row(down_meta.kind, down_meta.rows as u32, sel_u32, down_meta.width as u32)
    };

    let n_threads = (shared.n_workers + 1).max(1);
    let total_gu_rows = n_runs * n_ff;
    let r_gu = ((total_gu_rows / (n_threads * 4)).max(4).min(16) + 3) & !3;
    let gu_per_run = n_ff.div_ceil(r_gu);
    let total_d_rows = n_runs * width;
    let r_d = ((total_d_rows / (n_threads * 4)).max(16).min(64) + 15) & !15;
    let d_per_run = width.div_ceil(r_d);

    shared.layer_idx.store(layer_idx as u32, Ordering::Relaxed);
    shared.n_jobs.store(n_jobs as u32, Ordering::Relaxed);
    shared.n_runs.store(n_runs as u32, Ordering::Relaxed);
    shared.width.store(width as u32, Ordering::Relaxed);
    shared.n_ff.store(n_ff as u32, Ordering::Relaxed);
    shared.warps_gu.store(warps_gu, Ordering::Relaxed);
    shared.warps_d.store(warps_d, Ordering::Relaxed);
    shared.rows_per_gu_task.store(r_gu as u32, Ordering::Relaxed);
    shared.rows_per_d_task.store(r_d as u32, Ordering::Relaxed);
    shared.x_ptr.store(x_ptr as u64, Ordering::Relaxed);
    shared.y_ptr.store(y_ptr as u64, Ordering::Relaxed);

    let int8 = uses_int8(shared, meta);
    if int8 {
        let x_int = &mut *shared.x_int.get();
        for row in 0..rows {
            x_int.set(row, std::slice::from_raw_parts(x_ptr.add(row * width), width));
        }
    }

    // Phase 1: gate + up + SwiGLU (deduplicated per unique cold expert).
    dispatch_phase(shared, 1, (n_runs * gu_per_run) as u32);

    if int8 {
        let (acts, acts_int) = (&*shared.acts.get(), &mut *shared.acts_int.get());
        for j in 0..n_jobs {
            acts_int.set(j, &acts[j * n_ff..][..n_ff]);
        }
    }

    // Phase 2: down projection (deduplicated per unique cold expert).
    dispatch_phase(shared, 2, (n_runs * d_per_run) as u32);

    // Phase 3: accumulate weighted down outputs into `y[row * width + d]` in original job order
    // (matches `w4_moe_combine` order).
    let down_vals = &*shared.down_vals.get();
    let out = std::slice::from_raw_parts_mut(y_ptr, rows * width);
    out.fill(0.0);
    let use_avx2 = is_avx2();
    for j in 0..n_jobs {
        let jb = jobs[j];
        let src = &down_vals[j * width..(j + 1) * width];
        let dst = &mut out[jb.row * width..(jb.row + 1) * width];
        let wt = jb.weight;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            axpy_avx2_no_fma(dst, src, wt);
            continue;
        }
        for d in 0..width {
            dst[d] += wt * src[d];
        }
    }

    (n_jobs, n_runs)
}

/// Whether this layer's experts run on the integer kernels.
fn uses_int8(shared: &WorkerShared, meta: &LayerHostMeta) -> bool {
    shared.int8 && meta.tensors[..meta.n_tensors].iter().all(|t| cpu_int::takes(t.kind, t.width as usize))
}

/// `dot_row_multi`, or the integer kernels when the inputs come quantized.
///
/// # Safety
/// As [`dot_row_multi`] and [`cpu_int::dot_row`].
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn dot_row(
    kind: i32,
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    xs_int: Option<&[cpu_int::IntInput]>,
    out: &mut [f32],
    use_avx2: bool,
) {
    match xs_int {
        Some(xs) => {
            for (xs, out) in xs.chunks(4).zip(out.chunks_mut(4)) {
                cpu_int::dot_row(kind, row, width, xs, out);
            }
        }
        None => dot_row_multi(kind, row, width, warps, xs, out, use_avx2),
    }
}

fn run_phase_tasks(shared: &WorkerShared) {
    let phase = shared.phase.load(Ordering::Relaxed);
    let n_tasks = shared.n_tasks.load(Ordering::Relaxed);
    let layer_idx = shared.layer_idx.load(Ordering::Relaxed) as usize;
    let meta = &shared.layers[layer_idx];
    let n_ff = shared.n_ff.load(Ordering::Relaxed) as usize;
    let width = shared.width.load(Ordering::Relaxed) as usize;
    let warps_gu = shared.warps_gu.load(Ordering::Relaxed) as usize;
    let warps_d = shared.warps_d.load(Ordering::Relaxed) as usize;
    let use_avx2 = is_avx2();

    let jobs = unsafe { &*shared.jobs.get() };
    let by = unsafe { &*shared.by.get() };
    let run_start = unsafe { &*shared.run_start.get() };
    let run_tensors = unsafe { &*shared.run_tensors.get() };
    let int8 = uses_int8(shared, meta);

    if phase == 1 {
        let r_gu = shared.rows_per_gu_task.load(Ordering::Relaxed) as usize;
        let gu_per_run = n_ff.div_ceil(r_gu);
        let x_base = shared.x_ptr.load(Ordering::Relaxed) as *const f32;
        let acts = unsafe { &mut *shared.acts.get() };
        let gate_m = &meta.tensors[0];
        let up_m = &meta.tensors[1];

        loop {
            let t = shared.next_task.fetch_add(1, Ordering::Relaxed);
            if t >= n_tasks {
                break;
            }
            let u = t as usize / gu_per_run;
            let ri = t as usize % gu_per_run;
            let r0 = ri * r_gu;
            let r1 = (r0 + r_gu).min(n_ff);
            let i0 = run_start[u];
            let i1 = run_start[u + 1];
            let m = i1 - i0;

            let g_base = run_tensors[u][0] as *const u8;
            let u_base = run_tensors[u][1] as *const u8;
            let g_row_bytes = gate_m.expert_bytes / n_ff;
            let u_row_bytes = up_m.expert_bytes / n_ff;

            let mut xs = [std::ptr::null::<f32>(); BELL_MAX_JOBS];
            for k in 0..m {
                let row_id = jobs[by[i0 + k]].row;
                xs[k] = unsafe { x_base.add(row_id * width) };
            }
            // SAFETY: written before this phase started.
            let x_int = unsafe { &*shared.x_int.get() };
            let inputs: [_; BELL_MAX_JOBS] =
                std::array::from_fn(|k| x_int.get(if int8 && k < m { jobs[by[i0 + k]].row } else { 0 }));
            let xs_int = int8.then_some(&inputs[..m]);

            let mut gs = [0.0f32; 32 * 4];
            let mut us = [0.0f32; 32 * 4];
            let span = r1 - r0;
            if m <= 4 && span <= 32 {
                // Stream contiguous gate rows first, then contiguous up rows (DDR5 prefetcher friendly).
                for q in 0..span {
                    let row_ptr = unsafe { g_base.add((r0 + q) * g_row_bytes) };
                    if q + 2 < span {
                        prefetch_row_t0(unsafe { g_base.add((r0 + q + 2) * g_row_bytes) }, g_row_bytes);
                    }
                    unsafe {
                        dot_row(
                            gate_m.kind,
                            row_ptr,
                            width,
                            warps_gu,
                            &xs[..m], xs_int,
                            &mut gs[q * m..(q + 1) * m],
                            use_avx2,
                        );
                    }
                }
                for q in 0..span {
                    let row_ptr = unsafe { u_base.add((r0 + q) * u_row_bytes) };
                    if q + 2 < span {
                        prefetch_row_t0(unsafe { u_base.add((r0 + q + 2) * u_row_bytes) }, u_row_bytes);
                    }
                    unsafe {
                        dot_row(
                            up_m.kind,
                            row_ptr,
                            width,
                            warps_gu,
                            &xs[..m], xs_int,
                            &mut us[q * m..(q + 1) * m],
                            use_avx2,
                        );
                    }
                }
                for k in 0..m {
                    let j = by[i0 + k];
                    let dst = &mut acts[j * n_ff + r0..j * n_ff + r1];
                    for q in 0..span {
                        let g = gs[q * m + k];
                        let uv = us[q * m + k];
                        dst[q] = g / (1.0f32 + (-g).exp()) * uv;
                    }
                }
            } else {
                // Fallback for >4 duplicate jobs on one expert (rare).
                let mut g_tmp = [0.0f32; BELL_MAX_JOBS];
                let mut u_tmp = [0.0f32; BELL_MAX_JOBS];
                for r in r0..r1 {
                    let gp = unsafe { g_base.add(r * g_row_bytes) };
                    let up = unsafe { u_base.add(r * u_row_bytes) };
                    unsafe {
                        dot_row(gate_m.kind, gp, width, warps_gu, &xs[..m], xs_int, &mut g_tmp[..m], use_avx2);
                        dot_row(up_m.kind, up, width, warps_gu, &xs[..m], xs_int, &mut u_tmp[..m], use_avx2);
                    }
                    for k in 0..m {
                        let j = by[i0 + k];
                        let g = g_tmp[k];
                        acts[j * n_ff + r] = g / (1.0f32 + (-g).exp()) * u_tmp[k];
                    }
                }
            }
        }
    } else if phase == 2 {
        let r_d = shared.rows_per_d_task.load(Ordering::Relaxed) as usize;
        let d_per_run = width.div_ceil(r_d);
        let acts = unsafe { &*shared.acts.get() };
        let down_vals = unsafe { &mut *shared.down_vals.get() };
        let down_m = &meta.tensors[meta.n_tensors - 1];
        let d_row_bytes = down_m.expert_bytes / width;

        loop {
            let t = shared.next_task.fetch_add(1, Ordering::Relaxed);
            if t >= n_tasks {
                break;
            }
            let u = t as usize / d_per_run;
            let ri = t as usize % d_per_run;
            let r0 = ri * r_d;
            let r1 = (r0 + r_d).min(width);
            let i0 = run_start[u];
            let i1 = run_start[u + 1];
            let m = i1 - i0;
            let d_base = run_tensors[u][meta.n_tensors - 1] as *const u8;

            let mut xs = [std::ptr::null::<f32>(); BELL_MAX_JOBS];
            for k in 0..m {
                let j = by[i0 + k];
                xs[k] = unsafe { acts.as_ptr().add(j * n_ff) };
            }
            // SAFETY: written before this phase started.
            let acts_int = unsafe { &*shared.acts_int.get() };
            let inputs: [_; BELL_MAX_JOBS] =
                std::array::from_fn(|k| acts_int.get(if int8 && k < m { by[i0 + k] } else { 0 }));
            let xs_int = int8.then_some(&inputs[..m]);

            if m <= 4 {
                let mut out_tmp = [0.0f32; 4];
                for r in r0..r1 {
                    let rp = unsafe { d_base.add(r * d_row_bytes) };
                    if r + 2 < r1 {
                        prefetch_row_t0(unsafe { d_base.add((r + 2) * d_row_bytes) }, d_row_bytes);
                    }
                    unsafe {
                        dot_row(down_m.kind, rp, n_ff, warps_d, &xs[..m], xs_int, &mut out_tmp[..m], use_avx2);
                    }
                    for k in 0..m {
                        let j = by[i0 + k];
                        down_vals[j * width + r] = out_tmp[k];
                    }
                }
            } else {
                let mut out_tmp = [0.0f32; BELL_MAX_JOBS];
                for r in r0..r1 {
                    let rp = unsafe { d_base.add(r * d_row_bytes) };
                    unsafe {
                        dot_row(down_m.kind, rp, n_ff, warps_d, &xs[..m], xs_int, &mut out_tmp[..m], use_avx2);
                    }
                    for k in 0..m {
                        let j = by[i0 + k];
                        down_vals[j * width + r] = out_tmp[k];
                    }
                }
            }
        }
    }
}

#[inline]
pub(super) fn is_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Whether [`dot_row_multi`] has an AVX2 implementation for `(kind, width)`.
/// Kinds without AVX2 kernels fall back to scalar FP32 across all doorbell threads.
#[inline]
pub(super) fn has_avx2_kernel(kind: i32, width: usize) -> bool {
    match kind {
        21 | 23 => true,
        12 => width == 512,
        8 => width % 32 == 0,
        _ => false,
    }
}

/// Pick the physical core count on Linux (avoiding hyperthread spin-convoys inside
/// the doorbell barrier). Falls back to `available_parallelism` clamped to `[1, 24]`.
fn default_bell_threads() -> usize {
    #[cfg(target_os = "linux")]
    {
        use std::collections::BTreeSet;
        if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu") {
            let mut cores = BTreeSet::new();
            for entry in entries.flatten() {
                let name = entry.file_name();
                let s = name.to_string_lossy();
                if let Some(rest) = s.strip_prefix("cpu")
                    && !rest.is_empty()
                    && rest.bytes().all(|b| b.is_ascii_digit())
                {
                    let base = entry.path().join("topology");
                    if let (Ok(pkg), Ok(core)) = (
                        std::fs::read_to_string(base.join("physical_package_id")),
                        std::fs::read_to_string(base.join("core_id")),
                    ) {
                        cores.insert((pkg.trim().to_string(), core.trim().to_string()));
                    }
                }
            }
            if !cores.is_empty() {
                return cores.len().clamp(1, 24);
            }
        }
    }
    thread::available_parallelism()
        .map_or(16, |n| n.get())
        .clamp(1, 24)
}

#[inline]
fn prefetch_row_t0(p: *const u8, bytes: usize) {
    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let mut off = 0usize;
        while off < bytes {
            _mm_prefetch(p.add(off) as *const i8, _MM_HINT_T0);
            off += 256;
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (p, bytes);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_avx2_no_fma(dst: &mut [f32], src: &[f32], wt: f32) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let wv = _mm256_set1_ps(wt);
    let mut i = 0usize;
    while i + 8 <= n {
        let d = _mm256_loadu_ps(dst.as_ptr().add(i));
        let s = _mm256_loadu_ps(src.as_ptr().add(i));
        _mm256_storeu_ps(dst.as_mut_ptr().add(i), _mm256_add_ps(d, _mm256_mul_ps(wv, s)));
        i += 8;
    }
    while i < n {
        dst[i] += wt * src[i];
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
static IQ3S_GRID_F32: std::sync::LazyLock<[[f32; 4]; 512]> = std::sync::LazyLock::new(|| {
    let mut tbl = [[0.0f32; 4]; 512];
    for i in 0..512 {
        let g = IQ3S_GRID[i];
        tbl[i] = [
            (g & 255) as f32,
            ((g >> 8) & 255) as f32,
            ((g >> 16) & 255) as f32,
            ((g >> 24) & 255) as f32,
        ];
    }
    tbl
});

#[cfg(target_arch = "x86_64")]
const SIGN_FLIP_4: [[i32; 4]; 16] = {
    let mut tbl = [[0i32; 4]; 16];
    let mut s = 0usize;
    while s < 16 {
        let mut j = 0usize;
        while j < 4 {
            tbl[s][j] = if (s & (1 << j)) != 0 { i32::MIN } else { 0 };
            j += 1;
        }
        s += 1;
    }
    tbl
};

#[inline]
fn half_at(p: *const u8) -> f32 {
    unsafe {
        let bits = u16::from_le_bytes([*p, *p.add(1)]);
        f16::from_bits(bits).to_f32()
    }
}

#[inline]
fn warp_sum_32(lanes: &mut [f32; 32]) -> f32 {
    for off in [16usize, 8, 4, 2, 1] {
        let prev = *lanes;
        for l in 0..32 {
            lanes[l] = prev[l] + prev[l ^ off];
        }
    }
    lanes[0]
}

const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// Exact multi-input dot product for one packed row, matching `wave4.cu` (`fmad = false`)
/// lane-by-lane and butterfly-sum-by-butterfly-sum.
#[inline]
unsafe fn dot_row_multi(
    kind: i32,
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
    use_avx2: bool,
) {
    let m = xs.len();
    for v in out.iter_mut() {
        *v = 0.0;
    }
    match kind {
        21 => {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                match m {
                    1 => { out[0] = iq3_s_row_avx2_m::<1>(row, width, warps, xs)[0]; return; }
                    2 => { out[..2].copy_from_slice(&iq3_s_row_avx2_m::<2>(row, width, warps, xs)); return; }
                    3 => { out[..3].copy_from_slice(&iq3_s_row_avx2_m::<3>(row, width, warps, xs)); return; }
                    4 => { out[..4].copy_from_slice(&iq3_s_row_avx2_m::<4>(row, width, warps, xs)); return; }
                    _ => {}
                }
            }
            iq3_s_row_scalar_multi(row, width, warps, xs, out);
        }
        23 => {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                match m {
                    1 => { out[0] = iq4_xs_row_avx2_m::<1>(row, width, warps, xs)[0]; return; }
                    2 => { out[..2].copy_from_slice(&iq4_xs_row_avx2_m::<2>(row, width, warps, xs)); return; }
                    3 => { out[..3].copy_from_slice(&iq4_xs_row_avx2_m::<3>(row, width, warps, xs)); return; }
                    4 => { out[..4].copy_from_slice(&iq4_xs_row_avx2_m::<4>(row, width, warps, xs)); return; }
                    _ => {}
                }
            }
            iq4_xs_row_scalar_multi(row, width, warps, xs, out);
        }
        12 => {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && width == 512 {
                match m {
                    1 => { out[0] = q4_k_512_avx2_m::<1>(row, xs)[0]; return; }
                    2 => { out[..2].copy_from_slice(&q4_k_512_avx2_m::<2>(row, xs)); return; }
                    3 => { out[..3].copy_from_slice(&q4_k_512_avx2_m::<3>(row, xs)); return; }
                    4 => { out[..4].copy_from_slice(&q4_k_512_avx2_m::<4>(row, xs)); return; }
                    _ => {}
                }
            }
            q4_k_row_scalar_multi(row, width, warps, xs, out);
        }
        8 => {
            #[cfg(target_arch = "x86_64")]
            if use_avx2 && width % 32 == 0 {
                match m {
                    1 => { out[0] = q8_0_row_avx2_m::<1>(row, width, warps, xs)[0]; return; }
                    2 => { out[..2].copy_from_slice(&q8_0_row_avx2_m::<2>(row, width, warps, xs)); return; }
                    3 => { out[..3].copy_from_slice(&q8_0_row_avx2_m::<3>(row, width, warps, xs)); return; }
                    4 => { out[..4].copy_from_slice(&q8_0_row_avx2_m::<4>(row, width, warps, xs)); return; }
                    _ => {}
                }
            }
            q8_0_row_scalar_multi(row, width, warps, xs, out);
        }
        19 => iq1_s_row_scalar_multi(row, width, warps, xs, out),
        29 => iq1_m_row_scalar_multi(row, width, warps, xs, out),
        16 => iq2_xxs_row_scalar_multi(row, width, warps, xs, out),
        17 => iq2_xs_row_scalar_multi(row, width, warps, xs, out),
        _ => {}
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn transpose4_ps(
    r0: &mut std::arch::x86_64::__m128,
    r1: &mut std::arch::x86_64::__m128,
    r2: &mut std::arch::x86_64::__m128,
    r3: &mut std::arch::x86_64::__m128,
) {
    use std::arch::x86_64::*;
    let t0 = _mm_unpacklo_ps(*r0, *r1);
    let t1 = _mm_unpackhi_ps(*r0, *r1);
    let t2 = _mm_unpacklo_ps(*r2, *r3);
    let t3 = _mm_unpackhi_ps(*r2, *r3);
    *r0 = _mm_movelh_ps(t0, t2);
    *r1 = _mm_movehl_ps(t2, t0);
    *r2 = _mm_movelh_ps(t1, t3);
    *r3 = _mm_movehl_ps(t3, t1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn warp_sum_32_xmm(lanes: &[std::arch::x86_64::__m128; 8]) -> f32 {
    use std::arch::x86_64::*;
    let s16_0 = _mm_add_ps(lanes[0], lanes[4]);
    let s16_1 = _mm_add_ps(lanes[1], lanes[5]);
    let s16_2 = _mm_add_ps(lanes[2], lanes[6]);
    let s16_3 = _mm_add_ps(lanes[3], lanes[7]);
    let s8_0 = _mm_add_ps(s16_0, s16_2);
    let s8_1 = _mm_add_ps(s16_1, s16_3);
    let s4 = _mm_add_ps(s8_0, s8_1);
    let s2 = _mm_add_ps(s4, _mm_shuffle_ps(s4, s4, 0b00_00_11_10));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 0b00_00_00_01));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq3_s_row_avx2_m<const M: usize>(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
) -> [f32; M] {
    use std::arch::x86_64::*;
    let nsb = width >> 8;
    let mut out = [0.0f32; M];
    let grid = &*IQ3S_GRID_F32;
    let zero = _mm_setzero_ps();

    for part in 0..warps {
        let mut lanes = [[zero; 8]; M];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 110);
            let d = half_at(p);
            let x_sb_off = sb << 8;
            for ib in 0..8usize {
                let sc = *p.add(106 + (ib >> 1)) as u32;
                let db = _mm_set1_ps(d * (1 + 2 * ((sc >> (4 * (ib & 1))) & 15)) as f32);
                let qh = *p.add(66 + ib) as u32;
                let mut g_lo = [zero; 4];
                let mut g_hi = [zero; 4];
                let mut f_lo = [zero; 4];
                let mut f_hi = [zero; 4];
                for l in 0..4usize {
                    let qs = u16::from_le_bytes([
                        *p.add(2 + 8 * ib + 2 * l),
                        *p.add(3 + 8 * ib + 2 * l),
                    ]) as u32;
                    let signs = *p.add(74 + 4 * ib + l) as usize;
                    let i1 = ((qs & 255) | ((qh << (8 - 2 * l)) & 256)) as usize;
                    let i2 = ((qs >> 8) | ((qh << (7 - 2 * l)) & 256)) as usize;
                    g_lo[l] = _mm_loadu_ps(grid[i1].as_ptr());
                    g_hi[l] = _mm_loadu_ps(grid[i2].as_ptr());
                    f_lo[l] = _mm_castsi128_ps(_mm_loadu_si128(
                        SIGN_FLIP_4[signs & 15].as_ptr() as *const __m128i,
                    ));
                    f_hi[l] = _mm_castsi128_ps(_mm_loadu_si128(
                        SIGN_FLIP_4[signs >> 4].as_ptr() as *const __m128i,
                    ));
                }
                let xo = x_sb_off + ib * 32;
                for k in 0..M {
                    let xp = xs[k].add(xo);
                    let mut p0 = _mm_xor_ps(_mm_mul_ps(g_lo[0], _mm_loadu_ps(xp)), f_lo[0]);
                    let mut p1 = _mm_xor_ps(_mm_mul_ps(g_lo[1], _mm_loadu_ps(xp.add(8))), f_lo[1]);
                    let mut p2 = _mm_xor_ps(_mm_mul_ps(g_lo[2], _mm_loadu_ps(xp.add(16))), f_lo[2]);
                    let mut p3 = _mm_xor_ps(_mm_mul_ps(g_lo[3], _mm_loadu_ps(xp.add(24))), f_lo[3]);
                    transpose4_ps(&mut p0, &mut p1, &mut p2, &mut p3);
                    let mut dot = _mm_add_ps(zero, p0);
                    dot = _mm_add_ps(dot, p1);
                    dot = _mm_add_ps(dot, p2);
                    dot = _mm_add_ps(dot, p3);

                    let mut q0 = _mm_xor_ps(_mm_mul_ps(g_hi[0], _mm_loadu_ps(xp.add(4))), f_hi[0]);
                    let mut q1 = _mm_xor_ps(_mm_mul_ps(g_hi[1], _mm_loadu_ps(xp.add(12))), f_hi[1]);
                    let mut q2 = _mm_xor_ps(_mm_mul_ps(g_hi[2], _mm_loadu_ps(xp.add(20))), f_hi[2]);
                    let mut q3 = _mm_xor_ps(_mm_mul_ps(g_hi[3], _mm_loadu_ps(xp.add(28))), f_hi[3]);
                    transpose4_ps(&mut q0, &mut q1, &mut q2, &mut q3);
                    dot = _mm_add_ps(dot, q0);
                    dot = _mm_add_ps(dot, q1);
                    dot = _mm_add_ps(dot, q2);
                    dot = _mm_add_ps(dot, q3);

                    lanes[k][ib] = _mm_add_ps(lanes[k][ib], _mm_mul_ps(db, dot));
                }
            }
            sb += warps;
        }
        for k in 0..M {
            out[k] += warp_sum_32_xmm(&lanes[k]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn iq4_xs_row_avx2_m<const M: usize>(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
) -> [f32; M] {
    use std::arch::x86_64::*;
    let nsb = width >> 8;
    let mut out = [0.0f32; M];
    let zero = _mm_setzero_ps();
    let kval = _mm_loadu_si128(KVALUES_IQ4NL.as_ptr() as *const __m128i);
    let m4 = _mm_set1_epi8(0x0f);

    for part in 0..warps {
        let mut lanes = [[zero; 8]; M];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 136);
            let d = half_at(p);
            let sh = u16::from_le_bytes([*p.add(2), *p.add(3)]) as u32;
            let x_sb_off = sb << 8;
            for ib in 0..8usize {
                let lo = ((*p.add(4 + (ib >> 1)) as u32) >> (4 * (ib & 1))) & 15;
                let hi = (sh >> (2 * ib)) & 3;
                let dl = _mm_set1_ps(d * ((lo | (hi << 4)) as i32 - 32) as f32);
                let bits = _mm_loadu_si128(p.add(8 + ib * 16) as *const __m128i);
                let lo_i8 = _mm_shuffle_epi8(kval, _mm_and_si128(bits, m4));
                let hi_i8 = _mm_shuffle_epi8(kval, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
                let w_lo0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_i8));
                let w_lo1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_i8, 8)));
                let w_hi0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_i8));
                let w_hi1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_i8, 8)));
                let xo = x_sb_off + ib * 32;
                for k in 0..M {
                    let xa = xs[k].add(xo);
                    let xb = xa.add(16);
                    let pl0 = _mm256_mul_ps(w_lo0, _mm256_loadu_ps(xa));
                    let pl1 = _mm256_mul_ps(w_lo1, _mm256_loadu_ps(xa.add(8)));
                    let ph0 = _mm256_mul_ps(w_hi0, _mm256_loadu_ps(xb));
                    let ph1 = _mm256_mul_ps(w_hi1, _mm256_loadu_ps(xb.add(8)));

                    let mut r0 = _mm256_castps256_ps128(pl0);
                    let mut r1 = _mm256_extractf128_ps(pl0, 1);
                    let mut r2 = _mm256_castps256_ps128(pl1);
                    let mut r3 = _mm256_extractf128_ps(pl1, 1);
                    transpose4_ps(&mut r0, &mut r1, &mut r2, &mut r3);

                    let mut h0 = _mm256_castps256_ps128(ph0);
                    let mut h1 = _mm256_extractf128_ps(ph0, 1);
                    let mut h2 = _mm256_castps256_ps128(ph1);
                    let mut h3 = _mm256_extractf128_ps(ph1, 1);
                    transpose4_ps(&mut h0, &mut h1, &mut h2, &mut h3);

                    let mut dot = _mm_add_ps(r0, r1);
                    dot = _mm_add_ps(dot, r2);
                    dot = _mm_add_ps(dot, r3);
                    dot = _mm_add_ps(dot, h0);
                    dot = _mm_add_ps(dot, h1);
                    dot = _mm_add_ps(dot, h2);
                    dot = _mm_add_ps(dot, h3);

                    lanes[k][ib] = _mm_add_ps(lanes[k][ib], _mm_mul_ps(dl, dot));
                }
            }
            sb += warps;
        }
        for k in 0..M {
            out[k] += warp_sum_32_xmm(&lanes[k]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn q4_k_512_avx2_m<const M: usize>(
    row: *const u8,
    xs: &[*const f32],
) -> [f32; M] {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_ps();
    let m4 = _mm_set1_epi8(0x0f);
    let mut lanes = [[zero; 8]; M];

    for blk in 0..2usize {
        let first = blk << 8;
        let p = row.add(blk * 144);
        let d = half_at(p);
        let dm = half_at(p.add(2));
        let s0 = u32::from_le_bytes([*p.add(4), *p.add(5), *p.add(6), *p.add(7)]);
        let s1 = u32::from_le_bytes([*p.add(8), *p.add(9), *p.add(10), *p.add(11)]);
        let s2 = u32::from_le_bytes([*p.add(12), *p.add(13), *p.add(14), *p.add(15)]);
        for pair in 0..4usize {
            let qp = p.add(16 + (pair << 5));
            let q0 = _mm_loadu_si128(qp as *const __m128i);
            let q1 = _mm_loadu_si128(qp.add(16) as *const __m128i);
            let lidx = blk * 4 + pair;
            for half_i in 0..2usize {
                let group = 2 * pair + half_i;
                let shift = 8 * (group & 3);
                let lo = (s0 >> shift) & 255;
                let mid = (s1 >> shift) & 255;
                let hi = (s2 >> shift) & 255;
                let scale = if group < 4 { lo & 63 } else { (hi & 15) | ((lo >> 6) << 4) };
                let minimum = if group < 4 { mid & 63 } else { (hi >> 4) | ((mid >> 6) << 4) };
                let ds = _mm256_set1_ps(d * scale as f32);
                let ms = _mm256_set1_ps(dm * minimum as f32);

                let (n0, n1) = if half_i == 0 {
                    (_mm_and_si128(q0, m4), _mm_and_si128(q1, m4))
                } else {
                    (
                        _mm_and_si128(_mm_srli_epi16(q0, 4), m4),
                        _mm_and_si128(_mm_srli_epi16(q1, 4), m4),
                    )
                };
                let w0 = _mm256_sub_ps(_mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(n0))), ms);
                let w1 = _mm256_sub_ps(_mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(n0, 8)))), ms);
                let w2 = _mm256_sub_ps(_mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(n1))), ms);
                let w3 = _mm256_sub_ps(_mm256_mul_ps(ds, _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(n1, 8)))), ms);

                let xo = first + 32 * group;
                for k in 0..M {
                    let xp = xs[k].add(xo);
                    let p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xp));
                    let p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xp.add(8)));
                    let p2 = _mm256_mul_ps(w2, _mm256_loadu_ps(xp.add(16)));
                    let p3 = _mm256_mul_ps(w3, _mm256_loadu_ps(xp.add(24)));

                    let mut a0 = _mm256_castps256_ps128(p0);
                    let mut a1 = _mm256_castps256_ps128(p1);
                    let mut a2 = _mm256_castps256_ps128(p2);
                    let mut a3 = _mm256_castps256_ps128(p3);
                    transpose4_ps(&mut a0, &mut a1, &mut a2, &mut a3);

                    let mut b0 = _mm256_extractf128_ps(p0, 1);
                    let mut b1 = _mm256_extractf128_ps(p1, 1);
                    let mut b2 = _mm256_extractf128_ps(p2, 1);
                    let mut b3 = _mm256_extractf128_ps(p3, 1);
                    transpose4_ps(&mut b0, &mut b1, &mut b2, &mut b3);

                    let mut acc = lanes[k][lidx];
                    acc = _mm_add_ps(acc, a0);
                    acc = _mm_add_ps(acc, a1);
                    acc = _mm_add_ps(acc, a2);
                    acc = _mm_add_ps(acc, a3);
                    acc = _mm_add_ps(acc, b0);
                    acc = _mm_add_ps(acc, b1);
                    acc = _mm_add_ps(acc, b2);
                    acc = _mm_add_ps(acc, b3);
                    lanes[k][lidx] = acc;
                }
            }
        }
    }
    let mut out = [0.0f32; M];
    for k in 0..M {
        out[k] = warp_sum_32_xmm(&lanes[k]);
    }
    out
}

/// `w4_q8_0_row_part` lane by lane: lane `8 * (block & 3) + i` sums the four products
/// starting at element `4 * i` of its blocks, and `part` takes every `warps`-th group of
/// four blocks.
#[inline]
unsafe fn q8_0_row_scalar_multi(row: *const u8, width: usize, warps: usize, xs: &[*const f32], out: &mut [f32]) {
    let blocks = width / 32;
    for part in 0..warps {
        for (x, sum) in xs.iter().zip(out.iter_mut()) {
            let mut lanes = [0.0f32; 32];
            for b in (0..blocks).filter(|b| (b / 4) % warps == part) {
                let p = row.add(b * 34);
                let d = half_at(p);
                for i in 0..8 {
                    let product = |j: usize| *p.add(2 + 4 * i + j) as i8 as f32 * *x.add(b * 32 + 4 * i + j);
                    lanes[(b & 3) * 8 + i] += d * (product(0) + product(1) + product(2) + product(3));
                }
            }
            *sum += warp_sum_32(&mut lanes);
        }
    }
}

/// Same bits as [`q8_0_row_scalar_multi`]. Lanes stay in the order the in-register transpose
/// leaves them, 0 2 4 6 | 1 3 5 7, until the final sum.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn q8_0_row_avx2_m<const M: usize>(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
) -> [f32; M] {
    use std::arch::x86_64::*;
    let blocks = width / 32;
    let mut out = [0.0f32; M];
    for part in 0..warps {
        let mut lanes = [[_mm256_setzero_ps(); 4]; M];
        let mut group = part * 4;
        while group < blocks {
            for sub in 0..4.min(blocks - group) {
                let b = group + sub;
                let p = row.add(b * 34);
                let d = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                    (p as *const u16).read_unaligned(),
                ))));
                let w: [__m256; 4] = std::array::from_fn(|q| {
                    _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(p.add(2 + 8 * q) as *const __m128i)))
                });
                for k in 0..M {
                    let x = xs[k].add(b * 32);
                    let v0 = _mm256_mul_ps(w[0], _mm256_loadu_ps(x));
                    let v1 = _mm256_mul_ps(w[1], _mm256_loadu_ps(x.add(8)));
                    let v2 = _mm256_mul_ps(w[2], _mm256_loadu_ps(x.add(16)));
                    let v3 = _mm256_mul_ps(w[3], _mm256_loadu_ps(x.add(24)));
                    let t0 = _mm256_unpacklo_ps(v0, v1);
                    let t1 = _mm256_unpackhi_ps(v0, v1);
                    let t2 = _mm256_unpacklo_ps(v2, v3);
                    let t3 = _mm256_unpackhi_ps(v2, v3);
                    let p0 = _mm256_shuffle_ps::<0b01_00_01_00>(t0, t2);
                    let p1 = _mm256_shuffle_ps::<0b11_10_11_10>(t0, t2);
                    let p2 = _mm256_shuffle_ps::<0b01_00_01_00>(t1, t3);
                    let p3 = _mm256_shuffle_ps::<0b11_10_11_10>(t1, t3);
                    let dot = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), p2), p3);
                    lanes[k][sub] = _mm256_add_ps(lanes[k][sub], _mm256_mul_ps(d, dot));
                }
            }
            group += 4 * warps;
        }
        for k in 0..M {
            // `warp_sum` pairs lanes 16, 8, 4, 2 and then 1 apart.
            let l = &lanes[k];
            let s8 = _mm256_add_ps(_mm256_add_ps(l[0], l[2]), _mm256_add_ps(l[1], l[3]));
            let s4 = _mm256_add_ps(s8, _mm256_shuffle_ps::<0b01_00_11_10>(s8, s8));
            let s2 = _mm256_add_ps(s4, _mm256_shuffle_ps::<0b10_11_00_01>(s4, s4));
            out[k] += _mm_cvtss_f32(_mm_add_ss(_mm256_castps256_ps128(s2), _mm256_extractf128_ps::<1>(s2)));
        }
    }
    out
}

#[inline]
unsafe fn iq3_s_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 110);
            let d = half_at(p);
            for ib in 0..8usize {
                let sc = *p.add(106 + (ib >> 1)) as u32;
                let db = d * (1 + 2 * ((sc >> (4 * (ib & 1))) & 15)) as f32;
                let qh = *p.add(66 + ib) as u32;
                for l in 0..4usize {
                    let qs = u16::from_le_bytes([*p.add(2 + 8 * ib + 2 * l), *p.add(3 + 8 * ib + 2 * l)]) as u32;
                    let signs = *p.add(74 + 4 * ib + l) as u32;
                    let i1 = (qs & 255) | ((qh << (8 - 2 * l)) & 256);
                    let i2 = (qs >> 8) | ((qh << (7 - 2 * l)) & 256);
                    let gl = IQ3S_GRID[i1 as usize];
                    let gh = IQ3S_GRID[i2 as usize];
                    let mut gv = [0.0f32; 8];
                    let mut sg = [1.0f32; 8];
                    for j in 0..8usize {
                        let raw = ((if j < 4 { gl } else { gh }) >> (8 * (j & 3))) & 255;
                        gv[j] = raw as f32;
                        if (signs & (1u32 << j)) != 0 {
                            sg[j] = -1.0;
                        }
                    }
                    let xo = (sb << 8) + ib * 32 + l * 8;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xp = xs[k].add(xo);
                        let mut dot = 0.0f32;
                        for j in 0..8usize {
                            let v = gv[j] * *xp.add(j);
                            dot += if sg[j] < 0.0 { -v } else { v };
                        }
                        lanes[k][lane] += db * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn iq4_xs_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 136);
            let d = half_at(p);
            let sh = u16::from_le_bytes([*p.add(2), *p.add(3)]) as u32;
            for ib in 0..8usize {
                let lo = ((*p.add(4 + (ib >> 1)) as u32) >> (4 * (ib & 1))) & 15;
                let hi = (sh >> (2 * ib)) & 3;
                let dl = d * ((lo | (hi << 4)) as i32 - 32) as f32;
                for l in 0..4usize {
                    let qp = p.add(8 + ib * 16 + l * 4);
                    let q0 = *qp as usize;
                    let q1 = *qp.add(1) as usize;
                    let q2 = *qp.add(2) as usize;
                    let q3 = *qp.add(3) as usize;
                    let w0 = KVALUES_IQ4NL[q0 & 15] as f32;
                    let w1 = KVALUES_IQ4NL[q1 & 15] as f32;
                    let w2 = KVALUES_IQ4NL[q2 & 15] as f32;
                    let w3 = KVALUES_IQ4NL[q3 & 15] as f32;
                    let w4 = KVALUES_IQ4NL[q0 >> 4] as f32;
                    let w5 = KVALUES_IQ4NL[q1 >> 4] as f32;
                    let w6 = KVALUES_IQ4NL[q2 >> 4] as f32;
                    let w7 = KVALUES_IQ4NL[q3 >> 4] as f32;
                    let xo = (sb << 8) + ib * 32 + l * 4;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xa = xs[k].add(xo);
                        let xb = xa.add(16);
                        let dot = ((((((w0 * *xa) + w1 * *xa.add(1)) + w2 * *xa.add(2)) + w3 * *xa.add(3))
                            + w4 * *xb) + w5 * *xb.add(1)) + w6 * *xb.add(2) + w7 * *xb.add(3);
                        lanes[k][lane] += dl * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn q4_k_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    if width == 512 {
        // Exact match for `q4k_half_row_512` (1 warp).
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        for lane in 0..32usize {
            let blk = lane >> 4;
            let sub = lane & 15;
            let pair = sub >> 2;
            let col8 = (sub & 3) << 3;
            let first = blk << 8;
            let p = row.add(blk * 144);
            let d = half_at(p);
            let dm = half_at(p.add(2));
            let s0 = u32::from_le_bytes([*p.add(4), *p.add(5), *p.add(6), *p.add(7)]);
            let s1 = u32::from_le_bytes([*p.add(8), *p.add(9), *p.add(10), *p.add(11)]);
            let s2 = u32::from_le_bytes([*p.add(12), *p.add(13), *p.add(14), *p.add(15)]);
            let qp = p.add(16 + (pair << 5) + col8);
            let qb = std::slice::from_raw_parts(qp, 8);
            for half_i in 0..2usize {
                let group = 2 * pair + half_i;
                let shift = 8 * (group & 3);
                let lo = (s0 >> shift) & 255;
                let mid = (s1 >> shift) & 255;
                let hi = (s2 >> shift) & 255;
                let scale = if group < 4 { lo & 63 } else { (hi & 15) | ((lo >> 6) << 4) };
                let minimum = if group < 4 { mid & 63 } else { (hi >> 4) | ((mid >> 6) << 4) };
                let ds = d * scale as f32;
                let ms = dm * minimum as f32;
                let nsh = half_i << 2;
                let mut wv = [0.0f32; 8];
                for j in 0..8usize {
                    wv[j] = ds * ((qb[j] >> nsh) & 15) as f32 - ms;
                }
                let xo = first + 32 * group + col8;
                for k in 0..m {
                    let xp = xs[k].add(xo);
                    let mut acc = lanes[k][lane];
                    for j in 0..8usize {
                        acc += wv[j] * *xp.add(j);
                    }
                    lanes[k][lane] = acc;
                }
            }
        }
        for k in 0..m {
            out[k] = warp_sum_32(&mut lanes[k]);
        }
        return;
    }

    // Exact match for `q4k_wide_row_part` (width % 256 == 0, e.g. 2048).
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        for lane in 0..32usize {
            let mut parts = [[0.0f32; 8]; BELL_MAX_JOBS];
            let sub = lane & 7;
            let pair = sub >> 1;
            let mut blk = part * 4 + (lane >> 3);
            while blk < nsb {
                let first = blk << 8;
                let p = row.add(blk * 144);
                let d = half_at(p);
                let dm = half_at(p.add(2));
                let s0 = u32::from_le_bytes([*p.add(4), *p.add(5), *p.add(6), *p.add(7)]);
                let s1 = u32::from_le_bytes([*p.add(8), *p.add(9), *p.add(10), *p.add(11)]);
                let s2 = u32::from_le_bytes([*p.add(12), *p.add(13), *p.add(14), *p.add(15)]);
                let qb = std::slice::from_raw_parts(p.add(16 + sub * 16), 16);
                for half_i in 0..2usize {
                    let group = 2 * pair + half_i;
                    let shift = 8 * (group & 3);
                    let lo = (s0 >> shift) & 255;
                    let mid = (s1 >> shift) & 255;
                    let hi = (s2 >> shift) & 255;
                    let scale = if group < 4 { lo & 63 } else { (hi & 15) | ((lo >> 6) << 4) };
                    let minimum = if group < 4 { mid & 63 } else { (hi >> 4) | ((mid >> 6) << 4) };
                    let ds = d * scale as f32;
                    let ms = dm * minimum as f32;
                    let nsh = half_i << 2;
                    let xo = first + 32 * group + (sub & 1) * 16;
                    for word in 0..4usize {
                        for b in 0..4usize {
                            let wv = ds * ((qb[word * 4 + b] >> nsh) & 15) as f32 - ms;
                            let idx = xo + word * 4 + b;
                            for k in 0..m {
                                parts[k][half_i * 4 + b] += wv * *xs[k].add(idx);
                            }
                        }
                    }
                }
                blk += warps * 4;
            }
            for k in 0..m {
                let p = &parts[k];
                lanes[k][lane] = ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
            }
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn iq1_s_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 50);
            let d = half_at(p);
            for ib in 0..8usize {
                let qh = u16::from_le_bytes([*p.add(34 + 2 * ib), *p.add(35 + 2 * ib)]) as u32;
                let dl = d * (2 * ((qh >> 12) & 7) + 1) as f32;
                let delta = if (qh & 0x8000) != 0 { -0.125f32 } else { 0.125f32 };
                for l in 0..4usize {
                    let idx = (*p.add(2 + 4 * ib + l) as u32) | (((qh >> (3 * l)) & 7) << 8);
                    let g = IQ1S_GRID[idx as usize];
                    let mut gv = [0.0f32; 8];
                    for j in 0..8usize {
                        gv[j] = ((g >> (8 * j)) as u8 as i8) as f32 + delta;
                    }
                    let xo = (sb << 8) + ib * 32 + l * 8;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xp = xs[k].add(xo);
                        let mut dot = 0.0f32;
                        for j in 0..8usize {
                            dot += gv[j] * *xp.add(j);
                        }
                        lanes[k][lane] += dl * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn iq1_m_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 56);
            let s0 = u16::from_le_bytes([*p.add(48), *p.add(49)]);
            let s1 = u16::from_le_bytes([*p.add(50), *p.add(51)]);
            let s2 = u16::from_le_bytes([*p.add(52), *p.add(53)]);
            let s3 = u16::from_le_bytes([*p.add(54), *p.add(55)]);
            let dbits = (s0 >> 12) | ((s1 >> 8) & 0x00f0) | ((s2 >> 4) & 0x0f00) | (s3 & 0xf000);
            let d = f16::from_bits(dbits).to_f32();
            for ib in 0..8usize {
                let sc = u16::from_le_bytes([*p.add(48 + 2 * (ib >> 1)), *p.add(49 + 2 * (ib >> 1))]) as u32;
                for l in 0..4usize {
                    let shift = 6 * (ib & 1) + 3 * (l >> 1);
                    let dl = d * (2 * ((sc >> shift) & 7) + 1) as f32;
                    let qh = *p.add(32 + 2 * ib + (l >> 1)) as u32;
                    let hi = if (l & 1) != 0 { (qh << 4) & 0x700 } else { (qh << 8) & 0x700 };
                    let idx = (*p.add(4 * ib + l) as u32) | hi;
                    let delta = if (qh & if (l & 1) != 0 { 0x80 } else { 0x08 }) != 0 {
                        -0.125f32
                    } else {
                        0.125f32
                    };
                    let g = IQ1S_GRID[idx as usize];
                    let mut gv = [0.0f32; 8];
                    for j in 0..8usize {
                        gv[j] = ((g >> (8 * j)) as u8 as i8) as f32 + delta;
                    }
                    let xo = (sb << 8) + ib * 32 + l * 8;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xp = xs[k].add(xo);
                        let mut dot = 0.0f32;
                        for j in 0..8usize {
                            dot += gv[j] * *xp.add(j);
                        }
                        lanes[k][lane] += dl * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn iq2_xxs_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 66);
            let d = half_at(p);
            for ib in 0..8usize {
                let q = p.add(2 + 8 * ib);
                let aux1 = u32::from_le_bytes([*q.add(4), *q.add(5), *q.add(6), *q.add(7)]);
                let db = d * (0.5f32 + (aux1 >> 28) as f32) * 0.25f32;
                for l in 0..4usize {
                    let g = IQ2XXS_GRID[*q.add(l) as usize];
                    let signs = KSIGNS_IQ2XS[((aux1 >> (7 * l)) & 127) as usize];
                    let mut gv = [0.0f32; 8];
                    for j in 0..8usize {
                        gv[j] = ((g >> (8 * j)) & 255) as f32;
                    }
                    let xo = (sb << 8) + ib * 32 + l * 8;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xp = xs[k].add(xo);
                        let mut dot = 0.0f32;
                        for j in 0..8usize {
                            let v = gv[j] * *xp.add(j);
                            dot += if (signs & (1u8 << j)) != 0 { -v } else { v };
                        }
                        lanes[k][lane] += db * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[inline]
unsafe fn iq2_xs_row_scalar_multi(
    row: *const u8,
    width: usize,
    warps: usize,
    xs: &[*const f32],
    out: &mut [f32],
) {
    let m = xs.len();
    let nsb = width >> 8;
    for part in 0..warps {
        let mut lanes = [[0.0f32; 32]; BELL_MAX_JOBS];
        let mut sb = part;
        while sb < nsb {
            let p = row.add(sb * 74);
            let d = half_at(p);
            for ib in 0..8usize {
                let sc = *p.add(66 + ib) as u32;
                for l in 0..4usize {
                    let db = d * (0.5f32 + ((sc >> (4 * (l >> 1))) & 15) as f32) * 0.25f32;
                    let q = u16::from_le_bytes([
                        *p.add(2 + 2 * (4 * ib + l)),
                        *p.add(3 + 2 * (4 * ib + l)),
                    ]) as usize;
                    let g = IQ2XS_GRID[q & 511];
                    let signs = KSIGNS_IQ2XS[q >> 9];
                    let mut gv = [0.0f32; 8];
                    for j in 0..8usize {
                        gv[j] = ((g >> (8 * j)) & 255) as f32;
                    }
                    let xo = (sb << 8) + ib * 32 + l * 8;
                    let lane = ib * 4 + l;
                    for k in 0..m {
                        let xp = xs[k].add(xo);
                        let mut dot = 0.0f32;
                        for j in 0..8usize {
                            let v = gv[j] * *xp.add(j);
                            dot += if (signs & (1u8 << j)) != 0 { -v } else { v };
                        }
                        lanes[k][lane] += db * dot;
                    }
                }
            }
            sb += warps;
        }
        for k in 0..m {
            out[k] += warp_sum_32(&mut lanes[k]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_header_layout_matches_cuda() {
        assert_eq!(std::mem::offset_of!(BellHeader, ring), 0);
        assert_eq!(std::mem::offset_of!(BellHeader, ack), 4);
        assert_eq!(std::mem::offset_of!(BellHeader, abort), 8);
        assert_eq!(std::mem::offset_of!(BellHeader, layer), 12);
        assert_eq!(std::mem::offset_of!(BellHeader, n_jobs), 16);
        assert_eq!(std::mem::offset_of!(BellHeader, rows), 20);
        assert_eq!(std::mem::offset_of!(BellHeader, e), 24);
        assert_eq!(std::mem::offset_of!(BellHeader, row), 24 + BELL_MAX_JOBS * 4);
        assert_eq!(std::mem::offset_of!(BellHeader, w), 24 + BELL_MAX_JOBS * 8);
    }

    #[test]
    fn has_avx2_kernel_matches_dispatch_table() {
        assert!(has_avx2_kernel(21, 2048)); // IQ3_S
        assert!(has_avx2_kernel(23, 512)); // IQ4_XS
        assert!(has_avx2_kernel(23, 2048));
        assert!(has_avx2_kernel(12, 512)); // Q4_K width=512
        assert!(!has_avx2_kernel(12, 2048)); // Q4_K width!=512 is scalar-only
        assert!(has_avx2_kernel(8, 512)); // Q8_0
        assert!(has_avx2_kernel(8, 2048));
        assert!(!has_avx2_kernel(8, 48)); // not a whole number of blocks
        assert!(!has_avx2_kernel(16, 512)); // IQ2_XXS
        assert!(!has_avx2_kernel(17, 512)); // IQ2_XS
        assert!(!has_avx2_kernel(19, 2048)); // IQ1_S
        assert!(!has_avx2_kernel(29, 2048)); // IQ1_M
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn avx2_kernels_match_scalar_bit_exact() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|k| {
                (0..2048)
                    .map(|i| (((i + k * 97) as f32 * 0.017).sin()) * 0.5)
                    .collect()
            })
            .collect();
        let xptrs: Vec<*const f32> = xs.iter().map(|v| v.as_ptr()).collect();

        // IQ3_S (kind 21, width 2048)
        let mut iq3_row = vec![0u8; 8 * 110];
        for (i, b) in iq3_row.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xff) as u8;
        }
        for sb in 0..8 {
            iq3_row[sb * 110] = 0x00;
            iq3_row[sb * 110 + 1] = 0x28; // f16 0.03125
        }
        for warps in [1usize, 2, 4] {
            for m in 1..=4usize {
                let mut s_out = vec![0.0f32; m];
                let mut a_out = vec![0.0f32; m];
                unsafe {
                    iq3_s_row_scalar_multi(iq3_row.as_ptr(), 2048, warps, &xptrs[..m], &mut s_out);
                    dot_row_multi(21, iq3_row.as_ptr(), 2048, warps, &xptrs[..m], &mut a_out, true);
                }
                for k in 0..m {
                    assert_eq!(
                        s_out[k].to_bits(),
                        a_out[k].to_bits(),
                        "IQ3_S warps={warps} m={m} k={k}: got {} vs {}",
                        a_out[k],
                        s_out[k]
                    );
                }
            }
        }

        // IQ4_XS (kind 23, width 2048 & 512)
        let mut iq4_row = vec![0u8; 8 * 136];
        for (i, b) in iq4_row.iter_mut().enumerate() {
            *b = ((i * 53 + 29) & 0xff) as u8;
        }
        for sb in 0..8 {
            iq4_row[sb * 136] = 0x00;
            iq4_row[sb * 136 + 1] = 0x28;
        }
        for (width, warps_list) in [(2048usize, [1usize, 4]), (512usize, [1usize, 1])] {
            for warps in warps_list {
                for m in 1..=4usize {
                    let mut s_out = vec![0.0f32; m];
                    let mut a_out = vec![0.0f32; m];
                    unsafe {
                        iq4_xs_row_scalar_multi(iq4_row.as_ptr(), width, warps, &xptrs[..m], &mut s_out);
                        dot_row_multi(23, iq4_row.as_ptr(), width, warps, &xptrs[..m], &mut a_out, true);
                    }
                    for k in 0..m {
                        assert_eq!(
                            s_out[k].to_bits(),
                            a_out[k].to_bits(),
                            "IQ4_XS width={width} warps={warps} m={m} k={k}: got {} vs {}",
                            a_out[k],
                            s_out[k]
                        );
                    }
                }
            }
        }

        // Q4_K (kind 12, width 512)
        let mut q4k_row = vec![0u8; 2 * 144];
        for (i, b) in q4k_row.iter_mut().enumerate() {
            *b = ((i * 71 + 7) & 0xff) as u8;
        }
        for sb in 0..2 {
            q4k_row[sb * 144] = 0x00;
            q4k_row[sb * 144 + 1] = 0x28;
            q4k_row[sb * 144 + 2] = 0x00;
            q4k_row[sb * 144 + 3] = 0x24;
        }
        for m in 1..=4usize {
            let mut s_out = vec![0.0f32; m];
            let mut a_out = vec![0.0f32; m];
            unsafe {
                q4_k_row_scalar_multi(q4k_row.as_ptr(), 512, 1, &xptrs[..m], &mut s_out);
                dot_row_multi(12, q4k_row.as_ptr(), 512, 1, &xptrs[..m], &mut a_out, true);
            }
            for k in 0..m {
                assert_eq!(
                    s_out[k].to_bits(),
                    a_out[k].to_bits(),
                    "Q4_K(512) m={m} k={k}: got {} vs {}",
                    a_out[k],
                    s_out[k]
                );
            }
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn q8_0_avx2_kernel_matches_scalar_bit_exact() {
        if !std::is_x86_feature_detected!("avx2") {
            return;
        }
        let xs: Vec<Vec<f32>> = (0..4)
            .map(|k| (0..2048).map(|i| ((i + k * 97) as f32 * 0.017).sin() * 0.5).collect())
            .collect();
        let xptrs: Vec<*const f32> = xs.iter().map(|v| v.as_ptr()).collect();
        let mut row: Vec<u8> = (0..64 * 34).map(|i| ((i * 59 + 17) & 0xff) as u8).collect();
        for (b, block) in row.chunks_exact_mut(34).enumerate() {
            // Different scales per block, so a block added to the wrong lane changes the sum.
            block[..2].copy_from_slice(&f16::from_f32(0.01 + b as f32 * 0.003).to_bits().to_le_bytes());
        }
        for width in [512usize, 2048] {
            for warps in [1usize, 2, 4, 8] {
                for m in 1..=4usize {
                    let mut scalar = vec![0.0f32; m];
                    let mut simd = vec![0.0f32; m];
                    unsafe {
                        dot_row_multi(8, row.as_ptr(), width, warps, &xptrs[..m], &mut scalar, false);
                        dot_row_multi(8, row.as_ptr(), width, warps, &xptrs[..m], &mut simd, true);
                    }
                    for k in 0..m {
                        let exact: f64 = (0..width)
                            .map(|i| {
                                let b = &row[i / 32 * 34..];
                                f64::from(half_at(b.as_ptr())) * f64::from(b[2 + i % 32] as i8) * f64::from(xs[k][i])
                            })
                            .sum();
                        assert!((f64::from(scalar[k]) - exact).abs() < 1e-2, "{} vs {exact}", scalar[k]);
                        assert_eq!(scalar[k].to_bits(), simd[k].to_bits(), "width={width} warps={warps} m={m} k={k}");
                    }
                }
            }
        }
    }

    /// The integer kernels agree with the f32 ones, and give a token the same bits whatever the
    /// other tokens are.
    #[test]
    fn integer_kernels_match_f32() {
        const WIDTH: usize = 2048;
        let xs: Vec<Vec<f32>> = (0..4usize)
            .map(|k| (0..WIDTH).map(|i| ((i + k * 97) as f32 * 0.017).sin() * 0.5).collect())
            .collect();
        let ptrs: Vec<*const f32> = xs.iter().map(|x| x.as_ptr()).collect();
        let mut quantized = cpu_int::IntInputs::new(4, WIDTH);
        for (k, x) in xs.iter().enumerate() {
            quantized.set(k, x);
        }
        let inputs: Vec<_> = (0..4).map(|k| quantized.get(k)).collect();
        for (kind, bytes, halves) in [(8, 34, 1), (12, 144, 2), (21, 110, 1), (23, 136, 1)] {
            if !cpu_int::takes(kind, WIDTH) {
                return;
            }
            let blocks = WIDTH / if kind == 8 { 32 } else { 256 };
            let mut state = 7u32;
            let mut row: Vec<u8> = (0..blocks * bytes)
                .map(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    (state >> 24) as u8
                })
                .collect();
            for block in row.chunks_mut(bytes) {
                for h in 0..halves {
                    block[2 * h..2 * h + 2].copy_from_slice(&0x2800u16.to_le_bytes());
                }
            }
            let (mut want, mut all) = ([0.0f32; 4], [0.0f32; 4]);
            // SAFETY: `row` and the inputs hold `WIDTH` values.
            unsafe {
                dot_row_multi(kind, row.as_ptr(), WIDTH, 1, &ptrs, &mut want, false);
                cpu_int::dot_row(kind, row.as_ptr(), WIDTH, &inputs, &mut all);
            }
            let size = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for k in 0..4 {
                assert!((want[k] - all[k]).abs() < 1e-3 * size, "kind {kind}: {} vs {}", all[k], want[k]);
                let mut one = [0.0f32];
                // SAFETY: as above.
                unsafe { cpu_int::dot_row(kind, row.as_ptr(), WIDTH, &inputs[k..=k], &mut one) };
                assert_eq!(one[0].to_bits(), all[k].to_bits(), "kind {kind} token {k}");
            }
        }
    }
}
