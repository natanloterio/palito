use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use palito::Result;
use palito::manager::{
    EvictableModel, MAX_WAYLAND_RESERVE_BYTES, MIN_WAYLAND_RESERVE_BYTES, ModelBudget, ModelId,
    ModelLease, ResidencyPolicy, ResidencyState, VramArbiter, default_wayland_reserve,
};

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[derive(Default)]
struct MockModel {
    evict_calls: AtomicUsize,
    reload_calls: AtomicUsize,
}

impl MockModel {
    fn new() -> Arc<Self> {
        Arc::new(Self::default())
    }

    fn evicts(&self) -> usize {
        self.evict_calls.load(Ordering::SeqCst)
    }

    fn reloads(&self) -> usize {
        self.reload_calls.load(Ordering::SeqCst)
    }
}

impl EvictableModel for MockModel {
    fn evict_gpu(&self) -> Result<()> {
        self.evict_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn reload_gpu(&self) -> Result<()> {
        self.reload_calls.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }
}

#[test]
fn test_arbiter_evicts_lru_evictable_model_under_pressure() {
    // 8 GiB total VRAM with 2 GiB Wayland reserve => 6 GiB usable budget.
    let arbiter = VramArbiter::new(8 * GIB, 2 * GIB).with_driver_free_probe(Arc::new(|| None));

    let vlm = MockModel::new();
    let stt = MockModel::new();
    let tts = MockModel::new();

    // PinnedGpu VLM (4 GiB) + two EvictableGpu models (1.5 GiB each).
    arbiter
        .register(
            ModelId::new("vlm"),
            ResidencyPolicy::PinnedGpu,
            ModelBudget::new(4 * GIB, false),
            vlm.clone(),
        )
        .expect("register pinned VLM");
    arbiter
        .register(
            ModelId::new("stt"),
            ResidencyPolicy::EvictableGpu,
            ModelBudget::new(1536 * MIB, false),
            stt.clone(),
        )
        .expect("register evictable STT");
    arbiter
        .register(
            ModelId::new("tts"),
            ResidencyPolicy::EvictableGpu,
            ModelBudget::new(1536 * MIB, false),
            tts.clone(),
        )
        .expect("register evictable TTS");

    // Acquire first evictable model (4 + 1.5 = 5.5 GiB <= 6 GiB) and release its lease.
    {
        let lease = arbiter.acquire(ModelId::new("stt")).expect("acquire stt");
        assert!(lease.is_gpu(), "stt should be admitted on GPU");
        assert_eq!(stt.reloads(), 1);
    }

    // Acquire second evictable model (5.5 + 1.5 = 7.0 GiB > 6 GiB):
    // must evict the LRU evictable model (`stt`) and never evict `vlm`.
    let tts_lease = arbiter.acquire(ModelId::new("tts")).expect("acquire tts");
    assert!(tts_lease.is_gpu(), "tts should be admitted on GPU after eviction");
    assert_eq!(stt.evicts(), 1, "first evictable model must be evicted");
    assert_eq!(vlm.evicts(), 0, "pinned model must never be evicted");
    assert_eq!(tts.reloads(), 1, "second evictable model must be loaded");

    let ledger = arbiter.ledger();
    assert_eq!(ledger.usable_vram, 6 * GIB);
    assert_eq!(ledger.allocated_vram, 4 * GIB + 1536 * MIB);
    assert_eq!(ledger.entries[&ModelId::new("vlm")].state, ResidencyState::ResidentGpu);
    assert_eq!(ledger.entries[&ModelId::new("stt")].state, ResidencyState::EvictedToHost);
    assert_eq!(ledger.entries[&ModelId::new("tts")].state, ResidencyState::ResidentGpu);
}

#[test]
fn test_arbiter_returns_cpu_fallback_on_wayland_spike() {
    let wayland_reserve = 2 * GIB;
    let arbiter = VramArbiter::new(8 * GIB, wayland_reserve)
        // Simulate a Wayland compositor VRAM spike leaving driver_free < wayland_reserve.
        .with_driver_free_probe(Arc::new(move || Some(wayland_reserve - 256 * MIB)));

    let stt_with_fallback = MockModel::new();
    let stt_no_fallback = MockModel::new();

    arbiter
        .register(
            ModelId::new("stt-fallback"),
            ResidencyPolicy::EvictableGpu,
            ModelBudget::new(1024 * MIB, true),
            stt_with_fallback.clone(),
        )
        .expect("register stt with fallback");
    arbiter
        .register(
            ModelId::new("stt-strict"),
            ResidencyPolicy::EvictableGpu,
            ModelBudget::new(1024 * MIB, false),
            stt_no_fallback.clone(),
        )
        .expect("register stt without fallback");

    let lease = arbiter
        .acquire(ModelId::new("stt-fallback"))
        .expect("cpu_fallback=true should succeed with CpuFallback");
    assert!(
        matches!(lease, ModelLease::CpuFallback),
        "expected ModelLease::CpuFallback under Wayland spike"
    );
    assert_eq!(
        stt_with_fallback.reloads(),
        0,
        "must not reload onto GPU during Wayland spike"
    );

    let err = arbiter
        .acquire(ModelId::new("stt-strict"))
        .expect_err("cpu_fallback=false should fail under Wayland spike");
    let msg = err.to_string();
    assert!(
        msg.contains("Wayland") || msg.contains("VRAM") || msg.contains("headroom"),
        "unexpected error message: {msg}"
    );
}

#[test]
fn test_arbiter_respects_lru_order_and_active_leases() {
    // 6 GiB usable budget, three 2.5 GiB evictable models (only 2 fit simultaneously).
    let arbiter = VramArbiter::new(7 * GIB, 1 * GIB).with_driver_free_probe(Arc::new(|| None));
    let m1 = MockModel::new();
    let m2 = MockModel::new();
    let m3 = MockModel::new();

    for (name, m) in [("m1", &m1), ("m2", &m2), ("m3", &m3)] {
        arbiter
            .register(
                ModelId::new(name),
                ResidencyPolicy::EvictableGpu,
                ModelBudget::new(2560 * MIB, false),
                m.clone(),
            )
            .unwrap();
    }

    // Load m1, then m2, then touch m1 again so m2 becomes the LRU model.
    let _ = arbiter.acquire("m1").unwrap();
    let _ = arbiter.acquire("m2").unwrap();
    let _ = arbiter.acquire("m1").unwrap();

    // Acquiring m3 must evict m2 (LRU), not m1.
    let m3_lease = arbiter.acquire("m3").unwrap();
    assert!(m3_lease.is_gpu());
    assert_eq!(m2.evicts(), 1, "m2 was LRU and must be evicted");
    assert_eq!(m1.evicts(), 0, "m1 was recently used and must remain resident");

    // Hold m1 lease while acquiring m2: m3 is also leased, so neither m1 nor m3 can be evicted.
    let m1_lease = arbiter.acquire("m1").unwrap();
    assert!(m1_lease.is_gpu());
    let err = arbiter.acquire("m2");
    assert!(
        err.is_err(),
        "cannot evict actively leased models; acquisition must fail when cpu_fallback=false"
    );

    drop(m3_lease);
    // Now m3 is unleased and can be evicted to admit m2.
    let m2_lease = arbiter.acquire("m2").unwrap();
    assert!(m2_lease.is_gpu());
    assert_eq!(m3.evicts(), 1);
    drop(m1_lease);
    drop(m2_lease);
}

#[test]
fn test_default_wayland_reserve_clamping() {
    // 4 GiB * 12% = 491.5 MiB -> clamped up to 768 MiB
    assert_eq!(default_wayland_reserve(4 * GIB), MIN_WAYLAND_RESERVE_BYTES);
    // 12 GiB * 12% = 1474.56 MiB -> within [768 MiB, 2048 MiB]
    let r12 = default_wayland_reserve(12 * GIB);
    assert!(r12 > MIN_WAYLAND_RESERVE_BYTES && r12 < MAX_WAYLAND_RESERVE_BYTES);
    // 24 GiB * 12% = 2.88 GiB -> clamped down to 2048 MiB
    assert_eq!(default_wayland_reserve(24 * GIB), MAX_WAYLAND_RESERVE_BYTES);
}

#[test]
fn test_arbiter_releases_state_mutex_during_evict_and_reload_and_attributes_ledger_error() {
    struct ReentrantLedgerModel {
        arbiter: Arc<VramArbiter>,
        evict_calls: AtomicUsize,
        reload_calls: AtomicUsize,
    }

    impl EvictableModel for ReentrantLedgerModel {
        fn evict_gpu(&self) -> Result<()> {
            // Must not deadlock: `self.state` is released before calling `evict_gpu()`.
            let _ = self.arbiter.ledger();
            self.evict_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }

        fn reload_gpu(&self) -> Result<()> {
            // Must not deadlock: `self.state` is released before calling `reload_gpu()`.
            let _ = self.arbiter.ledger();
            self.reload_calls.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    // 6 GiB usable budget, plenty of simulated driver_free (10 GiB), so driver_fits == true.
    let arbiter = Arc::new(
        VramArbiter::new(8 * GIB, 2 * GIB)
            .with_driver_free_probe(Arc::new(|| Some(10 * GIB))),
    );
    let m1 = Arc::new(ReentrantLedgerModel {
        arbiter: Arc::clone(&arbiter),
        evict_calls: AtomicUsize::new(0),
        reload_calls: AtomicUsize::new(0),
    });
    let m2 = Arc::new(ReentrantLedgerModel {
        arbiter: Arc::clone(&arbiter),
        evict_calls: AtomicUsize::new(0),
        reload_calls: AtomicUsize::new(0),
    });

    arbiter
        .register("m1", ResidencyPolicy::EvictableGpu, ModelBudget::new(4 * GIB, false), m1.clone())
        .unwrap();
    arbiter
        .register("m2", ResidencyPolicy::EvictableGpu, ModelBudget::new(4 * GIB, false), m2.clone())
        .unwrap();

    // Load m1 and drop its lease; acquiring m2 triggers both evict_gpu(m1) and reload_gpu(m2)
    // which call arbiter.ledger() to prove `self.state` is not held during either hook.
    drop(arbiter.acquire("m1").unwrap());
    let lease2 = arbiter.acquire("m2").unwrap();
    assert!(lease2.is_gpu());
    assert_eq!(m1.evict_calls.load(Ordering::SeqCst), 1);
    assert_eq!(m2.reload_calls.load(Ordering::SeqCst), 1);

    // While lease2 is held, acquiring m1 fails because ledger_fits == false even though
    // driver_fits == true (10 GiB free). Error must attribute to ledger VRAM budget.
    let err = arbiter.acquire("m1").unwrap_err().to_string();
    assert!(
        err.contains("insufficient VRAM budget"),
        "expected ledger VRAM budget attribution, got: {err}"
    );
    drop(lease2);
}
