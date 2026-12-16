use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use palito::engine::FinishReason;
use palito::grammar::JsonSchema;
use palito::manager::{
    EngineFactory, EvictableModel, ImageInput, LlmChunk, LlmFinish, LlmRequest, LlmStreamSender,
    ManagedEngine, ManagerError, ModelCapabilities, ModelId, ModelKind, ModelManager,
    ModelSpec, Priority, ResidencyPolicy, ResolvedManifest, RoleBinding, RoleId,
    RuntimeConfig, Target, VramArbiter,
};
use palito::sampling::Sampling;
use palito::slots::CancelFlag;

#[derive(Clone, Debug, PartialEq, Eq)]
enum RecordedImage {
    RawRgb {
        width: u32,
        height: u32,
        ptr: usize,
        len: usize,
    },
    Encoded {
        ptr: usize,
        len: usize,
    },
}

struct MockLlmEngine {
    model_id: ModelId,
    kind: ModelKind,
    capabilities: ModelCapabilities,
    /// Optional execution log recording `(tag, priority, sampling, max_tokens)`.
    log: Arc<Mutex<Vec<(String, Priority, Sampling, Option<u32>)>>>,
    /// Optional image log recording zero-copy pointer metadata for received `LlmRequest::images`.
    image_log: Arc<Mutex<Vec<RecordedImage>>>,
    /// Optional gate `(entered, release)` to pause the first request so tests can queue multiple priorities.
    gate: Option<Arc<(Barrier, Barrier)>>,
    /// If true, streams tokens slowly until `cancel` is set.
    slow_stream: bool,
    /// If > 0, rapidly emits `flood_chunks` chunks to saturate the bounded stream buffer.
    flood_chunks: i32,
}

impl MockLlmEngine {
    fn new(model_id: ModelId, kind: ModelKind, capabilities: ModelCapabilities) -> Self {
        Self {
            model_id,
            kind,
            capabilities,
            log: Arc::new(Mutex::new(Vec::new())),
            image_log: Arc::new(Mutex::new(Vec::new())),
            gate: None,
            slow_stream: false,
            flood_chunks: 0,
        }
    }
}

impl EvictableModel for MockLlmEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for MockLlmEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    fn generate_llm_stream(
        &self,
        request: LlmRequest,
        cancel: CancelFlag,
        tx: &LlmStreamSender,
    ) -> palito::Result<LlmFinish> {
        let priority = request.priority.unwrap_or(Priority::Standard);
        let sampling = request.sampling.clone().unwrap_or_default();
        self.log.lock().unwrap().push((
            request.prompt.clone(),
            priority,
            sampling,
            request.max_tokens,
        ));
        if !request.images.is_empty() {
            let mut img_log = self.image_log.lock().unwrap();
            for img in &request.images {
                match img {
                    ImageInput::RawRgb {
                        width,
                        height,
                        data,
                    } => img_log.push(RecordedImage::RawRgb {
                        width: *width,
                        height: *height,
                        ptr: data.as_ptr() as usize,
                        len: data.len(),
                    }),
                    ImageInput::Encoded(data) => img_log.push(RecordedImage::Encoded {
                        ptr: data.as_ptr() as usize,
                        len: data.len(),
                    }),
                }
            }
        }

        if request.prompt == "__GATE__"
            && let Some(gate) = &self.gate
        {
            gate.0.wait();
            gate.1.wait();
        }

        if self.flood_chunks > 0 {
            for i in 0..self.flood_chunks {
                if cancel.is_cancelled() {
                    return Err(palito::Error::Cancelled);
                }
                tx.send_chunk(LlmChunk {
                    text: format!("f{i} "),
                    token_id: Some(i),
                })?;
            }
        } else if self.slow_stream {
            for i in 0..200 {
                if cancel.is_cancelled() {
                    return Err(palito::Error::Cancelled);
                }
                tx.send_chunk(LlmChunk {
                    text: format!("tok{i} "),
                    token_id: Some(i),
                })?;
                std::thread::sleep(Duration::from_millis(2));
            }
        } else {
            if cancel.is_cancelled() {
                return Err(palito::Error::Cancelled);
            }
            tx.send_chunk(LlmChunk {
                text: format!("reply:{}", request.prompt),
                token_id: Some(1),
            })?;
        }

        Ok(LlmFinish {
            finish_reason: FinishReason::Stop,
            prompt_tokens: 1,
            cached_tokens: 0,
            generated_tokens: 1,
            ttft_ns: 100,
            tokens_per_second: 1000.0,
        })
    }
}

fn single_model_manifest() -> ResolvedManifest {
    let mut models = BTreeMap::new();
    models.insert(
        ModelId::from("vlm_4b"),
        ModelSpec {
            kind: ModelKind::Vlm,
            source: "registry:qwen3-vl-4b".into(),
            format: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("text_only_llm"),
        ModelSpec {
            kind: ModelKind::Llm,
            source: "registry:qwen3-4b".into(),
            format: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("stt_small"),
        ModelSpec {
            kind: ModelKind::Stt,
            source: "registry:whisper-small".into(),
            format: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );

    let mut roles = BTreeMap::new();
    roles.insert(RoleId::from("planner"), ModelId::from("vlm_4b"));
    roles.insert(RoleId::from("grounder"), ModelId::from("vlm_4b"));
    roles.insert(RoleId::from("chat"), ModelId::from("text_only_llm"));
    roles.insert(RoleId::from("stt"), ModelId::from("stt_small"));

    ResolvedManifest {
        manifest_version: 1,
        profile: Some("compact_8gb".into()),
        runtime: RuntimeConfig {
            backend: Some("cpu".into()),
            ..RuntimeConfig::default()
        },
        roles,
        models,
    }
}

#[test]
fn test_single_model_role_aliasing_loads_once() {
    let manifest = single_model_manifest();
    let loads = Arc::new(AtomicUsize::new(0));
    let log = Arc::new(Mutex::new(Vec::new()));

    let loads_clone = Arc::clone(&loads);
    let log_clone = Arc::clone(&log);
    let factory: EngineFactory = Arc::new(move |id, spec| {
        loads_clone.fetch_add(1, Ordering::SeqCst);
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.log = Arc::clone(&log_clone);
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    // Configure distinct RoleBinding defaults for planner vs grounder on the same physical model.
    manager
        .set_role_binding(RoleBinding {
            role: RoleId::from("planner"),
            model_id: ModelId::from("vlm_4b"),
            default_priority: Priority::Standard,
            default_sampling: Sampling {
                temperature: 0.4,
                ..Sampling::GREEDY
            },
            default_max_tokens: Some(1024),
            default_json_schema: None,
            default_stop: vec!["</plan>".into()],
            system_prompt: Some("You are a planner.".into()),
        })
        .unwrap();

    manager
        .set_role_binding(RoleBinding {
            role: RoleId::from("grounder"),
            model_id: ModelId::from("vlm_4b"),
            default_priority: Priority::Interactive,
            default_sampling: Sampling::GREEDY,
            default_max_tokens: Some(128),
            default_json_schema: Some(JsonSchema::any_object()),
            default_stop: vec![],
            system_prompt: Some("You are a coordinate grounder.".into()),
        })
        .unwrap();

    let planner = manager.llm(Target::Role("planner".into())).unwrap();
    let grounder = manager.llm(Target::Role("grounder".into())).unwrap();

    // Both roles alias the exact same physical model and load it once.
    assert_eq!(planner.model_id(), &ModelId::from("vlm_4b"));
    assert_eq!(grounder.model_id(), &ModelId::from("vlm_4b"));
    assert_eq!(loads.load(Ordering::SeqCst), 1);
    assert_eq!(manager.physical_load_count(&ModelId::from("vlm_4b")), 1);

    // Distinct RoleBinding defaults are preserved on each client.
    let p_bind = planner.role_binding().expect("planner binding");
    let g_bind = grounder.role_binding().expect("grounder binding");
    assert_ne!(p_bind, g_bind);
    assert_eq!(p_bind.default_priority, Priority::Standard);
    assert_eq!(g_bind.default_priority, Priority::Interactive);
    assert_eq!(p_bind.default_max_tokens, Some(1024));
    assert_eq!(g_bind.default_max_tokens, Some(128));
    assert!(p_bind.default_json_schema.is_none());
    assert!(g_bind.default_json_schema.is_some());

    // Execute one request through each role and confirm defaults were applied.
    let (p_text, _) = planner
        .generate_stream(LlmRequest::from_prompt("plan"), CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    let (g_text, _) = grounder
        .generate_stream(LlmRequest::from_prompt("ground"), CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    assert_eq!(p_text, "reply:plan");
    assert_eq!(g_text, "reply:ground");
    assert_eq!(loads.load(Ordering::SeqCst), 1);

    let recorded = log.lock().unwrap();
    assert_eq!(recorded.len(), 2);
    assert_eq!(recorded[0].1, Priority::Standard);
    assert_eq!(recorded[0].2.temperature, 0.4);
    assert_eq!(recorded[0].3, Some(1024));
    assert_eq!(recorded[1].1, Priority::Interactive);
    assert_eq!(recorded[1].2.temperature, 0.0);
    assert_eq!(recorded[1].3, Some(128));
}

#[test]
fn test_capability_mismatch_fails_fast() {
    let manifest = single_model_manifest();
    let loads = Arc::new(AtomicUsize::new(0));
    let loads_clone = Arc::clone(&loads);
    let factory: EngineFactory = Arc::new(move |id, spec| {
        loads_clone.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        )))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    let err = manager
        .llm(Target::Role("stt".into()))
        .expect_err("stt role must not be addressable as an LLM");
    assert!(
        matches!(
            err,
            ManagerError::CapabilityMismatch {
                ref model_id,
                required: "text",
                ..
            } if model_id == &ModelId::from("stt_small")
        ),
        "unexpected error: {err:?}"
    );
    // Must fail fast without loading the physical model.
    assert_eq!(loads.load(Ordering::SeqCst), 0);

    // Also verify default `ModelManager::from_manifest` fails fast on capability mismatch.
    let default_manager = ModelManager::from_manifest(single_model_manifest()).unwrap();
    let default_err = default_manager
        .llm(Target::Role("stt".into()))
        .expect_err("stt role must fail fast on default ModelManager");
    assert!(matches!(
        default_err,
        ManagerError::CapabilityMismatch {
            required: "text",
            ..
        }
    ));
}

#[test]
fn test_four_lane_priority_scheduling_order() {
    let manifest = single_model_manifest();
    let log = Arc::new(Mutex::new(Vec::new()));
    let gate = Arc::new((Barrier::new(2), Barrier::new(2)));

    let log_clone = Arc::clone(&log);
    let gate_clone = Arc::clone(&gate);
    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.log = Arc::clone(&log_clone);
        engine.gate = Some(Arc::clone(&gate_clone));
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let client = manager.llm(Target::Model("vlm_4b".into())).unwrap();

    // Submit gate job to occupy the single scheduler worker while we enqueue all 4 lanes.
    let gate_stream = client
        .generate_stream(LlmRequest::from_prompt("__GATE__"), CancelFlag::new())
        .unwrap();
    gate.0.wait();

    // Enqueue lowest priority first, highest priority last.
    let bg = client
        .generate_stream(
            LlmRequest::from_prompt("bg").with_priority(Priority::Background),
            CancelFlag::new(),
        )
        .unwrap();
    let std = client
        .generate_stream(
            LlmRequest::from_prompt("std").with_priority(Priority::Standard),
            CancelFlag::new(),
        )
        .unwrap();
    let interactive = client
        .generate_stream(
            LlmRequest::from_prompt("interactive").with_priority(Priority::Interactive),
            CancelFlag::new(),
        )
        .unwrap();
    let audio = client
        .generate_stream(
            LlmRequest::from_prompt("audio").with_priority(Priority::RealtimeAudio),
            CancelFlag::new(),
        )
        .unwrap();

    // Release the gate so the scheduler drains the 4 lanes in priority order.
    gate.1.wait();

    let _ = gate_stream.collect_text().unwrap();
    let _ = audio.collect_text().unwrap();
    let _ = interactive.collect_text().unwrap();
    let _ = std.collect_text().unwrap();
    let _ = bg.collect_text().unwrap();

    let order: Vec<String> = log
        .lock()
        .unwrap()
        .iter()
        .skip(1) // skip __GATE__
        .map(|(prompt, _, _, _)| prompt.clone())
        .collect();
    assert_eq!(order, vec!["audio", "interactive", "std", "bg"]);
}

#[test]
fn test_cancel_all_aborts_inflight_and_queued_requests() {
    let manifest = single_model_manifest();
    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.slow_stream = true;
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let client = manager.llm(Target::Role("planner".into())).unwrap();

    let cancel_a = CancelFlag::new();
    let cancel_b = CancelFlag::new();
    let mut stream_a = client
        .generate_stream(LlmRequest::from_prompt("long_a"), cancel_a.clone())
        .unwrap();
    let stream_b = client
        .generate_stream(LlmRequest::from_prompt("long_b"), cancel_b.clone())
        .unwrap();

    // Read one chunk so we know stream_a is actively running.
    let first = stream_a.next().expect("first chunk").expect("ok chunk");
    assert_eq!(first.text, "tok0 ");

    // Trigger global Kill Switch.
    manager.cancel_all();

    assert!(cancel_a.is_cancelled());
    assert!(cancel_b.is_cancelled());

    // Both streams must terminate with ManagerError::Cancelled.
    let res_a = stream_a.collect_text();
    assert!(matches!(res_a, Err(ManagerError::Cancelled)), "got {res_a:?}");

    let res_b = stream_b.collect_text();
    assert!(matches!(res_b, Err(ManagerError::Cancelled)), "got {res_b:?}");
}

#[test]
fn test_unknown_role_and_vision_mismatch() {
    let manifest = single_model_manifest();
    let factory: EngineFactory = Arc::new(move |id, spec| {
        Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        )))
    });
    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    assert!(matches!(
        manager.llm(Target::Role("missing".into())),
        Err(ManagerError::UnknownRole(_))
    ));
    assert!(matches!(
        manager.llm(Target::Model("missing".into())),
        Err(ManagerError::UnknownModel(_))
    ));

    // Sending multimodal chunks to a text-only LLM fails fast with CapabilityMismatch.
    let chat = manager.llm(Target::Role("chat".into())).unwrap();
    let mut req = LlmRequest::from_prompt("look at this");
    req.multimodal = Some(vec![palito::vision::PromptChunk::Tokens(vec![1, 2, 3])]);
    let err = chat
        .generate_stream(req, CancelFlag::new())
        .expect_err("text-only LLM must reject multimodal input");
    assert!(matches!(
        err,
        ManagerError::CapabilityMismatch {
            required: "vision",
            ..
        }
    ));
}

#[test]
fn test_cancel_all_and_drop_do_not_deadlock_on_full_stream_buffer() {
    let manifest = single_model_manifest();
    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.flood_chunks = 256; // > DEFAULT_STREAM_CHANNEL_CAPACITY (64)
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let client = manager.llm(Target::Role("planner".into())).unwrap();

    // Start streaming without draining the 64-chunk buffer.
    let cancel = CancelFlag::new();
    let stream = client
        .generate_stream(LlmRequest::from_prompt("flood"), cancel.clone())
        .unwrap();

    // Give the worker enough time to fill all 64 slots of the bounded channel.
    std::thread::sleep(Duration::from_millis(30));

    // Drop client so `manager` is the sole Arc<ModelManager>, then cancel_all + drop
    // on a helper thread with a bounded timeout to prove there is zero deadlock.
    drop(client);
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        manager.cancel_all();
        drop(manager);
        let _ = done_tx.send(());
    });

    done_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("cancel_all + ModelManager::drop deadlocked with an undrained 64-chunk buffer");
    assert!(cancel.is_cancelled());

    // Draining the stream afterwards yields the buffered chunks followed by Cancelled.
    let res = stream.collect_text();
    assert!(
        matches!(res, Err(ManagerError::Cancelled)),
        "expected Cancelled after draining undrained buffer, got {res:?}"
    );
}

fn dual_model_manifest() -> ResolvedManifest {
    let mut models = BTreeMap::new();
    models.insert(
        ModelId::from("planner_14b"),
        ModelSpec {
            kind: ModelKind::Llm,
            source: "registry:qwen3-14b".into(),
            format: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("grounder_4b"),
        ModelSpec {
            kind: ModelKind::Vlm,
            source: "gcs://my-bucket/grounders/qwen-4b.plt1".into(),
            format: Some("plt1".into()),
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("stt_small"),
        ModelSpec {
            kind: ModelKind::Stt,
            source: "registry:whisper-small".into(),
            format: None,
            residency: ResidencyPolicy::CpuOnly,
            backend: Some("cpu".into()),
            cpu_fallback: true,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );

    let mut roles = BTreeMap::new();
    roles.insert(RoleId::from("planner"), ModelId::from("planner_14b"));
    roles.insert(RoleId::from("grounder"), ModelId::from("grounder_4b"));
    roles.insert(RoleId::from("stt"), ModelId::from("stt_small"));

    ResolvedManifest {
        manifest_version: 1,
        profile: Some("dual_24gb".into()),
        runtime: RuntimeConfig {
            backend: Some("cpu".into()),
            ..RuntimeConfig::default()
        },
        roles,
        models,
    }
}

#[test]
fn test_reload_roles_single_to_dual_model_atomic_swap() {
    let manifest = single_model_manifest();
    let loads = Arc::new(AtomicUsize::new(0));
    let loads_clone = Arc::clone(&loads);
    let factory: EngineFactory = Arc::new(move |id, spec| {
        loads_clone.fetch_add(1, Ordering::SeqCst);
        Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        )))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    // Initially Single-Model: planner & grounder both resolve to vlm_4b.
    let p_before = manager.llm(Target::Role("planner".into())).unwrap();
    let g_before = manager.llm(Target::Role("grounder".into())).unwrap();
    assert_eq!(p_before.model_id(), &ModelId::from("vlm_4b"));
    assert_eq!(g_before.model_id(), &ModelId::from("vlm_4b"));
    assert_eq!(loads.load(Ordering::SeqCst), 1);

    // Invalid reload (role referencing unknown model) must fail without mutating state.
    let mut bad_manifest = dual_model_manifest();
    bad_manifest
        .roles
        .insert(RoleId::from("broken"), ModelId::from("nonexistent"));
    let err = manager
        .reload_roles(bad_manifest)
        .expect_err("reload with unknown model must fail");
    assert!(matches!(err, ManagerError::UnknownModel(_)));
    assert_eq!(
        manager.manifest().profile.as_deref(),
        Some("compact_8gb"),
        "failed reload must leave existing manifest intact"
    );

    // Warm-reload from Single-Model (compact_8gb) -> Dual-Model (dual_24gb).
    let report = manager
        .reload_roles(dual_model_manifest())
        .expect("warm reload to dual-model should succeed");

    assert_eq!(report.previous_profile.as_deref(), Some("compact_8gb"));
    assert_eq!(report.new_profile.as_deref(), Some("dual_24gb"));
    assert!(report.updated_roles.contains(&(
        RoleId::from("planner"),
        ModelId::from("vlm_4b"),
        ModelId::from("planner_14b"),
    )));
    assert!(report.updated_roles.contains(&(
        RoleId::from("grounder"),
        ModelId::from("vlm_4b"),
        ModelId::from("grounder_4b"),
    )));
    assert!(report.removed_roles.contains(&RoleId::from("chat")));
    assert!(report.added_models.contains(&ModelId::from("planner_14b")));
    assert!(report.added_models.contains(&ModelId::from("grounder_4b")));
    assert!(report.kept_models.contains(&ModelId::from("stt_small")));
    assert!(report.removed_models.contains(&ModelId::from("vlm_4b")));

    assert_eq!(manager.manifest().profile.as_deref(), Some("dual_24gb"));

    // Subsequent role lookups route to the new physical models.
    let p_after = manager.llm(Target::Role("planner".into())).unwrap();
    let g_after = manager.llm(Target::Role("grounder".into())).unwrap();
    assert_eq!(p_after.model_id(), &ModelId::from("planner_14b"));
    assert_eq!(g_after.model_id(), &ModelId::from("grounder_4b"));

    let (p_text, _) = p_after
        .generate_stream(LlmRequest::from_prompt("plan_v2"), CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    let (g_text, _) = g_after
        .generate_stream(LlmRequest::from_prompt("ground_v2"), CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    assert_eq!(p_text, "reply:plan_v2");
    assert_eq!(g_text, "reply:ground_v2");
    assert!(matches!(
        manager.llm(Target::Role("chat".into())),
        Err(ManagerError::UnknownRole(_))
    ));
}

#[test]
fn test_reload_roles_drains_inflight_request_without_dropping() {
    let manifest = single_model_manifest();
    let gate = Arc::new((Barrier::new(2), Barrier::new(2)));
    let gate_clone = Arc::clone(&gate);

    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.gate = Some(Arc::clone(&gate_clone));
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let client = manager.llm(Target::Role("planner".into())).unwrap();

    // Start an in-flight request and hold it inside the engine via the gate.
    let inflight = client
        .generate_stream(LlmRequest::from_prompt("__GATE__"), CancelFlag::new())
        .unwrap();
    gate.0.wait();

    // Kick off reload_roles on another thread while the request is in flight.
    let manager_for_reload = Arc::clone(&manager);
    let (reload_tx, reload_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let res = manager_for_reload.reload_roles(dual_model_manifest());
        let _ = reload_tx.send(res);
    });

    // Reload must wait for the in-flight request to drain before swapping.
    assert!(
        reload_rx.recv_timeout(Duration::from_millis(30)).is_err(),
        "reload_roles must drain in-flight requests before completing swap"
    );

    // Release the in-flight request so it completes cleanly.
    gate.1.wait();

    let (text, _) = inflight
        .collect_text()
        .expect("in-flight request must finish cleanly without being dropped");
    assert_eq!(text, "reply:__GATE__");

    let report = reload_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("reload_roles should complete once in-flight work drains")
        .expect("reload_roles should succeed");
    assert!(report.drained_jobs >= 1);

    let planner_after = manager.llm(Target::Role("planner".into())).unwrap();
    assert_eq!(planner_after.model_id(), &ModelId::from("planner_14b"));
}

#[test]
fn test_zero_copy_raw_rgb_and_encoded_forwarding() {
    let manifest = single_model_manifest();
    let image_log = Arc::new(Mutex::new(Vec::new()));
    let image_log_clone = Arc::clone(&image_log);

    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.image_log = Arc::clone(&image_log_clone);
        Ok(Arc::new(engine))
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let grounder = manager.llm(Target::Role("grounder".into())).unwrap();

    // 4x4 RGB frame (48 bytes) held in an Arc<[u8]> for zero-copy forwarding.
    let rgb_buf: Arc<[u8]> = Arc::from(vec![128u8; 4 * 4 * 3].into_boxed_slice());
    let rgb_ptr = rgb_buf.as_ptr() as usize;

    let raw_req = LlmRequest::from_prompt("click submit").with_image(ImageInput::RawRgb {
        width: 4,
        height: 4,
        data: Arc::clone(&rgb_buf),
    });
    assert!(raw_req.requires_vision());

    let (text, _) = grounder
        .generate_stream(raw_req, CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    assert_eq!(text, "reply:click submit");

    // Encoded PNG/JPEG payload held in an Arc<[u8]> for zero-copy forwarding.
    let encoded_buf: Arc<[u8]> = Arc::from(vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A].into_boxed_slice());
    let encoded_ptr = encoded_buf.as_ptr() as usize;

    let enc_req = LlmRequest::from_prompt("describe screenshot")
        .with_image(ImageInput::Encoded(Arc::clone(&encoded_buf)));
    assert!(enc_req.requires_vision());

    let (text2, _) = grounder
        .generate_stream(enc_req, CancelFlag::new())
        .unwrap()
        .collect_text()
        .unwrap();
    assert_eq!(text2, "reply:describe screenshot");

    let recorded = image_log.lock().unwrap();
    assert_eq!(
        *recorded,
        vec![
            RecordedImage::RawRgb {
                width: 4,
                height: 4,
                ptr: rgb_ptr,
                len: 48,
            },
            RecordedImage::Encoded {
                ptr: encoded_ptr,
                len: 6,
            },
        ],
        "ImageInput buffers must be forwarded zero-copy with identical Arc<[u8]> backing pointers"
    );

    // Ensure no leaked Arc references remain inside the scheduler/engine.
    assert_eq!(Arc::strong_count(&rgb_buf), 1);
    assert_eq!(Arc::strong_count(&encoded_buf), 1);
}

#[test]
fn test_raw_rgb_and_encoded_vision_capability_enforcement_and_validation() {
    let manifest = single_model_manifest();
    let factory: EngineFactory = Arc::new(move |id, spec| {
        Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        )))
    });
    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    let chat = manager.llm(Target::Role("chat".into())).unwrap();
    let rgb_buf: Arc<[u8]> = Arc::from(vec![0u8; 2 * 2 * 3].into_boxed_slice());

    // Text-only model must reject RawRgb with CapabilityMismatch.
    let err_raw = chat
        .generate_stream(
            LlmRequest::from_prompt("look").with_image(ImageInput::RawRgb {
                width: 2,
                height: 2,
                data: Arc::clone(&rgb_buf),
            }),
            CancelFlag::new(),
        )
        .expect_err("text-only model must reject ImageInput::RawRgb");
    assert!(matches!(
        err_raw,
        ManagerError::CapabilityMismatch {
            required: "vision",
            ..
        }
    ));

    // Text-only model must reject Encoded with CapabilityMismatch.
    let err_enc = chat
        .generate_stream(
            LlmRequest::from_prompt("look").with_image(ImageInput::Encoded(Arc::from(
                vec![1u8, 2, 3, 4].into_boxed_slice(),
            ))),
            CancelFlag::new(),
        )
        .expect_err("text-only model must reject ImageInput::Encoded");
    assert!(matches!(
        err_enc,
        ManagerError::CapabilityMismatch {
            required: "vision",
            ..
        }
    ));

    // Vision-capable model must still fail fast on malformed RawRgb / empty Encoded payloads.
    let grounder = manager.llm(Target::Role("grounder".into())).unwrap();
    let bad_len = grounder
        .generate_stream(
            LlmRequest::from_prompt("bad").with_image(ImageInput::RawRgb {
                width: 4,
                height: 4,
                data: Arc::from(vec![0u8; 10].into_boxed_slice()),
            }),
            CancelFlag::new(),
        )
        .expect_err("mismatched RawRgb byte length must fail fast");
    assert!(matches!(bad_len, ManagerError::Core(palito::Error::Invalid(_))));

    let zero_dim = grounder
        .generate_stream(
            LlmRequest::from_prompt("zero").with_image(ImageInput::RawRgb {
                width: 0,
                height: 4,
                data: Arc::from(Vec::<u8>::new().into_boxed_slice()),
            }),
            CancelFlag::new(),
        )
        .expect_err("zero-dimension RawRgb must fail fast");
    assert!(matches!(zero_dim, ManagerError::Core(palito::Error::Invalid(_))));

    let empty_enc = grounder
        .generate_stream(
            LlmRequest::from_prompt("empty").with_image(ImageInput::Encoded(Arc::from(
                Vec::<u8>::new().into_boxed_slice(),
            ))),
            CancelFlag::new(),
        )
        .expect_err("empty Encoded image must fail fast");
    assert!(matches!(empty_enc, ManagerError::Core(palito::Error::Invalid(_))));
}

#[test]
fn test_raw_rgb_multimodal_cancellation() {
    let manifest = single_model_manifest();
    let factory: EngineFactory = Arc::new(move |id, spec| {
        let mut engine = MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
        engine.slow_stream = true;
        Ok(Arc::new(engine))
    });
    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();
    let grounder = manager.llm(Target::Role("grounder".into())).unwrap();

    let rgb_buf: Arc<[u8]> = Arc::from(vec![42u8; 4 * 4 * 3].into_boxed_slice());

    // Pre-cancelled flag must abort immediately before scheduling.
    let pre_cancel = CancelFlag::new();
    pre_cancel.cancel();
    let pre_err = grounder
        .generate_stream(
            LlmRequest::from_prompt("pre").with_image(ImageInput::RawRgb {
                width: 4,
                height: 4,
                data: Arc::clone(&rgb_buf),
            }),
            pre_cancel,
        )
        .expect_err("pre-cancelled RawRgb request must return Cancelled");
    assert!(matches!(pre_err, ManagerError::Cancelled));

    // Mid-stream cancellation via CancelFlag must abort cleanly.
    let mid_cancel = CancelFlag::new();
    let mut stream = grounder
        .generate_stream(
            LlmRequest::from_prompt("mid").with_image(ImageInput::RawRgb {
                width: 4,
                height: 4,
                data: Arc::clone(&rgb_buf),
            }),
            mid_cancel.clone(),
        )
        .unwrap();

    let first = stream.next().expect("first chunk").expect("ok chunk");
    assert_eq!(first.text, "tok0 ");

    mid_cancel.cancel();
    let res = stream.collect_text();
    assert!(
        matches!(res, Err(ManagerError::Cancelled)),
        "expected Cancelled after mid-stream cancel, got {res:?}"
    );
}
