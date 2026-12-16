use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::Duration;

use palito::audio::{
    AudioFrame, MelConfig, SttConfig, SttConv1dWeights, SttDecoderLayerWeights,
    SttEncoderLayerWeights, SttLayerNormWeights, SttLinearWeights, SttTranscript, SttWeights,
    TtsActivation, TtsConfig, TtsConv1dWeights, TtsConvTranspose1dWeights, TtsRequest,
    TtsResidualBlockWeights, TtsUpsampleStageWeights, TtsWeights,
};
use palito::engine::FinishReason;
use palito::grammar::JsonSchema;
use palito::manager::{
    AudioStreamSender, EngineFactory, EvictableModel, ImageInput, LlmChunk, LlmFinish, LlmRequest,
    LlmStreamSender, ManagedEngine, ManagerError, ModelCapabilities, ModelId, ModelKind,
    ModelManager, ModelSpec, Priority, ResidencyPolicy, ResolvedManifest, RoleBinding, RoleId,
    RuntimeConfig, SttEngine, Target, TtsEngine, VramArbiter, resolve_model_source,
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
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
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

fn det_audio_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = ((state >> 33) as u32) as f32 / (u32::MAX as f32);
        out.push((bits * 2.0 - 1.0) * scale);
    }
    out
}

fn tiny_stt_weights() -> SttWeights {
    let mel = MelConfig {
        sample_rate_hz: 16_000,
        n_fft: 256,
        hop_length: 160,
        n_mels: 16,
        f_min: 0.0,
        f_max: 8_000.0,
    };
    let d_model = 16;
    let n_head = 2;
    let d_ff = 32;
    let vocab_size = 16;
    let max_source_positions = 64;
    let max_target_positions = 16;

    let make_linear = |in_dim: usize, out_dim: usize, seed: u64| SttLinearWeights {
        in_dim,
        out_dim,
        weight: det_audio_vec(out_dim * in_dim, seed, 0.1),
        bias: Some(det_audio_vec(out_dim, seed + 1, 0.02)),
    };
    let make_ln = |seed: u64| SttLayerNormWeights {
        weight: vec![1.0; d_model],
        bias: det_audio_vec(d_model, seed, 0.01),
    };

    SttWeights {
        config: SttConfig {
            mel: mel.clone(),
            d_model,
            n_head,
            d_ff,
            n_encoder_layers: 1,
            n_decoder_layers: 1,
            vocab_size,
            max_source_positions,
            max_target_positions,
            sot_token_id: 1,
            eot_token_id: 2,
            max_decode_tokens: 4,
            eps: 1e-5,
        },
        conv1: SttConv1dWeights {
            in_channels: mel.n_mels,
            out_channels: d_model,
            kernel_size: 3,
            stride: 1,
            padding: 1,
            weight: det_audio_vec(d_model * mel.n_mels * 3, 10, 0.1),
            bias: det_audio_vec(d_model, 11, 0.01),
        },
        conv2: SttConv1dWeights {
            in_channels: d_model,
            out_channels: d_model,
            kernel_size: 3,
            stride: 2,
            padding: 1,
            weight: det_audio_vec(d_model * d_model * 3, 12, 0.1),
            bias: det_audio_vec(d_model, 13, 0.01),
        },
        enc_pos_embd: det_audio_vec(max_source_positions * d_model, 14, 0.05),
        encoder_layers: vec![SttEncoderLayerWeights {
            self_attn_ln: make_ln(20),
            q_proj: make_linear(d_model, d_model, 21),
            k_proj: make_linear(d_model, d_model, 22),
            v_proj: make_linear(d_model, d_model, 23),
            o_proj: make_linear(d_model, d_model, 24),
            ffn_ln: make_ln(25),
            fc1: make_linear(d_model, d_ff, 26),
            fc2: make_linear(d_ff, d_model, 27),
        }],
        enc_ln_post: make_ln(28),
        token_embd: det_audio_vec(vocab_size * d_model, 29, 0.15),
        dec_pos_embd: det_audio_vec(max_target_positions * d_model, 30, 0.05),
        decoder_layers: vec![SttDecoderLayerWeights {
            self_attn_ln: make_ln(40),
            self_q_proj: make_linear(d_model, d_model, 41),
            self_k_proj: make_linear(d_model, d_model, 42),
            self_v_proj: make_linear(d_model, d_model, 43),
            self_o_proj: make_linear(d_model, d_model, 44),
            cross_attn_ln: make_ln(45),
            cross_q_proj: make_linear(d_model, d_model, 46),
            cross_k_proj: make_linear(d_model, d_model, 47),
            cross_v_proj: make_linear(d_model, d_model, 48),
            cross_o_proj: make_linear(d_model, d_model, 49),
            ffn_ln: make_ln(50),
            fc1: make_linear(d_model, d_ff, 51),
            fc2: make_linear(d_ff, d_model, 52),
        }],
        dec_ln_post: make_ln(53),
        vocab_pieces: (0..vocab_size).map(|i| format!("w{i} ")).collect(),
    }
}

fn tiny_tts_weights() -> TtsWeights {
    let make_conv1d = |in_c: usize,
                       out_c: usize,
                       kernel_size: usize,
                       stride: usize,
                       padding: usize,
                       dilation: usize,
                       seed: u64| TtsConv1dWeights {
        in_channels: in_c,
        out_channels: out_c,
        kernel_size,
        stride,
        padding,
        dilation,
        weight: det_audio_vec(out_c * in_c * kernel_size, seed, 0.08),
        bias: det_audio_vec(out_c, seed + 1, 0.02),
    };
    let make_res = |ch: usize, seed: u64| TtsResidualBlockWeights {
        channels: ch,
        activation: TtsActivation::Silu,
        snake_alpha1: Vec::new(),
        conv1: make_conv1d(ch, ch, 3, 1, 1, 1, seed),
        snake_alpha2: Vec::new(),
        conv2: make_conv1d(ch, ch, 3, 1, 1, 1, seed + 2),
    };

    let d_acoustic = 8;
    let mel_channels = 8;
    let voc_ch = 8;
    let up_ch = 4;

    TtsWeights {
        config: TtsConfig {
            sample_rate_hz: 24_000,
            vocab_size: 128,
            n_voices: 2,
            d_acoustic,
            mel_channels,
            base_frames_per_token: 4,
            chunk_samples: 32,
            stream_channel_capacity: 8,
        },
        token_embd: det_audio_vec(128 * d_acoustic, 100, 0.1),
        voice_embd: det_audio_vec(2 * d_acoustic, 101, 0.05),
        voice_names: vec!["default".into(), "bright".into()],
        acoustic_in_conv: make_conv1d(d_acoustic, d_acoustic, 3, 1, 1, 1, 102),
        acoustic_blocks: vec![make_res(d_acoustic, 104)],
        acoustic_out_conv: make_conv1d(d_acoustic, mel_channels, 3, 1, 1, 1, 108),
        vocoder_conv_pre: make_conv1d(mel_channels, voc_ch, 3, 1, 1, 1, 110),
        vocoder_stages: vec![TtsUpsampleStageWeights {
            activation: TtsActivation::Silu,
            snake_alpha: Vec::new(),
            upsample: TtsConvTranspose1dWeights {
                in_channels: voc_ch,
                out_channels: up_ch,
                kernel_size: 4,
                stride: 2,
                padding: 1,
                weight: det_audio_vec(voc_ch * up_ch * 4, 112, 0.08),
                bias: det_audio_vec(up_ch, 113, 0.01),
            },
            res_blocks: vec![make_res(up_ch, 114)],
        }],
        vocoder_post_activation: TtsActivation::Silu,
        vocoder_post_snake_alpha: Vec::new(),
        vocoder_conv_post: make_conv1d(up_ch, 1, 3, 1, 1, 1, 118),
    }
}

fn voice_manifest(
    stt_residency: ResidencyPolicy,
    tts_residency: ResidencyPolicy,
    cpu_fallback: bool,
) -> ResolvedManifest {
    let mut models = BTreeMap::new();
    models.insert(
        ModelId::from("vlm_4b"),
        ModelSpec {
            kind: ModelKind::Vlm,
            source: "registry:qwen3-vl-4b".into(),
            format: None,
            mmproj: None,
            vocoder: None,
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
            mmproj: None,
            vocoder: None,
            residency: stt_residency,
            backend: Some("cpu".into()),
            cpu_fallback,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );
    models.insert(
        ModelId::from("tts_kokoro"),
        ModelSpec {
            kind: ModelKind::Tts,
            source: "registry:kokoro-82m".into(),
            format: None,
            mmproj: None,
            vocoder: None,
            residency: tts_residency,
            backend: Some("cpu".into()),
            cpu_fallback,
            kv: None,
            vision: None,
            audio: None,
            capabilities: None,
        },
    );

    let mut roles = BTreeMap::new();
    roles.insert(RoleId::from("planner"), ModelId::from("vlm_4b"));
    roles.insert(RoleId::from("stt"), ModelId::from("stt_small"));
    roles.insert(RoleId::from("tts"), ModelId::from("tts_kokoro"));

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

struct RecordingAudioEngine {
    model_id: ModelId,
    kind: ModelKind,
    capabilities: ModelCapabilities,
    events: Arc<Mutex<Vec<String>>>,
    slow_tts_frames: usize,
}

impl EvictableModel for RecordingAudioEngine {
    fn evict_gpu(&self) -> palito::Result<()> {
        Ok(())
    }
}

impl ManagedEngine for RecordingAudioEngine {
    fn model_id(&self) -> &ModelId {
        &self.model_id
    }

    fn kind(&self) -> ModelKind {
        self.kind
    }

    fn capabilities(&self) -> &ModelCapabilities {
        &self.capabilities
    }

    fn transcribe_stt(
        &self,
        pcm: &[f32],
        _use_cpu: bool,
        cancel: CancelFlag,
    ) -> palito::Result<SttTranscript> {
        if cancel.is_cancelled() {
            return Err(palito::Error::Cancelled);
        }
        self.events.lock().unwrap().push("stt".into());
        Ok(SttTranscript {
            text: format!("transcribed:{}", pcm.len()),
            token_ids: vec![1, 2],
            encoder_frames: 4,
        })
    }

    fn synthesize_tts_stream(
        &self,
        request: TtsRequest,
        _use_cpu: bool,
        cancel: CancelFlag,
        tx: &AudioStreamSender,
    ) -> palito::Result<()> {
        self.events.lock().unwrap().push("tts".into());
        let count = self.slow_tts_frames.max(2);
        for i in 0..count {
            if cancel.is_cancelled() {
                return Err(palito::Error::Cancelled);
            }
            let sample = ((i as f32) * 0.01).sin().clamp(-1.0, 1.0);
            tx.send_frame(AudioFrame::new(24_000, vec![sample; 32]))?;
            if self.slow_tts_frames > 0 {
                std::thread::sleep(Duration::from_millis(2));
            }
        }
        let _ = request.text;
        Ok(())
    }
}

#[test]
fn test_stt_and_tts_clients_route_with_realtime_audio_priority() {
    let manifest = voice_manifest(ResidencyPolicy::CpuOnly, ResidencyPolicy::CpuOnly, true);
    let factory: EngineFactory = Arc::new(|id, spec| match spec.kind {
        ModelKind::Stt => Ok(Arc::new(SttEngine::new_cpu(id.clone(), tiny_stt_weights())?)),
        ModelKind::Tts => Ok(Arc::new(TtsEngine::new_cpu(id.clone(), tiny_tts_weights())?)),
        _ => Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        ))),
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    // 1. SttClient via Target::Role("stt")
    let stt = manager.stt(Target::Role("stt".into())).unwrap();
    assert_eq!(stt.model_id(), &ModelId::from("stt_small"));
    assert_eq!(stt.effective_priority(), Priority::RealtimeAudio);
    assert!(stt.capabilities().audio_in);

    let pcm: Vec<f32> = (0..1600)
        .map(|i| (i as f32 * 0.05).sin() * 0.25)
        .collect();
    let transcript = stt.transcribe(&pcm, CancelFlag::new()).unwrap();
    assert!(transcript.encoder_frames > 0);
    assert!(!transcript.token_ids.is_empty());

    // 2. TtsClient via Target::Role("tts") streaming bounded AudioFrame chunks
    let tts = manager.tts(Target::Role("tts".into())).unwrap();
    assert_eq!(tts.model_id(), &ModelId::from("tts_kokoro"));
    assert_eq!(tts.effective_priority(), Priority::RealtimeAudio);
    assert_eq!(tts.sample_rate_hz(), 24_000);
    assert!(tts.capabilities().audio_out);

    let stream = tts
        .synthesize_stream(TtsRequest::new("hello voice"), CancelFlag::new())
        .unwrap();
    assert_eq!(stream.sample_rate_hz(), 24_000);
    let mut frames = Vec::new();
    for item in stream {
        let frame = item.expect("valid AudioFrame chunk");
        assert_eq!(frame.sample_rate_hz, 24_000);
        assert!(!frame.pcm.is_empty());
        assert!(frame.pcm.len() <= 32, "chunk must stay bounded");
        for &s in frame.pcm.iter() {
            assert!(s.is_finite() && (-1.0..=1.0).contains(&s));
        }
        frames.push(frame);
    }
    assert!(frames.len() >= 2, "expected multiple bounded PCM chunks");

    // 3. Verify P0 RealtimeAudio STT/TTS preempt lower-priority LLM lanes in the scheduler.
    let order = Arc::new(Mutex::new(Vec::<String>::new()));
    let gate = Arc::new((Barrier::new(2), Barrier::new(2)));
    let order_clone = Arc::clone(&order);
    let gate_clone = Arc::clone(&gate);
    let llm_log = Arc::new(Mutex::new(Vec::new()));
    let llm_log_clone = Arc::clone(&llm_log);
    let prio_factory: EngineFactory = Arc::new(move |id, spec| match spec.kind {
        ModelKind::Stt | ModelKind::Tts => Ok(Arc::new(RecordingAudioEngine {
            model_id: id.clone(),
            kind: spec.kind,
            capabilities: spec.effective_capabilities(),
            events: Arc::clone(&order_clone),
            slow_tts_frames: 0,
        })),
        _ => {
            let mut engine =
                MockLlmEngine::new(id.clone(), spec.kind, spec.effective_capabilities());
            engine.gate = Some(Arc::clone(&gate_clone));
            engine.log = Arc::clone(&llm_log_clone);
            Ok(Arc::new(engine))
        }
    });
    let arbiter2 = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let mgr2 = ModelManager::from_manifest_with_factory(
        voice_manifest(ResidencyPolicy::CpuOnly, ResidencyPolicy::CpuOnly, true),
        arbiter2,
        prio_factory,
    )
    .unwrap();

    let planner = mgr2.llm(Target::Role("planner".into())).unwrap();
    let stt2 = mgr2.stt(Target::Role("stt".into())).unwrap();
    let tts2 = mgr2.tts(Target::Role("tts".into())).unwrap();

    let gate_stream = planner
        .generate_stream(LlmRequest::from_prompt("__GATE__"), CancelFlag::new())
        .unwrap();
    gate.0.wait();

    // Enqueue Background LLM first, then RealtimeAudio TTS and STT.
    let bg_llm = planner
        .generate_stream(
            LlmRequest::from_prompt("bg_llm").with_priority(Priority::Background),
            CancelFlag::new(),
        )
        .unwrap();
    let tts_stream = tts2
        .synthesize_stream(TtsRequest::new("hi"), CancelFlag::new())
        .unwrap();
    let stt_handle = {
        let stt2 = stt2.clone();
        std::thread::spawn(move || stt2.transcribe(&[0.1f32; 320], CancelFlag::new()))
    };
    // Give the STT thread a moment to enqueue on P0 before releasing the gate.
    std::thread::sleep(Duration::from_millis(20));

    gate.1.wait();

    let _ = gate_stream.collect_text().unwrap();
    let tts_pcm = tts_stream.collect_pcm().unwrap();
    assert!(!tts_pcm.is_empty());
    let stt_res = stt_handle.join().unwrap().unwrap();
    assert_eq!(stt_res.text, "transcribed:320");
    let _ = bg_llm.collect_text().unwrap();

    let executed = order.lock().unwrap();
    assert_eq!(*executed, vec!["tts", "stt"]);
    let llm_recorded = llm_log.lock().unwrap();
    assert_eq!(llm_recorded.len(), 2);
    assert_eq!(llm_recorded[1].0, "bg_llm");
    assert_eq!(llm_recorded[1].1, Priority::Background);
}

#[test]
fn test_stt_and_tts_capability_mismatch_fails_fast() {
    let manifest = voice_manifest(ResidencyPolicy::CpuOnly, ResidencyPolicy::CpuOnly, true);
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

    // Requesting STT on planner (VLM) or tts (TTS) must fail fast with CapabilityMismatch.
    let err_stt_planner = manager
        .stt(Target::Role("planner".into()))
        .expect_err("planner must not be addressable as STT");
    assert!(matches!(
        err_stt_planner,
        ManagerError::CapabilityMismatch {
            required: "audio_in",
            ..
        }
    ));

    let err_stt_tts = manager
        .stt(Target::Role("tts".into()))
        .expect_err("tts role must not be addressable as STT");
    assert!(matches!(
        err_stt_tts,
        ManagerError::CapabilityMismatch {
            required: "audio_in",
            ..
        }
    ));

    // Requesting TTS on planner (VLM) or stt (STT) must fail fast with CapabilityMismatch.
    let err_tts_planner = manager
        .tts(Target::Role("planner".into()))
        .expect_err("planner must not be addressable as TTS");
    assert!(matches!(
        err_tts_planner,
        ManagerError::CapabilityMismatch {
            required: "audio_out",
            ..
        }
    ));

    let err_tts_stt = manager
        .tts(Target::Role("stt".into()))
        .expect_err("stt role must not be addressable as TTS");
    assert!(matches!(
        err_tts_stt,
        ManagerError::CapabilityMismatch {
            required: "audio_out",
            ..
        }
    ));

    // None of the physical models should have been loaded.
    assert_eq!(loads.load(Ordering::SeqCst), 0);

    // Unknown role / model errors still propagate cleanly.
    assert!(matches!(
        manager.stt(Target::Role("missing".into())),
        Err(ManagerError::UnknownRole(_))
    ));
    assert!(matches!(
        manager.tts(Target::Model("missing".into())),
        Err(ManagerError::UnknownModel(_))
    ));
}

#[test]
fn test_stt_and_tts_evictable_gpu_cpu_fallback_under_vram_pressure() {
    let manifest = voice_manifest(
        ResidencyPolicy::EvictableGpu,
        ResidencyPolicy::EvictableGpu,
        true,
    );

    let stt_engine = Arc::new(SttEngine::new_cpu(ModelId::from("stt_small"), tiny_stt_weights()).unwrap());
    let tts_engine = Arc::new(TtsEngine::new_cpu(ModelId::from("tts_kokoro"), tiny_tts_weights()).unwrap());
    let stt_ref = Arc::clone(&stt_engine);
    let tts_ref = Arc::clone(&tts_engine);

    let factory: EngineFactory = Arc::new(move |id, spec| match spec.kind {
        ModelKind::Stt => Ok(Arc::clone(&stt_ref) as Arc<dyn ManagedEngine>),
        ModelKind::Tts => Ok(Arc::clone(&tts_ref) as Arc<dyn ManagedEngine>),
        _ => Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        ))),
    });

    // Simulate an 8 GiB GPU during a Wayland compositor VRAM spike where driver-reported
    // free VRAM (256 MiB) is below the Wayland reserve (768 MiB), so VramArbiter cannot
    // admit EvictableGpu STT/TTS onto GPU and must route them to ModelLease::CpuFallback.
    let arbiter = Arc::new(
        VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024)
            .with_driver_free_probe(Arc::new(|| Some(256 * 1024 * 1024))),
    );
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    let stt = manager.stt(Target::Role("stt".into())).unwrap();
    let tts = manager.tts(Target::Role("tts".into())).unwrap();

    let pcm: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.04).sin() * 0.2).collect();
    let transcript = stt
        .transcribe(&pcm, CancelFlag::new())
        .expect("EvictableGpu { cpu_fallback: true } STT must fall back to CPU instead of OOM");
    assert!(transcript.encoder_frames > 0);
    assert_eq!(stt_engine.cpu_fallback_count(), 1);
    assert!(!stt_engine.is_gpu_resident());

    let tts_pcm = tts
        .synthesize_pcm(TtsRequest::new("fallback works"), CancelFlag::new())
        .expect("EvictableGpu { cpu_fallback: true } TTS must fall back to CPU instead of OOM");
    assert!(!tts_pcm.is_empty());
    assert!(tts_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    assert_eq!(tts_engine.cpu_fallback_count(), 1);
    assert!(!tts_engine.is_gpu_resident());

    // Contrast: when cpu_fallback is false under the same Wayland spike, VRAM pressure returns an error.
    let strict_manifest = voice_manifest(
        ResidencyPolicy::EvictableGpu,
        ResidencyPolicy::EvictableGpu,
        false,
    );
    let strict_factory: EngineFactory = Arc::new(|id, spec| match spec.kind {
        ModelKind::Stt => Ok(Arc::new(SttEngine::new_cpu(id.clone(), tiny_stt_weights())?)),
        ModelKind::Tts => Ok(Arc::new(TtsEngine::new_cpu(id.clone(), tiny_tts_weights())?)),
        _ => Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        ))),
    });
    let strict_arbiter = Arc::new(
        VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024)
            .with_driver_free_probe(Arc::new(|| Some(256 * 1024 * 1024))),
    );
    let strict_mgr =
        ModelManager::from_manifest_with_factory(strict_manifest, strict_arbiter, strict_factory)
            .unwrap();
    let strict_stt = strict_mgr.stt(Target::Role("stt".into())).unwrap();
    let err = strict_stt
        .transcribe(&pcm, CancelFlag::new())
        .expect_err("EvictableGpu { cpu_fallback: false } must fail under Wayland VRAM spike");
    assert!(matches!(err, ManagerError::Core(palito::Error::Backend(_))));
}

#[test]
fn test_stt_and_tts_cancel_flag_abort() {
    let manifest = voice_manifest(ResidencyPolicy::CpuOnly, ResidencyPolicy::CpuOnly, true);
    let events = Arc::new(Mutex::new(Vec::new()));
    let events_clone = Arc::clone(&events);
    let factory: EngineFactory = Arc::new(move |id, spec| match spec.kind {
        ModelKind::Stt | ModelKind::Tts => Ok(Arc::new(RecordingAudioEngine {
            model_id: id.clone(),
            kind: spec.kind,
            capabilities: spec.effective_capabilities(),
            events: Arc::clone(&events_clone),
            slow_tts_frames: 200,
        })),
        _ => Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        ))),
    });

    let arbiter = Arc::new(VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024));
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    let stt = manager.stt(Target::Role("stt".into())).unwrap();
    let tts = manager.tts(Target::Role("tts".into())).unwrap();

    // Pre-cancelled STT must abort immediately before scheduling.
    let pre_cancel = CancelFlag::new();
    pre_cancel.cancel();
    let stt_err = stt
        .transcribe(&[0.0f32; 320], pre_cancel.clone())
        .expect_err("pre-cancelled STT must return Cancelled");
    assert!(matches!(stt_err, ManagerError::Cancelled));

    // Pre-cancelled TTS must abort immediately before scheduling.
    let tts_err = tts
        .synthesize_stream(TtsRequest::new("abort"), pre_cancel)
        .err()
        .expect("pre-cancelled TTS must return Cancelled");
    assert!(matches!(tts_err, ManagerError::Cancelled));

    // Mid-stream TTS cancellation via CancelFlag must abort cleanly.
    let mid_cancel = CancelFlag::new();
    let mut stream = tts
        .synthesize_stream(TtsRequest::new("long utterance"), mid_cancel.clone())
        .unwrap();
    let first_frame = stream
        .next_frame()
        .expect("first frame")
        .expect("ok frame");
    assert_eq!(first_frame.pcm.len(), 32);

    mid_cancel.cancel();
    let res = stream.collect_pcm();
    assert!(
        matches!(res, Err(palito::Error::Cancelled)),
        "expected Cancelled after mid-stream cancel, got {res:?}"
    );
}

#[cfg(feature = "cuda")]
#[test]
fn test_cuda_stt_and_tts_engines_gpu_and_cpu_fallback_via_model_manager() {
    let Ok(runtime) = palito::manager::GpuRuntime::new(0, None) else {
        // Skip gracefully if no CUDA GPU is available in this test environment.
        return;
    };
    let runtime = Arc::new(runtime);

    // 1. Normal EvictableGpu admission onto CUDA GPU.
    let manifest = voice_manifest(
        ResidencyPolicy::EvictableGpu,
        ResidencyPolicy::EvictableGpu,
        true,
    );
    let stt_engine = Arc::new(
        SttEngine::new_cuda(
            ModelId::from("stt_small"),
            Arc::clone(&runtime),
            tiny_stt_weights(),
            false,
        )
        .unwrap(),
    );
    let tts_engine = Arc::new(
        TtsEngine::new_cuda(
            ModelId::from("tts_kokoro"),
            Arc::clone(&runtime),
            tiny_tts_weights(),
            false,
        )
        .unwrap(),
    );
    let stt_ref = Arc::clone(&stt_engine);
    let tts_ref = Arc::clone(&tts_engine);

    let factory: EngineFactory = Arc::new(move |id, spec| match spec.kind {
        ModelKind::Stt => Ok(Arc::clone(&stt_ref) as Arc<dyn ManagedEngine>),
        ModelKind::Tts => Ok(Arc::clone(&tts_ref) as Arc<dyn ManagedEngine>),
        _ => Ok(Arc::new(MockLlmEngine::new(
            id.clone(),
            spec.kind,
            spec.effective_capabilities(),
        ))),
    });

    let arbiter = Arc::new(
        VramArbiter::new(8 * 1024 * 1024 * 1024, 768 * 1024 * 1024)
            .with_driver_free_probe(Arc::new(|| Some(4 * 1024 * 1024 * 1024))),
    );
    let manager = ModelManager::from_manifest_with_factory(manifest, arbiter, factory).unwrap();

    let stt = manager.stt(Target::Role("stt".into())).unwrap();
    let tts = manager.tts(Target::Role("tts".into())).unwrap();
    let pcm: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();

    let transcript = stt.transcribe(&pcm, CancelFlag::new()).unwrap();
    assert!(transcript.encoder_frames > 0);
    assert_eq!(stt_engine.gpu_exec_count(), 1);
    assert_eq!(stt_engine.cpu_fallback_count(), 0);
    assert!(stt_engine.is_gpu_resident());

    let tts_pcm = tts
        .synthesize_pcm(TtsRequest::new("cuda voice"), CancelFlag::new())
        .unwrap();
    assert!(!tts_pcm.is_empty());
    assert!(tts_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
    assert_eq!(tts_engine.gpu_exec_count(), 1);
    assert_eq!(tts_engine.cpu_fallback_count(), 0);
    assert!(tts_engine.is_gpu_resident());
}

#[cfg(feature = "cuda")]
#[test]
fn test_shared_gpu_runtime_ptr_eq_across_engines() {
    let mut manifest = voice_manifest(
        ResidencyPolicy::EvictableGpu,
        ResidencyPolicy::EvictableGpu,
        true,
    );
    manifest.runtime.backend = Some("cuda".into());
    for spec in manifest.models.values_mut() {
        spec.backend = None;
    }

    let manager = ModelManager::from_manifest(manifest.clone()).unwrap();
    let Some(shared_rt) = manager.shared_gpu_runtime() else {
        // Skip gracefully if no CUDA GPU is available in this test environment.
        return;
    };

    // Repeated calls to ModelManager::shared_gpu_runtime() return the exact same Arc<GpuRuntime>
    // and share the manager's VramArbiter and single CudaContext.
    let shared_rt_again = manager
        .shared_gpu_runtime()
        .expect("shared_gpu_runtime must stay initialized");
    assert!(Arc::ptr_eq(&shared_rt, &shared_rt_again));
    assert!(Arc::ptr_eq(shared_rt.context(), shared_rt_again.context()));
    assert!(Arc::ptr_eq(shared_rt.arbiter(), manager.arbiter()));

    // Register STT and TTS engines backed by the manager's shared Arc<GpuRuntime>.
    let stt_spec = manifest.models.get(&ModelId::from("stt_small")).unwrap();
    let tts_spec = manifest.models.get(&ModelId::from("tts_kokoro")).unwrap();

    let stt_engine = Arc::new(
        SttEngine::from_weights_with_runtime(
            ModelId::from("stt_small"),
            stt_spec,
            tiny_stt_weights(),
            manager.shared_gpu_runtime(),
        )
        .expect("init SttEngine with shared GpuRuntime"),
    );
    let tts_engine = Arc::new(
        TtsEngine::from_weights_with_runtime(
            ModelId::from("tts_kokoro"),
            tts_spec,
            tiny_tts_weights(),
            manager.shared_gpu_runtime(),
        )
        .expect("init TtsEngine with shared GpuRuntime"),
    );

    manager
        .register_engine(ModelId::from("stt_small"), Arc::clone(&stt_engine) as Arc<dyn ManagedEngine>)
        .unwrap();
    manager
        .register_engine(ModelId::from("tts_kokoro"), Arc::clone(&tts_engine) as Arc<dyn ManagedEngine>)
        .unwrap();

    let stt_client = manager.stt(Target::Role("stt".into())).unwrap();
    let tts_client = manager.tts(Target::Role("tts".into())).unwrap();

    let stt_rt = stt_client
        .gpu_runtime()
        .expect("SttClient must hold shared GpuRuntime");
    let tts_rt = tts_client
        .gpu_runtime()
        .expect("TtsClient must hold shared GpuRuntime");

    // Verify exact Arc<GpuRuntime> and Arc<CudaContext> pointer identity across engines.
    assert!(Arc::ptr_eq(&shared_rt, stt_rt));
    assert!(Arc::ptr_eq(&shared_rt, tts_rt));
    assert!(Arc::ptr_eq(stt_rt, tts_rt));
    assert!(Arc::ptr_eq(stt_rt.context(), tts_rt.context()));
    assert!(Arc::ptr_eq(shared_rt.context(), stt_rt.context()));

    // Verify CudaSttEngine and CudaTtsEngine execute cleanly on the shared context.
    let pcm: Vec<f32> = (0..1600).map(|i| (i as f32 * 0.05).sin() * 0.2).collect();
    let transcript = stt_client.transcribe(&pcm, CancelFlag::new()).unwrap();
    assert!(transcript.encoder_frames > 0);

    let tts_pcm = tts_client
        .synthesize_pcm(TtsRequest::new("shared cuda context"), CancelFlag::new())
        .unwrap();
    assert!(!tts_pcm.is_empty());
    assert!(tts_pcm.iter().all(|s| s.is_finite() && (-1.0..=1.0).contains(s)));
}

#[test]
fn test_resolve_model_source_file_and_raw_paths_without_network() {
    let manifest_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml");
    let raw_str = manifest_path.to_str().expect("UTF-8 path");
    let model_id = ModelId::from("local_test");

    // Bare local path resolves without network access.
    let resolved_raw = resolve_model_source(&model_id, raw_str).expect("raw local path");
    assert_eq!(resolved_raw, manifest_path);

    // `file://` URI resolves without network access.
    let file_uri = format!("file://{raw_str}");
    let resolved_file_uri = resolve_model_source(&model_id, &file_uri).expect("file:// URI");
    assert_eq!(resolved_file_uri, manifest_path);

    // `file:` URI resolves without network access.
    let file_colon = format!("file:{raw_str}");
    let resolved_file_colon = resolve_model_source(&model_id, &file_colon).expect("file: URI");
    assert_eq!(resolved_file_colon, manifest_path);

    // Missing local file returns a clear ManagerError.
    let missing_err = resolve_model_source(&model_id, "/nonexistent/palito/model.gguf")
        .expect_err("missing local file must return an error");
    assert!(
        matches!(missing_err, ManagerError::Core(palito::Error::Invalid(_))),
        "unexpected error: {missing_err:?}"
    );
}

#[test]
fn test_resolve_model_source_unknown_registry_returns_clear_error() {
    let model_id = ModelId::from("unknown_registry_model");
    let err = resolve_model_source(&model_id, "registry:nonexistent-model-xyz")
        .expect_err("unknown registry source must return a clear ManagerError");

    assert!(
        matches!(
            err,
            ManagerError::EngineLoad {
                model_id: ref id,
                source: palito::Error::Invalid(_),
            } if id == &model_id
        ),
        "unexpected error variant: {err:?}"
    );

    let msg = err.to_string();
    #[cfg(feature = "hub")]
    assert!(
        msg.contains("nonexistent-model-xyz"),
        "expected error to mention model name, got: {msg}"
    );
    #[cfg(not(feature = "hub"))]
    assert!(
        msg.contains("hub"),
        "expected error to explain hub feature requirement, got: {msg}"
    );
}
