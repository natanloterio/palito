use palito::manager::manifest::{
    ArtifactAuthMode, HardwareProbe, Manifest, MetadataResolver, ModelId, ModelKind,
    ModelMemoryEstimate, ModelSpec, PreflightStatus, ResidencyPolicy, RoleId, SourceUri,
    estimate_vram, verify_sha256_bytes,
};
use std::collections::HashMap;

#[test]
fn test_parse_manifest_v1_and_alias_roles() {
    let toml_str = r#"
manifest_version = 1

[runtime]
backend = "cuda"
desktop_vram_reserve_mb = 1024

[models.vlm_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"
format = "plt1"
residency = "pinned_gpu"

[models.unused_14b]
kind = "llm"
source = "registry:qwen3-14b"
residency = "pinned_gpu"

[roles]
planner = "vlm_4b"
grounder = "vlm_4b"
"#;

    let manifest = Manifest::from_toml_str(toml_str).expect("valid v1 manifest should parse");
    assert_eq!(manifest.manifest_version, 1);

    let hw = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let resolved = manifest
        .resolve_profile(&hw, None)
        .expect("manifest should resolve cleanly");

    let planner = resolved
        .model_for_role(&RoleId::new("planner"))
        .expect("planner role should resolve");
    let grounder = resolved
        .model_for_role(&RoleId::new("grounder"))
        .expect("grounder role should resolve");

    assert_eq!(planner, &ModelId::new("vlm_4b"));
    assert_eq!(planner, grounder);

    let active = resolved.active_models();
    assert_eq!(active.len(), 1);
    assert!(active.contains_key(&ModelId::new("vlm_4b")));
    assert!(!active.contains_key(&ModelId::new("unused_14b")));

    let vlm = active.get(&ModelId::new("vlm_4b")).unwrap();
    assert_eq!(vlm.kind, ModelKind::Vlm);
    assert_eq!(vlm.residency, ResidencyPolicy::PinnedGpu);
    let caps = vlm.effective_capabilities();
    assert!(caps.text);
    assert!(caps.vision);
}

#[test]
fn test_auto_select_profile_by_vram() {
    let manifest = Manifest::embedded_default();

    let hw_8gb = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let resolved_8gb = manifest
        .resolve_profile(&hw_8gb, None)
        .expect("8GB CUDA hardware should select compact_8gb");
    assert_eq!(resolved_8gb.profile.as_deref(), Some("compact_8gb"));
    assert_eq!(
        resolved_8gb.model_for_role(&RoleId::new("planner")),
        resolved_8gb.model_for_role(&RoleId::new("grounder")),
        "compact_8gb should alias planner and grounder to the same model"
    );

    let hw_32gb = HardwareProbe {
        vram_mb: 32768,
        backend: "cuda".into(),
    };
    let resolved_32gb = manifest
        .resolve_profile(&hw_32gb, None)
        .expect("32GB CUDA hardware should select dual_24gb");
    assert_eq!(resolved_32gb.profile.as_deref(), Some("dual_24gb"));
    assert_ne!(
        resolved_32gb.model_for_role(&RoleId::new("planner")),
        resolved_32gb.model_for_role(&RoleId::new("grounder")),
        "dual_24gb should assign distinct planner and grounder models"
    );

    // Explicit profile override should be honored.
    let explicit = manifest
        .resolve_profile(&hw_32gb, Some("compact_8gb"))
        .expect("explicit profile should resolve");
    assert_eq!(explicit.profile.as_deref(), Some("compact_8gb"));
}

#[test]
fn test_reject_unsupported_manifest_version() {
    let toml_str = r#"
manifest_version = 99

[models.vlm_4b]
kind = "vlm"
source = "registry:qwen3-vl-4b"

[roles]
planner = "vlm_4b"
"#;

    let err = Manifest::from_toml_str(toml_str)
        .expect_err("manifest_version = 99 must be rejected");
    let msg = err.to_string();
    assert!(
        msg.contains("99") && msg.to_lowercase().contains("manifest_version"),
        "error should clearly mention unsupported manifest_version 99, got: {msg}"
    );
}

#[test]
fn test_reject_conflicting_residency_and_backend() {
    let cpu_only_with_cuda = r#"
manifest_version = 1

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "cpu_only"
backend = "cuda"

[roles]
stt = "stt"
"#;
    assert!(
        Manifest::from_toml_str(cpu_only_with_cuda).is_err(),
        "cpu_only residency with cuda backend must be rejected"
    );

    let pinned_gpu_with_cpu = r#"
manifest_version = 1

[models.vlm]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"
backend = "cpu"

[roles]
planner = "vlm"
"#;
    assert!(
        Manifest::from_toml_str(pinned_gpu_with_cpu).is_err(),
        "pinned_gpu residency with cpu backend must be rejected"
    );
}

struct MockMetadataResolver {
    estimates: HashMap<ModelId, ModelMemoryEstimate>,
}

impl MockMetadataResolver {
    fn new(entries: impl IntoIterator<Item = (&'static str, ModelMemoryEstimate)>) -> Self {
        Self {
            estimates: entries
                .into_iter()
                .map(|(id, est)| (ModelId::new(id), est))
                .collect(),
        }
    }
}

impl MetadataResolver for MockMetadataResolver {
    fn estimate_model(
        &self,
        id: &ModelId,
        _spec: &ModelSpec,
    ) -> palito::Result<ModelMemoryEstimate> {
        self.estimates
            .get(id)
            .cloned()
            .ok_or_else(|| palito::Error::Invalid(format!("missing mock estimate for '{id}'")))
    }
}

#[test]
fn test_preflight_fails_on_8gb_oom_with_remediation_hint() {
    let toml_str = r#"
manifest_version = 1

[runtime]
backend = "cuda"
desktop_vram_reserve_mb = 1200

[models.planner_14b]
kind = "llm"
source = "registry:qwen3-14b"
residency = "pinned_gpu"

[roles]
planner = "planner_14b"
"#;

    let manifest = Manifest::from_toml_str(toml_str).expect("manifest should parse");
    let hw = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let resolved = manifest
        .resolve_profile(&hw, None)
        .expect("manifest should resolve");
    let resolver = MockMetadataResolver::new([(
        "planner_14b",
        ModelMemoryEstimate {
            weights_mb: 9000,
            kv_mb: 1024,
            vision_mb: 0,
            overhead_mb: 0,
        },
    )]);

    let report = estimate_vram(&resolved, &hw, &resolver);
    assert_eq!(report.status, PreflightStatus::Fail);
    assert_eq!(report.desktop_reserve_mb, 1200);
    assert_eq!(report.usable_vram_mb, 8192 - 1200);
    assert!(report.required_vram_mb > report.usable_vram_mb);
    assert!(report.headroom_mb < 0);
    assert!(
        !report.hints.is_empty(),
        "OOM preflight report must include actionable remediation hints"
    );
}

#[test]
fn test_preflight_passes_compact_8gb_profile() {
    let manifest = Manifest::embedded_default();
    let hw = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let resolved = manifest
        .resolve_profile(&hw, Some("compact_8gb"))
        .expect("compact_8gb should resolve on 8GB GPU");

    let resolver = MockMetadataResolver::new([
        (
            "vlm_4b",
            ModelMemoryEstimate {
                weights_mb: 3200,
                kv_mb: 900,
                vision_mb: 0,
                overhead_mb: 0,
            },
        ),
        (
            "stt",
            ModelMemoryEstimate {
                weights_mb: 500,
                kv_mb: 0,
                vision_mb: 0,
                overhead_mb: 0,
            },
        ),
        (
            "tts",
            ModelMemoryEstimate {
                weights_mb: 350,
                kv_mb: 0,
                vision_mb: 0,
                overhead_mb: 0,
            },
        ),
    ]);

    let report = estimate_vram(&resolved, &hw, &resolver);
    assert_eq!(report.status, PreflightStatus::Pass);
    // Dynamic Wayland reserve: clamp(12% of 8192 = 983, 768, 2048) == 983
    assert_eq!(report.desktop_reserve_mb, 983);
    assert_eq!(report.pinned_vram_mb, 4100);
    assert_eq!(report.max_evictable_vram_mb, 0);
    assert_eq!(report.cpu_ram_mb, 850);
    assert!(report.headroom_mb > 0);
}

#[test]
fn test_preflight_dynamic_reserve_clamp_and_evictable_max() {
    let toml_str = r#"
manifest_version = 1

[runtime]
backend = "cuda"
scratch_arena_mb = 512

[models.base]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.evict_small]
kind = "stt"
source = "registry:whisper-small"
residency = "evictable_gpu"

[models.evict_large]
kind = "tts"
source = "registry:kokoro-82m"
residency = "evictable_gpu"

[roles]
planner = "base"
stt = "evict_small"
tts = "evict_large"
"#;

    let manifest = Manifest::from_toml_str(toml_str).expect("manifest should parse");
    let resolver = MockMetadataResolver::new([
        (
            "base",
            ModelMemoryEstimate {
                weights_mb: 2000,
                kv_mb: 500,
                vision_mb: 200,
                overhead_mb: 0,
            },
        ),
        (
            "evict_small",
            ModelMemoryEstimate {
                weights_mb: 400,
                kv_mb: 0,
                vision_mb: 0,
                overhead_mb: 0,
            },
        ),
        (
            "evict_large",
            ModelMemoryEstimate {
                weights_mb: 900,
                kv_mb: 0,
                vision_mb: 0,
                overhead_mb: 0,
            },
        ),
    ]);

    // 4096 MiB GPU -> 12% is 491 MiB, clamped up to 768 MiB
    let hw_4g = HardwareProbe {
        vram_mb: 4096,
        backend: "cuda".into(),
    };
    let resolved_4g = manifest.resolve_profile(&hw_4g, None).unwrap();
    let report_4g = estimate_vram(&resolved_4g, &hw_4g, &resolver);
    assert_eq!(report_4g.desktop_reserve_mb, 768);
    assert_eq!(report_4g.pinned_vram_mb, 2700);
    // Evictable models take max(400, 900) = 900, NOT sum (1300)
    assert_eq!(report_4g.max_evictable_vram_mb, 900);
    assert_eq!(report_4g.scratch_arena_mb, 512);
    assert_eq!(report_4g.required_vram_mb, 2700 + 900 + 512);
    // Usable = 4096 - 768 = 3328 < 4112 -> Fail
    assert_eq!(report_4g.status, PreflightStatus::Fail);

    // 24576 MiB GPU -> 12% is 2949 MiB, clamped down to 2048 MiB
    let hw_24g = HardwareProbe {
        vram_mb: 24576,
        backend: "cuda".into(),
    };
    let resolved_24g = manifest.resolve_profile(&hw_24g, None).unwrap();
    let report_24g = estimate_vram(&resolved_24g, &hw_24g, &resolver);
    assert_eq!(report_24g.desktop_reserve_mb, 2048);
    assert_eq!(report_24g.status, PreflightStatus::Pass);
    assert!(report_24g.format_table().contains("base"));
}

#[test]
fn test_profile_overlay_merges_nested_kv_vision_audio_fieldwise() {
    let toml_str = r#"
manifest_version = 1

[models.vlm]
kind = "vlm"
source = "registry:qwen3-vl-4b"
residency = "pinned_gpu"

[models.vlm.kv]
context_tokens = 8192
quant = "q8_0"
min_mb = 512

[models.vlm.vision]
enabled = true
max_pixels = 1048576
vram_mb = 400

[models.tts]
kind = "tts"
source = "registry:kokoro-82m"
residency = "cpu_only"

[models.tts.audio]
sample_rate = 24000
voice = "af_heart"

[roles]
planner = "vlm"
tts = "tts"

[profiles.compact]
min_vram_mb = 4096

[profiles.compact.models.vlm.kv]
context_tokens = 4096

[profiles.compact.models.vlm.vision]
max_pixels = 524288

[profiles.compact.models.tts.audio]
voice = "bf_emma"
"#;

    let manifest = Manifest::from_toml_str(toml_str).expect("manifest should parse");
    let hw = HardwareProbe {
        vram_mb: 8192,
        backend: "cuda".into(),
    };
    let resolved = manifest
        .resolve_profile(&hw, Some("compact"))
        .expect("compact profile should resolve");

    let vlm = resolved.model_spec(&ModelId::new("vlm")).unwrap();
    let kv = vlm.kv.as_ref().expect("kv should be present");
    assert_eq!(kv.context_tokens, Some(4096), "overlaid field updated");
    assert_eq!(kv.quant.as_deref(), Some("q8_0"), "unspecified kv.quant preserved");
    assert_eq!(kv.min_mb, Some(512), "unspecified kv.min_mb preserved");

    let vision = vlm.vision.as_ref().expect("vision should be present");
    assert_eq!(vision.enabled, Some(true), "unspecified vision.enabled preserved");
    assert_eq!(vision.max_pixels, Some(524288), "overlaid field updated");
    assert_eq!(vision.vram_mb, Some(400), "unspecified vision.vram_mb preserved");

    let tts = resolved.model_spec(&ModelId::new("tts")).unwrap();
    let audio = tts.audio.as_ref().expect("audio should be present");
    assert_eq!(audio.sample_rate, Some(24000), "unspecified audio.sample_rate preserved");
    assert_eq!(audio.voice.as_deref(), Some("bf_emma"), "overlaid field updated");
}

#[test]
fn test_reject_evictable_gpu_without_cpu_fallback_on_cpu() {
    let runtime_cpu = r#"
manifest_version = 1

[runtime]
backend = "cpu"

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "evictable_gpu"
cpu_fallback = false

[roles]
stt = "stt"
"#;
    assert!(
        Manifest::from_toml_str(runtime_cpu).is_err(),
        "evictable_gpu with cpu_fallback=false on runtime.backend=cpu must be rejected"
    );

    let hw_cpu_no_fallback = r#"
manifest_version = 1

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "evictable_gpu"

[roles]
stt = "stt"
"#;
    let manifest = Manifest::from_toml_str(hw_cpu_no_fallback).expect("should parse for auto backend");
    let cpu_hw = HardwareProbe {
        vram_mb: 0,
        backend: "cpu".into(),
    };
    assert!(
        manifest.resolve_profile(&cpu_hw, None).is_err(),
        "evictable_gpu with cpu_fallback=false on cpu hardware probe must be rejected"
    );

    let hw_cpu_with_fallback = r#"
manifest_version = 1

[models.stt]
kind = "stt"
source = "registry:whisper-small"
residency = "evictable_gpu"
cpu_fallback = true

[roles]
stt = "stt"
"#;
    let manifest_ok = Manifest::from_toml_str(hw_cpu_with_fallback).expect("should parse");
    assert!(
        manifest_ok.resolve_profile(&cpu_hw, None).is_ok(),
        "evictable_gpu with cpu_fallback=true on cpu hardware probe should succeed"
    );
}

#[test]
fn test_source_uri_parses_all_supported_schemes() {
    let reg = SourceUri::parse("registry:qwen3-vl-4b").expect("registry URI should parse");
    assert_eq!(
        reg,
        SourceUri::Registry {
            name: "qwen3-vl-4b".into(),
            sha256: None,
        }
    );
    assert_eq!(reg.auth_mode(), ArtifactAuthMode::None);

    let hf = SourceUri::parse("hf:Qwen/Qwen3-VL-4B-Instruct:qwen3-vl-4b-q4_k_m.gguf")
        .expect("hf URI should parse");
    assert_eq!(
        hf,
        SourceUri::HuggingFace {
            repo: "Qwen/Qwen3-VL-4B-Instruct".into(),
            file: Some("qwen3-vl-4b-q4_k_m.gguf".into()),
            sha256: None,
        }
    );
    assert_eq!(hf.auth_mode(), ArtifactAuthMode::None);

    let hf_slash = SourceUri::parse("hf://Qwen/Qwen3-VL-4B-Instruct/model.plt1")
        .expect("hf:// URI should parse");
    assert_eq!(
        hf_slash,
        SourceUri::HuggingFace {
            repo: "Qwen/Qwen3-VL-4B-Instruct".into(),
            file: Some("model.plt1".into()),
            sha256: None,
        }
    );

    let file_uri = SourceUri::parse("file:///opt/models/qwen3.plt1").expect("file URI should parse");
    assert_eq!(
        file_uri,
        SourceUri::File {
            path: "/opt/models/qwen3.plt1".into(),
            sha256: None,
        }
    );
    let bare_path = SourceUri::parse("/opt/models/qwen3.gguf").expect("bare path should parse");
    assert_eq!(
        bare_path,
        SourceUri::File {
            path: "/opt/models/qwen3.gguf".into(),
            sha256: None,
        }
    );

    let gcs = SourceUri::parse("gcs://my-gcp-bucket/grounders/qwen-4b.plt1")
        .expect("gcs:// URI should parse");
    assert_eq!(
        gcs,
        SourceUri::Gcs {
            bucket: "my-gcp-bucket".into(),
            object: "grounders/qwen-4b.plt1".into(),
            sha256: None,
        }
    );
    assert_eq!(gcs.auth_mode(), ArtifactAuthMode::GcpAdc);
    assert_eq!(
        gcs.https_endpoint().as_deref(),
        Some("https://storage.googleapis.com/my-gcp-bucket/grounders/qwen-4b.plt1")
    );

    let gs = SourceUri::parse("gs://my-gcp-bucket/grounders/qwen-4b.plt1")
        .expect("gs:// alias should parse as Gcs");
    assert_eq!(gs, gcs);

    let az = SourceUri::parse("az://myfoundryacct/models/grounders/qwen-2b.plt2")
        .expect("az:// URI should parse");
    assert_eq!(
        az,
        SourceUri::Azure {
            account: "myfoundryacct".into(),
            container: "models".into(),
            blob: "grounders/qwen-2b.plt2".into(),
            sha256: None,
        }
    );
    assert_eq!(az.auth_mode(), ArtifactAuthMode::AzureDefault);
    assert_eq!(
        az.https_endpoint().as_deref(),
        Some("https://myfoundryacct.blob.core.windows.net/models/grounders/qwen-2b.plt2")
    );

    let http = SourceUri::parse("https://cdn.example.com/models/qwen.plt1")
        .expect("https:// URI should parse");
    assert_eq!(
        http,
        SourceUri::Http {
            url: "https://cdn.example.com/models/qwen.plt1".into(),
            sha256: None,
        }
    );
    assert_eq!(http.auth_mode(), ArtifactAuthMode::None);
}

#[test]
fn test_source_uri_sha256_integrity_pin_and_verification() {
    let upper_pin = "B94D27B9934D3E08A52E52D7DA7DABFAC484EFE37A5380EE9088F7ACE2EFCDE9";
    let lower_pin = "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9";

    let gcs_pinned = SourceUri::parse(&format!(
        "gcs://my-bucket/grounder-4b.plt1#sha256={upper_pin}"
    ))
    .expect("gcs URI with #sha256 pin should parse");
    assert_eq!(gcs_pinned.sha256(), Some(lower_pin));

    let az_pinned = SourceUri::parse(&format!(
        "az://myacct/models/grounder-2b.plt2?sha256={lower_pin}"
    ))
    .expect("az URI with ?sha256 pin should parse");
    assert_eq!(az_pinned.sha256(), Some(lower_pin));

    // Malformed sha256 pins must be rejected.
    assert!(SourceUri::parse("gcs://my-bucket/obj#sha256=deadbeef").is_err());
    assert!(SourceUri::parse("az://acct/cont/blob?sha256=zzzz").is_err());
    assert!(SourceUri::parse("https://example.com/m.gguf#sha256=").is_err());

    // SHA-256 verification against "hello world".
    verify_sha256_bytes(b"hello world", lower_pin).expect("matching digest must pass");
    verify_sha256_bytes(b"hello world", upper_pin).expect("uppercase hex digest must pass");
    assert!(
        verify_sha256_bytes(b"tampered bytes", lower_pin).is_err(),
        "mismatched digest must fail"
    );
}

#[test]
fn test_source_uri_rejects_plaintext_secrets_and_malformed_uris() {
    let bad_uris = [
        "",
        "   ",
        "gcs://user:secret@my-bucket/model.plt1",
        "gcs://my-bucket/model.plt1?access_token=ya29.secret",
        "gcs://my-bucket/model.plt1?api_key=AIzaSecretKey",
        "gcs://bucket-without-object",
        "gcs://bucket-without-object/",
        "az://acct:secretkey@models/blob.plt1",
        "az://myacct/models/blob.plt1?sv=2022-11-02&sig=SECRET_SAS",
        "az://myacct/models/blob.plt1?AccountKey=SECRET",
        "az://myacct",
        "az://myacct/models",
        "az://myacct/models/",
        "https://user:password@example.com/model.gguf",
        "https://example.com/model.gguf?token=ghp_secret",
        "ftp://example.com/model.gguf",
    ];

    for uri in bad_uris {
        assert!(
            SourceUri::parse(uri).is_err(),
            "expected SourceUri::parse to reject '{uri}'"
        );
    }

    // Manifest validation must also reject embedded secrets in model sources.
    let manifest_with_secret = r#"
manifest_version = 1

[models.grounder]
kind = "vlm"
source = "az://myacct/models/grounder.plt1?sv=2022-11-02&sig=LEAKED"
residency = "pinned_gpu"

[roles]
grounder = "grounder"
"#;
    assert!(
        Manifest::from_toml_str(manifest_with_secret).is_err(),
        "manifest with embedded SAS token in source URI must be rejected"
    );

    // Clean gcs:// and az:// URIs parse as SourceUri (above), but the loader
    // cannot fetch them yet, so manifest validation rejects them up front.
    let clean_cloud_manifest = r#"
manifest_version = 1

[models.gcp_grounder]
kind = "vlm"
source = "gcs://my-gcp-bucket/grounders/qwen-4b.plt1#sha256=b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
residency = "pinned_gpu"

[models.az_grounder]
kind = "vlm"
source = "az://myfoundryacct/models/grounder-2b.plt2#sha256=b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
residency = "evictable_gpu"

[roles]
grounder = "gcp_grounder"
backup_grounder = "az_grounder"
"#;
    let err = Manifest::from_toml_str(clean_cloud_manifest)
        .expect_err("manifest with gcs:// / az:// sources must be rejected until supported")
        .to_string();
    assert!(err.contains("not supported yet"), "unexpected error: {err}");

    let https_manifest = r#"
manifest_version = 1

[models.planner]
kind = "llm"
source = "https://cdn.example.com/models/qwen.gguf"
residency = "pinned_gpu"

[roles]
planner = "planner"
"#;
    let err = Manifest::from_toml_str(https_manifest)
        .expect_err("manifest with https:// source must be rejected until supported")
        .to_string();
    assert!(err.contains("not supported yet"), "unexpected error: {err}");
}
