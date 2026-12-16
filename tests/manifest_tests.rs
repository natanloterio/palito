use palito::manager::manifest::{
    HardwareProbe, Manifest, ModelId, ModelKind, ResidencyPolicy, RoleId,
};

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
