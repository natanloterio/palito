//! Source-level Metal checks that run on every platform.

const SHADERS: &str = include_str!("../src/metal/shaders.metal");
const POSITION_ATTRIBUTES: [&str; 2] = [
    "threadgroup_position_in_grid",
    "thread_position_in_threadgroup",
];

fn attribute_type(signature: &str, attribute: &str) -> Option<String> {
    let marker = format!("[[{attribute}]]");
    let line = signature.lines().find(|line| line.contains(&marker))?;
    line.split_whitespace().next().map(str::to_owned)
}

const METAL_RS: &str = include_str!("../src/metal.rs");
const PLT1_ENTRY_POINTS: [&str; 6] = [
    "plt1_r1_enter",
    "plt1_r1_exit",
    "plt1_prep_input",
    "plt1_swiglu_prep",
    "plt1_hyb_matmul",
    "plt1_hyb_matmul_batch",
];

#[test]
fn plt1_kernels_exist_and_are_registered() {
    for name in PLT1_ENTRY_POINTS {
        assert!(
            SHADERS.contains(&format!("kernel void {name}(")),
            "missing MSL kernel {name} in src/metal/shaders.metal"
        );
        assert!(
            METAL_RS.contains(&format!("\"{name}\"")),
            "missing entry point \"{name}\" in src/metal.rs"
        );
    }
}

#[test]
fn kv_kernels_use_fp16_cache_buffers() {
    for name in ["cache_kv", "cache_kv_batch", "attention", "attention_batch"] {
        let marker = format!("kernel void {name}(");
        let (_, after) = SHADERS
            .split_once(&marker)
            .unwrap_or_else(|| panic!("missing kernel {name}"));
        let (signature, _) = after.split_once('{').unwrap();
        assert!(
            signature.contains("half *"),
            "expected {name} to use FP16 (half *) KV cache buffers, got:\n{signature}"
        );
    }
}

#[test]
fn kernel_position_attributes_share_one_type() {
    let mismatched: Vec<_> = SHADERS
        .split("kernel void ")
        .skip(1)
        .filter_map(|kernel| {
            let (signature, _) = kernel.split_once('{')?;
            let [group, thread] =
                POSITION_ATTRIBUTES.map(|attribute| attribute_type(signature, attribute));
            let name = signature.split('(').next()?;
            (group.is_some() && thread.is_some() && group != thread).then(|| name.to_owned())
        })
        .collect();
    assert!(mismatched.is_empty(), "mismatched kernels: {mismatched:?}");
}
