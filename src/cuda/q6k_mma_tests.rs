//! matvec_q6k_mma16 (tensor cores, FP16 hi + lo inputs) against the FP32
//! matvec_q6k_multi16 on the same Q6_K weights.

use super::*;

#[test]
#[ignore = "requires an sm_80+ GPU with CUDA 13"]
fn tensor_core_q6k_product_matches_the_fp32_kernel() -> Result<()> {
    let context = CudaContext::new(0).map_err(failure)?;
    let module = context
        .load_module(
            compile_ptx_with_opts(
                concat!(
                    "#define CUDA_PACKED_DECODE 1\n#define CUDA_NATIVE_HALF 1\n",
                    include_str!("kernels.cu")
                ),
                CompileOptions {
                    fmad: Some(false),
                    arch: Some("compute_80"),
                    ..Default::default()
                },
            )
            .map_err(failure)?,
        )
        .map_err(failure)?;
    let stream = context.default_stream();
    let reference = module.load_function("matvec_q6k_multi16").map_err(failure)?;
    let candidate = module.load_function("matvec_q6k_mma16").map_err(failure)?;
    // Rows not a multiple of the 256-row block; inputs not exact in FP16.
    let (width, rows) = (1024usize, 300usize);
    let t = DeviceTensor::upload(tests::packed_fixture(14, width, rows, 1), &stream)?;
    let x: Vec<f32> = (0..16 * width)
        .map(|i| ((i * 7919) % 1000) as f32 / 333.3 - 1.5 + (i % 7) as f32 * 1.3e-4)
        .collect();
    let x = stream.clone_htod(&x).map_err(failure)?;
    for tokens in [9i32, 12, 16] {
        let mut expected = stream.alloc_zeros::<f32>(16 * rows).map_err(failure)?;
        let mut actual = stream.clone_htod(&vec![12345.0f32; 16 * rows]).map_err(failure)?;
        let (width_i32, rows_i32) = (width as i32, rows as i32);
        let launch = |function: &CudaFunction, grid: u32, y: &mut CudaSlice<f32>| {
            let cfg = LaunchConfig { grid_dim: (grid, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
            let mut args = stream.launch_builder(function);
            args.arg(&t.bytes).arg(&x).arg(y).arg(&width_i32).arg(&rows_i32).arg(&tokens);
            // Shapes as the kernels document.
            unsafe { args.launch(cfg) }.map_err(failure)
        };
        launch(&reference, (rows as u32).div_ceil(8), &mut expected)?;
        launch(&candidate, (rows as u32).div_ceil(256), &mut actual)?;
        let expected = stream.clone_dtoh(&expected).map_err(failure)?;
        let actual = stream.clone_dtoh(&actual).map_err(failure)?;
        let n = tokens as usize * rows;
        let peak = expected[..n].iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let worst = expected[..n]
            .iter()
            .zip(&actual[..n])
            .map(|(e, a)| (e - a).abs())
            .fold(0.0f32, f32::max);
        // FP16-only inputs miss by ~1e-4 of the peak; hi + lo stays near FP32 rounding.
        assert!(worst <= 2e-6 * peak, "tokens {tokens}: off by {worst} of peak {peak}");
        assert!(actual[n..].iter().all(|&v| v == 12345.0), "wrote past {tokens} tokens");
    }
    Ok(())
}
