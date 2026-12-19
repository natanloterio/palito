//! `palito tune` and `palito reset`: offline 1-bit auto-tuning and Vault reset.

use crate::cli_ui;
use clap::{Args, ValueHint};
use palito::{
    Error, Result,
    autotune::{TunePolicy, reset_model, sidecar_paths, tune_model},
};
use std::path::PathBuf;

#[derive(Args)]
pub(crate) struct TuneArgs {
    /// Model to tune: a .gguf file or a downloaded model name.
    #[arg(value_name = "MODEL", value_hint = ValueHint::FilePath)]
    pub(crate) model: PathBuf,
    /// Coldest percentile of dense blocks / MoE experts to compress to 1-bit.
    #[arg(
        long,
        default_value_t = 25,
        value_parser = clap::value_parser!(u8).range(1..=90),
        value_name = "PCT"
    )]
    pub(crate) percentile: u8,
    /// Optional override for dense block compression percentile (0 disables dense tuning).
    #[arg(
        long,
        value_parser = clap::value_parser!(u8).range(0..=90),
        value_name = "PCT"
    )]
    pub(crate) dense_percentile: Option<u8>,
    /// Optional override for MoE expert compression percentile (0 disables MoE tuning).
    #[arg(
        long,
        value_parser = clap::value_parser!(u8).range(0..=90),
        value_name = "PCT"
    )]
    pub(crate) moe_percentile: Option<u8>,
    /// Minimum observed telemetry tokens required before tuning.
    #[arg(long, default_value_t = 1024, value_name = "N")]
    pub(crate) min_tokens: u64,
    /// Print the tuning report as JSON on stdout.
    #[arg(long)]
    pub(crate) json: bool,
}

#[derive(Args)]
pub(crate) struct ResetArgs {
    /// Model to reset: a .gguf file or a downloaded model name.
    #[arg(value_name = "MODEL", value_hint = ValueHint::FilePath)]
    pub(crate) model: PathBuf,
    /// Remove only the 1-bit overlay and keep recorded usage telemetry.
    #[arg(long)]
    pub(crate) keep_stats: bool,
    /// Print the reset report as JSON on stdout.
    #[arg(long)]
    pub(crate) json: bool,
}

pub(crate) fn tune(mut args: TuneArgs) -> Result<()> {
    crate::hub::commands::resolve_model(&mut args.model, false)?;
    cli_ui::check_model(&args.model)?;
    if palito::plt1::is_plt1_file(&args.model) || palito::plt1::is_plt2_file(&args.model) {
        return Err(Error::Invalid(
            "--auto-tune currently supports GGUF models on --backend cpu or --backend cuda".into(),
        ));
    }
    let policy = TunePolicy {
        bottom_percentile: args.percentile,
        dense_bottom_percentile: args.dense_percentile,
        moe_bottom_percentile: args.moe_percentile,
        min_tokens: args.min_tokens,
        ..TunePolicy::default()
    };
    policy.validate()?;
    let sidecars = sidecar_paths(&args.model)?;
    if !sidecars.stats.exists() {
        return Err(Error::Invalid(format!(
            "no auto-tune telemetry found for {}\n  hint: run the model with --auto-tune first to record usage paths",
            args.model.display()
        )));
    }
    let report = tune_model(&args.model, &policy)?;
    if args.json {
        println!("{}", serde_json::to_string(&report)?);
    } else {
        eprintln!(
            "Tuned {} ({} tokens observed): {}/{} dense blocks, {}/{} MoE experts compressed to 1-bit (~{} saved)",
            report.model_path.display(),
            report.tokens_observed,
            report.cold_dense_blocks,
            report.total_dense_blocks,
            report.cold_moe_experts,
            report.total_moe_experts,
            cli_ui::human_size(report.estimated_bytes_saved),
        );
        eprintln!("Overlay: {}", report.overlay_path.display());
    }
    Ok(())
}

pub(crate) fn reset(mut args: ResetArgs) -> Result<()> {
    crate::hub::commands::resolve_model(&mut args.model, false)?;
    cli_ui::check_model(&args.model)?;
    let report = reset_model(&args.model, args.keep_stats)?;
    if args.json {
        println!("{}", serde_json::to_string(&report)?);
    } else if !report.removed_overlay && !report.removed_stats {
        eprintln!(
            "Nothing to reset for {} (no auto-tune sidecars found).",
            report.model_path.display()
        );
    } else {
        let what = match (report.removed_overlay, report.removed_stats) {
            (true, true) => "overlay and telemetry",
            (true, false) => "overlay (telemetry kept)",
            (false, true) => "telemetry",
            (false, false) => unreachable!(),
        };
        eprintln!("Reset {} ({what}).", report.model_path.display());
    }
    Ok(())
}
