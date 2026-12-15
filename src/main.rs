#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::todo,
        clippy::unimplemented,
        clippy::unreachable,
        clippy::fn_params_excessive_bools,
        clippy::dbg_macro,
    )
)]

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use makos::app::{
    ModelRuntimeBundle, ParsedCli, run_cli_args, run_weightless_with_package, try_parse_cli_from,
};
use makos::serve::{
    ServeCliArgs, ServeCliDefaults, TextFrontend, run_serve_cli, try_parse_serve_cli_from,
};
use makos::step::DType;
use qwen4_35b_a3b_sm120::{
    KernelManifest, Qwen4Config, Qwen4ModelPackage, RuntimeOptions,
    config::{EOS_IDS, VOCAB},
    manifest::ARTIFACTS,
    state,
};

enum Command {
    Cli(ParsedCli),
    Serve(ServeCliArgs),
}

fn run() -> Result<i32, Box<dyn Error>> {
    let argv: Vec<_> = env::args_os().collect();
    let command = if argv.get(1).is_some_and(|a| a == "serve") {
        try_parse_serve_cli_from(&argv[1..]).map(Command::Serve)
    } else {
        try_parse_cli_from(&argv).map(Command::Cli)
    };
    let command = match command {
        Ok(command) => command,
        Err(code) => return Ok(code),
    };
    let runtime = RuntimeOptions::from_env()?;
    let artifacts = Path::new(env!("CARGO_MANIFEST_DIR")).join(ARTIFACTS);
    let manifest = KernelManifest::load(&artifacts)?;
    if let Command::Cli(args) = &command
        && args.is_weightless()
    {
        let package = Qwen4ModelPackage::try_new(Qwen4Config::weightless(runtime), &manifest)?;
        return Ok(run_weightless_with_package(&package, &[artifacts], args));
    }
    let dir = env::var_os("MAKOS_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/models/Qwen4-35B-A3B-FP8"));
    let config = Qwen4Config::from_hf_config(&dir.join("config.json"), runtime)?;
    let package = Qwen4ModelPackage::try_new(config, &manifest)?;
    let tokenizer_dir = if dir.join("tokenizer.json").is_file() {
        dir.clone()
    } else {
        dir.join("tokenizer-compat")
    };
    let frontend = Arc::new(TextFrontend::from_dir(&tokenizer_dir)?);
    let mut eos = frontend.eos_token_ids().clone();
    eos.extend(EOS_IDS);
    let bundle = ModelRuntimeBundle::new(Box::new(package), dir, VOCAB as usize)
        .with_artifact_roots(vec![artifacts])
        .with_eos_token_ids(eos.into_iter().collect())
        .with_layout_tag("qwen4-35b-a3b-sm120a-bf16-kv32")
        .with_batch_limits(runtime.max_batch_tokens, runtime.max_batch_seqs)
        .with_state_capacity(runtime.kv_pool_pages, runtime.per_seq_slots)
        .with_state_dtypes(BTreeMap::from([
            (state::KV.into(), DType::BF16),
            (state::SEQUENCE.into(), DType::U8),
        ]))
        .with_device(0);
    Ok(match command {
        Command::Cli(args) => run_cli_args(&bundle, frontend.as_ref(), &args),
        Command::Serve(mut args) => {
            if let Some(frames) = runtime.dram_frames
                && !argv.iter().any(|s| {
                    s == "--vericache-dram-frames"
                        || s.to_string_lossy().starts_with("--vericache-dram-frames=")
                })
            {
                args.vericache_dram_frames = frames;
            }
            let defaults = ServeCliDefaults::new("Qwen4-35B-A3B-FP8");
            run_serve_cli(bundle, frontend, &args, &defaults)
        }
    })
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => ExitCode::from(code as u8),
        Err(err) => {
            eprintln!("Qwen4 initialization failed: {err}");
            ExitCode::FAILURE
        }
    }
}
