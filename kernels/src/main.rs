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
        clippy::dbg_macro
    )
)]

mod basic;
mod common;
mod conv_history;
mod gdn;
mod gdn_wy;
mod gemv;
mod hc;
mod moe_fp8;
mod moe_group;
mod moe_mma;
mod moe_stages;
mod ple;
mod qsa;
mod topk;

use common::{Kernel, TARGET};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    env, fs,
    path::{Path, PathBuf},
    process::Command,
    thread,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const DOMAINS: [&str; 5] = ["contract", "memory", "sync", "functional", "numerics"];
const VERIFY_SOLVER: &str = "z3";
const FUSION: &str = "fusion_manifest.json";
const GROUPED: &str = "grouped_moe_manifest.json";
const QSA_VEC_SMEM: &str = "qsa_vec_smem_manifest.json";
const QSA_SCORE_WY: &str = "qsa_score_wy_manifest.json";
const LONGCTX: &str = "longctx_topk_manifest.json";
const PAD16: &str = "pad16_moe_manifest.json";
const SMALL_N: &str = "gemv_smalln_manifest.json";
const PREVIOUS: &str = "wave2c_manifest.json";
const UNIFIED: &str = "wave2d_manifest.json";

struct Options {
    out: PathBuf,
    filter: Option<String>,
    manifest_out: String,
    verify_only: bool,
    cli: PathBuf,
}

impl Options {
    fn parse() -> Result<Self> {
        let mut args = env::args().skip(1);
        if args.next().as_deref() != Some("build") {
            return Err("usage: qwen4-vk-kernels build [--out <dir>] [--manifest-out <basename.json>] [--filter <name>] [--verify-only]".into());
        }
        let mut out = PathBuf::from("out_sm_120a");
        let mut filter = None;
        let mut manifest_out = None;
        let mut verify_only = false;
        while let Some(arg) = args.next() {
            match arg.as_str() {
                "--out" => out = args.next().ok_or("missing --out path")?.into(),
                "--filter" => filter = Some(args.next().ok_or("missing --filter name")?),
                "--manifest-out" => {
                    manifest_out = Some(args.next().ok_or("missing --manifest-out filename")?)
                }
                "--verify-only" => verify_only = true,
                _ => return Err(format!("unknown argument {arg}").into()),
            }
        }
        let manifest_out =
            manifest_out.unwrap_or_else(|| inventory(filter.as_deref().unwrap_or_default()).into());
        if !manifest_out.ends_with("manifest.json") || manifest_out.contains('/') {
            return Err("--manifest-out must be a basename ending in manifest.json".into());
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR"));
        let cli = env::var_os("VERIKERNEL")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("target/release/verikernel"));
        let cli = cli.canonicalize().map_err(|e| {
            format!(
                "{}: {e}; build verikernel-cli first or set VERIKERNEL",
                cli.display()
            )
        })?;
        Ok(Self {
            out,
            filter,
            manifest_out,
            verify_only,
            cli,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    target_sm: String,
    kernels: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
struct Record {
    op_name: String,
    variant: String,
    symbol: String,
    cubin: String,
    cubin_sha256: String,
    vkcert: String,
    vkcert_sha256: String,
    candidate: String,
    params: Vec<String>,
    grid: [String; 3],
    block: [u32; 3],
    regs: u64,
    spills: u64,
}

fn write_json(path: &Path, doc: &impl Serialize) -> Result<()> {
    let mut bytes = serde_json::to_vec_pretty(doc)?;
    bytes.push(b'\n');
    fs::write(path, bytes)?;
    Ok(())
}

fn sha256(path: &Path) -> Result<String> {
    let result = Command::new("sha256sum").arg(path).output()?;
    if !result.status.success() {
        return Err(format!("cannot hash {}", path.display()).into());
    }
    let text = std::str::from_utf8(&result.stdout)?;
    let hash = text
        .split_whitespace()
        .next()
        .ok_or("missing sha256sum digest")?;
    if hash.len() != 64 || !hash.bytes().all(|c| c.is_ascii_hexdigit()) {
        return Err("invalid sha256sum digest".into());
    }
    Ok(hash.into())
}

fn check_verdict(report: &Value, symbol: &str, solver: &str) -> Result<()> {
    if report["verdict"] != "PASS"
        || report["solver"] != solver
        || report["entry"] != symbol
        || DOMAINS.iter().any(|d| report["domains"][*d] != "pass")
        || report["failures"].as_array().is_none_or(|v| !v.is_empty())
    {
        return Err(format!("{symbol}: {report}").into());
    }
    Ok(())
}

fn build_one(k: &Kernel, options: &Options, stage: &Path) -> Result<Option<Record>> {
    let symbol = &k.launch.entry;
    let ptx = format!("{symbol}.ptx");
    let spec = format!("{symbol}.spec.json");
    let launch = format!("{symbol}.launch.json");
    let cubin = format!("{symbol}.cubin");
    let vkcert = format!("{cubin}.vkcert.json");
    let candidate = format!("{symbol}.candidate.json");
    fs::write(stage.join(&ptx), &k.ptx)?;
    if let Some(request) = &k.fusion {
        let file = format!("{symbol}.fusion.json");
        write_json(&stage.join(&file), request)?;
        let output = Command::new(&options.cli)
            .current_dir(stage)
            .args([
                "fuse-spec",
                "--request",
                &file,
                "--out-spec",
                &spec,
                "--json",
            ])
            .output()?;
        if !output.status.success() {
            return Err(format!(
                "fusion failed: {}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            )
            .into());
        }
    } else {
        write_json(&stage.join(&spec), &k.spec)?;
    }
    write_json(&stage.join(&launch), &k.launch)?;
    let mut command = Command::new(&options.cli);
    command.current_dir(stage);
    let solver = if options.verify_only {
        command.args([
            "verify",
            "--solver",
            VERIFY_SOLVER,
            "--require",
            &DOMAINS.join(","),
        ]);
        VERIFY_SOLVER
    } else {
        command.args([
            "compile",
            "--op",
            &k.spec.op_name,
            "--module-name",
            symbol,
            "--out-cubin",
            &cubin,
            "--out-candidate",
            &candidate,
        ]);
        // Native compile has no solver option and issues dual-solver certificates.
        "dual"
    };
    let result = command
        .args([
            "--ptx",
            &ptx,
            "--spec",
            &spec,
            "--launch",
            &launch,
            "--timeout-ms",
            "30000",
            "--json",
        ])
        .output()?;
    if !result.status.success() {
        return Err(format!(
            "{symbol} {}: {}{}",
            result.status,
            String::from_utf8_lossy(&result.stdout),
            String::from_utf8_lossy(&result.stderr)
        )
        .into());
    }
    let report: Value = serde_json::from_slice(&result.stdout)?;
    check_verdict(&report, symbol, solver)?;
    let ms = report["duration_ms"]
        .as_u64()
        .ok_or("missing duration_ms")?;
    if options.verify_only {
        println!("PASS {symbol} verify={ms}ms");
        return Ok(None);
    }
    let build = &report["cubin"];
    let regs = build["registers"]
        .as_u64()
        .ok_or("missing register count")?;
    let spills = build["spill_bytes"].as_u64().ok_or("missing spill count")?;
    if build["arch"] != TARGET
        || build["entry"] != *symbol
        || !(1..=255).contains(&regs)
        || regs * u64::from(k.launch.block[0]) > 65536
        || spills != 0
    {
        return Err(format!("{symbol} invalid resource report: {build}").into());
    }
    let cert: Value = serde_json::from_slice(&fs::read(stage.join(&vkcert))?)?;
    let cubin_sha256 = sha256(&stage.join(&cubin))?;
    let cand: Value = serde_json::from_slice(&fs::read(stage.join(&candidate))?)?;
    if cert["format_version"] != 1
        || cert["multicast_verified"] != false
        || cert["solver"] != "dual"
        || cert["entry"] != *symbol
        || cert["target_sm"] != TARGET
        || cert["cubin_sha256"] != cubin_sha256
        || build["sha256"] != cubin_sha256
        || cand["modules"][0]["sha256"] != cubin_sha256
        || cand["modules"][0]["source"] != cubin
        || cand["modules"][0]["target_sm"] != TARGET
        || cand["launches"][0]["action"]["Kernel"]["entry"] != *symbol
        || cand["op"] != k.spec.op_name
        || cert["ptx_sha256"] != sha256(&stage.join(ptx))?
        || cert["launch_sha256"] != sha256(&stage.join(launch))?
        || cert["spec_sha256"] != sha256(&stage.join(spec))?
    {
        return Err(format!("{symbol}: artifact hash, ABI or target mismatch").into());
    }
    fs::copy(
        stage.join(&candidate),
        stage.join(format!("{symbol}.cand.json")),
    )?;
    let vkcert_sha256 = sha256(&stage.join(&vkcert))?;
    let params = k
        .spec
        .params
        .iter()
        .map(|p| {
            p["name"]
                .as_str()
                .map(String::from)
                .ok_or("missing parameter name")
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    println!("PASS {symbol} regs={regs} spills={spills} compile={ms}ms");
    Ok(Some(Record {
        op_name: k.spec.op_name.clone(),
        variant: k.variant.into(),
        symbol: symbol.clone(),
        cubin,
        cubin_sha256,
        vkcert,
        vkcert_sha256,
        candidate,
        params,
        grid: k.launch.grid.clone(),
        block: k.launch.block,
        regs,
        spills,
    }))
}

fn kernels() -> Vec<Kernel> {
    let mut kernels = basic::kernels();
    kernels.extend(moe_stages::kernels());
    kernels.extend(moe_fp8::kernels());
    kernels.extend(moe_group::kernels());
    kernels.extend(moe_mma::kernels());
    kernels.extend(ple::kernels());
    kernels.extend(hc::kernels());
    kernels.extend(gemv::kernels());
    kernels.extend(gdn::kernels());
    kernels.extend(gdn_wy::kernels());
    kernels.extend(qsa::kernels());
    kernels.extend(topk::kernels());
    kernels.extend(topk::longctx_kernels());
    kernels.extend([topk::score(true), gdn_wy::pack(true)]);
    kernels
}

fn build(options: &Options, stage: &Path, kernels: &[Kernel]) -> Result<()> {
    let workers = thread::available_parallelism()?.get().min(kernels.len());
    let results = thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|id| {
                scope.spawn(move || {
                    kernels
                        .iter()
                        .skip(id)
                        .step_by(workers)
                        .map(|k| build_one(k, options, stage))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|h| h.join().map_err(|_| "kernel worker panicked"))
            .collect::<std::result::Result<Vec<_>, _>>()
    })?;
    let mut records = vec![];
    let mut errors = 0;
    for result in results.into_iter().flatten() {
        match result {
            Ok(Some(record)) => records.push(record),
            Ok(None) => (),
            Err(e) => {
                eprintln!("{e}");
                errors += 1;
            }
        }
    }
    if errors != 0 {
        return Err(format!("{errors} of {} kernels failed", kernels.len()).into());
    }
    if options.verify_only {
        return Ok(());
    }
    let manifest_path = options.out.join(&options.manifest_out);
    if options.filter.is_some() && manifest_path.exists() {
        let prior: Manifest = serde_json::from_slice(&fs::read(&manifest_path)?)?;
        if prior.target_sm != TARGET {
            return Err("existing manifest target mismatch".into());
        }
        for old in prior.kernels {
            if !records.iter().any(|r| r.symbol == old.symbol) {
                records.push(old);
            }
        }
    }
    records.sort_by(|a, b| a.symbol.cmp(&b.symbol));
    if records
        .windows(2)
        .any(|pair| pair[0].symbol == pair[1].symbol)
    {
        return Err("duplicate kernel symbol".into());
    }
    // Publish only after the entire selection has passed. The manifest is the commit point.
    for entry in fs::read_dir(stage)? {
        let file = entry?;
        fs::rename(file.path(), options.out.join(file.file_name()))?;
    }
    let tmp = stage.join("manifest.json");
    write_json(
        &tmp,
        &Manifest {
            target_sm: TARGET.into(),
            kernels: records,
        },
    )?;
    fs::rename(tmp, manifest_path)?;
    Ok(())
}

fn inventory(name: &str) -> &'static str {
    match name.strip_prefix("vk_").unwrap_or(name) {
        "gdn_recurrent_decode_direct"
        | "gdn_conv_decode_direct"
        | "fused_gdn_silu_qk_norm"
        | "fused_hc_add_norm"
        | "fused_moe_merge_hc_add"
        | "hc_norm_v4" => FUSION,
        "moe_pad_experts_16" => PAD16,
        "qsa_index_score_fast"
        | "gdn_wy_pack_chunk_fast"
        | "gdn_wy_project_mma"
        | "gdn_wy_update_mma"
        | "gdn_wy_gram_mma"
        | "gdn_wy_transform_mma"
        | "gdn_wy_inverse_product"
        | "gdn_wy_inverse"
        | "gdn_wy_gather_out"
        | "gdn_wy_matrix_load"
        | "gdn_wy_matrix_commit" => QSA_SCORE_WY,
        op if op.starts_with("decode_gemv_bf16_") && op.ends_with("_1r") => SMALL_N,
        op if op.starts_with("moe_group_") => GROUPED,
        "moe_pack_e4m3"
        | "moe_unpack_bf16"
        | "moe_fp8_quant_act_e4m3"
        | "moe_fp8_grouped_gate_up_mma"
        | "moe_fp8_grouped_down_mma" => GROUPED,
        "ple_ngram_gather" | "ple_conv_load" | "ple_conv_window" | "ple_conv_commit"
        | "moe_gate_up" | "moe_down" | "rope_trig_eval" => PREVIOUS,
        "hc_silu_inject"
        | "hc_silu_inject_prefill"
        | "fused_hc_add_norm_prefill"
        | "gdn_conv_prefill_vec"
        | "gdn_conv_prefill_direct"
        | "fused_gdn_silu_qk_norm_prefill"
        | "hc_mix_prefill"
        | "moe_fp8_gate_up"
        | "moe_fp8_down"
        | "moe_fp8_gate_up_decode"
        | "moe_fp8_down_decode"
        | "ple_gate_bf16"
        | "ple_silu_add_bf16"
        | "gdn_output_bf16"
        | "qsa_attention_pack"
        | "qsa_attention_split"
        | "qsa_attention_reduce_gate"
        | "qsa_attention_gate_bf16" => "manifest.json",
        op if op.starts_with("qsa_attn_score_gather_") => "manifest.json",
        op if op.starts_with("gdn_wy_") || op == "gdn_log_gates" => UNIFIED,
        "gather_tail_masked"
        | "logits_argmax_parallel"
        | "moe_route"
        | "qsa_index_score"
        | "qsa_topk_select" => "wave2b_manifest.json",
        op if op.starts_with("qsa_topk_select_") => "wave2b_manifest.json",
        "qsa_topk_tile_4096" => LONGCTX,
        op if op.starts_with("qsa_topk_merge_") || op.starts_with("qsa_topk_gather_") => LONGCTX,
        op if op.starts_with("gdn_") || op.starts_with("qsa_") => "wave2a_manifest.json",
        _ => "wave1_manifest.json",
    }
}

fn included(name: &str, op: &str) -> bool {
    if name == SMALL_N {
        return inventory(op) == SMALL_N || matches!(op, "hc_add" | "hc_mix");
    }
    match inventory(op) {
        GROUPED => return matches!(name, GROUPED | PAD16 | "manifest.json"),
        LONGCTX => return name == LONGCTX,
        FUSION | PAD16 | QSA_SCORE_WY => return name == "manifest.json" || name == inventory(op),
        _ => (),
    }
    if inventory(op) == SMALL_N && name != "manifest.json" {
        return false;
    }
    match name {
        QSA_VEC_SMEM => matches!(
            op,
            "qsa_attention" | "qsa_attention_split" | "qsa_attention_reduce_gate"
        ),
        PREVIOUS => !matches!(inventory(op), UNIFIED | "manifest.json"),
        UNIFIED => inventory(op) != "manifest.json",
        "manifest.json" => !matches!(
            op,
            "add_sigmoid_gated"
                | "decode_gemv_bf16_k256_1r"
                | "decode_gemv_bf16_k512_1r"
                | "decode_gemv_bf16_k4096_1r"
                | "decode_gemv_bf16_k8192"
                | "embed_lookup"
                | "expand_4stream"
                | "fused_gated_shared_hc_combine"
                | "gather_tail_rows"
                | "hc_add"
                | "hc_norm"
                | "gdn_output"
                | "ple_gate"
                | "ple_silu_add"
                | "qsa_attention_gate"
                | "gdn_conv_decode"
                | "gdn_conv_silu"
                | "gdn_qk_norm"
                | "gdn_recurrent_decode"
                | "gdn_output_prefill"
                | "gdn_recurrent_prefill"
                | "gdn_wy_pack_chunk"
                | "gdn_wy_gram"
                | "gdn_wy_transform"
                | "gdn_wy_scale_tril"
                | "gdn_wy_tril_inv64_product"
                | "gdn_wy_tril_inv64"
                | "gdn_wy_unpack_out"
                | "gdn_wy_vnew"
                | "gdn_wy_out"
                | "gdn_matrix_commit"
                | "gdn_wy_state_update"
                | "qsa_index_score"
                | "logits_argmax"
                | "moe_down"
                | "moe_gate_up"
                | "moe_fp8_gate_up"
                | "moe_fp8_down"
                | "moe_fp8_reduce_topk_bf16"
                | "ple_conv_window"
                | "ple_dilated_conv"
                | "rmsnorm_1pw_2048"
                | "rmsnorm_1pw_256"
                | "rmsnorm_1pw_8192"
        ),
        _ => inventory(op) == name,
    }
}

fn main() -> Result<()> {
    let options = Options::parse()?;
    let mut kernels = kernels();
    match options.manifest_out.as_str() {
        "manifest.json" | PREVIOUS | UNIFIED
            if options.filter.is_some() && !options.verify_only =>
        {
            return Err("unified manifests require a full build; use a separate manifest for filtered builds".into());
        }
        name @ (GROUPED | PAD16 | FUSION | LONGCTX | SMALL_N | PREVIOUS | UNIFIED
        | "manifest.json" | QSA_VEC_SMEM | QSA_SCORE_WY) => {
            kernels.retain(|k| included(name, &k.spec.op_name))
        }
        "candidates_manifest.json" => kernels.retain(|k| k.variant != "reference"),
        name @ ("wave1_manifest.json" | "wave2a_manifest.json" | "wave2b_manifest.json") => {
            kernels.retain(|k| inventory(&k.spec.op_name) == name)
        }
        _ => (),
    }
    if let Some(name) = &options.filter {
        kernels.retain(|k| k.launch.entry == *name || k.spec.op_name == *name);
    }
    if kernels.is_empty() {
        return Err("no matching kernel".into());
    }
    fs::create_dir_all(&options.out)?;
    let stage = options.out.join(format!(".build-{}", std::process::id()));
    fs::create_dir(&stage)?;
    let result = build(&options, &stage, &kernels);
    fs::remove_dir_all(stage)?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn deterministic_unique_sm120a_entries() {
        let mut names = BTreeSet::new();
        for (a, b) in kernels().into_iter().zip(kernels()) {
            assert!(names.insert(a.launch.entry.clone()));
            assert_eq!(a.launch.entry, format!("vk_{}", a.spec.op_name));
            assert_eq!(a.ptx, b.ptx);
            assert_eq!(
                serde_json::to_value(&a.spec).unwrap(),
                serde_json::to_value(&b.spec).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&a.launch).unwrap(),
                serde_json::to_value(&b.launch).unwrap()
            );
            assert!(a.ptx.contains(".target sm_120a\n"));
            assert!(a.ptx.contains(&format!(".entry {}(", a.launch.entry)));
            assert!(a.spec.params.iter().all(|p| p["name"].is_string()));
            if a.variant == "reference" {
                assert!(matches!(
                    a.spec.op_name.as_str(),
                    "embed"
                        | "hc_norm"
                        | "hc_silu"
                        | "hc_add"
                        | "ple_gate"
                        | "swiglu"
                        | "moe_merge"
                        | "logits_argmax"
                ));
                assert_eq!(a.launch.block, [256, 1, 1]);
                assert_eq!(a.launch.grid[1..], ["1", "1"]);
            }
        }
    }

    #[test]
    fn sigmoid_and_fused_bf16_rounding_are_preserved() {
        let fused = hc::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "fused_gated_shared_hc_combine")
            .unwrap();
        let request = fused.fusion.unwrap();
        assert_eq!(request["cast_elision"], "preserve");
        assert_eq!(request["stages"][0]["spec"]["op_name"], "add_sigmoid_gated");
        assert_eq!(request["stages"][1]["spec"]["op_name"], "hc_add");
        let (first, second) = fused.ptx.split_once("cvt.rn.bf16x2.f32").unwrap();
        for stage in [first, second] {
            for opcode in [
                "fma.rm.f32",
                "ex2.approx.ftz.f32",
                "rcp.rn.f32",
                "fma.rn.f32",
            ] {
                assert!(stage.contains(opcode), "missing {opcode}");
            }
        }
    }

    #[test]
    fn block128_quantization_rounds_each_pair_to_e4m3() {
        let op = moe_stages::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "moe_fp8_quant_act_bf16")
            .unwrap();
        assert_eq!(op.launch.grid, ["tokens", "16", "1"]);
        assert_eq!(op.launch.block, [32, 1, 1]);
        assert_eq!(op.ptx.matches("cvt.rn.satfinite.e4m3x2.f32").count(), 2);
        assert_eq!(op.ptx.matches("cvt.rn.f16x2.e4m3x2").count(), 2);
        assert_eq!(op.ptx.matches("shfl.sync.bfly.b32").count(), 5);
    }

    #[test]
    fn dynamic_expert_scales_are_applied_per_block() {
        let kernels = moe_fp8::kernels();
        for (name, shape, projections) in [
            ("moe_fp8_gate_up", json!(["tokens", "16"]), 2),
            ("moe_fp8_down", json!(["tokens", "8", "4"]), 1),
        ] {
            let kernel = kernels.iter().find(|k| k.spec.op_name == name).unwrap();
            assert_eq!(kernel.spec.params[2]["shape"], shape);
            assert_eq!(
                kernel.ptx.matches("ld.global.v4.b32").count(),
                projections + 2
            );
            assert_eq!(kernel.ptx.matches("ld.global.f32").count(), projections + 1);
            assert_eq!(
                kernel
                    .spec
                    .math
                    .iter()
                    .filter(|m| m["inputs"][1] == "activation_scales")
                    .count(),
                projections
            );
        }
    }

    #[test]
    fn moe_projections_share_activation_loads_and_keep_bf16_boundaries() {
        let ops = moe_fp8::kernels();
        for (name, tiles, projections) in [("moe_gate_up", "16", 2), ("moe_down", "64", 1)] {
            let k = ops.iter().find(|k| k.spec.op_name == name).unwrap();
            assert_eq!(k.launch.grid, ["tokens", "8", tiles]);
            assert_eq!(k.launch.block, [32, 1, 1]);
            assert_eq!(k.ptx.matches("ld.global.v4.b32").count(), projections + 2);
            assert_eq!(
                k.ptx.matches("cvt.rn.f16x2.e4m3x2").count(),
                projections * 8
            );
            assert_eq!(k.ptx.matches("ld.global.f32").count(), projections);
            assert_eq!(
                k.spec.params[1]["value_range"],
                json!({"min":0., "max":255.})
            );
        }
        let fused = ops
            .iter()
            .find(|k| k.spec.op_name == "moe_gate_up")
            .unwrap();
        for (rounded, projection) in [("g", "gate_rows"), ("u", "up_rows")] {
            assert!(
                fused
                    .spec
                    .math
                    .contains(&common::pw(rounded, "cast_bf16", &[projection]))
            );
        }
        let (dots, sigmoid) = fused.ptx.split_once("fma.rm.f32").unwrap();
        assert_eq!(dots.matches("cvt.rn.bf16x2.f32").count(), 2);
        assert!(sigmoid.contains("ex2.approx.ftz.f32"));
        assert!(sigmoid.contains("rcp.rn.f32"));
        assert!(fused.spec.math.ends_with(&[
            common::pw("activated", "silu", &["g"]),
            common::pw("product", "mul", &["activated", "u"]),
            common::pw("act", "cast_bf16", &["product"]),
        ]));
    }

    #[test]
    fn ple_ngram_gather_uses_wide_offsets_and_four_bytes_per_lane() {
        let k = ple::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "ple_ngram_gather")
            .unwrap();
        assert_eq!(k.spec.params[0]["shape"], json!(["160003584", "128"]));
        assert_eq!(
            k.spec.params[1]["value_range"],
            json!({"min":0.,"max":160003583.})
        );
        assert_eq!(k.launch.grid, ["tokens", "16", "1"]);
        assert_eq!(k.launch.block, [32, 1, 1]);
        assert!(
            k.ptx
                .lines()
                .any(|s| s.contains("mul.wide.u32") && s.ends_with(", 128;"))
        );
        for opcode in [
            "ld.global.u32",
            "cvt.rn.f16x2.e4m3x2",
            "cvt.rn.bf16x2.f32",
            "st.global.b32",
        ] {
            assert_eq!(k.ptx.matches(opcode).count(), 2);
        }
    }

    #[test]
    fn rope_heads_use_the_evaluated_trig_row_without_an_index_table() {
        let ops = qsa::kernels();
        let eval = ops
            .iter()
            .find(|k| k.spec.op_name == "rope_trig_eval")
            .unwrap();
        assert_eq!(
            eval.spec.params[0]["value_range"],
            json!({"min":-6.3,"max":6.3})
        );
        assert_eq!(eval.spec.params[1]["shape"], json!(["tokens", "64"]));
        assert_eq!(eval.spec.math[2]["inputs"], json!(["cos", "sin"]));
        for head in ["q", "k", "iq", "ik"] {
            let k = ops
                .iter()
                .find(|k| k.spec.op_name == format!("qsa_{head}_rope"))
                .unwrap();
            assert_eq!(k.spec.params.len(), 5);
            assert_eq!(k.spec.params[2]["name"], "trig");
            assert_eq!(k.spec.params[2]["shape"], eval.spec.params[1]["shape"]);
            assert_eq!(k.spec.params[3]["name"], head);
        }
    }

    #[test]
    fn verdict_requires_the_requested_solver_and_every_domain() {
        let valid = json!({"verdict":"PASS","entry":"vk_test","solver":"z3","failures":[],"domains":{"contract":"pass","memory":"pass","sync":"pass","functional":"pass","numerics":"pass"}});
        check_verdict(&valid, "vk_test", VERIFY_SOLVER).unwrap();
        assert!(check_verdict(&valid, "vk_test", "dual").is_err());
        for name in DOMAINS {
            let mut report = valid.clone();
            report["domains"][name] = json!("inconclusive");
            assert!(check_verdict(&report, "vk_test", VERIFY_SOLVER).is_err());
        }
        let mut report = valid;
        report["solver"] = json!("dual");
        assert!(check_verdict(&report, "vk_test", VERIFY_SOLVER).is_err());
        check_verdict(&report, "vk_test", "dual").unwrap();
    }

    #[test]
    fn gdn_recurrent_projects_the_decayed_state_and_preserves_null_slots() {
        for k in gdn::kernels().into_iter().chain(ple::kernels()) {
            let math = &k.spec.math;
            for node in math
                .iter()
                .filter(|node| node["op"] == "scatter" && node["out"] != "y")
            {
                let buffer = k
                    .spec
                    .params
                    .iter()
                    .find(|p| p["name"] == node["base"])
                    .unwrap();
                let indices = k
                    .spec
                    .params
                    .iter()
                    .find(|p| p["name"] == node["indices"])
                    .unwrap();
                assert_eq!(buffer["null_slot_protected"], true);
                assert_eq!(
                    indices["elem_invariant"],
                    json!({"kind":"unique_except","value":0})
                );
                assert_eq!(node["null_index"], 0);
            }
            if k.spec.op_name.starts_with("gdn_recurrent_") {
                let direct = k.spec.op_name == "gdn_recurrent_decode_direct";
                assert_eq!(k.launch.block, [if direct { 32 } else { 128 }, 1, 1]);
                assert_eq!(
                    k.launch.grid,
                    ["32", "tokens", if direct { "4" } else { "1" }]
                );
                for (out, inputs) in [
                    ("d", ["pos", "coeff"]),
                    ("products", ["k", "decayed"]),
                    ("next", ["decayed", "update"]),
                    ("oprod", ["query", "next"]),
                    ("o", ["valid", "checked_row"]),
                ] {
                    let node = math.iter().find(|node| node["out"] == out).unwrap();
                    assert_eq!(node["inputs"], json!(inputs));
                }
            }
        }
    }

    #[test]
    fn gdn_conv_prefill_vec_preserves_guarded_taps_and_channel_order() {
        let ops = gdn::kernels();
        let kernel = |name: &str| ops.iter().find(|k| k.spec.op_name == name).unwrap();
        let scalar = kernel("gdn_conv_prefill");
        let vector = kernel("gdn_conv_prefill_vec");
        assert_eq!(vector.launch.grid, ["tokens", "4", "1"]);
        assert_eq!(vector.launch.block, [256, 1, 1]);
        assert_eq!(vector.spec.dims, scalar.spec.dims);
        let mut params = scalar.spec.params.clone();
        params[1]["shape"] = json!(["4096", "8"]);
        assert_eq!(vector.spec.params, params);
        let mut math = scalar.spec.math.clone();
        let transpose = math.iter_mut().find(|op| op["op"] == "transpose").unwrap();
        transpose["input"] = json!("channels");
        math.insert(0, common::reshape("channels", "weight", &["8192", "4"]));
        assert_eq!(vector.spec.math, math);
        assert_eq!(vector.ptx.matches("ld.global.u32").count(), 4);
        assert_eq!(vector.ptx.matches("setp.lt.u32").count(), 4);
        assert_eq!(vector.ptx.matches("ld.global.v4.b32").count(), 8);
        assert_eq!(vector.ptx.matches("st.global.v4.f32").count(), 2);
        assert_eq!(vector.ptx.matches("fma.rn.f32").count(), 32);
        assert!(!vector.ptx.contains("ld.global.b16"));
    }

    #[test]
    fn decode_fusions_reuse_rounded_values_and_vectorize_complete_rows() {
        let ops = kernels();
        let kernel = |name: &str| ops.iter().find(|k| k.spec.op_name == name).unwrap();
        let add = kernel("fused_hc_add_norm");
        assert!(
            add.spec
                .math
                .contains(&common::pw("rounded", "cast_bf16", &["next"]))
        );
        assert!(
            add.spec
                .math
                .iter()
                .any(|node| node["kind"] == "mean_sq" && node["input"] == "rounded")
        );
        assert_eq!(add.ptx.matches("cvt.rn.bf16x2.f32").count(), 8);
        let merge = kernel("fused_moe_merge_hc_add");
        let request = merge.fusion.as_ref().unwrap();
        assert_eq!(request["cast_elision"], "preserve");
        assert_eq!(request["stages"][0]["spec"]["op_name"], "moe_merge");
        assert_eq!(request["stages"][1]["spec"]["op_name"], "hc_add");
        assert_eq!(merge.ptx.matches("cvt.rn.bf16x2.f32").count(), 2);
        let qk = kernel("fused_gdn_silu_qk_norm");
        assert!(
            qk.spec
                .math
                .contains(&common::slice("x", "rounded", 1, 0, 32))
        );
        assert!(
            qk.spec
                .math
                .contains(&common::reshape("qkv", "rounded", &["tokens", "8192"]))
        );
        assert!(!qk.ptx.contains("ld.global.b16"));
        let norm = kernel("hc_norm_v4");
        assert_eq!(norm.ptx.matches("ld.global.v4.b32").count(), 2);
        assert_eq!(norm.ptx.matches("st.global.v4.b32").count(), 1);
    }

    #[test]
    fn strided_views_stop_at_the_last_plane_not_the_next_frame() {
        let generated = kernels();
        for (op, param, row, plane) in [
            ("gdn_conv_load", "history", 8192, 49_152),
            ("gdn_conv_commit", "history", 8192, 49_152),
            ("gdn_conv_decode_direct", "history", 8192, 49_152),
            ("ple_conv_load", "history", 8192, 147_456),
            ("ple_conv_commit", "history", 8192, 147_456),
            ("gdn_matrix_load", "state", 8192, 2_097_152),
            ("gdn_matrix_commit", "state", 8192, 2_097_152),
            ("gdn_wy_matrix_load", "state", 8192, 2_097_152),
            ("gdn_wy_matrix_commit", "state", 8192, 2_097_152),
            ("gdn_recurrent_decode_direct", "matrix", 65536, 2_097_152),
            ("qsa_index_decode", "tail", 512, 512),
            ("qsa_index_prefill", "tail", 512, 512),
            ("qsa_index_commit", "tail", 512, 512),
            ("qsa_kv_scatter", "kv", 1024, 65_536),
            ("qsa_ik_scatter", "plane", 256, 2048),
            ("qsa_index_score", "plane", 256, 2048),
            ("qsa_index_score_fast", "plane", 256, 2048),
            ("qsa_attention", "k", 4096, 32_768),
            ("qsa_attention", "v", 4096, 32_768),
            ("qsa_attention_split", "k", 4096, 32_768),
            ("qsa_attention_split", "v", 4096, 32_768),
        ] {
            let k = generated.iter().find(|k| k.spec.op_name == op).unwrap();
            let p = k.spec.params.iter().find(|p| p["name"] == param).unwrap();
            let shape = p["shape"].as_array().unwrap();
            let bytes = if p["dtype"] == "bf16" { 2 } else { 4 };
            let elements = shape[1..]
                .iter()
                .map(|n| n.as_str().unwrap().parse::<u32>().unwrap())
                .product::<u32>();
            assert_eq!(elements * bytes, row, "{op} {param}");
            let (dim, stride, min, max) = if matches!(param, "kv" | "plane" | "k" | "v") {
                ("kv_pages_m1", 675_840, 0, 262_143)
            } else {
                ("seq_slots_m1", 64_552_960, 1, 255)
            };
            assert_eq!(k.spec.dims[dim], json!({"min":min, "max":max}));
            assert_eq!(
                shape[0],
                format!("{} * {dim} + {}", stride / row, plane / row),
                "{op} {param}"
            );
        }
    }

    #[test]
    fn packed_projection_consumers_read_the_expected_bf16_columns() {
        let ops = kernels();
        for (name, width, ranges) in [
            ("gdn_conv_decode_direct", 12352, &[(0, 8192)][..]),
            ("gdn_gates", 12352, &[(12288, 12320), (12320, 12352)]),
            ("gdn_log_gates", 12352, &[(12288, 12320), (12320, 12352)]),
            ("gdn_conv_prefill_direct", 12352, &[(0, 8192)]),
            ("gdn_conv_commit", 12352, &[(0, 8192)]),
            ("gdn_output_bf16", 12352, &[(8192, 12288)]),
            ("qsa_q_rope", 9856, &[(0, 8192)]),
            ("qsa_k_rope", 9856, &[(8192, 8704)]),
            ("qsa_kv_scatter", 9856, &[(8704, 9216)]),
            ("qsa_iq_rope", 9856, &[(9216, 9728)]),
            ("qsa_index_decode", 9856, &[(9728, 9856)]),
            ("qsa_index_prefill", 9856, &[(9728, 9856)]),
            ("qsa_attention_gate_bf16", 9856, &[(0, 8192)]),
            ("qsa_attention_reduce_gate", 9856, &[(0, 8192)]),
            ("swiglu", 1280, &[(0, 512), (512, 1024)]),
            ("moe_route", 1280, &[(1024, 1280)]),
            ("hc_silu_inject", 260, &[(0, 256), (256, 260)]),
            ("hc_silu_inject_prefill", 260, &[(0, 256), (256, 260)]),
        ] {
            let k = ops.iter().find(|k| k.spec.op_name == name).unwrap();
            let p = k
                .spec
                .params
                .iter()
                .find(|p| p["name"] == "projected")
                .unwrap();
            let rows = if name == "qsa_index_prefill" {
                "max_rows"
            } else {
                "tokens"
            };
            assert_eq!(p["shape"], json!([rows, width.to_string()]), "{name}");
            let actual: Vec<_> = k
                .spec
                .math
                .iter()
                .filter(|m| m["input"] == "projected")
                .map(|m| {
                    assert_eq!(m["op"], "slice");
                    assert_eq!(m["axis"], 1);
                    let col = |key: &str| m[key].as_str().unwrap().parse::<u32>().unwrap();
                    (col("start"), col("end"))
                })
                .collect();
            assert_eq!(actual, ranges, "{name}");
        }
    }

    #[test]
    fn direct_recurrence_splits_columns_and_loads_one_head_id_before_both_passes() {
        let k = gdn::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "gdn_recurrent_decode_direct")
            .unwrap();
        let ids = k
            .spec
            .params
            .iter()
            .find(|p| p["name"] == "destinations")
            .unwrap();
        assert_eq!(ids["shape"], json!(["tokens", "32"]));
        assert_eq!(ids["value_range"]["max"], f64::from(255 * 985 + 31));
        let (setup, loops) = k.ptx.split_once("L_LOOP_").unwrap();
        // One destination ID and one reset position, plus a single V column.
        assert!(setup.contains("%ctaid.z"));
        assert_eq!(setup.matches("ld.global.u32").count(), 2);
        assert_eq!(setup.matches("ld.global.b16").count(), 1);
        assert!(!loops.contains("ld.global.u32"));
        assert_eq!(loops.matches("ld.global.v4.f32").count(), 12);
        assert_eq!(loops.matches("ld.global.f32").count(), 32);
        assert_eq!(loops.matches("st.global.f32").count(), 17);
        assert!(!k.ptx.contains("bar.sync"));
        assert!(!k.ptx.contains(".shared"));
    }

    #[test]
    fn qsa_attention_covers_dense_and_ranked_group_tails() {
        let generated = qsa::kernels();
        let gather = generated
            .iter()
            .find(|k| k.spec.op_name == "qsa_attn_score_gather")
            .unwrap();
        let attention = generated
            .iter()
            .find(|k| k.spec.op_name == "qsa_attention")
            .unwrap();
        assert!(gather.spec.math.contains(&common::pw(
            "prefix",
            "where",
            &["is_tail", "tails", "ranked"]
        )));
        let split = generated
            .iter()
            .find(|k| k.spec.op_name == "qsa_attention_split")
            .unwrap();
        assert_eq!(attention.launch.grid, ["2", "tokens", "1"]);
        assert_eq!(split.launch.grid, ["2", "16*tokens", "1"]);
        assert_eq!(split.spec.math[0]["out_lse"], "lse");
        assert_eq!(split.spec.params[3]["shape"], json!(["16*tokens", "33"]));
        assert_eq!(
            split.spec.params[6]["shape"],
            json!(["16*tokens", "16", "1"])
        );
        for (kernel, lse) in [(attention, 0), (split, 1)] {
            assert_eq!(kernel.launch.block, [128, 1, 1]);
            assert_eq!(json!(kernel.launch)["static_smem_bytes"], 33_792);
            assert_eq!(
                kernel.spec.params.last().unwrap()["binds_dim"],
                "kv_pages_m1"
            );
            assert_eq!(kernel.spec.params.last().unwrap()["positive"], false);
            let ptx = &kernel.ptx;
            assert!(!ptx.contains("%ctaid.z"));
            assert_eq!(ptx.matches("bar.sync 0;").count(), 2);
            let (prime, body) = ptx.split_once("L_LOOP_").unwrap();
            for stage in [prime, body] {
                assert_eq!(stage.matches("min.u32").count(), 8);
                assert_eq!(stage.matches("cp.async.cg.shared.global").count(), 8);
                assert_eq!(stage.matches("cp.async.commit_group;").count(), 1);
            }
            assert!(!prime.contains("cp.async.wait_group"));
            let (prefetch, rest) = body.split_once("bar.sync 0;").unwrap();
            let (compute, reuse) = rest.split_once("bar.sync 0;").unwrap();
            assert_eq!(prefetch.matches("cp.async.wait_group 1;").count(), 1);
            assert_eq!(prefetch.matches("cp.async.wait_group 0;").count(), 1);
            assert!(!compute.contains("cp.async"));
            assert_eq!(reuse.matches("xor.b32").count(), 1);
            assert_eq!(reuse.matches("cp.async.wait_group 0;").count(), 1);
            assert_eq!(
                compute
                    .matches("ldmatrix.sync.aligned.m8n8.x2.shared")
                    .count(),
                32
            );
            assert_eq!(
                compute
                    .matches("ldmatrix.sync.aligned.m8n8.x2.trans")
                    .count(),
                8
            );
            assert_eq!(
                compute
                    .matches("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
                    .count(),
                40
            );
            // Four score scales, two live accumulators per PV fragment and optional LSE.
            assert_eq!(ptx.matches("mul.f32").count(), 4 + 2 * 8 + lse);
            assert_eq!(ptx.matches("selp.f32").count(), 4);
            assert_eq!(ptx.matches("cvt.rn.bf16x2.f32").count(), 2);
            assert_eq!(ptx.matches("lg2.approx.f32").count(), lse);
            assert_eq!(ptx.matches("st.global.f32").count(), 16 + lse);
        }
        let merge = generated
            .iter()
            .find(|k| k.spec.op_name == "qsa_attention_reduce_gate")
            .unwrap();
        assert_eq!(merge.launch.grid, ["16", "tokens", "1"]);
        assert_eq!(merge.launch.block, [256, 1, 1]);
        assert_eq!(merge.ptx.matches("ld.global.v4.f32").count(), 2);
        assert_eq!(merge.ptx.matches("ld.global.v4.b32").count(), 1);
        assert!(merge.spec.math.ends_with(&[
            common::pw("attn", "cast_bf16", &["normalized"]),
            common::slice("qg_flat", "projected", 1, 0, 8192),
            common::reshape("qg", "qg_flat", &["tokens", "16", "512"]),
            common::slice("z", "qg", 2, 256, 512),
            common::pw("g", "sigmoid", &["z"]),
            common::pw("product", "mul", &["attn", "g"]),
            common::pw("y", "cast_bf16", &["product"]),
        ]));
        assert_eq!(attention.spec.math[0]["scale"], 0.0625);
        let table = attention
            .spec
            .params
            .iter()
            .find(|p| p["name"] == "selected")
            .unwrap();
        assert_eq!(table["shape"], json!(["tokens", "513"]));
        let lengths = attention
            .spec
            .params
            .iter()
            .find(|p| p["name"] == "kv_lens")
            .unwrap();
        assert_eq!(lengths["value_range"], json!({"min":1.0,"max":2051.0}));
        for n in [0usize, 1, 7, 8, 511, 512, 513, 262143] {
            for tail in 0..4 {
                let count = n.min(512);
                let mut selected = [0; 513];
                for (rank, group) in selected.iter_mut().enumerate().take(count) {
                    *group = if n <= 512 { rank } else { n - 1 - rank };
                }
                selected[count] = n;
                let mut visited = BTreeSet::new();
                for j in 0..4 * count + tail {
                    let pos = selected[j / 4] * 4 + j % 4;
                    assert!(pos < 4 * n + tail && visited.insert(pos));
                    let page = pos / 32;
                    let group = page * 165 + (pos % 32) / 4;
                    assert_eq!(
                        group * 4096 + (j % 4) * 1024,
                        page * 675840 + (pos % 32) * 1024
                    );
                }
            }
        }
    }

    #[test]
    fn wave2a_manifest_binds_exact_generated_inputs_and_cubins() {
        assert_inventory("wave2a_manifest.json");
    }

    #[test]
    fn wave2b_manifest_binds_exact_generated_inputs_and_cubins() {
        for k in topk::kernels() {
            assert_eq!(inventory(&k.launch.entry), "wave2b_manifest.json");
        }
        assert_inventory("wave2b_manifest.json");
    }

    #[test]
    fn longctx_topk_manifest_binds_exact_generated_inputs_and_cubins() {
        let kernels = topk::longctx_kernels();
        assert_eq!(kernels.len(), 7);
        for k in kernels {
            assert_eq!(inventory(&k.launch.entry), LONGCTX);
            assert!(!included("manifest.json", &k.spec.op_name));
        }
        assert_inventory(LONGCTX);
    }

    #[test]
    fn decode_fusion_inventory_is_certified_and_deployed() {
        let candidates: Vec<_> = kernels()
            .into_iter()
            .filter(|k| included(FUSION, &k.spec.op_name))
            .collect();
        assert_eq!(candidates.len(), 6);
        for k in candidates {
            assert_eq!(inventory(&k.launch.entry), FUSION);
            assert!(included("manifest.json", &k.spec.op_name));
        }
        assert_inventory(FUSION);
    }

    #[test]
    fn unified_manifest_binds_all_generated_inputs_and_cubins() {
        assert_inventory(SMALL_N);
        assert_inventory(GROUPED);
        assert_inventory(QSA_VEC_SMEM);
        assert_inventory(QSA_SCORE_WY);
        assert_inventory(PAD16);
        assert_inventory(PREVIOUS);
        assert_inventory(UNIFIED);
        assert_inventory("manifest.json");
    }

    fn assert_inventory(name: &str) {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("out_sm_120a");
        let manifest: Manifest =
            serde_json::from_slice(&fs::read(dir.join(name)).unwrap()).unwrap();
        let generated: Vec<_> = kernels()
            .into_iter()
            .filter(|k| included(name, &k.spec.op_name))
            .collect();
        assert_eq!(generated.len(), manifest.kernels.len());
        assert_eq!(manifest.target_sm, TARGET);
        for k in generated {
            let symbol = &k.launch.entry;
            let r = manifest
                .kernels
                .iter()
                .find(|r| r.symbol == *symbol)
                .unwrap();
            assert_eq!(r.op_name, k.spec.op_name);
            assert_eq!(r.variant, k.variant);
            assert_eq!(r.grid, k.launch.grid);
            assert_eq!(r.block, k.launch.block);
            assert_eq!(r.spills, 0);
            assert_eq!(
                r.params,
                k.spec
                    .params
                    .iter()
                    .map(|p| p["name"].as_str().unwrap())
                    .collect::<Vec<_>>()
            );
            let cert: Value =
                serde_json::from_slice(&fs::read(dir.join(&r.vkcert)).unwrap()).unwrap();
            assert_eq!(cert["solver"], "dual");
            assert_eq!(cert["target_sm"], TARGET);
            assert_eq!(cert["entry"], *symbol);
            assert_eq!(cert["cubin_sha256"], r.cubin_sha256);
            assert_eq!(sha256(&dir.join(&r.cubin)).unwrap(), r.cubin_sha256);
            assert_eq!(sha256(&dir.join(&r.vkcert)).unwrap(), r.vkcert_sha256);
            let candidate: Value =
                serde_json::from_slice(&fs::read(dir.join(&r.candidate)).unwrap()).unwrap();
            assert_eq!(candidate["modules"][0]["sha256"], r.cubin_sha256);
            assert_eq!(
                candidate["launches"][0]["action"]["Kernel"]["entry"],
                *symbol
            );
            let spec = dir.join(format!("{symbol}.spec.json"));
            assert_eq!(cert["spec_sha256"], sha256(&spec).unwrap());
            // For fuse-spec the generator input is the fusion request, not the lowered graph.
            let (input, expected) = match &k.fusion {
                Some(request) => (
                    dir.join(format!("{symbol}.fusion.json")),
                    serde_json::to_string_pretty(request).unwrap(),
                ),
                None => (spec, serde_json::to_string_pretty(&k.spec).unwrap()),
            };
            assert_eq!(fs::read_to_string(input).unwrap(), format!("{expected}\n"));
            for (ext, expected) in [
                ("ptx", k.ptx),
                (
                    "launch.json",
                    format!("{}\n", serde_json::to_string_pretty(&k.launch).unwrap()),
                ),
            ] {
                let path = dir.join(format!("{symbol}.{ext}"));
                assert_eq!(fs::read_to_string(&path).unwrap(), expected);
                let field = format!("{}_sha256", ext.trim_end_matches(".json"));
                assert_eq!(cert[field], sha256(&path).unwrap());
            }
        }
    }
}
