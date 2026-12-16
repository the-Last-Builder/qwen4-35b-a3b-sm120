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

mod qsa;

use makos::app::{run_weightless_with_package, try_parse_cli_from};
use makos::model::{ModelPackage, ModelTokenizer, OutputRole, StepBatch, StepInputs};
use makos::serve::TextFrontend;
use makos::step::{Access, DimExpr, KernelArg, ModuleKind, OpId, StepGraph, sha256_hex, verify};
use makos::weights::{RankAssignment, WeightBind};
use makos_testing::opt::{
    CallArg, GraphRoleBindings, LaunchAction, LaunchSpec, ModuleDecl, OpParam, ProfileKind,
    WeightPlan, resolve_profile,
};
use makos_testing::pool::{
    KeyNamespace, PAGED_ARENA, PER_SEQ_ARENA, Pool, PoolConfig, close_cpu_test_cache,
    evict_and_reclaim_cpu_dram, layout_fingerprint, open_cpu_test_cache, recommended_frame_size,
    recommended_per_seq_frame_size, register_cpu_test_stream, state_specs_from_graph,
};
use makos_testing::sim::{SafetensorsDir, resolve_weight_bind};
use qwen4_35b_a3b_sm120::{
    KernelManifest, Qwen4Config, Qwen4ModelPackage, RuntimeOptions,
    manifest::{ARTIFACTS, TARGET},
    state,
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

// StepGraph is opaque. Inspect only the public wire representation and SDK launch types.
#[derive(Deserialize)]
struct GraphView {
    buffers: Vec<Buffer>,
    modules: Vec<ModuleDecl>,
    ops: Vec<Op>,
    programs: Vec<Program>,
}
#[derive(Deserialize)]
struct Buffer {
    name: String,
    kind: serde_json::Value,
    shape: Vec<DimExpr>,
}
#[derive(Deserialize)]
struct Op {
    name: String,
    params: Vec<OpParam>,
    launches: Vec<LaunchSpec>,
}
#[derive(Deserialize)]
struct Program {
    name: String,
    calls: Vec<Call>,
}
#[derive(Deserialize)]
struct Call {
    op: OpId,
    args: Vec<CallArg>,
    lane: u32,
}

fn inspect(graph: &StepGraph) -> GraphView {
    serde_json::from_slice(&serde_json::to_vec(graph).unwrap()).unwrap()
}

fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
}

fn package(config: Qwen4Config) -> Qwen4ModelPackage {
    let kernels = KernelManifest::for_cpu_tests(&root().join(ARTIFACTS)).unwrap();
    Qwen4ModelPackage::try_new(config, &kernels).unwrap_or_else(|err| panic!("{err}"))
}

#[test]
fn graph_roles_profiles_and_layer_counts() {
    let pkg = package(Qwen4Config::default());
    let verified = verify(pkg.reference_graph()).unwrap();
    let caps = pkg.capabilities();
    assert!(caps.requires_turn_boundaries);
    let roles = GraphRoleBindings::project(
        &verified,
        &pkg.serving_bindings(),
        caps.max_context_tokens,
        caps.tool_parser_hint,
    )
    .unwrap();
    assert_eq!(roles.step_programs.len(), 4);
    assert!(roles.outputs.contains_key(&OutputRole::Logits));
    assert!(roles.outputs.contains_key(&OutputRole::SampledTokens));
    pkg.weight_bindings()
        .validate_against_graph(&verified)
        .unwrap();
    let graph = verified.graph();
    for (name, kind) in [
        ("reference", ProfileKind::Reference),
        ("optimized", ProfileKind::Optimized),
    ] {
        let path = root().join(format!("profiles/{name}_sm120a.toml"));
        let profile = resolve_profile(&path, pkg.package_id(), graph).unwrap();
        assert_eq!(profile.kind, kind);
        assert_eq!(profile.target_sm, TARGET);
    }
    let cli = try_parse_cli_from([
        "makos",
        "verify",
        "--profile",
        "profiles/reference_sm120a.toml",
    ])
    .unwrap();
    assert_eq!(
        run_weightless_with_package(&pkg, &[root().join(ARTIFACTS)], &cli),
        0
    );
    let view = inspect(graph);
    let var = |name| DimExpr::var(graph.var_id(name).unwrap());
    for name in ["i_rows", "group_rows"] {
        let table = &view.buffers[graph.buf_id(name).unwrap().index()];
        assert_eq!(table.shape[0], var("seqs").clamp(2, 94) + 2);
    }
    for program in &view.programs {
        // Verify the actual scalar expressions, not just the native parameter names.
        for call in &program.calls {
            let op = &view.ops[call.op.index()];
            for (param, arg) in op.params.iter().zip(&call.args) {
                let expected = match param.name.as_str() {
                    "kv_pages_m1" => var("kv_pool_pages_m1"),
                    "seq_slots_m1" => var("per_seq_slots_m1"),
                    "chunks" if op.name.starts_with("gdn_wy_") => var("gdn_chunks"),
                    "seq_slots" => var("seqs").clamp(2, 94) + 2,
                    "max_rows" => 8192u64.into(),
                    "row_cap" => 10_240u64.into(),
                    "hist_cap" => var("seqs") * 3 + 1,
                    "padded_rows" if program.name == "decode_grouped" => {
                        (var("seqs").clamp(0, 32) * 4 + var("seqs").clamp(33, 63).ceil_div(4))
                            * 2
                            * 16
                    }
                    "padded_rows" => {
                        (var("tokens").clamp(0, 32) * 8
                            + var("tokens").clamp(32, 8192 - 32).ceil_div(4))
                            * 32
                    }
                    _ => continue,
                };
                assert_eq!(*arg, CallArg::Dim(expected), "{}.{}", op.name, param.name);
            }
        }
        let count = |name: &str| {
            let op = graph.op_id(name).unwrap();
            program.calls.iter().filter(|call| call.op == op).count()
        };
        let prefill = matches!(program.name.as_str(), "prefill" | "prefill_grouped");
        let grouped = matches!(program.name.as_str(), "decode_grouped" | "prefill_grouped");
        let calls = match program.name.as_str() {
            "prefill" => 1705,
            "prefill_grouped" => 2105,
            "decode" => 1221,
            "decode_grouped" => 1661,
            name => panic!("unexpected program {name}"),
        };
        assert_eq!(program.calls.len(), calls);
        for op in [
            "ple_ngram_gather",
            "ple_gate_bf16",
            "ple_conv_load",
            "ple_conv_commit",
            "ple_silu_add_bf16",
            "logits_argmax_parallel",
        ] {
            assert_eq!(count(op), 1, "{op}");
        }
        assert_eq!(count("rope_trig_eval"), 2);
        assert_eq!(count("gdn_conv_prefill"), if prefill { 0 } else { 1 });
        assert_eq!(count("gdn_conv_prefill_vec"), usize::from(prefill));
        for op in [
            "gdn_conv_decode_direct",
            "fused_gdn_silu_qk_norm",
            "gdn_recurrent_decode_direct",
            "gdn_gates",
        ] {
            assert_eq!(count(op), if prefill { 0 } else { 30 }, "{op}");
        }
        assert_eq!(count("gdn_output_bf16"), if prefill { 0 } else { 30 });
        assert_eq!(count("gdn_matrix_load"), if prefill { 33 } else { 0 });
        for op in [
            "gdn_conv_prefill_direct",
            "gdn_conv_commit",
            "fused_gdn_silu_qk_norm_prefill",
            "gdn_matrix_commit",
            "gdn_wy_chunked_mma",
            "gdn_conv_load",
            "gdn_log_gates",
            "gdn_wy_prefix",
            "gdn_wy_pack_chunk_fast",
            "gdn_wy_gram_mma",
            "gdn_wy_gather_out",
            "gdn_wy_tril_inv2",
            "gdn_wy_tril_inv4",
            "gdn_wy_tril_inv8",
            "gdn_wy_tril_inv16",
            "gdn_wy_tril_inv32_product",
            "gdn_wy_tril_inv32",
            "gdn_wy_inverse_product",
            "gdn_wy_inverse",
            "gdn_wy_transform_mma",
        ] {
            assert_eq!(count(op), if prefill { 30 } else { 0 }, "{op}");
        }
        for op in [
            "qsa_q_rope",
            "qsa_k_rope",
            "qsa_iq_rope",
            "qsa_kv_scatter",
            "qsa_ik_rope",
            "qsa_ik_scatter",
            "qsa_index_score_fast",
            "qsa_topk_select",
            "qsa_attn_score_gather",
        ] {
            assert_eq!(count(op), 10, "{op}");
        }
        for op in ["qsa_attention", "qsa_attention_gate_bf16"] {
            assert_eq!(count(op), if prefill { 10 } else { 0 }, "{op}");
        }
        for op in [
            "qsa_attention_pack",
            "qsa_attention_split",
            "qsa_attention_reduce_gate",
        ] {
            assert_eq!(count(op), if prefill { 0 } else { 10 }, "{op}");
        }
        assert_eq!(count("qsa_index_prefill"), if prefill { 10 } else { 0 });
        assert_eq!(count("qsa_index_commit"), if prefill { 10 } else { 0 });
        assert_eq!(count("qsa_index_decode"), if prefill { 0 } else { 10 });
        for op in ["moe_route", "swiglu"] {
            assert_eq!(count(op), 40, "{op}");
        }
        for op in ["moe_fp8_gate_up_decode", "moe_fp8_down_decode"] {
            assert_eq!(count(op), if grouped { 0 } else { 40 });
        }
        assert_eq!(
            count("moe_fp8_quant_act_bf16"),
            if grouped { 0 } else { 120 }
        );
        for (op, layers) in [
            ("moe_fp8_grouped_gate_up_mma", 80),
            ("moe_fp8_grouped_down_mma", 40),
            ("moe_group_offsets", 40),
            ("moe_group_sort", 40),
            ("moe_group_init", 1),
            ("moe_group_clear", 39),
        ] {
            assert_eq!(
                count(op),
                if prefill && grouped { layers } else { 0 },
                "{op}"
            );
            assert_eq!(
                count(&format!("{op}_m16")),
                if !prefill && grouped { layers } else { 0 },
                "{op}_m16"
            );
        }
        for op in [
            "moe_fp8_quant_act_e4m3",
            "moe_pad_experts_16",
            "moe_group_histogram",
            "moe_group_prefix",
            "moe_group_counts",
            "moe_group_sizes",
            "moe_group_tiles",
            "moe_pack_e4m3",
            "moe_group_swiglu",
        ] {
            assert_eq!(count(op), if grouped { 40 } else { 0 }, "{op}");
        }
        for op in ["fused_hc_add_norm", "fused_moe_merge_hc_add"] {
            assert_eq!(count(op), if prefill { 0 } else { 40 }, "{op}");
        }
        assert_eq!(
            count("moe_unpack_bf16"),
            if !prefill && grouped { 40 } else { 0 }
        );
        assert_eq!(
            count("moe_group_merge"),
            if prefill && grouped { 40 } else { 0 }
        );
        assert_eq!(count("moe_merge"), if prefill && !grouped { 40 } else { 0 });
        assert_eq!(
            count("fused_hc_add_norm_prefill"),
            if prefill { 80 } else { 0 }
        );
        assert_eq!(count("hc_norm_v4"), if prefill { 4 } else { 44 });
        assert_eq!(count("hc_silu_inject"), if prefill { 0 } else { 80 });
        assert_eq!(
            count("hc_silu_inject_prefill"),
            if prefill { 80 } else { 0 }
        );
        assert_eq!(count("hc_silu"), 1);
        assert_eq!(count("hc_mix"), if prefill { 0 } else { 81 });
        assert_eq!(count("hc_mix_prefill"), if prefill { 81 } else { 0 });
        assert_eq!(count("gather_tail_masked"), if prefill { 1 } else { 0 });
        assert!(program.calls.iter().all(|call| call.lane == 0));
    }
}

#[test]
fn prefill_residuals_reach_the_next_norm_before_injection_reuse() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let view = inspect(&graph);
    let buffer = |name: &str| CallArg::Buffer {
        buf: graph.buf_id(name).unwrap(),
        byte_offset: 0u64.into(),
    };
    let weight = |path: &str| buffer(&format!("model.language_model.{path}.weight"));
    let tokens = DimExpr::var(graph.var_id("tokens").unwrap());
    for program in &view.programs {
        if !matches!(program.name.as_str(), "prefill" | "prefill_grouped") {
            continue;
        }
        let mut pending = false;
        let mut fused = 0;
        for (i, call) in program.calls.iter().enumerate() {
            match view.ops[call.op.index()].name.as_str() {
                "hc_silu_inject_prefill" => {
                    assert!(!pending, "injection overwritten at call {i}");
                    assert_eq!(call.args[2], buffer("hc_beta"));
                    pending = true;
                }
                "fused_hc_add_norm_prefill" => {
                    assert!(pending);
                    let layer = fused / 2;
                    let (norm, dst) = match fused {
                        1 => (weight("layers.1.ple.norm_query"), "ple_query_norm"),
                        79 => (weight("hyper_connection_mixer.hc_norm"), "normalized"),
                        n if n % 2 == 0 => (
                            weight(&format!("layers.{layer}.mlp_hyper_connection.hc_norm")),
                            "normalized",
                        ),
                        _ => (
                            weight(&format!(
                                "layers.{}.attn_hyper_connection.hc_norm",
                                layer + 1
                            )),
                            "normalized",
                        ),
                    };
                    assert_eq!(
                        call.args,
                        [
                            buffer("streams"),
                            buffer("branch"),
                            buffer("hc_beta"),
                            norm,
                            buffer(dst),
                            CallArg::Dim(tokens.clone()),
                        ]
                    );
                    let next = &program.calls[i + 1];
                    if fused == 1 {
                        assert_eq!(view.ops[next.op.index()].name, "ple_gate_bf16");
                        assert_eq!(next.args[1], buffer(dst));
                    } else {
                        assert_eq!(next.args[0], buffer(dst));
                    }
                    pending = false;
                    fused += 1;
                }
                "ple_silu_add_bf16" => {
                    assert!(!pending);
                    assert_eq!(fused, 2);
                    let next = &program.calls[i + 1];
                    assert_eq!(view.ops[next.op.index()].name, "hc_norm_v4");
                    assert_eq!(next.args[0], call.args[2]);
                    assert_eq!(
                        next.args[1],
                        weight("layers.1.attn_hyper_connection.hc_norm")
                    );
                }
                _ => {}
            }
        }
        assert!(!pending);
        assert_eq!(fused, 80);
    }
}

#[test]
fn audit_verikernel_certificates() {
    let dir = root().join(ARTIFACTS);
    let strict = dir.join("manifest.json").try_exists().unwrap()
        || std::env::var_os("MAKOS_REQUIRE_VK_CERTS").is_some_and(|v| v == "1");
    // Strict load verifies both file hashes, native solver issuance, proof inputs,
    // target and symbol for every record. Cross-check every graph launch independently.
    let manifest = if strict {
        KernelManifest::load(&dir)
    } else {
        KernelManifest::for_cpu_tests(&dir)
    }
    .unwrap();
    let graph = Qwen4ModelPackage::try_new(Qwen4Config::default(), &manifest)
        .unwrap()
        .reference_graph();
    let graph = inspect(&graph);
    let called: BTreeSet<_> = graph
        .programs
        .iter()
        .flat_map(|p| &p.calls)
        .map(|call| call.op.index())
        .collect();
    assert_eq!(called.len(), graph.ops.len(), "unused graph operations");
    let mut kernels = BTreeSet::new();
    for op in &graph.ops {
        for launch in &op.launches {
            match &launch.action {
                LaunchAction::Gemm { .. } => assert!(op.name.starts_with("gemm_bf16_k")),
                LaunchAction::Kernel {
                    module,
                    entry,
                    args,
                    block,
                    grid,
                    ..
                } => {
                    let artifact = &graph.modules[module.index()];
                    if let Some(width) = op.name.strip_prefix("gemm_bf16_k") {
                        let suffix = match width.split_once("_n") {
                            Some((k, n)) => match launch.when.unwrap().min {
                                1 if n == "1" => format!("{k}_1r"),
                                1 => format!("{k}_single"),
                                2 => format!("{width}_batch"),
                                start => panic!("unexpected decode GEMV lower bound: {start}"),
                            },
                            None => width.to_owned(),
                        };
                        assert_eq!(entry, &format!("vk_decode_gemv_bf16_k{suffix}"));
                    } else if op.name == "qsa_attn_score_gather" {
                        let guard = launch.when.unwrap();
                        assert_eq!(op.params[guard.param.index()].name, "max_groups");
                        if let Some(suffix) = entry.strip_prefix("vk_qsa_attn_score_gather_") {
                            let width = suffix.parse::<u64>().unwrap();
                            assert!([512, 1024, 2048, 4096].contains(&width));
                            assert_eq!(guard.max, width);
                            assert_eq!(guard.min, if width == 512 { 1 } else { width / 2 + 1 });
                        } else {
                            assert_eq!(entry, "vk_qsa_attn_score_gather");
                            assert_eq!((guard.min, guard.max), (4097, 262144));
                        }
                    } else if op.name == "qsa_topk_select" {
                        let guard = launch.when.unwrap();
                        assert_eq!(op.params[guard.param.index()].name, "max_groups");
                        if let Some(suffix) = entry.strip_prefix("vk_qsa_topk_select_") {
                            let width = suffix.parse::<u64>().unwrap();
                            assert!([512, 1024, 2048, 4096].contains(&width));
                            assert_eq!((guard.min, guard.max), (width, width));
                            assert_eq!(block[0], (width as u32 / 2).min(1024));
                        } else {
                            assert_eq!(entry, "vk_qsa_topk_select");
                            for width in [512, 1024, 2048, 4096] {
                                assert!(!(guard.min..=guard.max).contains(&width));
                            }
                        }
                    } else {
                        assert_eq!(entry, &format!("vk_{}", op.name));
                    }
                    assert_eq!(artifact.name, *entry);
                    assert_eq!(artifact.source, format!("{entry}.cubin"));
                    assert_eq!(artifact.target_sm, TARGET);
                    assert_eq!(artifact.kind, ModuleKind::Cubin);
                    let signature = include_str!("../KERNEL_ABI.md")
                        .split_once(&format!("`{entry}` · `{entry}.cubin`"))
                        .unwrap()
                        .1
                        .lines()
                        .nth(1)
                        .unwrap()
                        .trim()
                        .trim_matches('`');
                    let expected: Vec<_> = signature
                        .split(", ")
                        .map(|p| p.split_once(':').unwrap().0)
                        .collect();
                    let actual: Vec<_> = op
                        .params
                        .iter()
                        .take(args.len())
                        .enumerate()
                        .map(|(i, param)| {
                            let idx = makos::step::ParamIdx(i as u16);
                            assert!(
                                args[i] == KernelArg::param(idx)
                                    || args[i] == KernelArg::dim_u32(idx)
                            );
                            let prefix = match param.access {
                                Access::In => "",
                                Access::Out => "out ",
                                Access::InOut => "io ",
                            };
                            format!("{prefix}{}", param.name)
                        })
                        .collect();
                    assert_eq!(actual, expected, "{entry} ABI drift");
                    let launch_file = dir.join(format!("{entry}.launch.json"));
                    {
                        let certified: serde_json::Value =
                            serde_json::from_slice(&std::fs::read(launch_file).unwrap()).unwrap();
                        assert_eq!(certified["block"], serde_json::json!(block));
                        for (axis, expr) in grid.iter().enumerate() {
                            let text = match expr {
                                DimExpr::Const(n) => n.to_string(),
                                DimExpr::Param(p) => op.params[p.index()].name.clone(),
                                DimExpr::CeilDiv(dim, divisor) => {
                                    let DimExpr::Param(p) = **dim else {
                                        panic!("{expr:?}")
                                    };
                                    format!("cdiv({}, {divisor})", op.params[p.index()].name)
                                }
                                DimExpr::Mul(dim, n) => {
                                    let (DimExpr::Param(p), DimExpr::Const(n)) = (&**dim, &**n)
                                    else {
                                        panic!("{expr:?}")
                                    };
                                    format!("{n}*{}", op.params[p.index()].name)
                                }
                                _ => panic!("{expr:?}"),
                            };
                            assert_eq!(certified["grid"][axis], text, "{entry}");
                        }
                        let spec: serde_json::Value = serde_json::from_slice(
                            &std::fs::read(dir.join(format!("{entry}.spec.json"))).unwrap(),
                        )
                        .unwrap();
                        if entry.starts_with("vk_qsa_topk_select_") {
                            let width = launch.when.unwrap().min;
                            assert_eq!(spec["dims"]["max_groups"], serde_json::json!({"eq":width}));
                            assert_eq!(certified["static_smem_bytes"], width * 8);
                        }
                        let names: Vec<_> = spec["params"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|p| p["name"].as_str().unwrap())
                            .collect();
                        assert_eq!(names.len(), args.len());
                        assert!(
                            names.into_iter().eq(op
                                .params
                                .iter()
                                .take(args.len())
                                .map(|p| p.name.as_str())),
                            "{entry}"
                        );
                    }
                    if strict {
                        let cubin = std::fs::read(dir.join(&artifact.source)).unwrap();
                        assert_eq!(artifact.sha256, sha256_hex(&cubin));
                    } else {
                        assert_eq!(artifact.sha256, "0".repeat(64));
                    }
                    kernels.insert(entry);
                }
                _ => panic!("unexpected launch in {}", op.name),
            }
        }
    }
    assert_eq!(kernels.len(), 123);
    assert_eq!(graph.modules.len(), kernels.len());
    if strict {
        let deployed: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(deployed["kernels"].as_array().unwrap().len(), kernels.len());
    }
}

#[test]
fn decode_addresses_the_physical_gdn_planes_with_the_correct_row_offsets() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let view = inspect(&graph);
    assert_eq!(graph.per_seq_frame_bytes().unwrap(), Some(64_552_960));
    let dests = &view.buffers[graph.buf_id("gdn_direct_dests").unwrap().index()];
    assert_eq!(
        dests.shape,
        [DimExpr::var(graph.var_id("seqs").unwrap()), 32.into()]
    );
    for (name, codes, arg, prefix, chunks, offset) in [
        (
            "gdn_conv_decode_direct",
            "gdn_destinations",
            2,
            6u64,
            6u64,
            62_914_560,
        ),
        (
            "gdn_recurrent_decode_direct",
            "gdn_direct_dests",
            4,
            0,
            256,
            0,
        ),
    ] {
        for program in ["decode", "decode_grouped"] {
            let decode = view.programs.iter().find(|p| p.name == program).unwrap();
            let calls = decode
                .calls
                .iter()
                .filter(|c| view.ops[c.op.index()].name == name);
            for (layer, call) in calls.enumerate() {
                assert_eq!(
                    call.args[arg],
                    CallArg::Buffer {
                        buf: graph.buf_id(codes).unwrap(),
                        byte_offset: (prefix * 4).into(),
                    }
                );
                assert_eq!(
                    call.args[arg + 2],
                    CallArg::State {
                        state: graph.state_id(state::SEQUENCE).unwrap(),
                        byte_offset: (offset + layer as u64 * chunks * 8192).into(),
                    }
                );
            }
        }
    }
}

#[test]
fn full_batch_workspace_and_state_fit_the_serving_budget() {
    let opts = RuntimeOptions::from_env().unwrap();
    let pkg = package(Qwen4Config::weightless(opts));
    let verified = verify(pkg.reference_graph()).unwrap();
    let graph = verified.graph();
    let view = inspect(graph);
    for (name, calls) in [
        ("prefill", 1705),
        ("prefill_grouped", 2105),
        ("decode", 1221),
        ("decode_grouped", 1661),
    ] {
        assert_eq!(
            view.programs
                .iter()
                .find(|p| p.name == name)
                .unwrap()
                .calls
                .len(),
            calls
        );
    }
    for (name, rows) in [
        ("conv_rows_ple", 10_240),
        ("normalized", 8192 + 3 * 96 + 1),
        ("gdn_qk", 8193),
        ("mixed", 8192),
        ("wy_o_chunk_0", 224),
        ("moe_down_0", 73_728),
        ("moe_sorted", 73_728),
        ("moe_sorted_scales", 73_728),
    ] {
        assert_eq!(
            view.buffers[graph.buf_id(name).unwrap().index()].shape[0],
            DimExpr::Const(rows),
            "{name}"
        );
    }
    let tokens = DimExpr::var(graph.var_id("tokens").unwrap());
    assert_eq!(
        view.buffers[graph.buf_id("conv_rows_0").unwrap().index()].shape,
        [tokens, 8192u64.into()]
    );
    let chunks = DimExpr::var(graph.var_id("gdn_chunks").unwrap());
    let seqs = DimExpr::var(graph.var_id("seqs").unwrap());
    for (name, heads, rows, cols) in [
        ("wy_q_0", 16u64, 64u64, 128u64),
        ("wy_k_0", 16, 64, 128),
        ("wy_w_0", 32, 64, 128),
        ("wy_u_0", 32, 64, 128),
        ("wy_a_qk_0", 32, 64, 64),
        ("wy_k_scaled_t_0", 32, 128, 64),
    ] {
        let shape = &view.buffers[graph.buf_id(name).unwrap().index()].shape;
        assert_eq!(
            *shape,
            [chunks.clone(), heads.into(), rows.into(), cols.into()],
            "{name}"
        );
    }
    assert_eq!(
        view.buffers[graph.buf_id("compact_matrix").unwrap().index()].shape,
        [seqs.clone(), 32.into(), 128.into(), 128.into()]
    );
    for name in ["wy_seq_starts", "wy_seq_counts"] {
        assert_eq!(
            view.buffers[graph.buf_id(name).unwrap().index()].shape,
            std::slice::from_ref(&seqs)
        );
    }
    for name in ["wy_matrix_bf16", "wy_v_new", "wy_prior"] {
        assert!(graph.buf_id(name).is_none());
    }
    // Only the CLI exports the planner's arena size. The offline graph-only
    // harness can omit the production manifest, but the CLI cannot.
    if !root()
        .join(ARTIFACTS)
        .join("manifest.json")
        .try_exists()
        .unwrap()
    {
        return;
    }
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_makos"))
        .args([
            "verify",
            "--profile",
            "profiles/reference_sm120a.toml",
            "--check-artifacts",
            "--json",
        ])
        .env("MAKOS_MAX_MODEL_LEN", opts.max_model_len.to_string())
        .env("MAKOS_MAX_BATCH_TOKENS", opts.max_batch_tokens.to_string())
        .env("MAKOS_MAX_BATCH_SEQS", opts.max_batch_seqs.to_string())
        .env("MAKOS_KV_POOL_PAGES", opts.kv_pool_pages.to_string())
        .env("MAKOS_PER_SEQ_SLOTS", opts.per_seq_slots.to_string())
        .env("QWEN4_PLE_ON_HOST", "0")
        .output()
        .unwrap();
    assert!(result.status.success(), "{result:?}");
    let report: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let workspace = report["facts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f["section"] == "workspace")
        .unwrap();
    let arena: u64 = workspace["fields"]["arena_bytes"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    let weights: u64 = WeightPlan::from_verified(&verified, &pkg.weight_bindings())
        .weights
        .values()
        .map(|w| w.size_bytes)
        .sum();
    // Budget the observed automatic allocation on RTX PRO 6000 without pinning the pool.
    let kv = graph.paged_frame_bytes().unwrap().unwrap() * 28_045;
    let slots = graph.per_seq_frame_bytes().unwrap().unwrap() * u64::from(opts.per_seq_slots);
    let base = weights + kv + slots + arena;
    eprintln!(
        "workspace_arena_bytes={arena} weights_bytes={weights} kv_bytes={kv} seq_state_bytes={slots} base_bytes={base}"
    );
    assert_eq!(weights, 58_351_282_434);
    assert!(arena <= 7 * (1 << 29), "workspace: {arena} bytes");
    assert!(base <= 90 * (1 << 30), "base: {base} bytes");
}

#[test]
fn packed_chunk_mixed_and_decode_dispatch() {
    let pkg = package(Qwen4Config::default());
    let mut inputs = StepInputs::default();
    for (queries, expected) in [
        (vec![3, 2], "prefill"),
        (vec![1, 3], "prefill"),
        (vec![1, 1], "decode"),
    ] {
        let positions: Vec<_> = queries
            .iter()
            .zip([31, 200])
            .flat_map(|(&q, start)| start..start + q)
            .collect();
        let mut pages = vec![0; 2 * default_page_stride()];
        pages[..2].copy_from_slice(&[42, 7]);
        let stride = default_page_stride();
        pages[stride..stride + 7].copy_from_slice(&[13, 15, 17, 18, 19, 23, 29]);
        let batch = StepBatch {
            tokens: vec![23; positions.len()],
            positions,
            token_seq_indices: queries
                .iter()
                .enumerate()
                .flat_map(|(s, &q)| std::iter::repeat_n(s as u32, q as usize))
                .collect(),
            seq_lens: vec![31 + queries[0], 200 + queries[1]],
            query_lens: queries,
            page_tables: BTreeMap::from([(state::KV.into(), pages)]),
            slot_ids: BTreeMap::from([(state::SEQUENCE.into(), vec![2, 5])]),
            seq_custom_inputs: (0..2)
                .map(|_| std::sync::Arc::new(BTreeMap::from([("ple_prev_ids".into(), vec![0; 8])])))
                .collect(),
            ..Default::default()
        };
        assert_eq!(pkg.plan_step(&batch, &mut inputs).program_name, expected);
        assert_eq!(inputs.vars["tokens"], batch.tokens.len() as u64);
        assert_eq!(inputs.vars["seqs"], 2);
        for (name, values) in [
            ("token_ids", &batch.tokens),
            ("positions", &batch.positions),
            ("token_seq_indices", &batch.token_seq_indices),
            ("page_table", &batch.page_tables[state::KV]),
            ("slot_ids", &batch.slot_ids[state::SEQUENCE]),
            ("seq_lens", &batch.seq_lens),
            ("query_lens", &batch.query_lens),
        ] {
            assert_eq!(
                inputs.buffers[name],
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            );
        }
        let decode = expected == "decode";
        assert_eq!(inputs.buffers.len(), if decode { 29 } else { 42 });
        assert_eq!(word(&inputs, "kv_rows", 0), 42 * 660 + 31);
        assert_eq!(word(&inputs, "kv_rows", 1), 42 * 660 + 63);
        assert_eq!(word(&inputs, "tail_rows", 0), 126080 * 2);
        if !decode {
            assert_eq!(word(&inputs, "index_sources", 0), 126080 * 2);
            assert_eq!(word(&inputs, "index_rows", 0), 0);
            assert_eq!(word(&inputs, "index_rows", 1), 8192);
        }
        assert_eq!(word(&inputs, "completed", 0), 0);
        assert_eq!(word(&inputs, "ik_rows", 0), 42 * 2640 + 7);
        assert_eq!(word(&inputs, "group_rows", 7), 42 * 165 + 7);
        assert_eq!(word(&inputs, "i_rows", 7), 42 * 2640 + 7);
        assert_eq!(word(&inputs, "counts", 0), 8);
        assert_eq!(word(&inputs, "tails", 0), 0);
        let second = batch.query_lens[0] as usize;
        assert_eq!(word(&inputs, "tails", second), 29 * 165 + 2);
        if decode {
            assert_eq!(decode_len(&inputs, 0), 32);
            assert_eq!(decode_len(&inputs, second), 201);
            assert_eq!(word(&inputs, "gdn_direct_dests", 63), 5 * 985 + 31);
        } else {
            assert_eq!(word(&inputs, "kv_lens", 0), 32);
            assert_eq!(word(&inputs, "kv_lens", second), 201);
            assert_eq!(word(&inputs, "matrix_destinations", 767), 5 * 7880 + 255);
        }
        assert_eq!(word(&inputs, "ple_sources", 18), 2 * 7880);
        assert_eq!(word(&inputs, "gdn_destinations", 11), 2 * 7880 + 5);
        if !decode {
            assert_eq!(word(&inputs, "matrix_sources", 256), 2 * 7880);
            assert_eq!(word(&inputs, "gdn_sources", 11), 2 * 7880 + 5);
            assert_eq!(word(&inputs, "gdn_chunk_rows", 64), second as u32);
            assert_eq!(inputs.vars["gdn_chunks"], 2);
            assert_wy_partition(&inputs, &[1, 1]);
        }
        assert_eq!(
            word(&inputs, "in_rope_angles", 0),
            (31f64.rem_euclid(std::f64::consts::TAU) as f32).to_bits()
        );
        assert_eq!(
            word(&inputs, "in_ik_rope_angles", 0),
            (28f64.rem_euclid(std::f64::consts::TAU) as f32).to_bits()
        );
    }
}

#[test]
fn pool_vericache_exact_boundary_roundtrip() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let specs = state_specs_from_graph(&graph);
    let page = recommended_frame_size(&specs).unwrap();
    let slot = recommended_per_seq_frame_size(&specs).unwrap().unwrap();
    assert_eq!(graph.paged_frame_bytes().unwrap(), Some(page as u64));
    assert_eq!(graph.per_seq_frame_bytes().unwrap(), Some(slot as u64));
    let ns = KeyNamespace::new("cpu", layout_fingerprint(&specs, "qwen4-text").unwrap()).unwrap();
    let pool = Pool::new(PoolConfig::from_specs(&specs, 4, 3).unwrap(), ns).unwrap();
    let mut cache = open_cpu_test_cache(page, 4, Some((slot, 3))).unwrap();
    let stream = register_cpu_test_stream(&mut cache, 1).unwrap();
    let (mut lease, plan) = pool.lease(&mut cache, 64).unwrap();
    let slot = lease.slot_id().unwrap();
    assert_ne!(slot, 0);
    assert_eq!(plan.zero_slots, vec![slot]);
    lease
        .advance_filled_tokens(&(0..64).collect::<Vec<_>>())
        .unwrap();
    let checkpoint = pool.retire(&mut cache, lease, 64, Some(stream)).unwrap();
    pool.poll(&mut cache).unwrap();
    assert!(checkpoint.has_slot());
    assert!(pool.lease_from(&mut cache, &checkpoint, 32, 65).is_err());
    let (restored, plan) = pool.lease_from(&mut cache, &checkpoint, 64, 65).unwrap();
    assert_eq!(&restored.page_table()[..2], &checkpoint.page_ids());
    assert_eq!(plan.slot_copy, Some((slot, restored.slot_id().unwrap())));
    assert_ne!(restored.slot_id(), Some(slot));
    drop(plan);
    pool.abort(&mut cache, restored, Some(stream)).unwrap();
    drop(checkpoint);
    pool.poll(&mut cache).unwrap();
    evict_and_reclaim_cpu_dram(&mut cache, &[PAGED_ARENA, PER_SEQ_ARENA]);
    assert_eq!(pool.stats(&cache).free_pages, 4);
    assert_eq!(pool.stats(&cache).free_slots, 2);
    close_cpu_test_cache(cache).unwrap();
}

#[test]
fn checkpoint_index_and_safetensors_headers() {
    let dir = if let Some(path) = std::env::var_os("MAKOS_MODEL_DIR") {
        PathBuf::from(path)
    } else {
        let Some(path) = [
            "/models/Qwen4-35B-A3B-FP8",
            "/data/nvme2/lvjf/models/Qwen4-35B-A3B-FP8",
        ]
        .into_iter()
        .map(PathBuf::from)
        .find(|p| p.is_dir()) else {
            eprintln!(
                "optional checkpoint absent: set MAKOS_MODEL_DIR to require the real safetensors gate"
            );
            return;
        };
        path
    };
    let cfg =
        Qwen4Config::from_hf_config(&dir.join("config.json"), RuntimeOptions::default()).unwrap();
    let pkg = package(cfg);
    let mut inputs = StepInputs::default();
    assert_eq!(
        pkg.plan_step(&one_slot(0, &[23, 248319, 10]), &mut inputs)
            .program_name,
        "prefill"
    );
    assert_eq!(word(&inputs, "in_ple_rows", 0), 5415982);
    assert_eq!(word(&inputs, "in_ple_rows", 47), 152055654);
    let verified = verify(pkg.reference_graph()).unwrap();
    let plan = WeightPlan::from_verified(&verified, &pkg.weight_bindings());
    let buffers = inspect(verified.graph()).buffers;
    let shapes: BTreeMap<_, _> = buffers
        .iter()
        .map(|b| (b.name.as_str(), &b.shape))
        .collect();
    let ranks = RankAssignment::single_gpu()
        .validate_for_graph(verified.graph())
        .unwrap();
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("model.safetensors.index.json")).unwrap())
            .unwrap();
    let expected: BTreeSet<_> = index["weight_map"]
        .as_object()
        .unwrap()
        .keys()
        .filter(|n| n.starts_with("model.language_model.") || n.as_str() == "lm_head.weight")
        .cloned()
        .collect();
    let tensors = SafetensorsDir::open(&dir).unwrap();
    let mut actual = BTreeSet::new();
    let mut total = 0;
    for (name, spec) in &plan.weights {
        let resolved = resolve_weight_bind(
            name,
            spec.bind.as_ref().unwrap(),
            spec.dtype,
            spec.size_bytes,
            &tensors,
            &ranks,
        )
        .unwrap();
        let dimensions: Vec<_> = resolved.shape.into_iter().map(DimExpr::Const).collect();
        assert_eq!(shapes[name.as_str()], &dimensions, "{name}");
        total += spec.size_bytes;
        for segment in resolved.segments {
            assert!(actual.insert(segment.source_name));
        }
    }
    assert_eq!(total, 58_351_282_714 - 280);
    assert_eq!(actual.len(), 62_460);
    for name in [
        "layer_multipliers",
        "ngram_heads_offsets",
        "ngram_heads_vocab_sizes",
    ] {
        assert!(actual.insert(format!(
            "model.language_model.layers.1.ple.ple_embedding.{name}"
        )));
    }
    assert_eq!(actual, expected);
    assert_eq!(tensors.bytes_read_from_disk(), 0);
    let compat = dir.join("tokenizer-compat");
    if compat.join("tokenizer.json").is_file() {
        let frontend = TextFrontend::from_dir(&compat).unwrap();
        let tokens = frontend.encode_text("Hello").unwrap();
        assert_eq!(frontend.decode_tokens(&tokens).unwrap(), "Hello");
    }
}

#[test]
fn ple_placement_preserves_bindings_and_state() {
    let device = package(Qwen4Config::default());
    let host = package(Qwen4Config::weightless(RuntimeOptions {
        ple_on_host: true,
        ..Default::default()
    }));
    assert_eq!(device.weight_bindings(), host.weight_bindings());
    let device = device.reference_graph();
    let host = host.reference_graph();
    assert_eq!(
        state_specs_from_graph(&device),
        state_specs_from_graph(&host)
    );
    let device = inspect(&device);
    let host = inspect(&host);
    let changed: Vec<_> = device
        .buffers
        .iter()
        .zip(&host.buffers)
        .filter(|(a, b)| a.kind != b.kind)
        .collect();
    assert_eq!(changed.len(), 1);
    let (a, b) = changed[0];
    assert!(a.name.ends_with(".ngram_embedding"));
    assert_eq!(a.kind["Weight"]["origin"], "External");
    assert_eq!(b.kind["Weight"]["origin"], "HostMapped");
}

#[test]
fn packed_projection_bindings_follow_the_certified_slice_order() {
    let pkg = package(Qwen4Config::default());
    let bindings = pkg.weight_bindings();
    let check = |path: &str, name: &str, parts: &[&str]| {
        let key = format!("{path}.{name}.weight");
        let sources = parts
            .iter()
            .map(|p| WeightBind::tensor(format!("{path}.{p}.weight")))
            .collect();
        assert_eq!(
            bindings.get(&key),
            Some(&WeightBind::concat(0, sources)),
            "{key}"
        );
    };
    for i in 0..40 {
        let path = format!("model.language_model.layers.{i}");
        for branch in ["attn", "mlp"] {
            check(
                &format!("{path}.{branch}_hyper_connection"),
                "down_inject",
                &["input_mix_weight_down", "block_inject_weight"],
            );
        }
        if i % 4 == 3 {
            check(
                &format!("{path}.self_attn"),
                "in_proj",
                &["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"],
            );
        } else {
            check(
                &format!("{path}.linear_attn"),
                "in_proj",
                &["in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"],
            );
        }
        check(
            &format!("{path}.mlp"),
            "shared_input",
            &["shared_expert.gate_proj", "shared_expert.up_proj", "gate"],
        );
        let scalar = format!("{path}.mlp.shared_expert_gate.weight");
        assert_eq!(bindings.get(&scalar), Some(&WeightBind::tensor(&scalar)));
    }
}

#[test]
fn gemm_selects_static_output_width_and_tiles_packed_rows() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let view = inspect(&graph);
    for (k, one_row) in [
        (2048, true),
        (4096, false),
        (8192, true),
        (256, false),
        (512, false),
        (2048, false),
    ] {
        let suffix = if one_row { "_1r" } else { "" };
        let name = format!("gemm_bf16_k{k}{suffix}");
        let op = &view.ops[graph.op_id(&name).unwrap().index()];
        let [gemv, packed] = op.launches.as_slice() else {
            panic!("expected GEMV/GEMM pair")
        };
        let small = gemv.when.unwrap();
        let many = packed.when.unwrap();
        assert_eq!(op.params[small.param.index()].name, "m");
        assert_eq!(small.param, many.param);
        assert_eq!((small.min, small.max, many.min, many.max), (1, 1, 2, 8192));
        let n = DimExpr::param(makos::step::ParamIdx(3));
        let (blocks, threads) = if one_row {
            (n, 256)
        } else if matches!(k, 2048 | 4096) {
            (n.ceil_div(4), 128)
        } else {
            (n.ceil_div(8), 256)
        };
        assert!(
            matches!(&gemv.action, LaunchAction::Kernel { entry, block, grid, .. }
                if entry == &format!("vk_decode_gemv_bf16_k{k}{suffix}")
                    && *block == [threads, 1, 1]
                    && *grid == [blocks, small.param.into(), 1.into()])
        );
        assert!(
            matches!(packed.action, LaunchAction::Gemm { trans_b: true, k: DimExpr::Const(width), .. } if width == k)
        );
    }
    for program in &view.programs {
        let mut projections = 0;
        let mut packed_counts = BTreeMap::new();
        let mut streaming = 0;
        let mut weight_bytes = 0;
        for call in &program.calls {
            let op = &view.ops[call.op.index()];
            if !op.name.starts_with("gemm_bf16_k") {
                continue;
            }
            let CallArg::Buffer { buf, .. } = call.args[1] else {
                panic!("expected weight")
            };
            let [DimExpr::Const(n), DimExpr::Const(k)] = view.buffers[buf.index()].shape.as_slice()
            else {
                panic!("expected a fixed weight matrix")
            };
            assert_eq!(call.args[3], CallArg::Dim((*n).into()));
            if matches!(*n, 260 | 1280 | 9856 | 12352) {
                let input = if *n == 260 { "normalized" } else { "mixed" };
                assert_eq!(
                    call.args[0],
                    CallArg::Buffer {
                        buf: graph.buf_id(input).unwrap(),
                        byte_offset: 0u64.into()
                    }
                );
                let CallArg::Buffer { buf: dst, .. } = call.args[2] else {
                    panic!("expected packed output")
                };
                assert_eq!(view.buffers[dst.index()].shape[1], DimExpr::Const(*n));
                *packed_counts.entry((*n, *k)).or_insert(0) += 1;
            }
            let dim = if *n == 248320 { "seqs" } else { "tokens" };
            assert_eq!(
                call.args[4],
                CallArg::Dim(graph.var_id(dim).unwrap().into())
            );
            if program.name.starts_with("decode") {
                assert_eq!(op.name, format!("gemm_bf16_k{k}_n{n}"));
                let [single, batch, packed] = op.launches.as_slice() else {
                    panic!("expected two decode GEMVs and one GEMM")
                };
                for (launch, bounds) in [(single, (1, 1)), (batch, (2, 8)), (packed, (9, 8192))] {
                    let guard = launch.when.unwrap();
                    assert_eq!(guard.param, makos::step::ParamIdx(4));
                    assert_eq!((guard.min, guard.max), bounds);
                }
                assert!(matches!(single.action, LaunchAction::Kernel { .. }));
                let columns = DimExpr::param(makos::step::ParamIdx(3));
                let (blocks, threads) = if *n <= 1024 {
                    (columns, 32)
                } else {
                    (columns.ceil_div(4), 128)
                };
                assert!(
                    matches!(&batch.action, LaunchAction::Kernel { entry, block, grid, .. }
                        if entry == &format!("vk_decode_gemv_bf16_k{k}_n{n}_batch")
                            && *block == [threads, 1, 1]
                            && *grid == [blocks, 1.into(), 1.into()])
                );
                assert!(
                    matches!(packed.action, LaunchAction::Gemm { trans_b: true, k: DimExpr::Const(width), .. } if width == *k)
                );
            } else {
                let suffix = if *n <= 1024 || *k == 8192 { "_1r" } else { "" };
                assert_eq!(op.name, format!("gemm_bf16_k{k}{suffix}"), "n={n}");
            }
            if *k == 2048 && *n > 1024 {
                streaming += 1;
                weight_bytes += n * k * 2;
            }
            projections += 1;
        }
        assert_eq!(
            packed_counts,
            BTreeMap::from([
                ((260, 8192), 80),
                ((1280, 2048), 40),
                ((9856, 2048), 10),
                ((12352, 2048), 30)
            ])
        );
        assert_eq!((streaming, weight_bytes), (83, 3_190_292_480));
        assert_eq!(projections, 365, "{}", program.name);
    }
}

fn word(inputs: &StepInputs, name: &str, index: usize) -> u32 {
    u32::from_le_bytes(
        inputs.buffers[name][4 * index..4 * index + 4]
            .try_into()
            .unwrap(),
    )
}

fn decode_len(inputs: &StepInputs, seq: usize) -> u32 {
    (seq * 16..(seq + 1) * 16)
        .map(|i| word(inputs, "split_kv_lens", i) * word(inputs, "split_active", i))
        .sum()
}

fn default_page_stride() -> usize {
    RuntimeOptions::default()
        .max_model_len
        .div_ceil(state::TOKENS_PER_PAGE as usize)
}

fn one_slot(start: u32, tokens: &[u32]) -> StepBatch {
    let end = start + tokens.len() as u32;
    let mut pages = vec![0; default_page_stride().max(end.div_ceil(32) as usize)];
    for (i, p) in pages.iter_mut().take(end.div_ceil(32) as usize).enumerate() {
        *p = i as u32;
    }
    StepBatch {
        tokens: tokens.to_vec(),
        positions: (start..end).collect(),
        token_seq_indices: vec![0; tokens.len()],
        seq_lens: vec![end],
        query_lens: vec![tokens.len() as u32],
        page_tables: BTreeMap::from([(state::KV.into(), pages)]),
        slot_ids: BTreeMap::from([(state::SEQUENCE.into(), vec![31])]),
        ..Default::default()
    }
}

#[test]
fn ple_and_gdn_chunk_boundaries_reset_and_advance_history() {
    let pkg = package(Qwen4Config::default());
    let mut out = StepInputs::default();
    let first = one_slot(0, &[23, 248319]);
    assert_eq!(pkg.plan_step(&first, &mut out).program_name, "prefill");
    assert_eq!(out.vars["completed_groups"], 0);
    assert_eq!(word(&out, "in_ple_rows", 0), 5415982);
    assert_eq!(word(&out, "in_ple_rows", 8), 89880827);
    assert_eq!(word(&out, "in_ple_rows", 31), 157832744);
    for name in ["ple_sources", "gdn_sources", "matrix_sources"] {
        assert!(out.buffers[name].iter().all(|&b| b == 0));
    }
    for (i, row) in [11, 14, 17, 0, 12, 15, 18, 1].into_iter().enumerate() {
        assert_eq!(word(&out, "ple_taps", i), row);
    }
    for (i, row) in [3, 4, 5, 0, 4, 5, 0, 1].into_iter().enumerate() {
        assert_eq!(word(&out, "gdn_taps", i), row);
    }
    for (i, row) in [10, 11, 0, 1, 2, 3].into_iter().enumerate() {
        assert_eq!(word(&out, "gdn_tail", 6 + i), row);
    }
    assert_eq!(word(&out, "ple_destinations", 35), 31 * 7880 + 17);
    assert_eq!(word(&out, "gdn_destinations", 11), 31 * 7880 + 5);
    assert_eq!(word(&out, "matrix_destinations", 511), 31 * 7880 + 255);
    let next = one_slot(2, &[10]);
    assert_eq!(pkg.plan_step(&next, &mut out).program_name, "decode");
    assert_eq!(word(&out, "in_ple_rows", 0), 9458220);
    assert_eq!(word(&out, "in_ple_rows", 8), 86700434);
    assert_eq!(word(&out, "in_ple_rows", 15), 152055654);
    assert_eq!(word(&out, "gdn_destinations", 6), 31 * 7880);
    assert_eq!(word(&out, "gdn_direct_dests", 0), 31 * 985);
    for key in ["gdn_sources", "gdn_tail", "matrix_sources", "compact_slots"] {
        assert!(!out.buffers.contains_key(key));
    }
    assert_eq!(word(&out, "ple_sources", 31), 0);
    assert_eq!(word(&out, "ple_sources", 32), 31 * 7880 + 14);
    assert_eq!(
        pkg.plan_step(&one_slot(0, &[10]), &mut out).program_name,
        "decode"
    );
    assert_eq!(word(&out, "in_ple_rows", 15), 159263319);
    assert_eq!(
        pkg.plan_step(&one_slot(1, &[248044, 10]), &mut out)
            .program_name,
        "prefill"
    );
    assert_eq!(word(&out, "in_ple_rows", 31), 159263319);
}

#[test]
fn invalid_batch_does_not_dispatch_or_advance_ple() {
    let config = Qwen4Config::default();
    let invalid_slot = config.runtime.per_seq_slots;
    let pkg = package(config);
    let mut out = StepInputs::default();
    let mut bad = one_slot(0, &[23]);
    assert_eq!(pkg.plan_step(&bad, &mut out).program_name, "decode");
    let mut reject = |b: &StepBatch| {
        assert_eq!(pkg.plan_step(b, &mut out).program_name, "invalid_batch");
        assert!(out.vars.is_empty());
        assert!(out.buffers.is_empty());
    };
    reject(&one_slot(1, &[248320]));
    reject(&one_slot(2, &[1]));
    reject(&StepBatch::default());
    bad.positions[0] = 1;
    reject(&bad);
    bad.positions[0] = 0;
    let mut bad_pad = one_slot(0, &[0, 0]);
    bad_pad.slot_ids.get_mut(state::SEQUENCE).unwrap()[0] = 0;
    reject(&bad_pad);
    bad.slot_ids.get_mut(state::SEQUENCE).unwrap()[0] = invalid_slot;
    reject(&bad);
    bad.slot_ids.get_mut(state::SEQUENCE).unwrap()[0] = 1;
    bad.page_tables.get_mut(state::KV).unwrap()[0] = 262_144;
    reject(&bad);
    bad.page_tables.clear();
    reject(&bad);
    assert_eq!(
        pkg.plan_step(&one_slot(1, &[248319]), &mut out)
            .program_name,
        "decode"
    );
    assert_eq!(word(&out, "in_ple_rows", 15), 157832744);
}

#[test]
fn qsa_decode_buckets_only_the_score_stride() {
    for (context, end, width) in [
        (16384usize, 2051u32, 512usize),
        (16384, 2052, 1024),
        (16384, 4096, 1024),
        (16384, 4101, 2048),
        (16384, 8196, 4096),
        (16384, 16384, 4096),
        (5999, 5999, 1500),
    ] {
        let opts = RuntimeOptions {
            max_model_len: context,
            ..Default::default()
        };
        let pkg = package(Qwen4Config::weightless(opts));
        let mut batch = one_slot(end - 1, &[42]);
        batch
            .page_tables
            .get_mut(state::KV)
            .unwrap()
            .truncate(context.div_ceil(32));
        batch
            .seq_custom_inputs
            .push(std::sync::Arc::new(BTreeMap::from([(
                "ple_prev_ids".to_string(),
                vec![0; 8],
            )])));
        let mut out = StepInputs::default();
        assert_eq!(pkg.plan_step(&batch, &mut out).program_name, "decode");
        assert_eq!(out.vars["max_groups"], width as u64);
        assert_eq!(out.buffers["i_rows"].len(), 2 * width * 4);
        assert_eq!(word(&out, "positions", 0), end - 1);
        assert_eq!(decode_len(&out, 0), 2048 + end % 4);
        let stride = width.next_power_of_two();
        assert_eq!(out.vars["group_stride"], stride as u64);
        assert_eq!(out.buffers["group_rows"].len(), 2 * stride * 4);
        let n = end / 4;
        let last = n - 1;
        assert_eq!(
            word(&out, "i_rows", last as usize),
            2640 * (last / 8) + last % 8
        );
        if n < width as u32 {
            assert_eq!(word(&out, "i_rows", n as usize), 0);
            assert_eq!(word(&out, "ranks", n as usize), n);
        }
    }
}

#[test]
fn qsa_upper_bounds_sparse_selection_and_empty_segment() {
    let pkg = package(Qwen4Config::weightless(RuntimeOptions {
        max_model_len: 1_048_576,
        ..Default::default()
    }));
    let mut out = StepInputs::default();
    let mut batch = one_slot(1048574, &[1, 2]);
    batch
        .seq_custom_inputs
        .push(std::sync::Arc::new(BTreeMap::from([(
            "ple_prev_ids".to_string(),
            vec![0; 8],
        )])));
    let pages = batch.page_tables.get_mut(state::KV).unwrap();
    pages[32767] = 262_143;
    pages.resize(65536, 0);
    batch.slot_ids.get_mut(state::SEQUENCE).unwrap().push(0);
    batch.seq_lens.push(0);
    batch.query_lens.push(0);
    assert_eq!(pkg.plan_step(&batch, &mut out).program_name, "prefill");
    assert_eq!(out.vars["max_groups"], 262144);
    assert_eq!(out.vars["completed_groups"], 1);
    assert_eq!(word(&out, "kv_rows", 3), 660 * 262_143 + 63);
    assert_eq!(word(&out, "ranks", 262143), 262143);
    assert_eq!(word(&out, "i_rows", 262143), 2640 * 262_143 + 7);
    assert_eq!(word(&out, "group_rows", 262143), 165 * 262_143 + 7);
    assert_eq!(word(&out, "counts", 0), 512);
    assert_eq!(word(&out, "tails", 0), 165 * 262_143 + 7);
    assert_eq!(word(&out, "tails", 1), 0);
    assert_eq!(word(&out, "kv_lens", 0), 2051);
    assert_eq!(word(&out, "kv_lens", 1), 2048);
    assert_eq!(word(&out, "tail_indices", 1), 8192);
    assert_eq!(word(&out, "tail_rows", 1), 0);
    assert!(!out.buffers.contains_key("compact_slots"));
    assert_eq!(word(&out, "matrix_destinations", 512), 0);
}

#[test]
fn gdn_direct_taps_and_tail_resolve_short_mixed_segments() {
    let pkg = package(Qwen4Config::default());
    let lengths = [1u32, 2, 3, 0, 4, 1];
    let bases = [4, 1, 0, 0, 2, 0];
    let slots = [4, 1, 6, 0, 3, 0];
    let tokens = lengths.iter().sum::<u32>();
    let prefix = std::sync::Arc::new(BTreeMap::from([(
        "prefix_tail_tokens_u32".into(),
        [u32::MAX.to_le_bytes(), 42u32.to_le_bytes()].concat(),
    )]));
    let batch = StepBatch {
        tokens: vec![42; tokens as usize],
        positions: lengths
            .iter()
            .zip(bases)
            .flat_map(|(&q, base)| base..base + q)
            .collect(),
        token_seq_indices: lengths
            .iter()
            .enumerate()
            .flat_map(|(s, &q)| std::iter::repeat_n(s as u32, q as usize))
            .collect(),
        seq_lens: lengths
            .iter()
            .zip(bases)
            .map(|(&q, base)| base + q)
            .collect(),
        query_lens: lengths.to_vec(),
        page_tables: BTreeMap::from([(
            state::KV.into(),
            (0..(lengths.len() * default_page_stride()) as u32).collect(),
        )]),
        slot_ids: BTreeMap::from([(state::SEQUENCE.into(), slots.to_vec())]),
        seq_custom_inputs: vec![prefix; lengths.len()],
        ..Default::default()
    };
    let mut out = StepInputs::default();
    assert_eq!(pkg.plan_step(&batch, &mut out).program_name, "prefill");
    assert_eq!(word(&out, "gdn_sources", 4), 0);
    assert_eq!(word(&out, "gdn_sources", 5), 0);
    let mut start = 0;
    for (s, len) in lengths.into_iter().enumerate() {
        // Resolve a virtual row back to a sequence-local position, including
        // the history suffix. No lag may leak into a neighboring segment.
        let relative = |row: u32| {
            if row < tokens {
                assert!((start..start + len).contains(&row));
                (row - start) as i32
            } else {
                let lag = row - tokens - 1;
                assert_eq!(lag / 3, s as u32);
                (lag % 3) as i32 - 3
            }
        };
        for i in 0..len {
            for tap in 0..4 {
                let row = word(&out, "gdn_taps", (start + i) as usize * 4 + tap);
                assert_eq!(relative(row), i as i32 + tap as i32 - 3);
            }
        }
        for chunk in 0..6 {
            let idx = 6 * (s + 1) + chunk;
            let code = word(&out, "gdn_tail", idx);
            let lag = 3 - chunk as u32 / 2;
            assert_eq!(relative(code / 2), len as i32 - lag as i32);
            assert_eq!(code % 2, chunk as u32 % 2);
            let dest = if slots[s] != 0 {
                slots[s] * 7880 + chunk as u32
            } else {
                0
            };
            assert_eq!(word(&out, "gdn_destinations", idx), dest);
            assert_eq!(
                word(&out, "gdn_sources", idx),
                if bases[s] >= lag { dest } else { 0 }
            );
        }
        start += len;
    }
}

fn assert_wy_partition(inputs: &StepInputs, counts: &[u32]) {
    assert_eq!(inputs.buffers["wy_seq_starts"].len(), 4 * counts.len());
    assert_eq!(inputs.buffers["wy_seq_counts"].len(), 4 * counts.len());
    let mut start = 0;
    for (s, &count) in counts.iter().enumerate() {
        assert!(count > 0);
        assert_eq!(word(inputs, "wy_seq_starts", s), start);
        assert_eq!(word(inputs, "wy_seq_counts", s), count);
        start += count;
    }
    assert_eq!(inputs.vars["gdn_chunks"], u64::from(start));
    assert_eq!(
        inputs.buffers["gdn_chunk_rows"].len(),
        start as usize * 64 * 4
    );
}

#[test]
fn wy_mixed_tail_gather_and_absolute_reset() {
    let pkg = package(Qwen4Config::default());
    let mut out = StepInputs::default();
    let mut batch = one_slot(0, &[42; 65]);
    batch.tokens.extend([7; 130]);
    batch.positions.extend(64..194);
    batch.token_seq_indices.extend([2; 130]);
    batch.query_lens.extend([0, 130]);
    batch.seq_lens.extend([0, 194]);
    batch
        .slot_ids
        .get_mut(state::SEQUENCE)
        .unwrap()
        .extend([0, 7]);
    let pages = batch.page_tables.get_mut(state::KV).unwrap();
    pages.resize(3 * default_page_stride(), 0);
    let start = 2 * default_page_stride();
    pages[start..start + 7].copy_from_slice(&[3, 4, 5, 6, 7, 8, 9]);
    batch.seq_custom_inputs.resize_with(3, || {
        std::sync::Arc::new(BTreeMap::from([("ple_prev_ids".into(), vec![0; 8])]))
    });
    assert_eq!(
        pkg.plan_step(&batch, &mut out).program_name,
        "prefill_grouped"
    );
    assert_wy_partition(&out, &[2, 1, 3]);
    assert_eq!(word(&out, "gdn_sentinel", 0), 195);
    // Fresh, empty, then continued. Empty queries keep their own all-padding
    // interval but can neither read nor commit a physical matrix.
    for i in 0..256 {
        assert_eq!(word(&out, "matrix_sources", 256 + i), 0);
        assert_eq!(
            word(&out, "matrix_destinations", 256 + i),
            31 * 7880 + i as u32
        );
        assert_eq!(word(&out, "matrix_sources", 512 + i), 0);
        assert_eq!(word(&out, "matrix_destinations", 512 + i), 0);
        assert_eq!(word(&out, "matrix_sources", 768 + i), 7 * 7880 + i as u32);
        assert_eq!(
            word(&out, "matrix_destinations", 768 + i),
            7 * 7880 + i as u32
        );
    }
    let mut seen = BTreeSet::new();
    for (chunk, (start, len)) in [(0, 64), (64, 1), (0, 0), (65, 64), (129, 64), (193, 2)]
        .into_iter()
        .enumerate()
    {
        for t in 0..64 {
            let pos = 64 * chunk + t;
            let dst = word(&out, "gdn_chunk_rows", pos);
            if t < len {
                assert_eq!(dst as usize, start + t);
                assert_eq!(word(&out, "gdn_source_rows", dst as usize), pos as u32);
                assert!(seen.insert(dst));
            } else {
                assert_eq!(dst, 195);
            }
        }
    }
    assert_eq!(seen.len(), 195);
    for n in [1, 2, 4, 8, 16] {
        for i in 0..32 * n {
            let b = i / (n * n);
            let expected = (2 * n * b + n + (i / n) % n) * 64 + 2 * n * b + i % n;
            assert_eq!(word(&out, "gdn_indices", 32 * (n - 1) + i), expected as u32);
        }
    }
}

#[test]
fn wy_full_batch_runs_one_persistent_launch_per_layer() {
    let pkg = package(Qwen4Config::default());
    let graph = pkg.reference_graph();
    let view = inspect(&graph);
    let mut out = StepInputs::default();
    let batch = one_slot(0, &[42; 8192]);
    assert_eq!(
        pkg.plan_step(&batch, &mut out).program_name,
        "prefill_grouped"
    );
    assert_wy_partition(&out, &[128]);
    assert_eq!(word(&out, "gdn_chunk_rows", 8191), 8191);
    assert_eq!(word(&out, "gdn_source_rows", 8191), 8191);
    let recurrent = graph.op_id("gdn_wy_chunked_mma").unwrap();
    let launches = &view.ops[recurrent.index()].launches;
    assert_eq!(launches.len(), 1);
    assert!(launches[0].when.is_none());
    let seqs = graph.var_id("seqs").unwrap();
    let chunks = graph.var_id("gdn_chunks").unwrap();
    let buf = |name: &str, byte_offset| CallArg::Buffer {
        buf: graph.buf_id(name).unwrap(),
        byte_offset,
    };
    let input = graph.op_id("gemm_bf16_k2048").unwrap();
    let log_gates = graph.op_id("gdn_log_gates").unwrap();
    let fused = graph.op_id("fused_gdn_silu_qk_norm_prefill").unwrap();
    let gather = graph.op_id("gdn_wy_gather_out").unwrap();
    let commit = graph.op_id("gdn_matrix_commit").unwrap();
    for program in &view.programs {
        let mut count = 0;
        let mut projected = None;
        for [gates, load, conv, history, activation, matrix, prefix, pack] in
            program.calls.array_windows()
        {
            if activation.op != fused {
                continue;
            }
            assert_eq!(gates.op, log_gates);
            assert_eq!(load.op, graph.op_id("gdn_conv_load").unwrap());
            assert_eq!(conv.op, graph.op_id("gdn_conv_prefill_direct").unwrap());
            assert_eq!(history.op, graph.op_id("gdn_conv_commit").unwrap());
            assert_eq!(prefix.op, graph.op_id("gdn_wy_prefix").unwrap());
            assert_eq!(pack.op, graph.op_id("gdn_wy_pack_chunk_fast").unwrap());
            assert_eq!(matrix.op, graph.op_id("gdn_matrix_load").unwrap());
            assert_eq!(matrix.args[1], buf("matrix_sources", 1024u64.into()));
            assert_eq!(matrix.args[2], buf("compact_matrix", 0u64.into()));
            assert_eq!(matrix.args[3], CallArg::Dim(seqs * 256));
            let tokens = graph.var_id("tokens").unwrap();
            let hist_cap = graph.var_id("seqs").unwrap() * 3 + 1;
            assert_eq!(gates.args.len(), 6);
            assert_eq!(load.args[1], buf("gdn_sources", 16u64.into()));
            assert_eq!(load.args[2], buf("normalized", tokens * 16384));
            assert_eq!(load.args[3], CallArg::Dim(hist_cap.clone() * 2));
            assert_eq!(conv.args[0], gates.args[0]);
            assert_eq!(conv.args[1], load.args[2]);
            assert_eq!(conv.args[3], buf("gdn_taps", 0u64.into()));
            assert_eq!(conv.args[4], activation.args[0]);
            assert_eq!(conv.args[5], gates.args[5]);
            assert_eq!(conv.args[6], CallArg::Dim(hist_cap));
            assert_eq!(history.args[..2], conv.args[..2]);
            assert_eq!(history.args[2], buf("gdn_tail", 0u64.into()));
            assert_eq!(history.args[3], buf("gdn_destinations", 0u64.into()));
            assert_eq!(history.args[4], load.args[0]);
            assert_eq!(history.args[7..], conv.args[5..]);
            assert_eq!(activation.args[1], buf("active", 0u64.into()));
            assert_eq!(activation.args[2], buf("normalized", 0u64.into()));
            assert_eq!(activation.args[4], gates.args[5]);
            assert_eq!(gates.args[3..5], prefix.args[..2]);
            assert_eq!(activation.args[3], pack.args[0]);
            assert_eq!(activation.args[2], pack.args[1]);
        }
        for [first, second, after] in program.calls.array_windows() {
            if second.op == log_gates {
                assert_eq!(first.op, input);
                assert_eq!(first.args[3], CallArg::Dim(12352u64.into()));
                assert_eq!(first.args[2], second.args[0]);
                projected = Some(&first.args[2]);
            }
            if first.op == gather {
                assert_eq!(second.op, commit);
                assert_eq!(Some(&first.args[2]), projected.take());
                assert_eq!(after.args[0], first.args[4]);
            }
            if first.op != recurrent {
                continue;
            }
            assert_eq!(second.op, gather);
            assert_eq!(after.op, commit);
            for (i, name) in ["u", "w", "q", "a_qk", "k_scaled_t"]
                .into_iter()
                .enumerate()
            {
                assert_eq!(
                    first.args[i],
                    buf(&format!("wy_{name}_{count}"), 0u64.into())
                );
            }
            for (i, name) in [
                "wy_prefix",
                "wy_decay",
                "wy_seq_starts",
                "wy_seq_counts",
                "compact_matrix",
            ]
            .into_iter()
            .enumerate()
            {
                assert_eq!(first.args[5 + i], buf(name, 0u64.into()));
            }
            assert_eq!(
                first.args[10],
                buf(&format!("wy_o_chunk_{count}"), 0u64.into())
            );
            assert_eq!(first.args[11], CallArg::Dim(chunks.into()));
            assert_eq!(first.args[12], CallArg::Dim(seqs.into()));
            assert_eq!(second.args[0], first.args[10]);
            assert_eq!(after.args[0], first.args[9]);
            assert_eq!(after.args[1], buf("matrix_destinations", 1024u64.into()));
            assert_eq!(after.args[3], CallArg::Dim(seqs * 256));
            count += 1;
        }
        assert_eq!(
            count,
            if program.name.starts_with("decode") {
                0
            } else {
                30
            }
        );
    }
}

#[test]
fn padded_decode_and_all_pad_graph_warmup_isolate_mutable_state() {
    let defaults = RuntimeOptions::default();
    let mut out = StepInputs::default();
    let stride = default_page_stride();
    for (per_seq_slots, slots) in [
        (defaults.per_seq_slots, vec![1]),
        (defaults.per_seq_slots, vec![1, 0, 0, 0]),
        (defaults.per_seq_slots, (1..=8).collect()),
        (defaults.per_seq_slots, (1..=15).collect()),
        (defaults.per_seq_slots, (1..=16).collect()),
        (defaults.per_seq_slots, vec![0; 16]),
        (defaults.per_seq_slots, (1..=23).collect()),
        (defaults.per_seq_slots, (1..=24).collect()),
        (defaults.per_seq_slots, vec![0; 24]),
        (defaults.per_seq_slots, (1..=31).collect()),
        (32, (1..=31).collect()),
        (defaults.per_seq_slots, (1..=32).collect()),
        (defaults.per_seq_slots, (1..=64).collect()),
        (defaults.per_seq_slots, vec![0; 64]),
        (160, (1..=96).collect()),
        (160, vec![0; 96]),
    ] {
        let pkg = package(Qwen4Config::weightless(RuntimeOptions {
            per_seq_slots,
            max_batch_seqs: slots.len(),
            ..defaults
        }));
        let seqs = slots.len();
        let mut pages = vec![0; seqs * stride];
        for (s, &slot) in slots.iter().enumerate() {
            pages[s * stride] = if slot == 0 { 262_143 } else { 4 + slot };
        }
        let mut batch = StepBatch {
            tokens: vec![0; seqs],
            positions: vec![0; seqs],
            token_seq_indices: (0..seqs as u32).collect(),
            seq_lens: vec![1; seqs],
            query_lens: vec![1; seqs],
            page_tables: BTreeMap::from([(state::KV.into(), pages)]),
            slot_ids: BTreeMap::from([(state::SEQUENCE.into(), slots.clone())]),
            ..Default::default()
        };
        let grouped = seqs >= 16;
        let expected = if grouped { "decode_grouped" } else { "decode" };
        assert_eq!(pkg.plan_step(&batch, &mut out).program_name, expected);
        assert_eq!(out.vars["tokens"], seqs as u64);
        assert_eq!(out.vars["seqs"], seqs as u64);
        assert_eq!(out.vars["completed_groups"], 0);
        assert_eq!(out.buffers["group_rows"].len(), seqs.max(2) * 512 * 4);
        assert_eq!(out.buffers.len(), if grouped { 31 } else { 29 });
        for (name, words) in [("moe_ids", 2304), ("ceil_tiles", 65537)] {
            assert_eq!(
                out.buffers.get(name).map(Vec::len),
                grouped.then_some(words * 4)
            );
        }
        assert!(!out.vars.contains_key("gdn_chunks"));
        for name in [
            "index_rows",
            "gdn_tril",
            "gdn_indices",
            "gdn_chunk_rows",
            "gdn_taps",
            "gdn_sources",
            "gdn_tail",
            "matrix_sources",
            "matrix_destinations",
            "compact_slots",
            "tail_indices",
        ] {
            assert!(!out.buffers.contains_key(name), "{name}");
        }
        let mut kv_rows = BTreeSet::new();
        for (s, &slot) in slots.iter().enumerate() {
            let page = batch.page_tables[state::KV][s * stride];
            let k = word(&out, "kv_rows", 2 * s);
            let v = word(&out, "kv_rows", 2 * s + 1);
            if slot == 0 && slots[..s].contains(&0) {
                let null = 660 * 262_143 + 64;
                assert_eq!([k, v], [null; 2]);
            } else {
                assert_eq!(k, 660 * page);
                assert_eq!(v, k + 32);
                assert!(kv_rows.insert(k) && kv_rows.insert(v));
            }
            assert_eq!(decode_len(&out, s), 1);
            assert_eq!(word(&out, "tails", s), 165 * page);
            assert_eq!(word(&out, "tail_rows", s), 126080 * slot);
            assert_eq!(word(&out, "active", s), f32::from(slot != 0).to_bits());
            assert_eq!(
                &out.buffers["in_ple_rows"][64 * s..64 * (s + 1)],
                &out.buffers["in_ple_rows"][..64]
            );
            for i in 0..32 {
                let code = word(&out, "gdn_direct_dests", s * 32 + i);
                assert_eq!(code, if slot == 0 { 0 } else { slot * 985 + i as u32 });
            }
            for (prefix, chunks) in [("ple", 18), ("gdn", 6)] {
                for i in 0..chunks {
                    let index = (s + 1) * chunks + i;
                    if prefix == "ple" {
                        assert_eq!(word(&out, "ple_sources", index), 0);
                    }
                    let dst = word(&out, &format!("{prefix}_destinations"), index);
                    assert_eq!(dst, if slot == 0 { 0 } else { 7880 * slot + i as u32 });
                }
            }
        }
        if seqs > 1 && slots[0] != 0 {
            batch.page_tables.get_mut(state::KV).unwrap()[stride] = 5;
            assert_eq!(
                pkg.plan_step(&batch, &mut out).program_name,
                "invalid_batch"
            );
            batch.page_tables.get_mut(state::KV).unwrap()[stride] = 6;
            batch.slot_ids.get_mut(state::SEQUENCE).unwrap()[1] = 1;
            assert_eq!(
                pkg.plan_step(&batch, &mut out).program_name,
                "invalid_batch"
            );
        }
    }
}

#[test]
fn prefix_tail_tokens_hydrate_ple_after_a_vericache_block() {
    let pkg = package(Qwen4Config::default());
    let mut out = StepInputs::default();
    let mut chunk = one_slot(512, &[10, 11]);
    let tail = |ids: [u32; 2]| {
        ids.into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>()
    };
    let hydrate =
        |bytes| std::sync::Arc::new(BTreeMap::from([("prefix_tail_tokens_u32".into(), bytes)]));
    for malformed in [vec![0; 7], vec![0; 9], tail([248320, 0])] {
        chunk.seq_custom_inputs = vec![hydrate(malformed)];
        assert_eq!(
            pkg.plan_step(&chunk, &mut out).program_name,
            "invalid_batch"
        );
        assert!(out.buffers.is_empty());
    }
    chunk.seq_custom_inputs = vec![hydrate(tail([23, 248319]))];
    assert_eq!(pkg.plan_step(&chunk, &mut out).program_name, "prefill");
    assert_eq!(word(&out, "in_ple_rows", 0), 9458220);
    assert_eq!(word(&out, "in_ple_rows", 8), 86700434);
    assert_eq!(word(&out, "matrix_sources", 256), 31 * 7880);
    let resumed = out.buffers["in_ple_rows"].clone();
    assert_eq!(
        pkg.plan_step(&one_slot(514, &[12]), &mut out).program_name,
        "decode"
    );
    let next = out.buffers["in_ple_rows"].clone();
    assert_eq!(
        pkg.plan_step(&one_slot(0, &[23, 248319, 10, 11, 12]), &mut out)
            .program_name,
        "prefill"
    );
    assert_eq!(resumed, out.buffers["in_ple_rows"][128..256]);
    assert_eq!(next, out.buffers["in_ple_rows"][256..]);
    let second = out.buffers["in_ple_rows"][64..128].to_vec();
    let mut single = one_slot(1, &[248319]);
    single.seq_custom_inputs = vec![hydrate(tail([u32::MAX, 23]))];
    assert_eq!(pkg.plan_step(&single, &mut out).program_name, "decode");
    assert_eq!(out.buffers["in_ple_rows"], second);
}

#[test]
fn packed_shared_projection_feeds_routing_and_merge_in_every_program() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let view = inspect(&graph);
    let buffer = |name: &str| CallArg::Buffer {
        buf: graph.buf_id(name).unwrap(),
        byte_offset: 0u64.into(),
    };
    for program in &view.programs {
        let (merge, weights) = match program.name.as_str() {
            "decode" | "decode_grouped" => ("fused_moe_merge_hc_add", 1),
            "prefill" => ("moe_merge", 1),
            "prefill_grouped" => ("moe_group_merge", 2),
            name => panic!("unexpected program {name}"),
        };
        let mut layer = 0;
        for (i, call) in program.calls.iter().enumerate() {
            let weight = |name: &str| {
                buffer(&format!(
                    "model.language_model.layers.{layer}.mlp.{name}.weight"
                ))
            };
            match view.ops[call.op.index()].name.as_str() {
                "moe_route" => {
                    let projection = &program.calls[i - 1];
                    assert_eq!(projection.args[1], weight("shared_input"));
                    assert_eq!(projection.args[2], buffer("shared_input"));
                    assert_eq!(call.args[0], projection.args[2]);
                    assert_eq!(call.args[1], buffer("selected_experts"));
                    assert_eq!(call.args[2], buffer("routing_weights"));
                }
                "swiglu" => {
                    assert_eq!(call.args[0], buffer("shared_input"));
                    assert_eq!(call.args[1], buffer("shared_act"));
                    let [down, gate, combine] = program.calls[i + 1..].first_chunk().unwrap();
                    assert_eq!(down.args[0], call.args[1]);
                    assert_eq!(down.args[1], weight("shared_expert.down_proj"));
                    assert_eq!(down.args[2], buffer("shared_out"));
                    assert_eq!(gate.args[0], buffer("mixed"));
                    assert_eq!(gate.args[1], weight("shared_expert_gate"));
                    assert_eq!(gate.args[2], buffer("shared_router"));
                    assert_eq!(view.ops[combine.op.index()].name, merge);
                    assert_eq!(combine.args[weights], buffer("routing_weights"));
                    assert_eq!(combine.args[weights + 1], down.args[2]);
                    assert_eq!(combine.args[weights + 2], gate.args[2]);
                    if merge != "moe_group_merge" {
                        assert_eq!(combine.args[0], buffer(&format!("expert_out_{layer}")));
                    }
                    layer += 1;
                }
                _ => {}
            }
        }
        assert_eq!(layer, 40, "{}", program.name);
    }
}

#[test]
fn grouped_experts_pad_routing_but_gather_only_real_destinations() {
    let graph = package(Qwen4Config::default()).reference_graph();
    let view = inspect(&graph);
    let tokens = DimExpr::var(graph.var_id("tokens").unwrap());
    let chunks = tokens.clone().ceil_div(16);
    let tiles = tokens.clone().clamp(0, 32) * 8 + tokens.clone().clamp(32, 8192 - 32).ceil_div(4);
    let buffer = |name: &str| CallArg::Buffer {
        buf: graph.buf_id(name).unwrap(),
        byte_offset: 0u64.into(),
    };
    let groups = tokens.clone().ceil_div(256);
    for (name, shape) in [
        ("moe_prefix", [groups.clone(), 4096.into()]),
        ("moe_group_sums", [groups.clone(), 256.into()]),
        ("moe_group_bases", [32.into(), 256.into()]),
        ("moe_pad_rows", [256.into(), 32.into()]),
    ] {
        assert_eq!(
            view.buffers[graph.buf_id(name).unwrap().index()].shape,
            shape
        );
    }
    assert!(graph.buf_id("moe_act").is_none());
    for name in ["moe_gate", "moe_up"] {
        assert_eq!(
            view.buffers[graph.buf_id(name).unwrap().index()].shape,
            [tiles.clone() * 32, 512.into()]
        );
    }
    let padded = buffer("moe_experts_pad");
    let destinations = buffer("moe_destinations");
    for name in ["moe_experts_pad", "moe_destinations"] {
        let id = graph.buf_id(name).unwrap();
        assert_eq!(view.buffers[id.index()].shape, [chunks.clone(), 128.into()]);
    }
    for program in ["decode_grouped", "prefill_grouped"] {
        let grouped = view.programs.iter().find(|p| p.name == program).unwrap();
        let (tiles, swiglu_tiles, tile_rows, tile_experts) = if program == "decode_grouped" {
            let s = DimExpr::var(graph.var_id("seqs").unwrap());
            let pairs = s.clone().clamp(0, 32) * 4 + s.clamp(33, 63).ceil_div(4);
            let name = "moe_tile_experts_m16";
            assert_eq!(
                view.buffers[graph.buf_id(name).unwrap().index()].shape,
                [pairs.clone() * 2]
            );
            (pairs.clone() * 2, pairs, 16, buffer(name))
        } else {
            (tiles.clone(), tiles.clone(), 32, buffer("moe_tile_experts"))
        };
        let padded_rows = tiles.clone() * tile_rows;
        let mut layer = 0;
        let mut projections = ["gate", "up"].into_iter();
        for call in &grouped.calls {
            let op = &view.ops[call.op.index()];
            let args = &call.args;
            let dim = match op.name.trim_end_matches("_m16") {
                "moe_pad_experts_16" => {
                    assert_eq!(args[0], buffer("selected_experts"));
                    assert_eq!(args[1], padded);
                    assert_eq!(args[2], CallArg::Dim(tokens.clone()));
                    &chunks
                }
                "moe_group_histogram" => {
                    assert_eq!(args[0], padded);
                    assert_eq!(args[2], buffer("moe_hist"));
                    &chunks
                }
                "moe_group_prefix" => {
                    assert_eq!(args[0], buffer("moe_hist"));
                    assert_eq!(args[1], buffer("moe_prefix"));
                    assert_eq!(args[2], buffer("moe_group_sums"));
                    assert_eq!(args[3], CallArg::Dim(chunks.clone()));
                    &groups
                }
                "moe_group_counts" => {
                    assert_eq!(args[0], buffer("moe_group_sums"));
                    assert_eq!(args[1], buffer("moe_group_bases"));
                    assert_eq!(args[2], buffer("moe_counts"));
                    &groups
                }
                "moe_group_offsets" => {
                    assert_eq!(args[2], buffer("moe_counts"));
                    assert_eq!(args[3], buffer("moe_ids"));
                    assert_eq!(args[4], buffer("moe_pad_rows"));
                    continue;
                }
                "moe_group_sort" => {
                    assert_eq!(args[0], padded);
                    assert_eq!(args[1], buffer("moe_prefix"));
                    assert_eq!(args[2], buffer("moe_group_bases"));
                    assert_eq!(args[5], destinations);
                    &chunks
                }
                "moe_group_init" => {
                    assert_eq!(layer, 0);
                    assert_eq!(args[3], buffer("moe_sorted"));
                    assert_eq!(args[4], buffer("moe_sorted_scales"));
                    &tiles
                }
                "moe_group_clear" => {
                    assert!(layer > 0);
                    assert_eq!(args[0], buffer("moe_pad_rows"));
                    assert_eq!(args[2], buffer("moe_sorted"));
                    assert_eq!(args[3], buffer("moe_sorted_scales"));
                    &padded_rows
                }
                "moe_pack_e4m3" => {
                    assert_eq!(args[2], destinations);
                    assert_eq!(args[3], buffer("moe_sorted"));
                    assert_eq!(args[4], buffer("moe_sorted_scales"));
                    assert_eq!(args[5], CallArg::Dim(tokens.clone()));
                    &padded_rows
                }
                "moe_group_merge" | "moe_unpack_bf16" => {
                    assert_eq!(args[0], buffer(&format!("moe_down_{layer}")));
                    assert_eq!(args[1], destinations);
                    if program == "decode_grouped" {
                        assert_eq!(args[2], buffer(&format!("expert_out_{layer}")));
                    } else {
                        assert_eq!(args[2], buffer("routing_weights"));
                    }
                    layer += 1;
                    &tokens
                }
                "moe_fp8_grouped_gate_up_mma" => {
                    let projection = projections.next().unwrap();
                    let path = format!(
                        "model.language_model.layers.{layer}.mlp.experts.{projection}_proj"
                    );
                    assert_eq!(args[0], buffer("moe_sorted"));
                    assert_eq!(args[1], tile_experts);
                    assert_eq!(args[2], buffer("moe_sorted_scales"));
                    assert_eq!(args[3], buffer(&format!("{path}.weight")));
                    assert_eq!(args[4], buffer(&format!("{path}.weight_scale_inv")));
                    assert_eq!(args[5], buffer(&format!("moe_{projection}")));
                    &tiles
                }
                "moe_group_swiglu" => {
                    assert_eq!(projections.next(), None);
                    projections = ["gate", "up"].into_iter();
                    assert_eq!(args[0], buffer("moe_gate"));
                    assert_eq!(args[1], buffer("moe_up"));
                    assert_eq!(args[2], buffer("moe_quantized"));
                    assert_eq!(args[3], buffer("moe_act_scale"));
                    &swiglu_tiles
                }
                "moe_fp8_quant_act_e4m3" => {
                    assert_eq!(args[0], buffer("mixed"));
                    &tokens
                }
                "moe_fp8_grouped_down_mma" => {
                    assert_eq!(args[0], buffer("moe_quantized"));
                    assert_eq!(args[1], tile_experts);
                    assert_eq!(args[2], buffer("moe_act_scale"));
                    &tiles
                }
                "moe_group_tiles" => {
                    assert_eq!(args[2], tile_experts);
                    &tiles
                }
                _ => continue,
            };
            assert_eq!(args.last(), Some(&CallArg::Dim(dim.clone())));
        }
        assert_eq!(layer, 40);
    }
}

#[test]
fn grouped_prefill_dispatch_and_immutable_routing_tables() {
    let pkg = package(Qwen4Config::default());
    let mut out = StepInputs::default();
    for (tokens, program) in [
        (15, "prefill"),
        (16, "prefill_grouped"),
        (17, "prefill_grouped"),
        (31, "prefill_grouped"),
        (32, "prefill_grouped"),
        (458, "prefill_grouped"),
        (1025, "prefill_grouped"),
        (4095, "prefill_grouped"),
        (4096, "prefill_grouped"),
        (4097, "prefill_grouped"),
        (8191, "prefill_grouped"),
        (8192, "prefill_grouped"),
        (8193, "invalid_batch"),
        (1, "decode"),
    ] {
        let batch = one_slot(0, &vec![42; tokens]);
        assert_eq!(pkg.plan_step(&batch, &mut out).program_name, program);
        if program == "prefill_grouped" {
            assert_eq!(out.buffers.len(), 44);
            assert_eq!(out.buffers["moe_ids"].len(), 2304 * 4);
            assert_eq!(out.buffers["ceil_tiles"].len(), 65537 * 4);
            for i in 0..2304 {
                assert_eq!(word(&out, "moe_ids", i), i as u32);
            }
            for i in [0usize, 1, 31, 32, 33, 32767, 32768, 65535, 65536] {
                assert_eq!(
                    word(&out, "ceil_tiles", i),
                    (i.div_ceil(32) as f32).to_bits()
                );
            }
        } else {
            assert!(!out.buffers.contains_key("ceil_tiles"));
            assert!(!out.buffers.contains_key("moe_ids"));
        }
    }
}

#[test]
fn packed_capacity_keeps_wy_and_convolution_indices_inside_physical_views() {
    let opts = RuntimeOptions::from_env().unwrap();
    let pkg = package(Qwen4Config::weightless(opts));
    let (tokens, seqs) = (opts.max_batch_tokens, opts.max_batch_seqs);
    let stride = opts.max_model_len.div_ceil(32);
    // One long segment and singleton tails maximize the number of partial chunks.
    let first = tokens - seqs + 1;
    let mut lengths = vec![1; seqs];
    lengths[0] = first as u32;
    let batch = StepBatch {
        tokens: vec![42; tokens],
        positions: lengths.iter().flat_map(|&len| 0..len).collect(),
        token_seq_indices: lengths
            .iter()
            .enumerate()
            .flat_map(|(s, &len)| std::iter::repeat_n(s as u32, len as usize))
            .collect(),
        seq_lens: lengths.clone(),
        query_lens: lengths,
        page_tables: BTreeMap::from([(state::KV.into(), (0..(seqs * stride) as u32).collect())]),
        slot_ids: BTreeMap::from([(state::SEQUENCE.into(), (1..=seqs as u32).collect())]),
        ..Default::default()
    };
    let mut out = StepInputs::default();
    assert_eq!(
        pkg.plan_step(&batch, &mut out).program_name,
        "prefill_grouped"
    );
    let mut counts = vec![1; seqs];
    counts[0] = first.div_ceil(64) as u32;
    assert_wy_partition(&out, &counts);
    let chunks = out.vars["gdn_chunks"] as usize;
    assert!(chunks <= 224);
    assert_eq!(
        out.buffers["matrix_destinations"].len(),
        (seqs + 1) * 256 * 4
    );
    assert_eq!(word(&out, "gdn_sentinel", 0), tokens as u32);
    for row in 0..tokens {
        let packed = word(&out, "gdn_source_rows", row) as usize;
        assert!(packed < chunks * 64);
        assert_eq!(word(&out, "gdn_chunk_rows", packed), row as u32);
    }
    for (prefix, rows) in [
        ("ple", tokens + 9 * (seqs + 1)),
        ("gdn", tokens + 1 + 3 * seqs),
    ] {
        for (suffix, bound) in [("taps", rows), ("tail", 2 * rows)] {
            let name = format!("{prefix}_{suffix}");
            for i in 0..out.buffers[&name].len() / 4 {
                assert!(word(&out, &name, i) < bound as u32);
            }
        }
    }
}

#[test]
fn grouped_decode_at_capacity_binds_all_heads_and_sparse_rows() {
    for seqs in [16usize, 24, 32, 33, 34, 64, 96] {
        let opts = RuntimeOptions {
            max_batch_seqs: seqs,
            per_seq_slots: if seqs == 96 { 160 } else { 128 },
            ..Default::default()
        };
        let pkg = package(Qwen4Config::weightless(opts));
        let stride = default_page_stride();
        let slots = opts.per_seq_slots - seqs as u32..opts.per_seq_slots;
        let mut out = StepInputs::default();
        let prefix = std::sync::Arc::new(BTreeMap::from([(
            "prefix_tail_tokens_u32".into(),
            vec![0; 8],
        )]));
        for end in [2048u32, 4096, 16384] {
            let batch = StepBatch {
                tokens: vec![42; seqs],
                positions: vec![end - 1; seqs],
                token_seq_indices: (0..seqs as u32).collect(),
                seq_lens: vec![end; seqs],
                query_lens: vec![1; seqs],
                page_tables: BTreeMap::from([(
                    state::KV.into(),
                    (0..(seqs * stride) as u32).collect(),
                )]),
                slot_ids: BTreeMap::from([(state::SEQUENCE.into(), slots.clone().collect())]),
                seq_custom_inputs: vec![prefix.clone(); seqs],
                ..Default::default()
            };
            assert_eq!(
                pkg.plan_step(&batch, &mut out).program_name,
                "decode_grouped"
            );
            assert!(!out.vars.contains_key("gdn_chunks"));
            assert_eq!(out.vars["completed_groups"], seqs as u64);
            assert_eq!(out.buffers["gdn_direct_dests"].len(), seqs * 32 * 4);
            assert_eq!(
                word(&out, "ceil_tiles", seqs * 8),
                (seqs.div_ceil(2) as f32).to_bits()
            );
            for i in [0_usize, 1, 15, 16, 17, 31, 32, 33, 768, 65536] {
                assert_eq!(
                    word(&out, "ceil_tiles", i),
                    (i.div_ceil(16) as f32).to_bits()
                );
            }
            let groups = end as usize / 4;
            for name in ["i_rows", "group_rows"] {
                assert_eq!(out.buffers[name].len(), seqs * groups * 4);
            }
            for (s, slot) in slots.clone().enumerate() {
                let p = (s * stride) as u32 + end / 32 - 1;
                let last = (s + 1) * groups - 1;
                assert_eq!(word(&out, "group_rows", last), 165 * p + 7);
                assert_eq!(word(&out, "i_rows", last), 2640 * p + 7);
                assert_eq!(word(&out, "ik_rows", s), 2640 * p + 7);
                assert_eq!(decode_len(&out, s), 2048);
                for h in 0..32 {
                    assert_eq!(
                        word(&out, "gdn_direct_dests", s * 32 + h),
                        985 * slot + h as u32
                    );
                }
            }
            if !cfg!(debug_assertions) {
                let mut timings = Vec::new();
                for _ in 0..201 {
                    let start = std::time::Instant::now();
                    let dispatch = pkg.plan_step(&batch, &mut out);
                    timings.push(start.elapsed());
                    assert_eq!(dispatch.program_name, "decode_grouped");
                }
                timings.sort_unstable();
                eprintln!(
                    "plan_step seqs={seqs} end={end} p50={:?} p95={:?}",
                    timings[100], timings[190]
                );
            }
        }
    }
}
