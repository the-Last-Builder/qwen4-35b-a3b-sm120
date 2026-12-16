//! The same ordered declarations drive the manifest check and the StepGraph launch.
use crate::manifest::{KernelManifest, TARGET};
use makos::Diagnostic;
use makos::step::DType::{BF16, F32, FP8E4M3, U32};
use makos::step::{
    Access, DType, DimExpr, KernelArg, ModuleId, ModuleKind, OpId, ParamIdx, ResourceSlice,
    StepBuilder,
};
use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

#[derive(Clone, Copy)]
enum Arg {
    Read(DType),
    Write(DType),
    Update(DType),
    State(DType),
    MutState(DType),
    Dim,
}
use Arg::*;

impl Arg {
    fn signature(self, name: &str) -> (&str, &str, Option<&str>) {
        let (dtype, access) = match self {
            Read(ty) | State(ty) => (ty, Some("in")),
            Write(ty) => (ty, Some("out")),
            Update(ty) | MutState(ty) => (ty, Some("in_out")),
            Dim => (U32, None),
        };
        let dtype = match dtype {
            BF16 => "bf16",
            F32 => "f32",
            FP8E4M3 => "e4m3",
            U32 => "u32",
            _ => "unsupported",
        };
        (name, dtype, access)
    }
}

fn kernel(
    b: &mut StepBuilder,
    manifest: &KernelManifest,
    name: &str,
    axes: [&str; 3],
    threads: u32,
    params: &[(&str, Arg)],
) -> Result<OpId, Diagnostic> {
    let signature: Vec<_> = params.iter().map(|&(n, a)| a.signature(n)).collect();
    let mut declare = |name: &str, threads| {
        let sha = manifest.digest(name, &signature, axes, threads)?;
        let symbol = format!("vk_{name}");
        let module = b.module(
            &symbol,
            sha,
            format!("{symbol}.cubin"),
            ModuleKind::Cubin,
            TARGET,
        );
        Ok::<_, Diagnostic>((module, symbol))
    };
    let (module, symbol) = declare(name, threads)?;
    let mut selectors = Vec::new();
    let gather = name == "qsa_attn_score_gather";
    if gather || name == "qsa_topk_select" {
        for width in [512, 1024, 2048, 4096] {
            let block = if gather {
                threads
            } else {
                (width as u32 / 2).min(1024)
            };
            let (id, entry) = declare(&format!("{name}_{width}"), block)?;
            selectors.push((width, block, id, entry));
        }
    }
    // Resolve only the package's own grid literals, not expressions supplied by artifacts.
    let axis = |expr: &str| -> Result<DimExpr, Diagnostic> {
        if let Ok(n) = expr.parse::<u64>() {
            return Ok(n.into());
        }
        if expr == "cdiv(max_groups, 16)" {
            return Ok(DimExpr::param(ParamIdx(8)).ceil_div(16));
        }
        let (scale, dim) = expr.split_once('*').unwrap_or(("1", expr));
        let invalid = || {
            Diagnostic::verify(
                name,
                "grid over a scalar parameter",
                expr,
                "invalid grid axis",
            )
        };
        let scale = scale.parse::<u64>().map_err(|_| invalid())?;
        let index = params
            .iter()
            .position(|&(n, a)| n == dim && matches!(a, Dim))
            .ok_or_else(invalid)?;
        let p = ParamIdx(index as u16);
        Ok(if scale == 1 { p.into() } else { p * scale })
    };
    let grid = [axis(axes[0])?, axis(axes[1])?, axis(axes[2])?];
    Ok(b.op(name, |op| {
        let args: Vec<_> = params
            .iter()
            .map(|&(n, arg)| {
                KernelArg::param(match arg {
                    Read(ty) => op.buf(n, ty, Access::In),
                    Write(ty) => op.buf(n, ty, Access::Out),
                    Update(ty) => op.buf(n, ty, Access::InOut),
                    State(_) => op.state(n, Access::In),
                    MutState(_) => op.state(n, Access::InOut),
                    Dim => return KernelArg::dim_u32(op.dim(n)),
                })
            })
            .collect();
        // Keep the canonical serving-role inputs as op dependencies. Only the derived
        // indices cross the native ABI, which ends before these role parameters.
        if name == "qsa_kv_scatter" {
            op.buf("page_table", U32, Access::In);
        } else if matches!(name, "gdn_conv_load" | "gdn_conv_decode_direct") {
            op.buf("slot_ids", U32, Access::In);
            op.buf("seq_lens", U32, Access::In);
            op.buf("query_lens", U32, Access::In);
        }
        if !selectors.is_empty() {
            // Selection requires exact widths. The gather has a static table stride
            // rounded up to the next bucket; its guard is not a native argument.
            let max_groups = if gather {
                op.dim("max_groups")
            } else {
                ParamIdx(5)
            };
            let mut start = 1;
            for (width, block, id, entry) in selectors {
                if !gather {
                    op.kernel(module, &symbol, grid.clone(), [threads, 1, 1], args.clone())
                        .when(max_groups, start, width - 1);
                    start = width;
                }
                op.kernel(id, entry, grid.clone(), [block, 1, 1], args.clone())
                    .when(max_groups, start, width);
                start = width + 1;
            }
            op.kernel(module, symbol, grid, [threads, 1, 1], args).when(
                max_groups,
                start,
                (crate::config::CONTEXT / 4) as u64,
            );
            return;
        }
        let mut launch = op.kernel(module, symbol, grid, [threads, 1, 1], args);
        if name == "qsa_ik_scatter" {
            launch.when(ParamIdx(4), 1, crate::config::MAX_BATCH_TOKENS);
        }
    }))
}

// Projection N is fixed at graph construction. A launch has only one
// `when` range, reserved for the dynamic packed row count M.
fn one_row_gemv(k: u64, n: u64) -> bool {
    n <= 1024 || k == 8192
}

fn dense(
    b: &mut StepBuilder,
    manifest: &KernelManifest,
    modules: &mut BTreeMap<String, ModuleId>,
    k: u64,
    columns: u64,
    decode: bool,
) -> Result<OpId, Diagnostic> {
    let mut declare = |suffix: &str, grid: [&str; 3], threads| {
        let name = format!("decode_gemv_bf16_k{k}{suffix}");
        let symbol = format!("vk_{name}");
        let sha = manifest.digest(
            &name,
            &[
                Read(BF16).signature("x"),
                Read(BF16).signature("w"),
                Write(BF16).signature("out"),
                Dim.signature("n"),
                Dim.signature("m"),
            ],
            grid,
            threads,
        )?;
        let module = *modules.entry(symbol.clone()).or_insert_with(|| {
            b.module(
                &symbol,
                sha,
                format!("{symbol}.cubin"),
                ModuleKind::Cubin,
                TARGET,
            )
        });
        Ok::<_, Diagnostic>((module, symbol))
    };
    let one_row = one_row_gemv(k, columns);
    let (suffix, grid_x, threads) = if one_row {
        ("_1r", "n", if k == 8192 { 256 } else { k as u32 / 8 })
    } else if k >= crate::config::HIDDEN {
        ("", "cdiv(n, 4)", 128)
    } else {
        ("", "cdiv(n, 8)", 256)
    };
    // The scalar router keeps its block reduction. All prefill calls, including
    // single-sequence LM heads, retain the original modules and M ranges.
    let single = decode && columns != 1;
    let (module, symbol) = if single {
        declare("_single", [grid_x, "1", "1"], threads)?
    } else {
        declare(suffix, [grid_x, "m", "1"], threads)?
    };
    let (name, batch) = if decode {
        let (axis, block) = if one_row {
            ("n", 32)
        } else {
            ("cdiv(n, 4)", 128)
        };
        let (id, entry) = declare(&format!("_n{columns}_batch"), [axis, "1", "1"], block)?;
        (
            format!("gemm_bf16_k{k}_n{columns}"),
            Some((id, entry, block)),
        )
    } else {
        (format!("gemm_bf16_k{k}{suffix}"), None)
    };
    Ok(b.op(name, |op| {
        let x = op.buf("x", BF16, Access::In);
        let w = op.buf("w", BF16, Access::In);
        let y = op.buf("out", BF16, Access::Out);
        let n = op.dim("n");
        let m = op.dim("m");
        let args = vec![
            KernelArg::param(x),
            KernelArg::param(w),
            KernelArg::param(y),
            KernelArg::dim_u32(n),
            KernelArg::dim_u32(m),
        ];
        let blocks = if one_row {
            n.into()
        } else {
            DimExpr::param(n).ceil_div(u64::from(threads / 32))
        };
        let rows = if single { 1.into() } else { m.into() };
        op.kernel(
            module,
            symbol,
            [blocks, rows, 1.into()],
            [threads, 1, 1],
            args.clone(),
        )
        .when(m, 1, 1);
        let first_gemm = if let Some((id, entry, block)) = batch {
            let blocks = if one_row {
                n.into()
            } else {
                DimExpr::param(n).ceil_div(4)
            };
            op.kernel(id, entry, [blocks, 1.into(), 1.into()], [block, 1, 1], args)
                .when(m, 2, 8);
            9
        } else {
            2
        };
        op.gemm(
            ResourceSlice::param(x),
            ResourceSlice::param(w),
            ResourceSlice::param(y),
            m,
            n,
            k,
        )
        .trans_b(true)
        .when(m, first_gemm, crate::config::MAX_BATCH_TOKENS);
    }))
}

macro_rules! declare_ops {
    ($($name:ident [$x:literal, $y:literal, $z:literal; $threads:literal] ($($param:ident: $kind:expr),+);)+) => {
        pub struct Ops {
            prefill_gemm: BTreeMap<(u64, bool), OpId>,
            decode_gemm: BTreeMap<[u64; 2], OpId>,
            $(pub $name: OpId,)+
        }
        impl Ops {
            pub fn gemm(&self, k: u64, n: u64, decode: bool) -> OpId {
                if decode {
                    self.decode_gemm[&[n, k]]
                } else {
                    self.prefill_gemm[&(k, one_row_gemv(k, n))]
                }
            }

            pub fn declare(
                b: &mut StepBuilder,
                manifest: &KernelManifest,
                projection_shapes: &BTreeSet<[u64; 2]>,
            ) -> Result<Self, Diagnostic> {
                let mut modules = BTreeMap::new();
                let mut prefill_gemm = BTreeMap::new();
                for &[n, k] in projection_shapes {
                    let one_row = one_row_gemv(k, n);
                    if let Entry::Vacant(op) = prefill_gemm.entry((k, one_row)) {
                        op.insert(dense(b, manifest, &mut modules, k, n, false)?);
                    }
                }
                Ok(Self {
                    prefill_gemm,
                    $($name: kernel(b, manifest, stringify!($name), [$x, $y, $z], $threads, &[$((stringify!($param), $kind)),+])?,)+
                    // Append the shape-specific entries without renumbering prefill.
                    decode_gemm: projection_shapes.iter().map(|&[n, k]| {
                        dense(b, manifest, &mut modules, k, n, true).map(|op| ([n, k], op))
                    }).collect::<Result<_, _>>()?,
                })
            }
        }
    };
}

declare_ops! {
    embed ["4*tokens", "1", "1"; 256] (ids: Read(U32), weight: Read(BF16), h: Write(BF16), tokens: Dim);
    fused_hc_add_norm_prefill ["4", "tokens", "1"; 256] (h: Update(BF16), y: Read(BF16), beta: Read(F32), weight: Read(BF16), norm: Write(BF16), tokens: Dim);
    hc_norm_v4 ["4*tokens", "1", "1"; 256] (x: Read(BF16), weight: Read(BF16), y: Write(BF16), tokens: Dim);
    fused_hc_add_norm ["4*tokens", "1", "1"; 256] (h: Update(BF16), y: Read(BF16), inject: Read(BF16), weight: Read(BF16), norm: Write(BF16), tokens: Dim);
    hc_silu ["tokens", "1", "1"; 256] (x: Update(BF16), tokens: Dim);
    hc_silu_inject ["tokens", "1", "1"; 256] (projected: Read(BF16), low: Write(BF16), inject: Write(BF16), tokens: Dim);
    hc_mix ["tokens", "16", "1"; 128] (norm: Read(BF16), up: Read(BF16), x: Write(BF16), tokens: Dim);
    hc_mix_prefill ["tokens", "1", "1"; 256] (norm: Read(BF16), up: Read(BF16), x: Write(BF16), tokens: Dim);
    // Reuse prefill-only slots to keep captured decode operation IDs stable.
    hc_silu_inject_prefill ["tokens", "1", "1"; 256] (projected: Read(BF16), low: Write(BF16), beta: Write(F32), tokens: Dim);

    ple_ngram_gather ["tokens", "16", "1"; 32] (table: Read(FP8E4M3), rows: Read(U32), scale: Read(BF16), embedding: Write(BF16), tokens: Dim);
    ple_gate_bf16 ["4*tokens", "1", "1"; 256] (key: Read(BF16), query: Read(BF16), value: Read(BF16), gate: Write(BF16), tokens: Dim);
    ple_conv_load ["chunks", "1", "1"; 512] (history: State(BF16), sources: Read(U32), rows: Write(BF16), chunks: Dim, seq_slots_m1: Dim);
    ple_conv_commit ["chunks", "1", "1"; 512] (rows: Read(BF16), tail: Read(U32), destinations: Read(U32), history: MutState(BF16), chunks: Dim, seq_slots_m1: Dim, row_cap: Dim);
    ple_silu_add_bf16 ["32*tokens", "1", "1"; 256] (gate: Read(BF16), conv: Read(F32), h: Update(BF16), tokens: Dim);

    gdn_conv_load ["chunks", "1", "1"; 512] (history: State(BF16), sources: Read(U32), rows: Write(BF16), chunks: Dim, seq_slots_m1: Dim);
    gdn_conv_decode_direct ["tokens", "16", "2"; 256] (projected: Read(BF16), weight: Read(BF16), destinations: Read(U32), positions: Read(U32), history: MutState(BF16), conv: Write(F32), tokens: Dim, seq_slots_m1: Dim);
    fused_gdn_silu_qk_norm ["32", "tokens", "1"; 128] (conv: Read(F32), active: Read(F32), qkv: Write(BF16), qk: Write(F32), tokens: Dim);
    gdn_conv_prefill ["tokens", "32", "1"; 256] (rows: Read(BF16), weight: Read(BF16), taps: Read(U32), conv: Write(F32), tokens: Dim, row_cap: Dim);
    gdn_conv_prefill_vec ["tokens", "4", "1"; 256] (rows: Read(BF16), weight: Read(BF16), taps: Read(U32), conv: Write(F32), tokens: Dim, row_cap: Dim);
    gdn_conv_commit ["chunks", "1", "1"; 512] (projected: Read(BF16), previous: Read(BF16), tail: Read(U32), destinations: Read(U32), history: MutState(BF16), chunks: Dim, seq_slots_m1: Dim, tokens: Dim, hist_cap: Dim);
    fused_gdn_silu_qk_norm_prefill ["4", "tokens", "2"; 128] (conv: Read(F32), active: Read(F32), qkv: Write(BF16), qk: Write(F32), tokens: Dim);
    gdn_gates ["tokens", "1", "1"; 32] (projected: Read(BF16), a_log: Read(BF16), dt_bias: Read(BF16), decay: Write(F32), beta: Write(F32), tokens: Dim);
    gdn_matrix_load ["chunks", "1", "1"; 512] (state: State(F32), sources: Read(U32), matrix: Write(F32), chunks: Dim, seq_slots_m1: Dim);
    gdn_recurrent_decode_direct ["32", "tokens", "4"; 32] (qk: Read(F32), qkv: Read(BF16), decay: Read(F32), beta: Read(F32), destinations: Read(U32), positions: Read(U32), matrix: MutState(F32), o: Write(F32), tokens: Dim, seq_slots_m1: Dim);
    gdn_log_gates ["tokens", "1", "1"; 32] (projected: Read(BF16), a_log: Read(BF16), dt_bias: Read(BF16), g: Write(F32), beta: Write(F32), tokens: Dim);
    gdn_wy_prefix ["chunks", "64", "1"; 32] (g: Read(F32), beta: Read(F32), chunk_rows: Read(U32), tril: Read(F32), prefix: Write(F32), beta_chunk: Write(F32), sentinel: Read(U32), chunks: Dim, max_rows: Dim);
    gdn_wy_pack_chunk_fast ["chunks", "16", "8"; 256] (qk: Read(F32), qkv: Read(BF16), chunk_rows: Read(U32), prefix: Read(F32), beta_chunk: Read(F32), q_chunk: Write(BF16), k_chunk: Write(BF16), w_raw: Write(BF16), u_raw: Write(BF16), k_scaled_t: Write(BF16), chunk_decay: Write(F32), sentinel: Read(U32), chunks: Dim);
    gdn_wy_gram_mma ["32*chunks", "2", "2"; 128] (q_chunk: Read(BF16), k_chunk: Read(BF16), prefix: Read(F32), beta_chunk: Read(F32), ranks: Read(U32), a_kk: Write(F32), a_qk: Write(BF16), chunks: Dim);
    gdn_wy_tril_inv2 ["32*chunks", "1", "1"; 32] (a_kk: Read(F32), indices: Read(U32), inverse: Write(F32), chunks: Dim);
    gdn_wy_tril_inv4 ["32*chunks", "2", "1"; 32] (a_kk: Read(F32), indices: Read(U32), diag: Read(F32), inverse: Write(F32), chunks: Dim);
    gdn_wy_tril_inv8 ["32*chunks", "4", "1"; 32] (a_kk: Read(F32), indices: Read(U32), diag: Read(F32), inverse: Write(F32), chunks: Dim);
    gdn_wy_tril_inv16 ["32*chunks", "8", "1"; 32] (a_kk: Read(F32), indices: Read(U32), diag: Read(F32), inverse: Write(F32), chunks: Dim);
    gdn_wy_tril_inv32_product ["32*chunks", "16", "1"; 32] (a_kk: Read(F32), indices: Read(U32), diag: Read(F32), left_rows: Write(F32), right_rows: Write(F32), mid: Write(F32), chunks: Dim);
    gdn_wy_tril_inv32 ["32*chunks", "16", "1"; 32] (mid: Read(F32), left_rows: Read(F32), right_rows: Read(F32), inverse: Write(F32), chunks: Dim);
    gdn_wy_inverse_product ["32*chunks", "1", "1"; 256] (a_kk: Read(F32), diag: Read(F32), left_rows: Write(F32), right_rows: Write(F32), mid: Write(F32), chunks: Dim);
    gdn_wy_inverse ["32*chunks", "4", "2"; 256] (mid: Read(F32), left_rows: Read(F32), right_rows: Read(F32), inverse: Write(BF16), chunks: Dim);
    gdn_wy_transform_mma ["64*chunks", "4", "1"; 128] (inverse: Read(BF16), w_raw: Read(BF16), u_raw: Read(BF16), w: Write(BF16), u: Write(BF16), chunks: Dim);
    gdn_wy_chunked_mma ["seqs", "32", "8"; 128] (u: Read(BF16), w: Read(BF16), q: Read(BF16), a: Read(BF16), kt: Read(BF16), p: Read(F32), decay: Read(F32), starts: Read(U32), counts: Read(U32), state: Update(F32), out: Write(BF16), chunks: Dim, seqs: Dim);
    gdn_wy_gather_out ["8", "tokens", "1"; 128] (o_chunk: Read(BF16), source_rows: Read(U32), projected: Read(BF16), weight: Read(BF16), y: Write(BF16), tokens: Dim);
    gdn_matrix_commit ["chunks", "1", "1"; 512] (matrix: Read(F32), destinations: Read(U32), state: MutState(F32), chunks: Dim, seq_slots_m1: Dim);
    gdn_output_bf16 ["32", "tokens", "1"; 128] (o: Read(F32), projected: Read(BF16), weight: Read(BF16), y: Write(BF16), tokens: Dim);

    rope_trig_eval ["tokens", "1", "1"; 32] (angles_rad: Read(F32), trig: Write(F32), tokens: Dim);
    qsa_q_rope ["16", "tokens", "1"; 32] (projected: Read(BF16), q_norm: Read(BF16), trig: Read(F32), q: Write(BF16), tokens: Dim);
    qsa_k_rope ["2", "tokens", "1"; 32] (projected: Read(BF16), k_norm: Read(BF16), trig: Read(F32), k: Write(BF16), tokens: Dim);
    qsa_iq_rope ["4", "tokens", "1"; 32] (projected: Read(BF16), iq_norm: Read(BF16), trig: Read(F32), iq: Write(BF16), tokens: Dim);
    qsa_kv_scatter ["tokens", "1", "1"; 64] (k: Read(BF16), projected: Read(BF16), rows: Read(U32), kv: MutState(BF16), tokens: Dim, kv_pages_m1: Dim);
    qsa_index_decode ["tokens", "1", "1"; 128] (projected: Read(BF16), positions: Read(U32), tail_rows: Read(U32), tail: MutState(F32), mean: Write(BF16), tokens: Dim, seq_slots_m1: Dim);
    qsa_index_prefill ["groups", "1", "1"; 128] (projected: Read(BF16), rows: Read(U32), sources: Read(U32), tail: State(F32), sums: Write(F32), mean: Write(BF16), groups: Dim, seq_slots_m1: Dim, max_rows: Dim);
    qsa_index_commit ["seqs", "1", "1"; 128] (sums: Read(F32), last: Read(U32), tail_rows: Read(U32), tail: MutState(F32), seqs: Dim, seq_slots_m1: Dim, max_rows: Dim);
    qsa_ik_rope ["tokens", "1", "1"; 32] (mean: Read(BF16), ik_norm: Read(BF16), trig: Read(F32), ik: Write(BF16), tokens: Dim);
    qsa_ik_scatter ["groups", "1", "1"; 128] (ik: Read(BF16), completed: Read(U32), rows: Read(U32), plane: MutState(BF16), groups: Dim, kv_pages_m1: Dim, max_rows: Dim);
    qsa_index_score_fast ["cdiv(max_groups, 16)", "tokens", "1"; 128] (iq: Read(BF16), positions: Read(U32), token_seq_indices: Read(U32), i_rows: Read(U32), plane: State(BF16), ranks: Read(U32), scores: Write(F32), tokens: Dim, max_groups: Dim, kv_pages_m1: Dim, seq_slots: Dim);
    qsa_topk_select ["tokens", "1", "1"; 512] (scores: Read(F32), positions: Read(U32), ranks: Read(U32), groups: Write(U32), tokens: Dim, max_groups: Dim);
    qsa_attn_score_gather ["tokens", "1", "1"; 512] (group_rows: Read(U32), token_seq_indices: Read(U32), groups: Read(U32), ranks: Read(U32), counts: Read(U32), tails: Read(U32), selected: Write(U32), tokens: Dim, seq_slots: Dim);
    qsa_attention_pack ["16*tokens", "1", "1"; 512] (q: Read(BF16), selected: Read(U32), indices: Read(U32), queries: Write(BF16), pages: Write(U32), tokens: Dim);
    qsa_attention_split ["2", "16*tokens", "1"; 128] (q: Read(BF16), k: State(BF16), v: State(BF16), selected: Read(U32), kv_lens: Read(U32), out: Write(F32), lse: Write(F32), tokens: Dim, kv_pages_m1: Dim);
    qsa_attention_reduce_gate ["16", "tokens", "1"; 256] (parts: Read(F32), lse: Read(F32), active: Read(U32), projected: Read(BF16), y: Write(BF16), tokens: Dim, splits: Dim);
    qsa_attention ["2", "tokens", "1"; 128] (q: Read(BF16), k: State(BF16), v: State(BF16), selected: Read(U32), kv_lens: Read(U32), out: Write(F32), tokens: Dim, kv_pages_m1: Dim);
    qsa_attention_gate_bf16 ["16*tokens", "1", "1"; 256] (out: Read(F32), projected: Read(BF16), y: Write(BF16), tokens: Dim);

    moe_route ["tokens", "1", "1"; 128] (projected: Read(BF16), experts: Write(U32), weights: Write(BF16), tokens: Dim);
    moe_fp8_quant_act_bf16 ["tokens", "16", "1"; 32] (x: Read(BF16), x_q: Write(BF16), x_scale: Write(F32), tokens: Dim);
    moe_fp8_gate_up_decode ["tokens", "8", "32"; 128] (x: Read(BF16), experts: Read(U32), x_scale: Read(F32), gate: Read(FP8E4M3), gate_scale: Read(F32), up: Read(FP8E4M3), up_scale: Read(F32), act: Write(BF16), tokens: Dim);
    moe_fp8_down_decode ["tokens", "8", "128"; 128] (act: Read(BF16), experts: Read(U32), act_scale: Read(F32), down: Read(FP8E4M3), down_scale: Read(F32), routed: Write(BF16), tokens: Dim);

    moe_fp8_quant_act_e4m3 ["tokens", "4", "1"; 128] (x: Read(BF16), x_q: Write(FP8E4M3), x_scale: Write(F32), tokens: Dim);
    moe_pad_experts_16 ["chunks", "1", "1"; 128] (experts: Read(U32), experts_pad: Write(U32), tokens: Dim, chunks: Dim);
    moe_group_histogram ["chunks", "16", "1"; 128] (experts: Read(U32), expert_ids: Read(U32), hist: Write(F32), chunks: Dim);
    moe_group_prefix ["groups", "8", "1"; 32] (hist: Read(F32), local: Write(F32), sums: Write(F32), chunks: Dim, groups: Dim);
    moe_group_counts ["8", "1", "1"; 32] (sums: Read(F32), bases: Write(F32), counts: Write(U32), groups: Dim);
    moe_group_sizes ["1", "1", "1"; 256] (counts: Read(U32), ceil_tiles: Read(F32), sizes: Write(F32));
    moe_group_offsets ["256", "1", "1"; 256] (sizes: Read(F32), expert_ids: Read(U32), counts: Read(U32), row_ids: Read(U32), pad_rows: Write(U32), offsets: Write(F32), ends: Write(F32));
    moe_group_sort ["chunks", "8", "1"; 128] (experts: Read(U32), prefix: Read(F32), bases: Read(F32), offsets: Read(F32), slot_ids: Read(U32), destinations: Write(U32), chunks: Dim);
    moe_group_tiles ["tiles", "1", "1"; 256] (ends: Read(F32), tile_ids: Read(U32), tile_expert_ids: Write(U32), tiles: Dim);
    moe_group_clear ["256", "32", "1"; 256] (pad_rows: Read(U32), column_ids: Read(U32), sorted: Update(FP8E4M3), scales: Update(F32), padded_rows: Dim);
    moe_pack_e4m3 ["tokens", "1", "1"; 256] (x: Read(FP8E4M3), scale: Read(F32), destinations: Read(U32), sorted: Update(FP8E4M3), scales: Update(F32), tokens: Dim, padded_rows: Dim);
    moe_fp8_grouped_gate_up_mma ["4", "tiles", "1"; 128] (x: Read(FP8E4M3), tile_expert_ids: Read(U32), x_scale: Read(F32), w: Read(FP8E4M3), w_scale: Read(F32), y: Write(BF16), tiles: Dim);
    moe_group_swiglu ["8*tiles", "4", "1"; 128] (gate: Read(BF16), up: Read(BF16), x_q: Write(FP8E4M3), x_scale: Write(F32), tiles: Dim);
    moe_fp8_grouped_down_mma ["16", "tiles", "1"; 128] (x: Read(FP8E4M3), tile_expert_ids: Read(U32), x_scale: Read(F32), w: Read(FP8E4M3), w_scale: Read(F32), y: Write(BF16), tiles: Dim);
    moe_unpack_bf16 ["tokens", "8", "1"; 256] (sorted: Read(BF16), destinations: Read(U32), routed: Write(BF16), tokens: Dim);
    moe_group_merge ["tokens", "1", "1"; 256] (sorted: Read(BF16), destinations: Read(U32), weights: Read(BF16), shared: Read(BF16), shared_gate: Read(BF16), y: Write(BF16), tokens: Dim);

    swiglu ["tokens", "2", "1"; 256] (projected: Read(BF16), act: Write(BF16), tokens: Dim);
    fused_moe_merge_hc_add ["tokens", "8", "1"; 256] (routed: Read(BF16), weights: Read(BF16), shared: Read(BF16), shared_gate: Read(BF16), h: Update(BF16), inject: Read(BF16), tokens: Dim);
    moe_merge ["8*tokens", "1", "1"; 256] (routed: Read(BF16), weights: Read(BF16), shared: Read(BF16), shared_gate: Read(BF16), y: Write(BF16), tokens: Dim);
    gather_tail_masked ["seqs", "1", "1"; 256] (x: Read(BF16), tail_indices: Read(U32), tail: Write(BF16), seqs: Dim, max_rows: Dim);
    logits_argmax_parallel ["seqs", "1", "1"; 512] (raw: Read(BF16), logits: Write(F32), sampled: Write(U32), seqs: Dim);

    // Append new operations without renumbering direct decode operations.
    moe_group_init ["tiles", "32", "1"; 256] (tile_ids: Read(U32), row_ids: Read(U32), column_ids: Read(U32), sorted: Write(FP8E4M3), scales: Write(F32), tiles: Dim);
    gdn_conv_prefill_direct ["tokens", "4", "1"; 256] (projected: Read(BF16), previous: Read(BF16), weight: Read(BF16), taps: Read(U32), conv: Write(F32), tokens: Dim, hist_cap: Dim);

    moe_group_offsets_m16 ["256", "1", "1"; 256] (sizes: Read(F32), expert_ids: Read(U32), counts: Read(U32), row_ids: Read(U32), pad_rows: Write(U32), offsets: Write(F32), ends: Write(F32));
    moe_group_sort_m16 ["chunks", "8", "1"; 128] (experts: Read(U32), prefix: Read(F32), bases: Read(F32), offsets: Read(F32), slot_ids: Read(U32), destinations: Write(U32), chunks: Dim);
    moe_group_init_m16 ["tiles", "16", "1"; 256] (tile_ids: Read(U32), row_ids: Read(U32), column_ids: Read(U32), sorted: Write(FP8E4M3), scales: Write(F32), tiles: Dim);
    moe_group_clear_m16 ["256", "16", "1"; 256] (pad_rows: Read(U32), column_ids: Read(U32), sorted: Update(FP8E4M3), scales: Update(F32), padded_rows: Dim);
    moe_fp8_grouped_gate_up_mma_m16 ["4", "tiles", "1"; 128] (x: Read(FP8E4M3), tile_expert_ids: Read(U32), x_scale: Read(F32), w: Read(FP8E4M3), w_scale: Read(F32), y: Write(BF16), tiles: Dim);
    moe_fp8_grouped_down_mma_m16 ["16", "tiles", "1"; 128] (x: Read(FP8E4M3), tile_expert_ids: Read(U32), x_scale: Read(F32), w: Read(FP8E4M3), w_scale: Read(F32), y: Write(BF16), tiles: Dim);
}

#[cfg(test)]
mod tests {
    use super::one_row_gemv;

    #[test]
    fn one_row_gemv_selects_the_inclusive_width_boundary() {
        for k in [256, 512, 2048, 4096, 8192] {
            assert!(one_row_gemv(k, 1024), "k={k}");
            assert_eq!(one_row_gemv(k, 1025), k == 8192, "k={k}");
        }
    }
}
