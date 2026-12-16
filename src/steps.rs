//! Build one reference topology with eager packed prefill and captured single-query decode.
use crate::config::{
    EXPERTS, HIDDEN, LAYERS, MAX_BATCH_SEQS, MAX_BATCH_TOKENS, PLE_LAYER, RuntimeOptions, VOCAB,
    WIDTH,
};
use crate::manifest::KernelManifest;
use crate::ops::Ops;
use crate::plan::{
    Batch, CHUNK, DECODE, DECODE_GROUPED, PREFILL, PREFILL_GROUPED, PREFILL_GROUPED_M64,
    QSA_SPLIT_GROUPS, QSA_SPLITS, moe_tile_rows,
};
use crate::state::{self, State};
use crate::weights::{self, Attention, Gdn, Linear, Mixer, Moe, Ple, Qsa, Weights};
use makos::Diagnostic;
use makos::step::{BufId, DType, DimExpr, OpId, ProgramBuilder, StepBuilder, StepGraph, VarId};
use makos::weights::WeightBindings;

// PLE history consumes nine rows per sequence, including the reserved prefix.
const PLE_CONV_ROWS: u64 =
    (MAX_BATCH_TOKENS + 9 * (MAX_BATCH_SEQS as u64 + 1)).next_multiple_of(2048);
const MAX_CHUNKS: u64 = MAX_BATCH_TOKENS.div_ceil(CHUNK as u64) + MAX_BATCH_SEQS as u64;
const PADDED_ROWS: u64 = (MAX_BATCH_TOKENS.div_ceil(8) + EXPERTS) * 64;

pub fn build(
    options: RuntimeOptions,
    manifest: &KernelManifest,
) -> Result<(StepGraph, WeightBindings), Diagnostic> {
    let mut b = StepBuilder::new();
    let batch = Batch::declare(&mut b, options);
    let state = State::declare(&mut b);
    let (weights, bindings) = weights::declare(&mut b, options.ple_on_host);
    let ops = Ops::declare(&mut b, manifest, &weights.projection_shapes)?;
    let scratch = Workspace::declare(&mut b, &batch);
    for name in [
        PREFILL,
        DECODE,
        PREFILL_GROUPED,
        DECODE_GROUPED,
        PREFILL_GROUPED_M64,
    ] {
        let decode = matches!(name, DECODE | DECODE_GROUPED);
        b.step_program(name, decode, |program| {
            let mut step = Step {
                program,
                decode,
                batch: &batch,
                state: &state,
                ops: &ops,
                scratch: &scratch,
            };
            step.forward(&weights, moe_tile_rows(name));
        });
    }
    Ok((b.build(), bindings))
}

// A workspace ID stays live from its first through its last call. Give the
// largest scratch buffers layer-local IDs so the planner can overlay the
// convolution, WY products, QSA scores and routed projections.
struct ConvWorkspace {
    rows: BufId,
    sum: BufId,
}

impl ConvWorkspace {
    fn declare(b: &mut StepBuilder, tokens: VarId, name: &str, rows: DimExpr) -> Self {
        Self {
            rows: b.workspace(
                format!("conv_rows_{name}"),
                DType::BF16,
                [rows, WIDTH.into()],
            ),
            sum: b.workspace(
                format!("conv_sum_{name}"),
                DType::F32,
                [DimExpr::var(tokens), WIDTH.into()],
            ),
        }
    }
}

struct WyViews {
    q: BufId,
    k: BufId,
    k_scaled_t: BufId,
    a_qk: BufId,
    w: BufId,
    u: BufId,
    o_chunk: BufId,
}

struct WyWorkspace {
    views: [WyViews; state::GDN_LAYERS as usize],
    prefix: BufId,
    beta: BufId,
    w_raw: BufId,
    u_raw: BufId,
    decay: BufId,
    a_kk: BufId,
    inverses: [BufId; 6],
    left: BufId,
    right: BufId,
    mid: BufId,
    matrix_bf16: BufId,
    v_new: BufId,
    prior: BufId,
}

impl WyWorkspace {
    fn declare(b: &mut StepBuilder, batch: &Batch) -> Self {
        use DType::{BF16, F32};
        let mut chunk = |name: &str, dtype, elements: u64| {
            b.workspace(
                name,
                dtype,
                [DimExpr::var(batch.wy.chunks), (32 * elements).into()],
            )
        };
        Self {
            beta: chunk("wy_beta", F32, 64),
            w_raw: chunk("wy_w_raw", BF16, 64 * 128),
            u_raw: chunk("wy_u_raw", BF16, 64 * 128),
            a_kk: chunk("wy_a_kk", F32, 64 * 64),
            inverses: [2, 4, 8, 16, 32, 64].map(|width| {
                chunk(
                    &format!("wy_inv{width}"),
                    if width == 64 { BF16 } else { F32 },
                    64 * width,
                )
            }),
            left: chunk("wy_left", F32, 32 * 32),
            right: chunk("wy_right", F32, 32 * 32),
            mid: chunk("wy_mid", F32, 32 * 32),
            views: std::array::from_fn(|i| {
                let mut view = |name: &str, heads, rows, cols| {
                    b.workspace(
                        format!("wy_{name}_{i}"),
                        BF16,
                        [MAX_CHUNKS, heads, rows, cols],
                    )
                };
                WyViews {
                    q: view("q", 16, 64, 128),
                    k: view("k", 16, 64, 128),
                    k_scaled_t: view("k_scaled_t", 32, 128, 64),
                    a_qk: view("a_qk", 32, 64, 64),
                    w: view("w", 32, 64, 128),
                    u: view("u", 32, 64, 128),
                    o_chunk: view("o_chunk", 32, 64, 128),
                }
            }),
            prefix: b.workspace("wy_prefix", F32, [MAX_CHUNKS, 32, 64]),
            decay: b.workspace("wy_decay", F32, [MAX_CHUNKS, 32]),
            matrix_bf16: b.workspace(
                "wy_matrix_bf16",
                BF16,
                [batch.seqs + 1, 32.into(), 128.into(), 128.into()],
            ),
            v_new: b.workspace("wy_v_new", BF16, [MAX_BATCH_SEQS as u64, 32, 128, 64]),
            prior: b.workspace("wy_prior", BF16, [MAX_BATCH_SEQS as u64, 32, 128, 64]),
        }
    }
}

struct GroupedWorkspace {
    chunks: DimExpr,
    groups: DimExpr,
    tiles: DimExpr,
    tiles_m64: DimExpr,
    experts_pad: BufId,
    hist: BufId,
    prefix: BufId,
    sums: BufId,
    bases: BufId,
    pad_rows: BufId,
    counts: BufId,
    sizes: BufId,
    offsets: BufId,
    ends: BufId,
    destinations: BufId,
    tile_experts: BufId,
    x: BufId,
    sorted: BufId,
    scales: BufId,
    gate: BufId,
    up: BufId,
    quantized: BufId,
    act_scale: BufId,
    down: [BufId; LAYERS],
}

impl GroupedWorkspace {
    fn declare(b: &mut StepBuilder, batch: &Batch) -> Self {
        use DType::{BF16, F32, FP8E4M3, U32};
        let t = DimExpr::var(batch.tokens);
        let chunks = t.clone().ceil_div(16);
        let groups = t.clone().ceil_div(256);
        // Once all 256 experts have a tile, each additional tile requires
        // another M routes. M=32 bounds the tile count, M=64 the row count.
        let tile_count = |m: u64| {
            t.clone().clamp(0, 32) * 8 + t.clone().clamp(32, MAX_BATCH_TOKENS - 32).ceil_div(m / 8)
        };
        let tiles = tile_count(32);
        let tiles_m64 = tile_count(64);
        let rows = tiles_m64.clone() * 64;
        let intermediate = [rows.clone(), 512.into()];
        Self {
            experts_pad: b.workspace("moe_experts_pad", U32, [chunks.clone(), 128.into()]),
            hist: b.workspace("moe_hist", F32, [chunks.clone(), 256.into()]),
            prefix: b.workspace("moe_prefix", F32, [groups.clone(), 4096.into()]),
            sums: b.workspace("moe_group_sums", F32, [groups.clone(), 256.into()]),
            bases: b.workspace("moe_group_bases", F32, [32u64, 256]),
            pad_rows: b.workspace("moe_pad_rows", U32, [256u64, 64]),
            counts: b.workspace("moe_counts", U32, [256u64]),
            sizes: b.workspace("moe_sizes", F32, [256u64]),
            offsets: b.workspace("moe_offsets", F32, [256u64]),
            ends: b.workspace("moe_ends", F32, [256u64]),
            destinations: b.workspace("moe_destinations", U32, [chunks.clone(), 128.into()]),
            tile_experts: b.workspace("moe_tile_experts", U32, [tiles.clone()]),
            x: b.workspace("moe_x", FP8E4M3, [t, HIDDEN.into()]),
            // All layers update the same initialized packed activation storage.
            sorted: b.workspace("moe_sorted", FP8E4M3, [PADDED_ROWS, HIDDEN]),
            scales: b.workspace("moe_sorted_scales", F32, [PADDED_ROWS, 16]),
            down: std::array::from_fn(|i| {
                b.workspace(format!("moe_down_{i}"), BF16, [PADDED_ROWS, HIDDEN])
            }),
            gate: b.workspace("moe_gate", BF16, intermediate.clone()),
            up: b.workspace("moe_up", BF16, intermediate.clone()),
            quantized: b.workspace("moe_quantized", FP8E4M3, intermediate),
            act_scale: b.workspace("moe_act_scale", F32, [rows, 4.into()]),
            chunks,
            groups,
            tiles,
            tiles_m64,
        }
    }
}

struct Workspace {
    grouped: GroupedWorkspace,
    wy: WyWorkspace,
    h: BufId,
    norm: BufId,
    down_inject: BufId,
    low_rank: BufId,
    up: BufId,
    inject: BufId,
    hc_beta: BufId,
    x: BufId,
    y: BufId,
    ple_embedding: BufId,
    ple_key: BufId,
    ple_value: BufId,
    ple_kn: BufId,
    ple_qn: BufId,
    ple_gate: BufId,
    ple_conv: ConvWorkspace,
    gdn_conv: [ConvWorkspace; state::GDN_LAYERS as usize],
    gdn_input: [BufId; state::GDN_LAYERS as usize],
    qk: BufId,
    decay: BufId,
    beta: BufId,
    matrix: BufId,
    o: BufId,
    trig: BufId,
    ik_trig: BufId,
    rotated_k: BufId,
    sums: BufId,
    mean: BufId,
    ik: BufId,
    index_scores: [BufId; state::QSA_LAYERS as usize],
    selected: BufId,
    split_queries: BufId,
    split_pages: BufId,
    split_parts: BufId,
    split_lse: BufId,
    heads: BufId,
    qsa_input: [BufId; state::QSA_LAYERS as usize],
    q: BufId,
    iq: BufId,
    groups: BufId,
    shared_input: BufId,
    experts: BufId,
    weights: BufId,
    act: BufId,
    quantized: BufId,
    scales: BufId,
    routed: [BufId; LAYERS],
    shared_act: BufId,
    shared: BufId,
    shared_router: BufId,
    tail: BufId,
    raw_logits: BufId,
}

impl Workspace {
    fn declare(b: &mut StepBuilder, batch: &Batch) -> Self {
        let t = DimExpr::var(batch.tokens);
        let s = DimExpr::var(batch.seqs);
        let h = b.workspace("streams", DType::BF16, [t.clone(), WIDTH.into()]);
        // After HC mix, prefill reuses the prefix for activated QKV and the
        // suffix for raw history. WY pack needs the full 8193-row indexed view.
        let norm = b.workspace(
            "normalized",
            DType::BF16,
            [MAX_BATCH_TOKENS + 3 * MAX_BATCH_SEQS as u64 + 1, WIDTH],
        );
        let mut bf16 =
            |name: &str, width: u64| b.workspace(name, DType::BF16, [t.clone(), width.into()]);
        Self {
            h,
            norm,
            down_inject: bf16("down_inject", 260),
            low_rank: bf16("low_rank", 256),
            up: bf16("mix_up", WIDTH),
            inject: bf16("inject", 4),
            y: bf16("branch", HIDDEN),
            ple_embedding: bf16("ple_embedding", HIDDEN),
            ple_key: bf16("ple_key", WIDTH),
            ple_value: bf16("ple_value", HIDDEN),
            ple_kn: bf16("ple_key_norm", WIDTH),
            ple_qn: bf16("ple_query_norm", WIDTH),
            ple_gate: bf16("ple_gate", WIDTH),
            gdn_input: std::array::from_fn(|i| bf16(&format!("gdn_input_{i}"), 12352)),
            heads: bf16("attention_heads", 4096),
            q: bf16("qsa_q", 4096),
            iq: bf16("qsa_iq", 512),
            shared_input: bf16("shared_input", 1280),
            weights: bf16("routing_weights", 8),
            act: bf16("expert_act", 8 * 512),
            quantized: bf16("expert_quantized", 8 * 512),
            routed: std::array::from_fn(|i| bf16(&format!("expert_out_{i}"), 8 * HIDDEN)),
            shared_act: bf16("shared_act", 512),
            shared: bf16("shared_out", HIDDEN),
            shared_router: bf16("shared_router", 1),
            rotated_k: bf16("qsa_rotated_key", 512),
            // Indexed kernels require the entire certified view, even for small batches.
            x: b.workspace("mixed", DType::BF16, [MAX_BATCH_TOKENS, HIDDEN]),
            ple_conv: ConvWorkspace::declare(b, batch.tokens, "ple", PLE_CONV_ROWS.into()),
            gdn_conv: std::array::from_fn(|i| {
                // Only decode needs dedicated rows for the activated QKV.
                ConvWorkspace::declare(b, batch.tokens, &i.to_string(), t.clone())
            }),
            wy: WyWorkspace::declare(b, batch),
            grouped: GroupedWorkspace::declare(b, batch),
            qk: b.workspace("gdn_qk", DType::F32, [MAX_BATCH_TOKENS + 1, 4096]),
            // The zeroing adapter stores a full 2048-float tile starting at row tokens.
            decay: b.workspace("gdn_decay", DType::F32, [MAX_BATCH_TOKENS + 64, 32]),
            beta: b.workspace("gdn_beta", DType::F32, [MAX_BATCH_TOKENS + 64, 32]),
            matrix: b.workspace(
                "compact_matrix",
                DType::F32,
                [batch.seqs + 1, 32.into(), 128.into(), 128.into()],
            ),
            o: b.workspace(
                "attention_accumulator",
                DType::F32,
                [t.clone(), 4096.into()],
            ),
            trig: b.workspace("rope_trig", DType::F32, [t.clone(), 64.into()]),
            ik_trig: b.workspace(
                "ik_rope_trig",
                DType::F32,
                [DimExpr::var(batch.groups), 64.into()],
            ),
            qsa_input: std::array::from_fn(|i| {
                b.workspace(
                    format!("qsa_input_{i}"),
                    DType::BF16,
                    [MAX_BATCH_TOKENS, 9856],
                )
            }),
            sums: b.workspace("qsa_index_sums", DType::F32, [MAX_BATCH_TOKENS, 128]),
            mean: b.workspace(
                "qsa_index_mean",
                DType::BF16,
                [DimExpr::var(batch.groups), 128.into()],
            ),
            ik: b.workspace("qsa_index_key", DType::BF16, [MAX_BATCH_TOKENS, 128]),
            index_scores: std::array::from_fn(|i| {
                b.workspace(
                    format!("qsa_scores_{i}"),
                    DType::F32,
                    [batch.tokens, batch.max_groups],
                )
            }),
            selected: b.workspace("qsa_selected", DType::U32, [t.clone(), 513.into()]),
            // Decode has one query per sequence. Bound the split workspace by
            // sequence count rather than the much larger packed token capacity.
            split_queries: b.workspace(
                "qsa_split_queries",
                DType::BF16,
                [s.clone(), (QSA_SPLITS * 4096).into()],
            ),
            split_pages: b.workspace(
                "qsa_split_pages",
                DType::U32,
                [s.clone(), (QSA_SPLITS * QSA_SPLIT_GROUPS).into()],
            ),
            split_parts: b.workspace(
                "qsa_split_parts",
                DType::F32,
                [s.clone(), (QSA_SPLITS * 4096).into()],
            ),
            split_lse: b.workspace(
                "qsa_split_lse",
                DType::F32,
                [s.clone(), (QSA_SPLITS * 16).into()],
            ),
            groups: b.workspace("selected_groups", DType::U32, [t.clone(), 512.into()]),
            scales: b.workspace("expert_scales", DType::F32, [t.clone(), 32.into()]),
            experts: b.workspace("selected_experts", DType::U32, [t, 8.into()]),
            tail: b.workspace("tail", DType::BF16, [s.clone(), HIDDEN.into()]),
            raw_logits: b.workspace("raw_logits", DType::BF16, [s, VOCAB.into()]),
            hc_beta: b.workspace(
                "hc_beta",
                DType::F32,
                [DimExpr::var(batch.tokens), 4.into()],
            ),
        }
    }
}

struct Step<'a> {
    decode: bool,
    program: &'a mut ProgramBuilder,
    batch: &'a Batch,
    state: &'a State,
    ops: &'a Ops,
    scratch: &'a Workspace,
}

impl Step<'_> {
    fn forward(&mut self, weights: &Weights, tile_rows: Option<u64>) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        if !self.decode {
            self.wy_sentinels();
        }
        self.rows(ops.embed, &[b.ids, weights.embedding, w.h], b.tokens);
        self.rows(ops.rope_trig_eval, &[b.rope_angles, w.trig], b.tokens);
        self.rows(ops.rope_trig_eval, &[b.ik_rope_angles, w.ik_trig], b.groups);
        let (mut gdn, mut qsa) = (0, 0);
        for (i, layer) in weights.layers.iter().enumerate() {
            if i == PLE_LAYER {
                self.ple(&weights.ple);
            }
            // Decode merged into h already. In prefill PLE consumes the pending
            // MoE residual itself, then updates h before the attention mixer.
            let add_moe = !self.decode && i != 0 && i != PLE_LAYER;
            self.mix(&layer.attn_connection, add_moe);
            match &layer.attention {
                Attention::Gdn(attn) => {
                    self.gdn(attn, gdn);
                    gdn += 1;
                }
                Attention::Qsa(attn) => {
                    self.qsa(attn, qsa);
                    qsa += 1;
                }
            }
            self.mix(&layer.mlp_connection, true);
            self.moe(&layer.moe, tile_rows, i);
        }
        // The checkpoint's final hc_norm belongs to the read-only mixer, not a second norm.
        self.mix(&weights.mixer, !self.decode);
        let last = if self.decode {
            w.x
        } else {
            self.program.call(ops.gather_tail_masked, |c| {
                c.buf(w.x)
                    .buf(b.tail_indices)
                    .buf(w.tail)
                    .dim(b.seqs)
                    .dim(MAX_BATCH_TOKENS);
            });
            w.tail
        };
        self.project(last, weights.head, w.raw_logits, b.seqs);
        self.rows(
            ops.logits_argmax_parallel,
            &[w.raw_logits, b.logits, b.sampled],
            b.seqs,
        );
    }

    fn rows(&mut self, op: OpId, buffers: &[BufId], rows: impl Into<DimExpr>) {
        self.program.call(op, |call| {
            for &id in buffers {
                call.buf(id);
            }
            call.dim(rows);
        });
    }

    fn project(&mut self, input: BufId, projection: Linear, output: BufId, rows: VarId) {
        let op = self.ops.gemm(projection.k, projection.n);
        self.program.call(op, |c| {
            c.buf(input)
                .buf(projection.weight)
                .buf(output)
                .dim(projection.n)
                .dim(rows);
        });
    }

    fn norm(&mut self, input: BufId, weight: BufId, output: BufId) {
        self.rows(
            self.ops.hc_norm_v4,
            &[input, weight, output],
            self.batch.tokens,
        );
    }

    fn residual_norm(&mut self, weight: BufId, output: BufId, add_residual: bool) {
        let w = self.scratch;
        if add_residual {
            let (op, gain) = if self.decode {
                (self.ops.fused_hc_add_norm, w.inject)
            } else {
                (self.ops.fused_hc_add_norm_prefill, w.hc_beta)
            };
            self.rows(op, &[w.h, w.y, gain, weight, output], self.batch.tokens);
        } else {
            self.norm(w.h, weight, output);
        }
    }

    fn mix(&mut self, m: &Mixer, add_residual: bool) {
        let (w, t, ops) = (self.scratch, self.batch.tokens, self.ops);
        // Consume the branch and injection before the next projection replaces them.
        self.residual_norm(m.norm, w.norm, add_residual);
        if m.down.n == 256 {
            // The read-only final mixer has no block injection.
            self.project(w.norm, m.down, w.low_rank, t);
            self.rows(ops.hc_silu, &[w.low_rank], t);
        } else {
            self.project(w.norm, m.down, w.down_inject, t);
            let (op, gain) = if self.decode {
                (ops.hc_silu_inject, w.inject)
            } else {
                (ops.hc_silu_inject_prefill, w.hc_beta)
            };
            self.rows(op, &[w.down_inject, w.low_rank, gain], t);
        }
        self.project(w.low_rank, m.up, w.up, t);
        let mix = if self.decode {
            ops.hc_mix
        } else {
            ops.hc_mix_prefill
        };
        self.rows(mix, &[w.norm, w.up, w.x], t);
    }

    fn ple(&mut self, p: &Ple) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        self.rows(
            ops.ple_ngram_gather,
            &[p.table, b.ple_rows, p.scale, w.ple_embedding],
            b.tokens,
        );
        self.project(w.ple_embedding, p.key, w.ple_key, b.tokens);
        self.project(w.ple_embedding, p.value, w.ple_value, b.tokens);
        self.norm(w.ple_key, p.key_norm, w.ple_kn);
        self.residual_norm(p.query_norm, w.ple_qn, !self.decode);
        self.rows(
            ops.ple_gate_bf16,
            &[w.ple_kn, w.ple_qn, w.ple_value, w.ple_gate],
            b.tokens,
        );
        self.norm(w.ple_gate, p.conv_norm, w.ple_conv.rows);
        let inputs = &b.ple;
        let scratch = &w.ple_conv;
        self.program.call(ops.ple_conv_load, |c| {
            c.state_at(self.state.sequence, state::PLE_CONV)
                .buf(inputs.sources)
                .buf_at(scratch.rows, b.tokens * (WIDTH * 2))
                .dim(inputs.chunks.clone())
                .dim(b.per_seq_slots_m1);
        });
        let conv = if self.decode {
            ops.gdn_conv_prefill
        } else {
            ops.gdn_conv_prefill_vec
        };
        self.program.call(conv, |c| {
            c.buf(scratch.rows)
                .buf(p.conv)
                .buf(inputs.taps)
                .buf(scratch.sum)
                .dim(b.tokens)
                .dim(PLE_CONV_ROWS);
        });
        self.program.call(ops.ple_conv_commit, |c| {
            c.buf(scratch.rows)
                .buf(inputs.tail)
                .buf(inputs.destinations)
                .state_at(self.state.sequence, state::PLE_CONV)
                .dim(inputs.chunks.clone())
                .dim(b.per_seq_slots_m1)
                .dim(PLE_CONV_ROWS);
        });
        self.rows(
            ops.ple_silu_add_bf16,
            &[w.ple_gate, scratch.sum, w.h],
            b.tokens,
        );
    }

    fn gdn(&mut self, g: &Gdn, layer: u64) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        let scratch = &w.gdn_conv[layer as usize];
        let projected = w.gdn_input[layer as usize];
        self.project(w.x, g.input, projected, b.tokens);
        let conv = state::CONV + layer * state::CONV_LAYER;
        let matrix = layer * state::MATRIX_LAYER;
        if self.decode {
            // Only the convolution transfer table has a reserved prefix.
            // Fresh real slots still have nonzero destinations.
            self.program.call(ops.gdn_conv_decode_direct, |c| {
                c.buf(projected)
                    .buf(g.conv)
                    .buf_at(b.gdn.destinations, 6u64 * 4)
                    .buf(b.positions)
                    .state_at(self.state.sequence, conv)
                    .buf(scratch.sum)
                    .dim(b.tokens)
                    .dim(b.per_seq_slots_m1)
                    .buf(b.slots)
                    .buf(b.lengths)
                    .buf(b.queries);
            });
            self.rows(
                ops.fused_gdn_silu_qk_norm,
                &[scratch.sum, b.active, scratch.rows, w.qk],
                b.tokens,
            );
            self.rows(
                ops.gdn_gates,
                &[projected, g.a_log, g.dt_bias, w.decay, w.beta],
                b.tokens,
            );
            self.program.call(ops.gdn_recurrent_decode_direct, |c| {
                c.buf(w.qk)
                    .buf(scratch.rows)
                    .buf(w.decay)
                    .buf(w.beta)
                    .buf(b.gdn_direct_dests)
                    .buf(b.positions)
                    .state_at(self.state.sequence, matrix)
                    .buf(w.o)
                    .dim(b.tokens)
                    .dim(b.per_seq_slots_m1);
            });
            self.rows(
                ops.gdn_output_bf16,
                &[w.o, projected, g.norm, w.heads],
                b.tokens,
            );
        } else {
            self.rows(
                ops.gdn_log_gates,
                &[projected, g.a_log, g.dt_bias, w.decay, w.beta],
                b.tokens,
            );
            let hist_cap = b.seqs * 3 + 1;
            let history = b.tokens * (WIDTH * 2);
            self.program.call(ops.gdn_conv_load, |c| {
                // Skip four of the six reserved half rows; the remaining two
                // initialize the zero sentinel at row T for WY pack.
                c.state_at(self.state.sequence, conv)
                    .buf_at(b.gdn.sources, 4u64 * 4)
                    .buf_at(w.norm, history.clone())
                    .dim(hist_cap.clone() * 2)
                    .dim(b.per_seq_slots_m1)
                    .buf(b.slots)
                    .buf(b.lengths)
                    .buf(b.queries);
            });
            self.program.call(ops.gdn_conv_prefill_direct, |c| {
                c.buf(projected)
                    .buf_at(w.norm, history.clone())
                    .buf(g.conv)
                    .buf(b.gdn.taps)
                    .buf(scratch.sum)
                    .dim(b.tokens)
                    .dim(hist_cap.clone());
            });
            self.program.call(ops.gdn_conv_commit, |c| {
                c.buf(projected)
                    .buf_at(w.norm, history)
                    .buf(b.gdn.tail)
                    .buf(b.gdn.destinations)
                    .state_at(self.state.sequence, conv)
                    .dim(b.gdn.chunks.clone())
                    .dim(b.per_seq_slots_m1)
                    .dim(b.tokens)
                    .dim(hist_cap);
            });
            self.rows(
                ops.fused_gdn_silu_qk_norm_prefill,
                &[scratch.sum, b.active, w.norm, w.qk],
                b.tokens,
            );
            self.program.call(ops.gdn_wy_matrix_load, |c| {
                c.state_at(self.state.sequence, matrix)
                    .buf(b.matrix_sources)
                    .buf(w.matrix)
                    .buf(w.wy.matrix_bf16)
                    .dim((b.seqs + 1) * 32)
                    .dim(b.per_seq_slots_m1);
            });
            self.wy_prefill(layer as usize, g.norm);
            self.program.call(ops.gdn_wy_matrix_commit, |c| {
                c.buf(w.matrix)
                    .buf(b.matrix_destinations)
                    .state_at(self.state.sequence, matrix)
                    .dim((b.seqs + 1) * 32)
                    .dim(b.per_seq_slots_m1);
            });
        }
        self.project(w.heads, g.out, w.y, b.tokens);
    }

    // The reserved compact slot has all-zero source codes. Clear the indexed padding
    // once per program: each layer writes only the prefix preceding these rows.
    fn wy_sentinels(&mut self) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        for (buf, stride, tiles) in [(w.qk, 16384, 2u64), (w.decay, 128, 1), (w.beta, 128, 1)] {
            self.program.call(ops.gdn_matrix_load, |c| {
                c.state(self.state.sequence)
                    .buf(b.matrix_sources)
                    .buf_at(buf, b.tokens * stride)
                    .dim(tiles)
                    .dim(b.per_seq_slots_m1);
            });
        }
    }

    fn wy_prefill(&mut self, layer: usize, norm: BufId) {
        let (w, ops, batch) = (self.scratch, self.ops, self.batch);
        let (a, x) = (&batch.wy, &w.wy);
        let v = &x.views[layer];
        let chunks = a.chunks;
        self.program.call(ops.gdn_wy_prefix, |c| {
            c.buf(w.decay)
                .buf(w.beta)
                .buf(a.chunk_rows)
                .buf(a.tril)
                .buf(x.prefix)
                .buf(x.beta)
                .buf(a.sentinel)
                .dim(chunks)
                .dim(MAX_BATCH_TOKENS);
        });
        self.rows(
            ops.gdn_wy_pack_chunk_fast,
            &[
                w.qk,
                w.norm,
                a.chunk_rows,
                x.prefix,
                x.beta,
                v.q,
                v.k,
                x.w_raw,
                x.u_raw,
                v.k_scaled_t,
                x.decay,
                a.sentinel,
            ],
            chunks,
        );
        self.rows(
            ops.gdn_wy_gram_mma,
            &[v.q, v.k, x.prefix, x.beta, batch.ranks, x.a_kk, v.a_qk],
            chunks,
        );
        for (level, (inverse, product)) in [
            (ops.gdn_wy_tril_inv2, None),
            (ops.gdn_wy_tril_inv4, None),
            (ops.gdn_wy_tril_inv8, None),
            (ops.gdn_wy_tril_inv16, None),
            (ops.gdn_wy_tril_inv32, Some(ops.gdn_wy_tril_inv32_product)),
        ]
        .into_iter()
        .enumerate()
        {
            // Each half-width n adds 32*n indices to the concatenated table.
            let byte_offset = 4 * 32 * ((1u64 << level) - 1);
            self.program.call(product.unwrap_or(inverse), |c| {
                c.buf(x.a_kk).buf_at(a.indices, byte_offset);
                if level != 0 {
                    c.buf(x.inverses[level - 1]);
                }
                if product.is_some() {
                    c.buf(x.left).buf(x.right).buf(x.mid);
                } else {
                    c.buf(x.inverses[level]);
                }
                c.dim(chunks);
            });
            if product.is_some() {
                self.rows(
                    inverse,
                    &[x.mid, x.left, x.right, x.inverses[level]],
                    chunks,
                );
            }
        }
        self.rows(
            ops.gdn_wy_inverse_product,
            &[x.a_kk, x.inverses[4], x.left, x.right, x.mid],
            chunks,
        );
        self.rows(
            ops.gdn_wy_inverse,
            &[x.mid, x.left, x.right, x.inverses[5]],
            chunks,
        );
        self.rows(
            ops.gdn_wy_transform_mma,
            &[x.inverses[5], x.w_raw, x.u_raw, v.w, v.u],
            chunks,
        );
        // The matrix adapters reserve slot zero. Every active prefix starts
        // at slot one; shrinking the prefix preserves completed sequences.
        const MATRIX_BYTES: u64 = 32 * 128 * 128 * 4;
        const VECTOR_BYTES: u64 = 32 * 64 * 128 * 2;
        for (d, &(seqs, offset)) in a.counts.iter().enumerate() {
            let active = DimExpr::var(a.depths).clamp(d as u64, 1);
            self.program.call(ops.gdn_wy_project_mma, |c| {
                c.buf_at(v.w, offset * VECTOR_BYTES)
                    .buf_at(v.q, offset * (VECTOR_BYTES / 2))
                    .buf_at(v.u, offset * VECTOR_BYTES)
                    .buf_at(x.prefix, offset * (32 * 64 * 4))
                    .buf_at(x.matrix_bf16, MATRIX_BYTES / 2)
                    .buf(x.v_new)
                    .buf(x.prior)
                    .dim(seqs)
                    .dim(active.clone());
            });
            self.program.call(ops.gdn_wy_update_mma, |c| {
                c.buf(x.v_new)
                    .buf(x.prior)
                    .buf_at(v.a_qk, offset * (32 * 64 * 64 * 2))
                    .buf_at(v.k_scaled_t, offset * VECTOR_BYTES)
                    .buf_at(x.decay, offset * (32 * 4))
                    .buf_at(w.matrix, MATRIX_BYTES)
                    .buf_at(x.matrix_bf16, MATRIX_BYTES / 2)
                    .buf_at(v.o_chunk, offset * VECTOR_BYTES)
                    .dim(seqs)
                    .dim(active);
            });
        }
        self.rows(
            ops.gdn_wy_gather_out,
            &[v.o_chunk, a.source_rows, w.gdn_input[layer], norm, w.heads],
            batch.tokens,
        );
    }

    fn qsa(&mut self, q: &Qsa, layer: u64) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        let plane = layer * state::KV_LAYER;
        let tail = state::INDEX_TAIL + layer * state::INDEX_LAYER;
        let projected = w.qsa_input[layer as usize];
        self.project(w.x, q.input, projected, b.tokens);
        self.rows(
            ops.qsa_q_rope,
            &[projected, q.q_norm, w.trig, w.q],
            b.tokens,
        );
        self.rows(
            ops.qsa_k_rope,
            &[projected, q.k_norm, w.trig, w.rotated_k],
            b.tokens,
        );
        self.rows(
            ops.qsa_iq_rope,
            &[projected, q.iq_norm, w.trig, w.iq],
            b.tokens,
        );
        self.program.call(ops.qsa_kv_scatter, |c| {
            c.buf(w.rotated_k)
                .buf(projected)
                .buf(b.kv_rows)
                .state_at(self.state.kv, plane)
                .dim(b.tokens)
                .dim(b.kv_pool_pages_m1)
                .buf(b.pages);
        });
        if self.decode {
            self.program.call(ops.qsa_index_decode, |c| {
                c.buf(projected)
                    .buf(b.positions)
                    .buf(b.tail_rows)
                    .state_at(self.state.sequence, tail)
                    .buf(w.mean)
                    .dim(b.tokens)
                    .dim(b.per_seq_slots_m1);
            });
        } else {
            self.program.call(ops.qsa_index_prefill, |c| {
                c.buf(projected)
                    .buf(b.index_rows)
                    .buf(b.index_sources)
                    .state_at(self.state.sequence, tail)
                    .buf(w.sums)
                    .buf(w.mean)
                    .dim(b.groups)
                    .dim(b.per_seq_slots_m1)
                    .dim(MAX_BATCH_TOKENS);
            });
            self.program.call(ops.qsa_index_commit, |c| {
                c.buf(w.sums)
                    .buf(b.last)
                    .buf(b.tail_rows)
                    .state_at(self.state.sequence, tail)
                    .dim(b.seqs)
                    .dim(b.per_seq_slots_m1)
                    .dim(MAX_BATCH_TOKENS);
            });
        }
        self.rows(
            ops.qsa_ik_rope,
            &[w.mean, q.ik_norm, w.ik_trig, w.ik],
            b.groups,
        );
        self.program.call(ops.qsa_ik_scatter, |c| {
            c.buf(w.ik)
                .buf(b.completed)
                .buf(b.ik_rows)
                .state_at(self.state.kv, plane + 65536)
                .dim(b.completed_groups)
                .dim(b.kv_pool_pages_m1)
                .dim(MAX_BATCH_TOKENS);
        });
        self.program.call(ops.qsa_index_score_fast, |c| {
            c.buf(w.iq)
                .buf(b.positions)
                .buf(b.indices)
                .buf(b.i_rows)
                .state_at(self.state.kv, plane + 65536)
                .buf(b.ranks)
                .buf(w.index_scores[layer as usize])
                .dim(b.tokens)
                .dim(b.max_groups)
                .dim(b.kv_pool_pages_m1)
                .dim(b.qsa_rows.clone());
        });
        self.program.call(ops.qsa_topk_select, |c| {
            c.buf(w.index_scores[layer as usize])
                .buf(b.positions)
                .buf(b.ranks)
                .buf(w.groups)
                .dim(b.tokens)
                .dim(b.max_groups);
        });
        self.program.call(ops.qsa_attn_score_gather, |c| {
            c.buf(b.group_rows)
                .buf(b.indices)
                .buf(w.groups)
                .buf(b.ranks)
                .buf(b.counts)
                .buf(b.tails)
                .buf(w.selected)
                .dim(b.tokens)
                .dim(b.qsa_rows.clone())
                .dim(b.max_groups);
        });
        if self.decode {
            self.rows(
                ops.qsa_attention_pack,
                &[
                    w.q,
                    w.selected,
                    b.split_indices,
                    w.split_queries,
                    w.split_pages,
                ],
                b.seqs,
            );
            self.program.call(ops.qsa_attention_split, |c| {
                c.buf(w.split_queries)
                    .state_at(self.state.kv, plane)
                    .state_at(self.state.kv, plane + 32768)
                    .buf(w.split_pages)
                    .buf(b.split_kv_lens)
                    .buf(w.split_parts)
                    .buf(w.split_lse)
                    .dim(b.seqs)
                    .dim(b.kv_pool_pages_m1);
            });
            self.program.call(ops.qsa_attention_reduce_gate, |c| {
                c.buf(w.split_parts)
                    .buf(w.split_lse)
                    .buf(b.split_active)
                    .buf(projected)
                    .buf(w.heads)
                    .dim(b.seqs)
                    .dim(QSA_SPLITS);
            });
        } else {
            self.program.call(ops.qsa_attention, |c| {
                c.buf(w.q)
                    .state_at(self.state.kv, plane)
                    .state_at(self.state.kv, plane + 32768)
                    .buf(w.selected)
                    .buf(b.kv_lens)
                    .buf(w.o)
                    .dim(b.tokens)
                    .dim(b.kv_pool_pages_m1);
            });
            self.rows(
                ops.qsa_attention_gate_bf16,
                &[w.o, projected, w.heads],
                b.tokens,
            );
        }
        self.project(w.heads, q.out, w.y, b.tokens);
    }

    fn moe(&mut self, m: &Moe, tile_rows: Option<u64>, layer: usize) {
        let (w, t, ops) = (self.scratch, self.batch.tokens, self.ops);
        self.project(w.x, m.shared_input, w.shared_input, t);
        self.rows(ops.moe_route, &[w.shared_input, w.experts, w.weights], t);
        if let Some(rows) = tile_rows {
            self.grouped_experts(m, layer, rows);
        } else {
            self.direct_experts(m, layer);
        }
        self.rows(ops.swiglu, &[w.shared_input, w.shared_act], t);
        self.project(w.shared_act, m.shared_down, w.shared, t);
        self.project(w.x, m.shared_router, w.shared_router, t);
        if self.decode {
            self.rows(
                ops.fused_moe_merge_hc_add,
                &[
                    w.routed[layer],
                    w.weights,
                    w.shared,
                    w.shared_router,
                    w.h,
                    w.inject,
                ],
                t,
            );
        } else if tile_rows.is_some() {
            self.rows(
                ops.moe_group_merge,
                &[
                    w.grouped.down[layer],
                    w.grouped.destinations,
                    w.weights,
                    w.shared,
                    w.shared_router,
                    w.y,
                ],
                t,
            );
        } else {
            self.rows(
                ops.moe_merge,
                &[w.routed[layer], w.weights, w.shared, w.shared_router, w.y],
                t,
            );
        }
    }

    fn direct_experts(&mut self, m: &Moe, layer: usize) {
        let (w, t, ops) = (self.scratch, self.batch.tokens, self.ops);
        self.rows(ops.moe_fp8_quant_act_bf16, &[w.x, w.quantized, w.scales], t);
        self.rows(
            ops.moe_fp8_gate_up_decode,
            &[
                w.quantized,
                w.experts,
                w.scales,
                m.gate.weight,
                m.gate.scale,
                m.up.weight,
                m.up.scale,
                w.act,
            ],
            t,
        );
        // Eight 512-wide ranks flatten to two 2048-wide rows per token. Splitting
        // the contiguous tensor in half keeps each quantizer grid within 32768.
        for half in 0..2 {
            self.program.call(ops.moe_fp8_quant_act_bf16, |c| {
                c.buf_at(w.act, t * (half * 2048 * 2))
                    .buf_at(w.quantized, t * (half * 2048 * 2))
                    .buf_at(w.scales, t * (half * 16 * 4))
                    .dim(t);
            });
        }
        self.rows(
            ops.moe_fp8_down_decode,
            &[
                w.quantized,
                w.experts,
                w.scales,
                m.down.weight,
                m.down.scale,
                w.routed[layer],
            ],
            t,
        );
    }

    fn grouped_experts(&mut self, m: &Moe, layer: usize, tile_rows: u64) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        let g = &w.grouped;
        let chunks = &g.chunks;
        let tiles = if tile_rows == 64 {
            &g.tiles_m64
        } else {
            &g.tiles
        };
        let select = |small, large| if tile_rows == 64 { large } else { small };
        // All immutable ID inputs are zero-based prefixes of the same iota.
        let ids = b.moe_ids;
        self.program.call(ops.moe_pad_experts_16, |c| {
            c.buf(w.experts)
                .buf(g.experts_pad)
                .dim(b.tokens)
                .dim(chunks.clone());
        });
        self.rows(ops.moe_fp8_quant_act_e4m3, &[w.x, g.x, w.scales], b.tokens);
        self.rows(
            ops.moe_group_histogram,
            &[g.experts_pad, ids, g.hist],
            chunks.clone(),
        );
        self.program.call(ops.moe_group_prefix, |c| {
            c.buf(g.hist)
                .buf(g.prefix)
                .buf(g.sums)
                .dim(chunks.clone())
                .dim(g.groups.clone());
        });
        self.rows(
            ops.moe_group_counts,
            &[g.sums, g.bases, g.counts],
            g.groups.clone(),
        );
        self.program.call(ops.moe_group_sizes, |c| {
            c.buf(g.counts).buf(b.ceil_tiles).buf(g.sizes);
        });
        self.program.call(
            select(ops.moe_group_offsets, ops.moe_group_offsets_m64),
            |c| {
                c.buf(g.sizes)
                    .buf(ids)
                    .buf(g.counts)
                    .buf(ids)
                    .buf(g.pad_rows)
                    .buf(g.offsets)
                    .buf(g.ends);
            },
        );
        self.rows(
            select(ops.moe_group_sort, ops.moe_group_sort_m64),
            &[
                g.experts_pad,
                g.prefix,
                g.bases,
                g.offsets,
                ids,
                g.destinations,
            ],
            chunks.clone(),
        );
        self.rows(
            ops.moe_group_tiles,
            &[g.ends, ids, g.tile_experts],
            tiles.clone(),
        );
        let rows = tiles.clone() * tile_rows;
        if layer == 0 {
            self.rows(
                select(ops.moe_group_init, ops.moe_group_init_m64),
                &[ids, ids, ids, g.sorted, g.scales],
                tiles.clone(),
            );
        } else {
            self.rows(
                select(ops.moe_group_clear, ops.moe_group_clear_m64),
                &[g.pad_rows, ids, g.sorted, g.scales],
                rows.clone(),
            );
        }
        self.program.call(ops.moe_pack_e4m3, |c| {
            c.buf(g.x)
                .buf(w.scales)
                .buf(g.destinations)
                .buf(g.sorted)
                .buf(g.scales)
                .dim(b.tokens)
                .dim(rows);
        });
        for (projection, output) in [(&m.gate, g.gate), (&m.up, g.up)] {
            self.rows(
                select(
                    ops.moe_fp8_grouped_gate_up_mma,
                    ops.moe_fp8_grouped_gate_up_mma_m64,
                ),
                &[
                    g.sorted,
                    g.tile_experts,
                    g.scales,
                    projection.weight,
                    projection.scale,
                    output,
                ],
                tiles.clone(),
            );
        }
        // The fused quantizer's native tile always represents 32 rows.
        self.rows(
            ops.moe_group_swiglu,
            &[g.gate, g.up, g.quantized, g.act_scale],
            if tile_rows == 64 {
                tiles.clone() * 2
            } else {
                tiles.clone()
            },
        );
        self.rows(
            select(
                ops.moe_fp8_grouped_down_mma,
                ops.moe_fp8_grouped_down_mma_m64,
            ),
            &[
                g.quantized,
                g.tile_experts,
                g.act_scale,
                m.down.weight,
                m.down.scale,
                g.down[layer],
            ],
            tiles.clone(),
        );
        if self.decode {
            self.rows(
                ops.moe_unpack_bf16,
                &[g.down[layer], g.destinations, w.routed[layer]],
                b.tokens,
            );
        }
    }
}
