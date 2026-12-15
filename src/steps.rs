//! Build one reference topology with eager packed prefill and captured single-query decode.
use crate::config::{HIDDEN, LAYERS, PLE_LAYER, RuntimeOptions, VOCAB, WIDTH};
use crate::manifest::KernelManifest;
use crate::ops::Ops;
use crate::plan::{
    Batch, ConvInputs, DECODE, DEPTH_ROWS, DEPTH_SLOTS, PREFILL, PREFILL_GROUPED, QSA_SPLIT_GROUPS,
    QSA_SPLITS,
};
use crate::state::{self, State};
use crate::weights::{self, Attention, Connection, Gdn, Linear, Mixer, Moe, Ple, Qsa, Weights};
use makos::Diagnostic;
use makos::step::{BufId, DType, DimExpr, OpId, ProgramBuilder, StepBuilder, StepGraph, VarId};
use makos::weights::WeightBindings;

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
    for name in [PREFILL, DECODE, PREFILL_GROUPED] {
        let decode = name == DECODE;
        b.step_program(name, decode, |program| {
            let mut step = Step {
                program,
                batch: &batch,
                state: &state,
                ops: &ops,
                scratch: &scratch,
            };
            step.forward(&weights, decode, name == PREFILL_GROUPED);
        });
    }
    Ok((b.build(), bindings))
}

// A workspace ID stays live from its first through its last call. Give the
// large indexed views layer-local IDs so the planner can overlay them with
// QSA scores and the grouped projections between consecutive WY layers.
struct WyViews {
    q_scaled: BufId,
    k_scaled: BufId,
    a_qk: BufId,
    w: BufId,
    u: BufId,
}

struct WyWorkspace {
    views: [WyViews; state::GDN_LAYERS as usize],
    prefix: BufId,
    beta: BufId,
    q: BufId,
    k: BufId,
    w_raw: BufId,
    u_raw: BufId,
    decay: BufId,
    kk: BufId,
    qk: BufId,
    a_kk: BufId,
    inverses: [BufId; 6],
    left: BufId,
    right: BufId,
    mid: BufId,
    v_new: BufId,
    o_chunk: BufId,
}

impl WyWorkspace {
    fn declare(b: &mut StepBuilder, batch: &Batch) -> Self {
        let mut chunk = |name: &str, elements: u64| {
            b.workspace(
                name,
                DType::F32,
                [DimExpr::var(batch.wy.chunks), (32 * elements).into()],
            )
        };
        Self {
            prefix: chunk("wy_prefix", 64),
            beta: chunk("wy_beta", 64),
            q: chunk("wy_q", 64 * 128),
            k: chunk("wy_k", 64 * 128),
            w_raw: chunk("wy_w_raw", 64 * 128),
            u_raw: chunk("wy_u_raw", 64 * 128),
            kk: chunk("wy_kk", 64 * 64),
            qk: chunk("wy_qk", 64 * 64),
            a_kk: chunk("wy_a_kk", 64 * 64),
            inverses: [2, 4, 8, 16, 32, 64]
                .map(|width| chunk(&format!("wy_inv{width}"), 64 * width)),
            left: chunk("wy_left", 32 * 32),
            right: chunk("wy_right", 32 * 32),
            mid: chunk("wy_mid", 32 * 32),
            // Step-local gathers have fixed physical views, even for one active chunk.
            views: std::array::from_fn(|i| {
                let mut view = |name: &str, cols: u64| {
                    b.workspace(format!("wy_{name}_{i}"), DType::F32, [544, 32, 64, cols])
                };
                WyViews {
                    q_scaled: view("q_scaled", 128),
                    k_scaled: view("k_scaled", 128),
                    a_qk: view("a_qk", 64),
                    w: view("w", 128),
                    u: view("u", 128),
                }
            }),
            decay: b.workspace("wy_decay", DType::F32, [544u64, 32]),
            v_new: b.workspace(
                "wy_v_new",
                DType::F32,
                [DimExpr::var(batch.seqs), (32u64 * 64 * 128).into()],
            ),
            o_chunk: b.workspace("wy_o_chunk", DType::F32, [32u64, 32, 64, 128]),
        }
    }
}

struct GroupedWorkspace {
    chunks: DimExpr,
    tiles: DimExpr,
    hist: BufId,
    prefix: BufId,
    counts: BufId,
    sizes: BufId,
    offsets: BufId,
    ends: BufId,
    destinations: BufId,
    tile_experts: BufId,
    x: BufId,
    sorted: [BufId; LAYERS],
    scales: BufId,
    gate: BufId,
    up: BufId,
    act: BufId,
    quantized: BufId,
    act_scale: BufId,
    down: [BufId; LAYERS],
}

impl GroupedWorkspace {
    fn declare(b: &mut StepBuilder, batch: &Batch) -> Self {
        use DType::{BF16, F32, FP8E4M3, U32};
        let t = DimExpr::var(batch.tokens);
        let chunks = t.clone().ceil_div(16);
        // Eight ranks per token, 32 rows per tile and one rounding tile per expert.
        let tiles = t.clone().ceil_div(4) + 256;
        let rows = tiles.clone() * 32;
        let intermediate = [rows.clone(), 512.into()];
        Self {
            hist: b.workspace("moe_hist", F32, [chunks.clone(), 256.into()]),
            prefix: b.workspace("moe_prefix", F32, [chunks.clone(), 256.into()]),
            counts: b.workspace("moe_counts", U32, [256u64]),
            sizes: b.workspace("moe_sizes", F32, [256u64]),
            offsets: b.workspace("moe_offsets", F32, [256u64]),
            ends: b.workspace("moe_ends", F32, [256u64]),
            destinations: b.workspace("moe_destinations", U32, [t.clone(), 8.into()]),
            tile_experts: b.workspace("moe_tile_experts", U32, [tiles.clone()]),
            x: b.workspace("moe_x", FP8E4M3, [t, HIDDEN.into()]),
            // Indexed pack/unpack require the full physical views, not just live rows.
            sorted: std::array::from_fn(|i| {
                b.workspace(format!("moe_sorted_{i}"), FP8E4M3, [270336, HIDDEN])
            }),
            scales: b.workspace("moe_sorted_scales", F32, [270336u64, 16]),
            down: std::array::from_fn(|i| {
                b.workspace(format!("moe_down_{i}"), BF16, [270336, HIDDEN])
            }),
            gate: b.workspace("moe_gate", BF16, intermediate.clone()),
            up: b.workspace("moe_up", BF16, intermediate.clone()),
            act: b.workspace("moe_act", BF16, intermediate.clone()),
            quantized: b.workspace("moe_quantized", FP8E4M3, intermediate),
            act_scale: b.workspace("moe_act_scale", F32, [rows, 4.into()]),
            chunks,
            tiles,
        }
    }
}

struct Workspace {
    grouped: GroupedWorkspace,
    wy: WyWorkspace,
    h: BufId,
    norm: BufId,
    low_rank: BufId,
    up: BufId,
    inject: BufId,
    x: BufId,
    y: BufId,
    ple_embedding: BufId,
    ple_key: BufId,
    ple_value: BufId,
    ple_kn: BufId,
    ple_qn: BufId,
    ple_gate: BufId,
    rows: BufId,
    conv: BufId,
    raw: BufId,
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
    z: BufId,
    a: BufId,
    b: BufId,
    heads: BufId,
    qg: BufId,
    k: BufId,
    v: BufId,
    index: BufId,
    q: BufId,
    iq: BufId,
    groups: BufId,
    scores: BufId,
    experts: BufId,
    weights: BufId,
    act: BufId,
    quantized: BufId,
    scales: BufId,
    routed: BufId,
    shared_gate: BufId,
    shared_up: BufId,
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
        let mut bf16 =
            |name: &str, width: u64| b.workspace(name, DType::BF16, [t.clone(), width.into()]);
        Self {
            h: bf16("streams", WIDTH),
            norm: bf16("normalized", WIDTH),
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
            raw: bf16("gdn_raw", 8192),
            z: bf16("gdn_z", 4096),
            a: bf16("gdn_a", 32),
            b: bf16("gdn_b", 32),
            heads: bf16("attention_heads", 4096),
            qg: bf16("qsa_qg", 8192),
            k: bf16("qsa_k", 512),
            v: bf16("qsa_v", 512),
            q: bf16("qsa_q", 4096),
            iq: bf16("qsa_iq", 512),
            scores: bf16("router_scores", 256),
            weights: bf16("routing_weights", 8),
            act: bf16("expert_act", 8 * 512),
            quantized: bf16("expert_quantized", 8 * 512),
            routed: bf16("expert_out", 8 * HIDDEN),
            shared_gate: bf16("shared_gate", 512),
            shared_up: bf16("shared_up", 512),
            shared_act: bf16("shared_act", 512),
            shared: bf16("shared_out", HIDDEN),
            shared_router: bf16("shared_router", 1),
            rotated_k: bf16("qsa_rotated_key", 512),
            // Indexed kernels require the entire certified view, even for small batches.
            x: b.workspace("mixed", DType::BF16, [32768, HIDDEN]),
            rows: b.workspace("conv_rows", DType::BF16, [65536, WIDTH]),
            conv: b.workspace("conv_sum", DType::F32, [t.clone(), WIDTH.into()]),
            wy: WyWorkspace::declare(b, batch),
            grouped: GroupedWorkspace::declare(b, batch),
            qk: b.workspace("gdn_qk", DType::F32, [32769u64, 4096]),
            // The zeroing adapter stores a full 2048-float tile starting at row tokens.
            decay: b.workspace("gdn_decay", DType::F32, [32768u64 + 64, 32]),
            beta: b.workspace("gdn_beta", DType::F32, [32768u64 + 64, 32]),
            matrix: b.workspace("compact_matrix", DType::F32, [32u64, 32, 128, 128]),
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
            index: b.workspace("qsa_index_qk", DType::BF16, [32768 * 640 + HIDDEN]),
            sums: b.workspace("qsa_index_sums", DType::F32, [32768u64, 128]),
            mean: b.workspace(
                "qsa_index_mean",
                DType::BF16,
                [DimExpr::var(batch.groups), 128.into()],
            ),
            ik: b.workspace("qsa_index_key", DType::BF16, [32768u64, 128]),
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
        }
    }
}

struct Step<'a> {
    program: &'a mut ProgramBuilder,
    batch: &'a Batch,
    state: &'a State,
    ops: &'a Ops,
    scratch: &'a Workspace,
}

impl Step<'_> {
    fn forward(&mut self, weights: &Weights, decode: bool, grouped: bool) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        if !decode {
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
            self.read(&layer.attn_connection);
            match &layer.attention {
                Attention::Gdn(attn) => {
                    self.gdn(attn, gdn, decode);
                    gdn += 1;
                }
                Attention::Qsa(attn) => {
                    self.qsa(attn, qsa, decode);
                    qsa += 1;
                }
            }
            self.rows(ops.hc_add, &[w.h, w.y, w.inject], b.tokens);
            self.read(&layer.mlp_connection);
            self.moe(&layer.moe, grouped, i);
            self.rows(ops.hc_add, &[w.h, w.y, w.inject], b.tokens);
        }
        // The checkpoint's final hc_norm belongs to the read-only mixer, not a second norm.
        self.mix(&weights.mixer);
        let last = if decode {
            w.x
        } else {
            self.rows(
                ops.gather_tail_masked,
                &[w.x, b.tail_indices, w.tail],
                b.seqs,
            );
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

    fn mix(&mut self, m: &Mixer) {
        let (w, t) = (self.scratch, self.batch.tokens);
        self.rows(self.ops.hc_norm, &[w.h, m.norm, w.norm], t);
        self.project(w.norm, m.down, w.low_rank, t);
        self.rows(self.ops.hc_silu, &[w.low_rank], t);
        self.project(w.low_rank, m.up, w.up, t);
        self.rows(self.ops.hc_mix, &[w.norm, w.up, w.x], t);
    }

    fn read(&mut self, c: &Connection) {
        self.mix(&c.mixer);
        self.project(
            self.scratch.norm,
            c.inject,
            self.scratch.inject,
            self.batch.tokens,
        );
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
        self.rows(ops.hc_norm, &[w.ple_key, p.key_norm, w.ple_kn], b.tokens);
        self.rows(ops.hc_norm, &[w.h, p.query_norm, w.ple_qn], b.tokens);
        self.rows(
            ops.ple_gate_bf16,
            &[w.ple_kn, w.ple_qn, w.ple_value, w.ple_gate],
            b.tokens,
        );
        self.rows(ops.hc_norm, &[w.ple_gate, p.conv_norm, w.rows], b.tokens);
        self.convolution(
            &b.ple,
            state::PLE_CONV,
            [ops.ple_conv_load, ops.ple_conv_commit],
            p.conv,
            false,
        );
        self.rows(ops.ple_silu_add_bf16, &[w.ple_gate, w.conv, w.h], b.tokens);
    }

    fn convolution(
        &mut self,
        inputs: &ConvInputs,
        offset: u64,
        [load, commit]: [OpId; 2],
        weight: BufId,
        decode: bool,
    ) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        // Parallel taps address the raw prefix and the loaded history in one allocation.
        let byte_offset = if decode {
            DimExpr::Const(0)
        } else {
            b.tokens * (WIDTH * 2)
        };
        self.program.call(load, |c| {
            c.state_at(self.state.sequence, offset)
                .buf(inputs.sources)
                .buf_at(w.rows, byte_offset)
                .dim(inputs.chunks.clone());
            if load == ops.gdn_conv_load {
                c.buf(b.slots).buf(b.lengths).buf(b.queries);
            }
        });
        if decode {
            self.program.call(ops.gdn_conv_decode, |c| {
                c.buf(w.raw)
                    .buf(weight)
                    .buf(b.compact)
                    .buf(b.positions)
                    .buf(w.rows)
                    .buf(w.conv)
                    .dim(b.tokens)
                    .dim(b.seqs + 1);
            });
        } else {
            self.rows(
                ops.gdn_conv_prefill,
                &[w.rows, weight, inputs.taps, w.conv],
                b.tokens,
            );
        }
        self.program.call(commit, |c| {
            c.buf(w.rows)
                .buf(inputs.tail)
                .buf(inputs.destinations)
                .state_at(self.state.sequence, offset)
                .dim(inputs.chunks.clone());
        });
    }

    fn gdn(&mut self, g: &Gdn, layer: u64, decode: bool) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        self.project(w.x, g.qkv, if decode { w.raw } else { w.rows }, b.tokens);
        self.project(w.x, g.z, w.z, b.tokens);
        self.project(w.x, g.a, w.a, b.tokens);
        self.project(w.x, g.b, w.b, b.tokens);
        self.convolution(
            &b.gdn,
            state::CONV + layer * state::CONV_LAYER,
            [ops.gdn_conv_load, ops.gdn_conv_commit],
            g.conv,
            decode,
        );
        // History is committed: reuse its allocation for QKV. In prefill the
        // first zero-coded history row at tokens is also the WY padding row.
        self.rows(ops.gdn_conv_silu, &[w.conv, b.active, w.rows], b.tokens);
        self.rows(ops.gdn_qk_norm, &[w.rows, w.qk], b.tokens);
        self.rows(
            if decode {
                ops.gdn_gates
            } else {
                ops.gdn_log_gates
            },
            &[w.a, w.b, g.a_log, g.dt_bias, w.decay, w.beta],
            b.tokens,
        );
        let offset = layer * state::MATRIX_LAYER;
        self.program.call(ops.gdn_matrix_load, |c| {
            c.state_at(self.state.sequence, offset)
                .buf(b.matrix_sources)
                .buf(w.matrix)
                .dim((b.seqs + 1) * 256);
        });
        if decode {
            self.rows(
                ops.gdn_recurrent_decode,
                &[
                    w.qk,
                    w.rows,
                    w.decay,
                    w.beta,
                    b.compact,
                    b.positions,
                    w.matrix,
                    w.o,
                ],
                b.tokens,
            );
        } else {
            self.wy_prefill(layer as usize);
        }
        self.program.call(ops.gdn_matrix_commit, |c| {
            c.buf(w.matrix)
                .buf(b.matrix_destinations)
                .state_at(self.state.sequence, offset)
                .dim((b.seqs + 1) * 256);
        });
        let output = if decode { w.o } else { w.qk };
        self.rows(
            ops.gdn_output_bf16,
            &[output, w.z, g.norm, w.heads],
            b.tokens,
        );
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
                    .dim(tiles);
            });
        }
    }

    fn wy_prefill(&mut self, layer: usize) {
        let (w, ops, batch) = (self.scratch, self.ops, self.batch);
        let (a, x) = (&batch.wy, &w.wy);
        let v = &x.views[layer];
        let chunks = a.chunks;
        self.rows(
            ops.gdn_wy_prefix,
            &[
                w.decay,
                w.beta,
                a.chunk_rows,
                a.tril,
                x.prefix,
                x.beta,
                a.sentinel,
            ],
            chunks,
        );
        self.rows(
            ops.gdn_wy_pack_chunk,
            &[
                w.qk,
                w.rows,
                a.chunk_rows,
                x.prefix,
                x.beta,
                x.q,
                x.k,
                x.w_raw,
                x.u_raw,
                v.q_scaled,
                v.k_scaled,
                x.decay,
                a.sentinel,
            ],
            chunks,
        );
        self.rows(ops.gdn_wy_gram, &[x.q, x.k, x.kk, x.qk], chunks);
        self.rows(
            ops.gdn_wy_scale_tril,
            &[x.kk, x.qk, x.prefix, x.beta, batch.ranks, x.a_kk, v.a_qk],
            chunks,
        );
        for (level, (inverse, product)) in [
            (ops.gdn_wy_tril_inv2, None),
            (ops.gdn_wy_tril_inv4, None),
            (ops.gdn_wy_tril_inv8, None),
            (ops.gdn_wy_tril_inv16, None),
            (ops.gdn_wy_tril_inv32, Some(ops.gdn_wy_tril_inv32_product)),
            (ops.gdn_wy_tril_inv64, Some(ops.gdn_wy_tril_inv64_product)),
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
            ops.gdn_wy_transform,
            &[x.inverses[5], x.w_raw, x.u_raw, v.w, v.u],
            chunks,
        );
        for (d, &(seqs, valid)) in a.counts.iter().enumerate() {
            let active = DimExpr::var(a.depths).clamp(d as u64, 1);
            let slot = (4 * d * DEPTH_SLOTS) as u64;
            let row = (4 * d * DEPTH_ROWS) as u64;
            for (op, lhs, rhs, output) in [
                (ops.gdn_wy_vnew, v.w, v.u, Some(x.v_new)),
                (ops.gdn_wy_out, v.q_scaled, v.a_qk, Some(x.o_chunk)),
                (ops.gdn_wy_state_update, v.k_scaled, x.decay, None),
            ] {
                self.program.call(op, |c| {
                    c.buf(lhs).buf(rhs);
                    if op != ops.gdn_wy_vnew {
                        c.buf(x.v_new);
                    }
                    c.buf_at(a.chunk_ids, slot)
                        .buf_at(a.slots, slot)
                        .buf_at(a.resets, slot)
                        .buf(w.matrix);
                    if let Some(buf) = output {
                        c.buf(buf);
                    }
                    c.dim(seqs).dim(active.clone());
                });
            }
            // Packed QK is dead after packing. Scatter O there before reusing o_chunk.
            self.program.call(ops.gdn_wy_unpack_out, |c| {
                c.buf(x.o_chunk)
                    .buf_at(a.source_rows, row)
                    .buf_at(a.rows, row)
                    .buf(w.qk)
                    .dim(valid)
                    .dim(active);
            });
        }
    }

    fn qsa(&mut self, q: &Qsa, layer: u64, decode: bool) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        let plane = layer * state::KV_LAYER;
        let tail = state::INDEX_TAIL + layer * state::INDEX_LAYER;
        self.project(w.x, q.q, w.qg, b.tokens);
        self.project(w.x, q.k, w.k, b.tokens);
        self.project(w.x, q.v, w.v, b.tokens);
        self.project(w.x, q.index, w.index, b.tokens);
        self.rows(ops.qsa_q_rope, &[w.qg, q.q_norm, w.trig, w.q], b.tokens);
        self.rows(
            ops.qsa_k_rope,
            &[w.k, q.k_norm, w.trig, w.rotated_k],
            b.tokens,
        );
        self.rows(
            ops.qsa_iq_rope,
            &[w.index, q.iq_norm, w.trig, w.iq],
            b.tokens,
        );
        self.program.call(ops.qsa_kv_scatter, |c| {
            c.buf(w.rotated_k)
                .buf(w.v)
                .buf(b.kv_rows)
                .state_at(self.state.kv, plane)
                .dim(b.tokens)
                .buf(b.pages);
        });
        if decode {
            self.program.call(ops.qsa_index_decode, |c| {
                c.buf(w.index)
                    .buf(b.positions)
                    .buf(b.tail_rows)
                    .state_at(self.state.sequence, tail)
                    .buf(w.mean)
                    .dim(b.tokens);
            });
        } else {
            // A virtual masked tail yields a real BF16 zero row at index[32768].
            self.program.call(ops.gather_tail_masked, |c| {
                c.buf(w.x)
                    .buf(b.zero_row)
                    .buf_at(w.index, 32768u64 * 640 * 2)
                    .dim(1u64);
            });
            self.program.call(ops.qsa_index_prefill, |c| {
                c.buf(w.index)
                    .buf(b.index_rows)
                    .buf(b.index_sources)
                    .state_at(self.state.sequence, tail)
                    .buf(w.sums)
                    .buf(w.mean)
                    .dim(b.groups);
            });
            self.program.call(ops.qsa_index_commit, |c| {
                c.buf(w.sums)
                    .buf(b.last)
                    .buf(b.tail_rows)
                    .state_at(self.state.sequence, tail)
                    .dim(b.seqs);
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
                .dim(b.completed_groups);
        });
        self.program.call(ops.qsa_index_score, |c| {
            c.buf(w.iq)
                .buf(b.positions)
                .buf(b.indices)
                .buf(b.i_rows)
                .state_at(self.state.kv, plane + 65536)
                .buf(b.ranks)
                .buf(w.index_scores[layer as usize])
                .dim(b.tokens)
                .dim(b.max_groups);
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
                .dim(b.max_groups);
        });
        if decode {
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
                    .dim(b.seqs);
            });
            self.program.call(ops.qsa_attention_reduce_gate, |c| {
                c.buf(w.split_parts)
                    .buf(w.split_lse)
                    .buf(b.split_active)
                    .buf(w.qg)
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
                    .dim(b.tokens);
            });
            self.rows(ops.qsa_attention_gate_bf16, &[w.o, w.qg, w.heads], b.tokens);
        }
        self.project(w.heads, q.out, w.y, b.tokens);
    }

    fn moe(&mut self, m: &Moe, grouped: bool, layer: usize) {
        let (w, t, ops) = (self.scratch, self.batch.tokens, self.ops);
        self.project(w.x, m.router, w.scores, t);
        self.rows(ops.moe_route, &[w.scores, w.experts, w.weights], t);
        if grouped {
            self.grouped_experts(m, layer);
        } else {
            self.direct_experts(m);
        }
        self.project(w.x, m.shared_gate, w.shared_gate, t);
        self.project(w.x, m.shared_up, w.shared_up, t);
        self.rows(ops.swiglu, &[w.shared_gate, w.shared_up, w.shared_act], t);
        self.project(w.shared_act, m.shared_down, w.shared, t);
        self.project(w.x, m.shared_router, w.shared_router, t);
        self.rows(
            ops.moe_merge,
            &[w.routed, w.weights, w.shared, w.shared_router, w.y],
            t,
        );
    }

    fn direct_experts(&mut self, m: &Moe) {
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
                w.routed,
            ],
            t,
        );
    }

    fn grouped_experts(&mut self, m: &Moe, layer: usize) {
        let (w, b, ops) = (self.scratch, self.batch, self.ops);
        let g = &w.grouped;
        let (chunks, tiles) = (&g.chunks, &g.tiles);
        // All immutable ID inputs are zero-based prefixes of the same iota.
        let ids = b.moe_ids;
        self.rows(ops.moe_fp8_quant_act_e4m3, &[w.x, g.x, w.scales], b.tokens);
        self.rows(
            ops.moe_group_histogram,
            &[w.experts, ids, g.hist],
            chunks.clone(),
        );
        self.rows(
            ops.moe_group_prefix,
            &[g.hist, ids, g.prefix],
            chunks.clone(),
        );
        self.rows(ops.moe_group_counts, &[g.hist, g.counts], chunks.clone());
        self.program.call(ops.moe_group_sizes, |c| {
            c.buf(g.counts).buf(b.ceil_tiles).buf(g.sizes);
        });
        self.program.call(ops.moe_group_offsets, |c| {
            c.buf(g.sizes).buf(ids).buf(g.offsets).buf(g.ends);
        });
        self.rows(
            ops.moe_group_sort,
            &[w.experts, g.prefix, g.offsets, ids, g.destinations],
            chunks.clone(),
        );
        self.rows(
            ops.moe_group_tiles,
            &[g.ends, ids, g.tile_experts],
            tiles.clone(),
        );
        self.rows(
            ops.moe_group_clear,
            &[ids, ids, ids, g.sorted[layer], g.scales],
            tiles.clone(),
        );
        self.rows(
            ops.moe_pack_e4m3,
            &[g.x, w.scales, g.destinations, g.sorted[layer], g.scales],
            b.tokens,
        );
        for (projection, output) in [(&m.gate, g.gate), (&m.up, g.up)] {
            self.rows(
                ops.moe_fp8_grouped_gate_up_mma,
                &[
                    g.sorted[layer],
                    g.tile_experts,
                    g.scales,
                    projection.weight,
                    projection.scale,
                    output,
                ],
                tiles.clone(),
            );
        }
        self.rows(ops.moe_group_swiglu, &[g.gate, g.up, g.act], tiles.clone());
        // Four contiguous 512-element ranks form one 2048-wide quantizer row.
        self.rows(
            ops.moe_fp8_quant_act_e4m3,
            &[g.act, g.quantized, g.act_scale],
            tiles.clone() * 8,
        );
        self.rows(
            ops.moe_fp8_grouped_down_mma,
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
        self.rows(
            ops.moe_unpack_bf16,
            &[g.down[layer], g.destinations, w.routed],
            b.tokens,
        );
    }
}
