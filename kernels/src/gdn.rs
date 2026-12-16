use crate::{common::*, conv_history};
use serde_json::json;

const MATRIX_HEADS: StridedRows = StridedRows::per_seq(65536, 32);
pub(super) const MATRIX_CHUNKS: StridedRows = StridedRows::per_seq(8192, 256);

pub fn kernels() -> Vec<Kernel> {
    vec![
        conv_decode(),
        conv_decode_direct(),
        conv_prefill(Conv::Scalar),
        conv_prefill(Conv::Vector),
        conv_prefill(Conv::Direct),
        conv_silu(),
        conv_history::load("gdn_conv_load", 3),
        conv_commit(),
        matrix_load(),
        matrix_commit(),
        qk_norm(QkNorm::Standalone),
        qk_norm(QkNorm::Decode),
        qk_norm(QkNorm::Prefill),
        recurrent(Recurrence::Decode),
        recurrent(Recurrence::Prefill),
        recurrent(Recurrence::Direct),
        gates(false),
        output(Output::Dense),
        output(Output::Scatter),
        output(Output::Materialized),
    ]
}

fn conv_decode() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_decode");
    let shape = ["tokens", "8192"];
    let raw = s.bf16(&mut k, "raw", &shape, "in");
    let weight = s.bf16(&mut k, "weight", &["8192", "4"], "in");
    let slots = s.destinations(&mut k, "slot_ids", &["tokens"], MAX_SEQ_SLOTS, true);
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let history = s.state(
        &mut k,
        "history",
        "bf16",
        &["seq_slots", "3", "8192"],
        65536.,
    );
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let bound = s.dim(&mut k, "seq_slots", 2, MAX_SEQ_SLOTS);
    let row = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let i = k.mad_lo_u32_imm(row, 8192, col);
    let slot = id_at(&mut k, slots, row);
    let pos = id_at(&mut k, positions, row);
    let x = load(&mut k, raw, i);
    let mut taps = [x; 4];
    for a in &mut taps[..3] {
        *a = k.const_f32(0.);
    }
    let valid = k.setp_ne_u32_imm(slot, 0);
    k.if_then(valid, |k| {
        let ok = k.setp_lt_u32(slot, bound);
        k.if_then(ok, |k| {
            let base = k.global_addr_2d(history, slot, 49152, col, 2);
            let ptrs = [base, k.add_u64_imm(base, 16384), k.add_u64_imm(base, 32768)];
            let prev = ptrs.map(|p| k.ld_global_bf16_as_f32(p));
            for j in 0..3 {
                let lag = k.const_u32(3 - j as u32);
                let present = k.setp_ge_u32(pos, lag);
                k.if_then(present, |k| k.assign_f32(taps[j], prev[j]));
            }
            for (p, v) in ptrs.into_iter().zip([prev[1], prev[2], x]) {
                k.st_global_f32_as_bf16(p, v);
            }
        });
    });
    let mut acc = k.const_f32(0.);
    for (j, tap) in taps.into_iter().enumerate() {
        let t = k.const_u32(j as u32);
        let p = k.global_addr_2d(weight, col, 8, t, 2);
        let w = k.ld_global_bf16_as_f32(p);
        acc = k.fma_f32(w, tap, acc);
    }
    store_f32(&mut k, out, i, acc);
    s.math = vec![
        json!({"op":"causal_conv1d","out":"conv","state_inout":"history","input":"raw","weight":"weight","slot_ids":"slot_ids","positions":"positions","window":4,"scale":1.0,"null_slot_id":0}),
    ];
    s.finish(k, "decode", ["tokens", "32", "1"], 256)
}

fn conv_decode_direct() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_decode_direct");
    let chunks = conv_history::history_chunks(3);
    let shape = ["tokens", "8192"];
    let projected = s.bf16(&mut k, "projected", &["tokens", "12352"], "in");
    let weight = s.bf16(&mut k, "weight", &["8192", "4"], "in");
    let ids = s.destinations(
        &mut k,
        "destinations",
        &["tokens", "3", "2"],
        chunks.max(),
        true,
    );
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let history = s.state(
        &mut k,
        "history",
        "bf16",
        &[&chunks.shape(), "4096"],
        65536.,
    );
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let bound = chunks.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tile = k.ctaid_y();
    let half = k.ctaid_z();
    let tid = k.tid_x();
    let lane = k.mad_lo_u32_imm(tile, 256, tid);
    let col = k.mad_lo_u32_imm(half, 4096, lane);
    let i = k.mad_lo_u32_imm(t, 8192, col);
    let pos = id_at(&mut k, positions, t);
    let src = k.global_addr_2d(projected, t, 24704, col, 2);
    let x = k.ld_global_bf16_as_f32(src);
    let mut taps = [x; 4];
    let first = k.mad_lo_u32_imm(t, 6, half);
    let rows = [0, 1, 2].map(|j| {
        let idx = k.add_u32_imm(first, 2 * j);
        let code = id_at(&mut k, ids, idx);
        let addr = k.global_addr_2d(history, code, 8192, lane, 2);
        let active = k.setp_ne_u32_imm(code, 0);
        let in_range = k.setp_lt_u32(code, bound);
        let valid = k.and_pred(active, in_range);
        let lag = k.const_u32(3 - j);
        let present = k.setp_ge_u32(pos, lag);
        let v = k.const_f32(0.);
        k.if_then(valid, |k| {
            k.if_then(present, |k| {
                let old = k.ld_global_bf16_as_f32(addr);
                k.assign_f32(v, old);
            })
        });
        taps[j as usize] = v;
        (addr, valid)
    });
    // Load all three lags before shifting. On a fresh or short prefix the
    // missing lags remain zero in the committed history, not stale slot data.
    for ((p, valid), v) in rows.into_iter().zip(&taps[1..]) {
        k.if_then(valid, |k| k.st_global_f32_as_bf16(p, *v));
    }
    let mut acc = k.const_f32(0.);
    for (j, tap) in taps.into_iter().enumerate() {
        let t = k.const_u32(j as u32);
        let p = k.global_addr_2d(weight, col, 8, t, 2);
        let w = k.ld_global_bf16_as_f32(p);
        acc = k.fma_f32(w, tap, acc);
    }
    store_f32(&mut k, out, i, acc);
    s.math.extend(padded_table("padded", "history"));
    s.math.extend([
        gather("old", "padded", "destinations"),
        reshape("live", "destinations", &["tokens", "3", "2", "1"]),
        masked("previous", "live", "old"),
        reshape("prev", "previous", &["tokens", "3", "8192"]),
        reshape("pos", "positions", &["tokens", "1", "1"]),
        slice("raw", "projected", 1, 0, 8192),
        reshape("v3", "raw", &["tokens", "1", "8192"]),
        json!({"op":"transpose","out":"wt","input":"weight","perm":[1,0]}),
    ]);
    for j in 0..4 {
        let v = format!("v{j}");
        if j < 3 {
            let lag = format!("lag{j}");
            let missing = format!("missing{j}");
            let zero = format!("zero{j}");
            s.math.extend([
                slice(&lag, "prev", 1, j, j + 1),
                constant(&missing, "cmp_lt", "pos", f64::from(3 - j)),
                constant(&zero, "scale", &lag, 0.),
                pw(&v, "where", &[&missing, &zero, &lag]),
            ]);
        }
        let w = format!("w{j}");
        s.math.extend([
            slice(&w, "wt", 0, j, j + 1),
            pw(&format!("p{j}"), "mul", &[&v, &w]),
        ]);
    }
    s.math.extend([
        json!({"op":"concat","out":"shifted","inputs":["v1", "v2", "v3"],"axis":1}),
        reshape("updates", "shifted", &["tokens", "3", "2", "4096"]),
        scatter("history", "destinations", "updates", true),
        pw("a", "add", &["p0", "p1"]),
        pw("b", "add", &["a", "p2"]),
        pw("sum", "add", &["b", "p3"]),
        reshape("conv", "sum", &shape),
    ]);
    s.finish(k, "decode", ["tokens", "16", "2"], 256)
}

pub(super) fn exp(k: &mut KernelBuilder, x: RegF32) -> RegF32 {
    let log2 = k.mul_f32_imm(x, std::f32::consts::LOG2_E);
    k.ex2_approx_f32(log2)
}

pub(super) fn gates(log_decay: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if log_decay {
        "gdn_log_gates"
    } else {
        "gdn_gates"
    });
    let coefficient = if log_decay { "g" } else { "decay" };
    let shape = ["tokens", "32"];
    let projected = s.bf16(&mut k, "projected", &["tokens", "12352"], "in");
    let a_log = s.buffer(&mut k, "a_log", "bf16", &["32"], "in", Some((-16., 16.)));
    let dt_bias = s.bf16(&mut k, "dt_bias", &["32"], "in");
    let decay = s.buffer(&mut k, coefficient, "f32", &shape, "out", None);
    let beta = s.buffer(&mut k, "beta", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let h = k.tid_x();
    let i = k.mad_lo_u32_imm(t, 32, h);
    let base = k.global_addr_2d(projected, t, 24704, h, 2);
    let a = k.add_u64_imm(base, 24576);
    let b = k.add_u64_imm(base, 24640);
    let av = k.ld_global_bf16_as_f32(a);
    let bv = k.ld_global_bf16_as_f32(b);
    let bias = load(&mut k, dt_bias, h);
    let log = load(&mut k, a_log, h);
    let u = k.add_f32(av, bias);
    let abs = k.abs_f32(u);
    let neg = k.neg_f32(abs);
    let e = exp(&mut k, neg);
    let arg = k.add_f32_imm(e, 1.);
    let log2 = k.lg2_approx_ftz_f32(arg);
    let zero = k.const_f32(0.);
    let positive = k.max_f32(u, zero);
    let ln2 = k.const_f32(std::f32::consts::LN_2);
    // Recover the low bits lost in 1 + e. The correction vanishes in real
    // arithmetic; for tiny e it keeps a negative gate from rounding to zero.
    let rounded = k.add_f32_imm(arg, -1.);
    let error = k.sub_f32(rounded, e);
    let correction = k.div_rn_f32(error, arg);
    let log_arg = k.mul_f32(log2, ln2);
    let corrected = k.sub_f32(log_arg, correction);
    let log1p = k.max_f32(corrected, zero);
    let softplus = k.add_f32(positive, log1p);
    let alpha = exp(&mut k, log);
    let rate = k.mul_f32(alpha, softplus);
    let minus = k.neg_f32(rate);
    let d = if log_decay { minus } else { exp(&mut k, minus) };
    let g = sigmoid(&mut k, bv);
    store_f32(&mut k, decay, i, d);
    store_f32(&mut k, beta, i, g);
    s.math = vec![
        slice("a", "projected", 1, 12288, 12320),
        slice("b", "projected", 1, 12320, 12352),
        pw("u", "add", &["a", "dt_bias"]),
        pw("abs", "abs", &["u"]),
        pw("neg", "neg", &["abs"]),
        pw("e", "exp", &["neg"]),
        constant("arg", "add", "e", 1.),
        pw("log", "log", &["arg"]),
        constant("positive", "max", "u", 0.),
        constant("rounded", "add", "arg", -1.),
        pw("error", "sub", &["rounded", "e"]),
        pw("correction", "div", &["error", "arg"]),
        pw("corrected", "sub", &["log", "correction"]),
        constant("log1p", "max", "corrected", 0.),
        pw("softplus", "add", &["log1p", "positive"]),
        pw("alpha", "exp", &["a_log"]),
        pw("rate", "mul", &["alpha", "softplus"]),
        pw(if log_decay { "g" } else { "minus" }, "neg", &["rate"]),
    ];
    if !log_decay {
        s.math.push(pw("decay", "exp", &["minus"]));
    }
    s.math.push(pw("beta", "sigmoid", &["b"]));
    s.finish(k, "stage", ["tokens", "1", "1"], 32)
}

pub(super) enum Output {
    Dense,
    Scatter,
    Materialized,
    Wy,
}

pub(super) fn output(layout: Output) -> Kernel {
    let compact = matches!(layout, Output::Wy);
    let prefill = matches!(layout, Output::Scatter);
    let materialize = matches!(layout, Output::Materialized | Output::Wy);
    let (mut s, mut k) = OpSpec::new(match layout {
        Output::Dense => "gdn_output",
        Output::Scatter => "gdn_output_prefill",
        Output::Materialized => "gdn_output_bf16",
        Output::Wy => "gdn_wy_gather_out",
    });
    let shape = ["tokens", "32", "128"];
    let physical = if prefill {
        ["max_rows", "32", "128"]
    } else {
        shape
    };
    let (o, source_rows) = if compact {
        use crate::gdn_wy::{C, CHUNKS};
        let capacity = C * CHUNKS;
        let o = s.buffer(
            &mut k,
            "o_chunk",
            "bf16",
            &[&CHUNKS.to_string(), "32", "64", "128"],
            "in",
            Some((-1e14, 1e14)),
        );
        let rows = s.ids(&mut k, "source_rows", &["tokens"], capacity);
        s.math.extend([
            json!({"op":"transpose","input":"o_chunk","out":"tokens_first","perm":[0,2,1,3]}),
            reshape(
                "table",
                "tokens_first",
                &[&capacity.to_string(), "32", "128"],
            ),
            gather("o", "table", "source_rows"),
        ]);
        (o, Some(rows))
    } else {
        (
            s.buffer(&mut k, "o", "f32", &shape, "in", Some((-1e12, 1e12))),
            None,
        )
    };
    let z = if materialize {
        s.math.extend([
            slice("z_flat", "projected", 1, 8192, 12288),
            reshape("z", "z_flat", &shape),
        ]);
        s.bf16(&mut k, "projected", &["tokens", "12352"], "in")
    } else {
        s.bf16(
            &mut k,
            if prefill { "z_table" } else { "z" },
            &physical,
            "in",
        )
    };
    let rows = prefill.then(|| s.destinations(&mut k, "rows", &["tokens"], MAX_TOKENS, false));
    let weight = s.bf16(&mut k, "weight", &["128"], "in");
    let y = s.bf16(
        &mut k,
        "y",
        &physical,
        if prefill { "in_out" } else { "out" },
    );
    if let Some(rows) = source_rows {
        s.dim(&mut k, "tokens", 1, MAX_BATCH_TOKENS);
        wy_gather(&mut k, o, rows, z, weight, y);
        output_math(&mut s, "o", prefill, materialize);
        return s.finish(k, "prefill", ["8", "tokens", "1"], 128);
    }
    s.tokens(&mut k);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let row = k.mad_lo_u32_imm(t, 32, h);
    let packed = rows.map_or(t, |p| id_at(&mut k, p, t));
    if prefill {
        let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
        let skip = k.setp_ge_u32(packed, max_rows);
        k.return_if(skip);
    }
    let head = k.mad_lo_u32_imm(packed, 32, h);
    let tid = reduction_thread(&mut k);
    let i = k.mad_lo_u32_imm(row, 128, tid);
    let v = load_f32(&mut k, o, i);
    // The attention output is BF16 at the RMSNorm input. Keep the normalization,
    // learned weight and sigmoid product in FP32 until the output store.
    let (v, input) = if matches!(layout, Output::Materialized) {
        s.math.push(pw("attention", "cast_bf16", &["o"]));
        (round_bf16(&mut k, v), "attention")
    } else {
        (v, "o")
    };
    let square = k.mul_f32(v, v);
    let sum = block_sum(&mut k, square, 128);
    let scale = k.const_f32(1. / 128.);
    let eps = k.const_f32(EPSILON);
    let var = k.fma_f32(sum, scale, eps);
    let inv = k.rsqrt_approx_f32(var);
    let norm = k.mul_f32(v, inv);
    let rounded = if materialize {
        norm
    } else {
        round_bf16(&mut k, norm)
    };
    let w = load(&mut k, weight, tid);
    let weighted = k.mul_f32(rounded, w);
    let col = k.tid_x();
    let idx = k.mad_lo_u32_imm(head, 128, col);
    let zv = if materialize {
        let channel = k.mad_lo_u32_imm(h, 128, col);
        let base = k.global_addr_2d(z, t, 24704, channel, 2);
        let ptr = k.add_u64_imm(base, 16384);
        k.ld_global_bf16_as_f32(ptr)
    } else {
        load(&mut k, z, idx)
    };
    let g = sigmoid(&mut k, zv);
    let prod = k.mul_f32(weighted, g);
    store(&mut k, y, idx, prod);
    output_math(&mut s, input, prefill, materialize);
    s.finish(
        k,
        if prefill { "prefill" } else { "stage" },
        ["32", "tokens", "1"],
        128,
    )
}

fn output_math(s: &mut OpSpec, input: &str, prefill: bool, materialize: bool) {
    if prefill {
        s.math.push(gather("z", "z_table", "rows"));
    }
    s.math.extend([
        json!({"op":"reduce","kind":"mean_sq","out":"var","input":input,"axis":2,"keepdims":true,"eps":f64::from(EPSILON)}),
        pw("inv","rsqrt",&["var"]),
        pw("scaled","mul",&[input,"inv"]),
    ]);
    let normalized = if materialize {
        "scaled"
    } else {
        s.math.push(pw("rounded", "cast_bf16", &["scaled"]));
        "rounded"
    };
    s.math.extend([
        pw("weighted", "mul", &[normalized, "weight"]),
        pw("gate", "sigmoid", &["z"]),
        pw("prod", "mul", &["weighted", "gate"]),
        pw(if prefill { "result" } else { "y" }, "cast_bf16", &["prod"]),
    ]);
    if prefill {
        s.math.push(scatter("y", "rows", "result", false));
    }
}

fn wy_gather(k: &mut KernelBuilder, o: Reg64, rows: Reg64, z: Reg64, weight: Reg64, y: Reg64) {
    let tile = k.ctaid_x();
    let t = k.ctaid_y();
    let warp = k.warpid();
    let lane = k.laneid();
    let h = k.mad_lo_u32_imm(tile, 4, warp);
    let idx = id_at(k, rows, t);
    let chunk = k.shr_u32_imm(idx, 6);
    let token = k.and_b32_imm(idx, 63);
    let head = k.mad_lo_u32_imm(chunk, 32, h);
    let row = k.mad_lo_u32_imm(head, 64, token);
    let channel = k.mad_lo_u32_imm(h, 128, lane);
    let src = k.global_addr_2d(o, row, 256, lane, 2);
    let weights = k.global_addr_1d(weight, lane, 2);
    let gate = k.global_addr_2d(z, t, 24704, channel, 2);
    let dst = k.global_addr_2d(y, t, 8192, channel, 2);
    let mut stripes = |base, start: u64| {
        [0, 64, 128, 192].map(|offset| {
            let ptr = k.add_u64_imm(base, start + offset);
            k.ld_global_bf16_as_f32(ptr)
        })
    };
    let values = stripes(src, 0);
    let weights = stripes(weights, 0);
    let logits = stripes(gate, 16384);
    // Each stripe reproduces one former warp. Match read_partials' balanced
    // four-warp tree exactly: a left fold can change the rounded BF16 output.
    let [a, b, c, d] = values.map(|v| {
        let square = k.mul_f32(v, v);
        k.warp_reduce_sum_f32(square)
    });
    let lo = k.add_f32(a, b);
    let hi = k.add_f32(c, d);
    let sum = k.add_f32(lo, hi);
    let scale = k.const_f32(1. / 128.);
    let eps = k.const_f32(EPSILON);
    let var = k.fma_f32(sum, scale, eps);
    let inv = k.rsqrt_approx_f32(var);
    for i in 0..4 {
        let norm = k.mul_f32(values[i], inv);
        let weighted = k.mul_f32(norm, weights[i]);
        let gate = sigmoid(k, logits[i]);
        let prod = k.mul_f32(weighted, gate);
        let dst = k.add_u64_imm(dst, i as u64 * 64);
        k.st_global_f32_as_bf16(dst, prod);
    }
}

fn conv_silu() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_silu");
    let shape = ["tokens", "8192"];
    let conv = s.buffer(
        &mut k,
        "conv",
        "f32",
        &shape,
        "in",
        Some((-17179869184., 17179869184.)),
    );
    let active = s.buffer(
        &mut k,
        "active",
        "f32",
        &["tokens", "1"],
        "in",
        Some((0., 1.)),
    );
    let out = s.bf16(&mut k, "qkv", &shape, "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let off = k.mad_lo_u32_imm(tile, 256, tid);
    let i = k.mad_lo_u32_imm(row, 8192, off);
    let x = load_f32(&mut k, conv, i);
    let v = silu(&mut k, x);
    let mask = load_f32(&mut k, active, row);
    let y = k.mul_f32(mask, v);
    store(&mut k, out, i, y);
    s.math = vec![
        pw("activated", "silu", &["conv"]),
        pw("masked", "mul", &["activated", "active"]),
        pw("qkv", "cast_bf16", &["masked"]),
    ];
    s.finish(k, "stage", ["tokens", "32", "1"], 256)
}

const MAX_HISTORY_ROWS: u32 = 3 * MAX_BATCH_SEQS + 1;

// The gather table is virtual: only the last hist_cap rows are materialized.
struct ConvRows {
    projected: Reg64,
    history: Reg64,
    tokens: Reg32,
    hist_cap: Reg32,
}

impl ConvRows {
    fn inputs(s: &mut OpSpec, k: &mut KernelBuilder) -> (Reg64, Reg64) {
        let projected = s.bf16(k, "projected", &["tokens", "12352"], "in");
        let history = s.bf16(k, "previous", &["hist_cap", "8192"], "in");
        s.math.extend([
            slice("raw", "projected", 1, 0, 8192),
            json!({"op":"concat","out":"rows","inputs":["raw","previous"],"axis":0}),
        ]);
        (projected, history)
    }

    fn load(&self, k: &mut KernelBuilder, row: Reg32, col: Reg32) -> [RegF32; 8] {
        let values = [(); 8].map(|_| k.const_f32(0.));
        let bound = k.add_u32(self.tokens, self.hist_cap);
        let valid = k.setp_lt_u32(row, bound);
        k.if_then(valid, |k| {
            let current = k.setp_lt_u32(row, self.tokens);
            k.if_else(
                current,
                |k| {
                    let src = k.global_addr_2d(self.projected, row, 24704, col, 16);
                    for (dst, x) in values.into_iter().zip(load8(k, src, 0)) {
                        k.assign_f32(dst, x);
                    }
                },
                |k| {
                    let lag = k.sub_u32(row, self.tokens);
                    let src = k.global_addr_2d(self.history, lag, 16384, col, 16);
                    for (dst, x) in values.into_iter().zip(load8(k, src, 0)) {
                        k.assign_f32(dst, x);
                    }
                },
            );
        });
        values
    }
}

fn conv_commit() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_commit");
    let chunks = conv_history::history_chunks(3);
    let (projected, history) = ConvRows::inputs(&mut s, &mut k);
    let tail = s.ids(
        &mut k,
        "tail",
        &["chunks"],
        2 * (MAX_BATCH_TOKENS + MAX_HISTORY_ROWS),
    );
    let ids = s.destinations(&mut k, "destinations", &["chunks"], chunks.max(), true);
    let state = s.state(
        &mut k,
        "history",
        "bf16",
        &[&chunks.shape(), "4096"],
        65536.,
    );
    s.dim(&mut k, "chunks", 1, 6 * (MAX_BATCH_SEQS + 1));
    let bound = chunks.bind(&mut s, &mut k);
    let tokens = s.dim(&mut k, "tokens", 1, MAX_BATCH_TOKENS);
    let hist_cap = s.dim(&mut k, "hist_cap", 1, MAX_HISTORY_ROWS);
    let rows = ConvRows {
        projected,
        history,
        tokens,
        hist_cap,
    };
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let slot = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(slot, 0);
    k.return_if(null);
    let skip = k.setp_ge_u32(slot, bound);
    k.return_if(skip);
    let code = id_at(&mut k, tail, t);
    let row = k.shr_u32_imm(code, 1);
    let half = k.and_b32_imm(code, 1);
    let col = k.mad_lo_u32_imm(half, 512, tid);
    let values = rows.load(&mut k, row, col);
    let dst = k.global_addr_2d(state, slot, 8192, tid, 16);
    store8(&mut k, dst, 0, values);
    s.math.push(reshape(
        "halves",
        "rows",
        &["2 * tokens + 2 * hist_cap", "4096"],
    ));
    s.math.extend(padded_table("padded", "halves"));
    s.math.extend([
        gather("last", "padded", "tail"),
        scatter("history", "destinations", "last", true),
    ]);
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}

enum Conv {
    Scalar,
    Vector,
    Direct,
}

fn conv_prefill(mode: Conv) -> Kernel {
    let vector = !matches!(mode, Conv::Scalar);
    let direct = matches!(mode, Conv::Direct);
    let (mut s, mut k) = OpSpec::new(match mode {
        Conv::Direct => "gdn_conv_prefill_direct",
        Conv::Vector => "gdn_conv_prefill_vec",
        Conv::Scalar => "gdn_conv_prefill",
    });
    let shape = ["tokens", "8192"];
    let (projected, rows) = if direct {
        let (projected, history) = ConvRows::inputs(&mut s, &mut k);
        (Some(projected), history)
    } else {
        (None, s.bf16(&mut k, "rows", &["row_cap", "8192"], "in"))
    };
    // One vector spans the four taps of two adjacent channels.
    let weight = if vector {
        s.math.push(reshape("channels", "weight", &["8192", "4"]));
        s.bf16(&mut k, "weight", &["4096", "8"], "in")
    } else {
        s.bf16(&mut k, "weight", &["8192", "4"], "in")
    };
    let capacity = if direct {
        MAX_BATCH_TOKENS + MAX_HISTORY_ROWS
    } else {
        2 * MAX_TOKENS
    };
    let taps = s.ids(&mut k, "taps", &["tokens", "4"], capacity);
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    let tokens = s.dim(
        &mut k,
        "tokens",
        1,
        if direct { MAX_BATCH_TOKENS } else { MAX_TOKENS },
    );
    let row_cap = if direct {
        s.dim(&mut k, "hist_cap", 1, MAX_HISTORY_ROWS)
    } else {
        s.dim(&mut k, "row_cap", 1, 2 * MAX_TOKENS)
    };
    let split = projected.map(|projected| ConvRows {
        projected,
        history: rows,
        tokens,
        hist_cap: row_cap,
    });
    let t = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    s.math.extend(padded_table("padded", "rows"));
    let channels = if vector { "channels" } else { "weight" };
    s.math.extend([
        gather("window", "padded", "taps"),
        json!({"op":"transpose","out":"wt","input":channels,"perm":[1,0]}),
    ]);
    for j in 0..4 {
        let view = format!("view{j}");
        let v = format!("v{j}");
        let w = format!("w{j}");
        s.math.extend([
            slice(&view, "window", 1, j, j + 1),
            reshape(&v, &view, &shape),
            slice(&w, "wt", 0, j, j + 1),
            pw(&format!("p{j}"), "mul", &[&v, &w]),
        ]);
    }
    s.math.extend([
        pw("a", "add", &["p0", "p1"]),
        pw("b", "add", &["a", "p2"]),
        pw("conv", "add", &["b", "p3"]),
    ]);
    if vector {
        // Eight consecutive channels share the same four guarded tap rows.
        let indices: [_; 4] = if direct {
            // Keep five 256-thread CTAs within the SM register budget. The
            // four tap IDs share a row address but remain independent indices.
            k.maxnreg(48);
            let row = k.global_addr_1d(taps, t, 16);
            std::array::from_fn(|j| {
                let ptr = k.add_u64_imm(row, j as u64 * 4);
                k.ld_global_u32(ptr)
            })
        } else {
            std::array::from_fn(|j| {
                let tap = k.const_u32(j as u32);
                let idx = k.mad_lo_u32_imm(t, 4, tap);
                id_at(&mut k, taps, idx)
            })
        };
        let w = k.global_addr_1d(weight, col, 64);
        let coeff: [_; 4] = std::array::from_fn(|i| load8(&mut k, w, 16 * i as i32));
        let mut acc = [k.const_f32(0.); 8];
        for (j, row) in indices.into_iter().enumerate() {
            let x = if let Some(split) = &split {
                split.load(&mut k, row, col)
            } else {
                guarded_load8(&mut k, rows, row, row_cap, 16384, col)
            };
            for i in 0..8 {
                acc[i] = k.fma_f32(x[i], coeff[i / 2][4 * (i % 2) + j], acc[i]);
            }
        }
        let dst = k.global_addr_2d(out, t, 32768, col, 32);
        let [a, b, c, d, e, f, g, h] = acc;
        k.st_global_v4_f32(dst, 0, [a, b, c, d]);
        k.st_global_v4_f32(dst, 16, [e, f, g, h]);
        return s.finish(k, "prefill", ["tokens", "4", "1"], 256);
    }
    let mut acc = k.const_f32(0.);
    for j in 0..4 {
        let tap = k.const_u32(j);
        let idx = k.mad_lo_u32_imm(t, 4, tap);
        let row = id_at(&mut k, taps, idx);
        let p = k.global_addr_2d(rows, row, 16384, col, 2);
        let x = k.const_f32(0.);
        let valid = k.setp_lt_u32(row, row_cap);
        k.if_then(valid, |k| {
            let value = k.ld_global_bf16_as_f32(p);
            k.assign_f32(x, value);
        });
        let w = k.global_addr_2d(weight, col, 8, tap, 2);
        let coeff = k.ld_global_bf16_as_f32(w);
        acc = k.fma_f32(x, coeff, acc);
    }
    let dst = k.global_addr_2d(out, t, 32768, col, 4);
    k.st_global_f32(dst, acc);
    s.finish(k, "prefill", ["tokens", "32", "1"], 256)
}

enum QkNorm {
    Standalone,
    Decode,
    Prefill,
}

fn qk_norm(mode: QkNorm) -> Kernel {
    let fused = !matches!(mode, QkNorm::Standalone);
    let (mut s, mut k) = OpSpec::new(match mode {
        QkNorm::Standalone => "gdn_qk_norm",
        QkNorm::Decode => "fused_gdn_silu_qk_norm",
        QkNorm::Prefill => "fused_gdn_silu_qk_norm_prefill",
    });
    let shape = ["tokens", "64", "128"];
    let input = fused.then(|| {
        let conv = s.buffer(
            &mut k,
            "conv",
            "f32",
            &shape,
            "in",
            Some((-17179869184., 17179869184.)),
        );
        let active = s.buffer(
            &mut k,
            "active",
            "f32",
            &["tokens", "1", "1"],
            "in",
            Some((0., 1.)),
        );
        (conv, active)
    });
    let qkv = if fused {
        s.bf16(&mut k, "qkv", &["tokens", "8192"], "out")
    } else {
        s.bf16(&mut k, "qkv", &shape, "in")
    };
    let shape: &[&str] = if matches!(mode, QkNorm::Prefill) {
        &["tokens", "4096"]
    } else {
        &["tokens", "32", "128"]
    };
    let out = s.buffer(&mut k, "qk", "f32", shape, "out", None);
    qk_norm_math(&mut s, &mode);
    if let (QkNorm::Prefill, Some((conv, active))) = (mode, input) {
        s.dim(&mut k, "tokens", 1, MAX_BATCH_TOKENS);
        qk_norm_prefill(&mut k, conv, active, qkv, out);
        return s.finish(k, "prefill", ["4", "tokens", "2"], 128);
    }
    s.tokens(&mut k);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let tid = reduction_thread(&mut k);
    let off = k.mad_lo_u32_imm(h, 128, tid);
    let src = k.global_addr_2d(qkv, t, 16384, off, 2);
    let x = if let Some((conv, active)) = input {
        // One Q/K head and one V head per CTA. Materialize both BF16 rows,
        // but feed the rounded Q/K values to the reduction from registers.
        let p = k.global_addr_2d(conv, t, 32768, off, 4);
        let pv = k.add_u64_imm(p, 16384);
        let mask = load_f32(&mut k, active, t);
        let [x, v] = [p, pv].map(|ptr| {
            let val = k.ld_global_f32(ptr);
            let act = silu(&mut k, val);
            k.mul_f32(mask, act)
        });
        let dst = k.add_u64_imm(src, 8192);
        k.st_global_f32_as_bf16(src, x);
        k.st_global_f32_as_bf16(dst, v);
        round_bf16(&mut k, x)
    } else {
        k.ld_global_bf16_as_f32(src)
    };
    let sq = k.mul_f32(x, x);
    let total = block_sum(&mut k, sq, 128);
    let var = k.add_f32_imm(total, EPSILON);
    let inv = k.rsqrt_approx_f32(var);
    let norm = k.mul_f32(x, inv);
    let dst = k.global_addr_2d(out, t, 16384, off, 4);
    k.st_global_f32(dst, norm);
    s.finish(
        k,
        if fused { "fused" } else { "stage" },
        ["32", "tokens", "1"],
        128,
    )
}

fn qk_norm_math(s: &mut OpSpec, mode: &QkNorm) {
    let fused = !matches!(mode, QkNorm::Standalone);
    if matches!(mode, QkNorm::Prefill) {
        s.math.extend([
            pw("activated", "silu", &["conv"]),
            pw("masked", "mul", &["activated", "active"]),
            pw("rounded", "cast_bf16", &["masked"]),
        ]);
    } else if fused {
        // Keep the two exact FP32 coefficients from exp_neg_parts visible
        // through the BF16 boundary and the sum-of-squares reduction.
        s.math.extend([
            constant("hi", "scale", "conv", f64::from(NEG_LOG2_E_HI)),
            constant("lo", "scale", "conv", f64::from(NEG_LOG2_E_LO)),
            pw("total", "add", &["hi", "lo"]),
            constant("z", "scale", "total", std::f64::consts::LN_2),
            pw("e", "exp", &["z"]),
            constant("den", "add", "e", 1.),
            pw("activated", "div", &["conv", "den"]),
            pw("masked", "mul", &["activated", "active"]),
            pw("rounded", "cast_bf16", &["masked"]),
        ]);
    }
    s.math.extend([
        slice("x", if fused { "rounded" } else { "qkv" }, 1, 0, 32),
        pw("sq", "mul", &["x", "x"]),
    ]);
    if matches!(mode, QkNorm::Prefill) {
        s.math
            .push(reshape("vectors", "sq", &["tokens", "32", "16", "8"]));
        for i in 0..8 {
            s.math
                .push(slice(&format!("sq{i}"), "vectors", 3, i, i + 1));
        }
        for (name, i) in [("even", 0), ("odd", 4)] {
            let left = format!("{name}_left");
            let right = format!("{name}_right");
            let partial = format!("{name}_partial");
            let lanes = format!("{name}_lanes");
            s.math.extend([
                pw(&left, "add", &[&format!("sq{i}"), &format!("sq{}", i+1)]),
                pw(&right, "add", &[&format!("sq{}", i+2), &format!("sq{}", i+3)]),
                pw(&partial, "add", &[&left, &right]),
                reshape(&lanes, &partial, &["tokens", "32", "16"]),
                json!({"op":"reduce","kind":"sum","out":name,"input":lanes,"axis":2,"keepdims":true}),
            ]);
        }
        s.math.push(pw("sum", "add", &["even", "odd"]));
    } else {
        s.math.push(
            json!({"op":"reduce","kind":"sum","out":"sum","input":"sq","axis":2,"keepdims":true}),
        );
    }
    s.math.extend([
        constant("var", "add", "sum", f64::from(EPSILON)),
        pw("inv", "rsqrt", &["var"]),
    ]);
    if matches!(mode, QkNorm::Prefill) {
        s.math.push(pw("normalized", "mul", &["x", "inv"]));
        s.math
            .push(reshape("qk", "normalized", &["tokens", "4096"]));
    } else {
        s.math.push(pw("qk", "mul", &["x", "inv"]));
    }
    if fused {
        s.math.push(reshape("qkv", "rounded", &["tokens", "8192"]));
    }
}

fn qk_norm_prefill(k: &mut KernelBuilder, conv: Reg64, active: Reg64, qkv: Reg64, out: Reg64) {
    // Each half warp handles one head. A lane owns two adjacent groups of
    // four channels, corresponding to an even and odd lane in the old tree.
    let tile = k.ctaid_x();
    let t = k.ctaid_y();
    let tid = reduction_thread(k);
    let vector = k.mad_lo_u32_imm(tile, 128, tid);
    let half = k.ctaid_z();
    let column = k.mad_lo_u32_imm(half, 512, vector);
    let src = k.global_addr_2d(conv, t, 32768, column, 32);
    let dst = k.global_addr_2d(qkv, t, 16384, column, 16);
    let mask = load_f32(k, active, t);
    let values = [0, 16].map(|off| {
        k.ld_global_v4_f32(src, off).map(|x| {
            let y = silu(k, x);
            k.mul_f32(mask, y)
        })
    });
    let pairs = std::array::from_fn(|i| {
        let row = values[i / 2];
        let j = i % 2 * 2;
        k.cvt_rn_bf16x2_f32(row[j + 1], row[j])
    });
    k.st_global_v4_b32(dst, 0, pairs);
    let is_value = k.setp_ne_u32_imm(half, 0);
    k.return_if(is_value);
    let x = unpack8(k, pairs);
    let [even, odd] = [0, 4].map(|i| {
        let sq = [0, 1, 2, 3].map(|j| k.mul_f32(x[i + j], x[i + j]));
        let lo = k.add_f32(sq[0], sq[1]);
        let hi = k.add_f32(sq[2], sq[3]);
        let mut sum = k.add_f32(lo, hi);
        // Match XOR 16,8,4,2 on the original lane indices. Only the final
        // XOR 1 becomes a local addition of the two independent results.
        for offset in [8, 4, 2, 1] {
            let peer = k.shfl_bfly_f32(sum, offset);
            sum = k.add_f32(sum, peer);
        }
        sum
    });
    let total = k.add_f32(even, odd);
    let var = k.add_f32_imm(total, EPSILON);
    let inv = k.rsqrt_approx_f32(var);
    let normalized = x.map(|v| k.mul_f32(v, inv));
    // Keep the output coverage witness linear in the physical thread ID.
    let tid = k.tid_x();
    let vector = k.mad_lo_u32_imm(tile, 128, tid);
    let dst = k.global_addr_2d(out, t, 16384, vector, 32);
    for i in 0..2 {
        k.st_global_v4_f32(
            dst,
            i as i32 * 16,
            std::array::from_fn(|j| normalized[i * 4 + j]),
        );
    }
}

enum Recurrence {
    Decode,
    Prefill,
    Direct,
}

fn recurrent(mode: Recurrence) -> Kernel {
    let prefill = matches!(mode, Recurrence::Prefill);
    let direct = matches!(mode, Recurrence::Direct);
    let (mut s, mut k) = OpSpec::new(match mode {
        Recurrence::Direct => "gdn_recurrent_decode_direct",
        Recurrence::Prefill => "gdn_recurrent_prefill",
        Recurrence::Decode => "gdn_recurrent_decode",
    });
    let n = if prefill { "max_rows" } else { "tokens" };
    let source = |name: &str| {
        if prefill {
            format!("{name}_table")
        } else {
            name.to_owned()
        }
    };
    let qk = s.buffer(
        &mut k,
        &source("qk"),
        "f32",
        &[n, "32", "128"],
        "in",
        Some((-1.01, 1.01)),
    );
    let qkv = s.bf16(&mut k, &source("qkv"), &[n, "64", "128"], "in");
    let decay = s.buffer(
        &mut k,
        &source("decay"),
        "f32",
        &[n, "32"],
        "in",
        Some((0., 1.)),
    );
    let beta = s.buffer(
        &mut k,
        &source("beta"),
        "f32",
        &[n, "32"],
        "in",
        Some((0., 1.)),
    );
    let rows = prefill.then(|| s.destinations(&mut k, "rows", &["tokens"], MAX_TOKENS, false));
    let slots = if direct {
        s.destinations(
            &mut k,
            "destinations",
            &["tokens", "32"],
            MATRIX_HEADS.max(),
            true,
        )
    } else {
        s.destinations(&mut k, "slot_ids", &["tokens"], MAX_SEQ_SLOTS, true)
    };
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let state = if direct {
        s.state(
            &mut k,
            "matrix",
            "f32",
            &[&MATRIX_HEADS.shape(), "128", "128"],
            65536.,
        )
    } else {
        s.state(
            &mut k,
            "matrix",
            "f32",
            &["seq_slots", "32", "128", "128"],
            65536.,
        )
    };
    let out = s.buffer(&mut k, "o", "f32", &["tokens", "32", "128"], "out", None);
    s.tokens(&mut k);
    let bound = if direct {
        MATRIX_HEADS.bind(&mut s, &mut k)
    } else {
        s.dim(&mut k, "seq_slots", 2, MAX_SEQ_SLOTS)
    };
    let max_rows = prefill.then(|| s.dim(&mut k, "max_rows", 1, MAX_TOKENS));
    let scale = 1. / 128_f64.sqrt();
    let inputs = [qk, qkv, decay, beta];
    let history = [slots, positions, state];
    if direct {
        recurrent_direct(&mut k, inputs, history, out, bound, scale as f32);
    } else {
        recurrent_compact(
            &mut k,
            inputs,
            history,
            out,
            bound,
            scale as f32,
            rows.zip(max_rows),
        );
    }
    if prefill {
        for name in ["qk", "qkv", "decay", "beta"] {
            let padded = format!("{name}_padded");
            s.math.extend(padded_table(&padded, &source(name)));
            s.math.push(gather(name, &padded, "rows"));
        }
    }
    let indices = if direct { "destinations" } else { "slot_ids" };
    s.math.push(gather("state", "matrix", indices));
    s.math.extend([
        reshape("pos", "positions", &["tokens", "1", "1", "1"]),
        reshape("coeff", "decay", &["tokens", "32", "1", "1"]),
        masked("d", "pos", "coeff"),
        pw("decayed", "mul", &["d", "state"]),
        slice("v", "qkv", 1, 32, 64),
    ]);
    for (name, offset) in [("q", 0), ("k", 16)] {
        let x = format!("{name}_slice");
        let y = format!("{name}_single");
        let z = format!("{name}_heads");
        s.math.extend([
            slice(&x, "qk", 1, offset, offset + 16),
            reshape(&y, &x, &["tokens", "16", "1", "128"]),
            json!({"op":"concat","out":z,"inputs":[y,y],"axis":2}),
            reshape(name, &z, &["tokens", "32", "128", "1"]),
        ]);
    }
    s.math.extend([
        constant("query", "scale", "q", scale),
        pw("products", "mul", &["k", "decayed"]),
        json!({"op":"reduce","kind":"sum","out":"proj","input":"products","axis":2,"keepdims":false}),
        pw("err", "sub", &["v", "proj"]),
        reshape("b", "beta", &["tokens", "32", "1"]),
        pw("delta", "mul", &["b", "err"]),
        reshape("row", "delta", &["tokens", "32", "1", "128"]),
        pw("update", "mul", &["k", "row"]),
        pw("next", "add", &["decayed", "update"]),
    ]);
    s.math.extend([
        pw("oprod", "mul", &["query", "next"]),
        json!({"op":"reduce","kind":"sum","out":"readout","input":"oprod","axis":2,"keepdims":false}),
    ]);
    if direct {
        // Select the readout only for in-bounds head IDs. The final row is
        // virtual zero padding, not an additional physical head.
        s.math.extend([
            slice("head", "matrix", 1, 0, 1),
            slice("col", "head", 2, 0, 1),
            reshape("axis4", "col", &[&MATRIX_HEADS.shape(), "1", "1", "1"]),
            json!({"op":"transpose","input":"axis4","out":"axis","perm":[1,2,0,3]}),
            constant("zeros", "scale", "axis", 0.),
            reshape("value", "readout", &["tokens", "32", "1", "128"]),
            pw("broadcast", "add", &["value", "zeros"]),
            constant("padding", "scale", "value", 0.),
            json!({"op":"concat", "out":"checked", "inputs":["broadcast","padding"], "axis":2}),
            json!({"op":"gather", "out":"checked_row", "table":"checked", "indices":"destinations", "axis":2,"batch_dims":2}),
            reshape("valid", "destinations", &["tokens", "32", "1"]),
        ]);
    } else {
        checked_result(
            &mut s,
            "checked_row",
            "readout",
            "matrix",
            "slot_ids",
            "tokens",
            "128",
        );
        s.math
            .push(reshape("valid", "slot_ids", &["tokens", "1", "1"]));
    }
    s.math.extend([
        masked("o", "valid", "checked_row"),
        scatter("matrix", indices, "next", true),
    ]);
    s.finish(
        k,
        if prefill { "prefill" } else { "decode" },
        ["32", "tokens", if direct { "4" } else { "1" }],
        if direct { 32 } else { 128 },
    )
}

// The destination is a whole 64 KiB head. Distinct nonzero IDs imply
// disjoint writes, even across the gaps between physical sequence frames.
fn recurrent_direct(
    k: &mut KernelBuilder,
    [qk, qkv, decay, beta]: [Reg64; 4],
    [destinations, positions, matrix]: [Reg64; 3],
    out: Reg64,
    bound: Reg32,
    scale: f32,
) {
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    // One warp per 128-byte segment. Every column sees all 128 keys in
    // order; no partial dot products or inter-CTA communication are needed.
    let segment = k.ctaid_z();
    let lane = k.tid_x();
    let j = k.mad_lo_u32_imm(segment, 32, lane);
    let bh = k.mad_lo_u32_imm(t, 32, h);
    let head = id_at(k, destinations, bh);
    let active = k.setp_ne_u32_imm(head, 0);
    let fits = k.setp_lt_u32(head, bound);
    let o = k.const_f32(0.);
    let half = k.shr_u32_imm(h, 1);
    let qrow = k.mad_lo_u32_imm(t, 32, half);
    let qp = k.global_addr_1d(qk, qrow, 512);
    let vh = k.mad_lo_u32_imm(t, 64, h);
    let vp = k.global_addr_2d(qkv, vh, 256, j, 2);
    let vp = k.add_u64_imm(vp, 8192);
    let v = k.ld_global_bf16_as_f32(vp);
    let d = load_f32(k, decay, bh);
    let b = load_f32(k, beta, bh);
    let pos = id_at(k, positions, t);
    let fresh = k.setp_eq_u32_imm(pos, 0);
    let zero = k.const_f32(0.);
    k.if_then(fresh, |k| k.assign_f32(d, zero));
    let update = |k: &mut KernelBuilder| {
        let mat = k.global_addr_2d(matrix, head, 65536, j, 4);
        let end = k.const_u32(128);
        let projected = k.const_f32(0.);
        let mut delta = None;
        // Prefetch 16 coalesced rows at once, keeping the original serial
        // FMA chains and vectorizing the warp-uniform Q/K reads.
        for pass in 0..2 {
            let start = k.const_u32(0);
            k.while_lt_u32_step(start, end, 16, |k, i| {
                let i = k.and_b32_imm(i, 112);
                let a = k.global_addr_1d(mat, i, 512);
                let q = k.global_addr_1d(qp, i, 4);
                let keys = [0, 16, 32, 48].map(|offset| k.ld_global_v4_f32(q, 8192 + offset));
                let update = delta.map(|delta| {
                    (
                        delta,
                        [0, 16, 32, 48].map(|offset| k.ld_global_v4_f32(q, offset)),
                    )
                });
                let rows: [_; 16] = std::array::from_fn(|u| {
                    let addr = k.add_u64_imm(a, u as u64 * 512);
                    (addr, k.ld_global_f32(addr))
                });
                for (u, (addr, value)) in rows.into_iter().enumerate() {
                    let key = keys[u / 4][u % 4];
                    let decayed = k.mul_f32(d, value);
                    if let Some((delta, queries)) = update {
                        let query = k.mul_f32_imm(queries[u / 4][u % 4], scale);
                        let x = k.fma_f32(key, delta, decayed);
                        k.fma_f32_into(o, query, x, o);
                        k.st_global_f32(addr, x);
                    } else {
                        k.fma_f32_into(projected, key, decayed, projected);
                    }
                }
            });
            if pass == 0 {
                let err = k.sub_f32(v, projected);
                delta = Some(k.mul_f32(b, err));
            }
        }
    };
    k.if_then(active, |k| k.if_then(fits, update));
    let dst = k.global_addr_2d(out, bh, 512, j, 4);
    k.st_global_f32(dst, o);
}

fn recurrent_compact(
    k: &mut KernelBuilder,
    [qk, qkv, decay, beta]: [Reg64; 4],
    [slots, positions, state]: [Reg64; 3],
    out: Reg64,
    bound: Reg32,
    scale: f32,
    prefill: Option<(Reg64, Reg32)>,
) {
    let (rows, max_rows) = prefill.unzip();
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let j = k.tid_x();
    let slot = id_at(k, slots, t);
    let row = rows.map_or(t, |p| id_at(k, p, t));
    let bh = k.mad_lo_u32_imm(row, 32, h);
    let out_row = k.mad_lo_u32_imm(t, 32, h);
    let dst = k.global_addr_2d(out, out_row, 512, j, 4);
    let active = k.setp_ne_u32_imm(slot, 0);
    let fits = k.setp_lt_u32(slot, bound);
    let zero = k.const_f32(0.);
    let o = k.const_f32(0.);
    let update = |k: &mut KernelBuilder| {
        let half = k.shr_u32_imm(h, 1);
        let qoff = k.mad_lo_u32_imm(half, 128, j);
        let qp = k.global_addr_2d(qk, row, 16384, qoff, 4);
        let kp = k.add_u64_imm(qp, 8192);
        let vi = k.mad_lo_u32_imm(h, 128, j);
        let vp = k.global_addr_2d(qkv, row, 16384, vi, 2);
        let vp = k.add_u64_imm(vp, 8192);
        let inputs = |k: &mut KernelBuilder| {
            [
                k.ld_global_f32(qp),
                k.ld_global_f32(kp),
                k.ld_global_bf16_as_f32(vp),
                load_f32(k, decay, bh),
                load_f32(k, beta, bh),
            ]
        };
        let [qv, kv, v, d, b] = if let Some(cap) = max_rows {
            let valid = k.setp_lt_u32(row, cap);
            let values = [(); 5].map(|_| k.const_f32(0.));
            k.if_then(valid, |k| {
                for (dst, x) in values.into_iter().zip(inputs(k)) {
                    k.assign_f32(dst, x);
                }
            });
            values
        } else {
            inputs(k)
        };
        let qv = k.mul_f32_imm(qv, scale);
        let sq = k.declare_shared("sq", SmemAlign::B16, "f32", 4, 128);
        let sk = k.declare_shared("sk", SmemAlign::B16, "f32", 4, 128);
        let sq = k.smem_base(&sq);
        let sk = k.smem_base(&sk);
        let qa = k.mad_lo_u32_imm(j, 4, sq);
        let ka = k.mad_lo_u32_imm(j, 4, sk);
        k.st_shared_f32(qa, qv);
        k.st_shared_f32(ka, kv);
        k.bar_sync();
        let pos = id_at(k, positions, t);
        let fresh = k.setp_eq_u32_imm(pos, 0);
        k.if_then(fresh, |k| k.assign_f32(d, zero));
        let mat = k.global_addr_2d(state, slot, 2097152, h, 65536);
        let end = k.const_u32(128);
        let projected = k.const_f32(0.);
        let mut delta = None;
        // Each thread owns one matrix column. Recompute the decayed entries in
        // the update pass instead of keeping a 128-register column live.
        for pass in 0..2 {
            let start = k.const_u32(0);
            k.while_lt_u32_step(start, end, 8, |k, i| {
                let i = k.shr_u32_imm(i, 3);
                let i = k.and_b32_imm(i, 15);
                let i = k.shl_b32_imm(i, 3);
                let a = k.global_addr_2d(mat, i, 512, j, 4);
                let ka = k.mad_lo_u32_imm(i, 4, sk);
                let qa = k.mad_lo_u32_imm(i, 4, sq);
                let count = 8;
                let addrs: Vec<_> = (0..count)
                    .map(|u| k.add_u64_imm(a, 512 * u as u64))
                    .collect();
                let values: Vec<_> = addrs.iter().map(|&p| k.ld_global_f32(p)).collect();
                let next: Vec<_> = (0..count)
                    .map(|u| {
                        let off = k.add_u32_imm(ka, 4 * u as u32);
                        let key = k.ld_shared_f32(off);
                        let decayed = k.mul_f32(d, values[u]);
                        if let Some(delta) = delta {
                            let updated = k.fma_f32(key, delta, decayed);
                            let off = k.add_u32_imm(qa, 4 * u as u32);
                            let query = k.ld_shared_f32(off);
                            k.fma_f32_into(o, query, updated, o);
                            updated
                        } else {
                            k.fma_f32_into(projected, key, decayed, projected);
                            decayed
                        }
                    })
                    .collect();
                if delta.is_some() {
                    for (p, x) in addrs.into_iter().zip(next) {
                        k.st_global_f32(p, x);
                    }
                }
            });
            if pass == 0 {
                let err = k.sub_f32(v, projected);
                delta = Some(k.mul_f32(b, err));
            }
        }
    };
    k.if_then(active, |k| k.if_then(fits, update));
    k.st_global_f32(dst, o);
}

fn matrix_load() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_matrix_load");
    let state = s.buffer(
        &mut k,
        "state",
        "f32",
        &[&MATRIX_CHUNKS.shape(), "2048"],
        "in",
        Some((-65536., 65536.)),
    );
    let ids = s.ids(&mut k, "sources", &["chunks"], MATRIX_CHUNKS.max());
    let matrix = s.buffer(&mut k, "matrix", "f32", &["chunks", "2048"], "out", None);
    s.dim(&mut k, "chunks", 1, MAX_SEQ_SLOTS * 256);
    let bound = MATRIX_CHUNKS.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let id = id_at(&mut k, ids, t);
    let active = k.setp_ne_u32_imm(id, 0);
    let in_range = k.setp_lt_u32(id, bound);
    let valid = k.and_pred(active, in_range);
    let dst = k.global_addr_2d(matrix, t, 8192, tid, 16);
    let row = std::array::from_fn(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(state, id, 8192, tid, 16);
        for (dst, x) in row.into_iter().zip(k.ld_global_v4_f32(src, 0)) {
            k.assign_f32(dst, x);
        }
    });
    k.st_global_v4_f32(dst, 0, row);
    s.math.extend(padded_table("padded", "state"));
    s.math.extend([
        gather("prev", "padded", "sources"),
        reshape("valid", "sources", &["chunks", "1"]),
        masked("matrix", "valid", "prev"),
    ]);
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}

fn matrix_commit() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_matrix_commit");
    let matrix = s.buffer(
        &mut k,
        "matrix",
        "f32",
        &["chunks", "2048"],
        "in",
        Some((-65536., 65536.)),
    );
    let ids = s.destinations(
        &mut k,
        "destinations",
        &["chunks"],
        MATRIX_CHUNKS.max(),
        true,
    );
    let state = s.state(
        &mut k,
        "state",
        "f32",
        &[&MATRIX_CHUNKS.shape(), "2048"],
        65536.,
    );
    s.dim(&mut k, "chunks", 1, MAX_SEQ_SLOTS * 256);
    let bound = MATRIX_CHUNKS.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let id = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(id, 0);
    k.return_if(null);
    let skip = k.setp_ge_u32(id, bound);
    k.return_if(skip);
    let src = k.global_addr_2d(matrix, t, 8192, tid, 16);
    let dst = k.global_addr_2d(state, id, 8192, tid, 16);
    let row = k.ld_global_v4_f32(src, 0);
    k.st_global_v4_f32(dst, 0, row);
    s.math = vec![scatter("state", "destinations", "matrix", true)];
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gdn_wy_gather_out_reduces_four_independent_warp_stripes() {
        let gather = output(Output::Wy);
        assert_eq!(gather.launch.grid, ["8", "tokens", "1"]);
        assert_eq!(gather.launch.block, [128, 1, 1]);
        assert!(!gather.ptx.contains("bar.sync"));
        assert!(!gather.ptx.contains(".shared"));
        let distances: Vec<_> = gather
            .ptx
            .lines()
            .filter(|line| line.contains("shfl.sync.bfly.b32"))
            .map(|line| line.split(", ").nth(2).unwrap())
            .collect();
        assert_eq!(distances, ["16", "8", "4", "2", "1"].repeat(4));
        assert_eq!(gather.ptx.matches("rsqrt.approx.f32").count(), 1);
        assert_eq!(gather.ptx.matches("st.global.b16").count(), 4);
    }

    #[test]
    fn prefill_silu_normalizes_rounded_qk_in_half_a_warp_and_keeps_v() {
        let prefill = qk_norm(QkNorm::Prefill);
        let decode = qk_norm(QkNorm::Decode);
        let mut params = decode.spec.params;
        assert_eq!(params[3]["name"], "qk");
        params[3]["shape"] = json!(["tokens", "4096"]);
        assert_eq!(prefill.spec.params, params);
        assert_eq!(prefill.spec.dims["tokens"], json!({"min":1,"max":8192}));
        assert_eq!(prefill.launch.grid, ["4", "tokens", "2"]);
        assert_eq!(prefill.launch.block, [128, 1, 1]);
        assert!(prefill.spec.math.contains(&slice("x", "rounded", 1, 0, 32)));
        assert!(
            prefill
                .spec
                .math
                .contains(&reshape("qkv", "rounded", &["tokens", "8192"]))
        );
        let (activate, normalize) = prefill.ptx.split_once("bra L_DONE").unwrap();
        assert_eq!(activate.matches("ld.global.v4.f32").count(), 2);
        assert_eq!(activate.matches("fma.rm.f32").count(), 8);
        assert_eq!(activate.matches("cvt.rn.bf16x2.f32").count(), 4);
        assert_eq!(activate.matches("st.global.v4.b32").count(), 1);
        assert!(!normalize.contains("ld.global"));
        assert_eq!(normalize.matches("shfl.sync.bfly.b32").count(), 8);
        assert_eq!(normalize.matches("st.global.v4.f32").count(), 2);
        assert!(!prefill.ptx.contains("bar.sync"));
    }

    #[test]
    fn log_gates_reads_only_scalar_inputs_and_writes_two_gates() {
        let gates = gates(true);
        assert_eq!(gates.launch.grid, ["tokens", "1", "1"]);
        assert_eq!(gates.launch.block, [32, 1, 1]);
        assert_eq!(gates.spec.params.len(), 6);
        assert_eq!(gates.ptx.matches("ld.global.b16").count(), 4);
        assert_eq!(gates.ptx.matches("lg2.approx.ftz.f32").count(), 1);
        assert_eq!(gates.ptx.matches("st.global.f32").count(), 2);
        assert!(!gates.ptx.contains("global.v4"));
    }

    #[test]
    fn direct_convolution_and_tail_use_the_same_virtual_rows() {
        let conv = conv_prefill(Conv::Direct);
        let commit = conv_commit();
        let ple = conv_prefill(Conv::Vector);
        assert_eq!(conv.launch.grid, ple.launch.grid);
        assert_eq!(conv.launch.block, ple.launch.block);
        assert_eq!(conv.spec.math[2..], ple.spec.math);
        assert_eq!(conv.spec.math[..2], commit.spec.math[..2]);
        assert_eq!(conv.spec.params[..2], commit.spec.params[..2]);
        assert_eq!(conv.spec.math[1]["inputs"], json!(["raw", "previous"]));
        assert_eq!(conv.ptx.matches("fma.rn.f32").count(), 32);
        assert_eq!(conv.ptx.matches("st.global.v4.f32").count(), 2);
        assert_eq!(commit.ptx.matches("st.global.v4.b32").count(), 1);
        for (kernel, taps) in [(&conv, 4), (&commit, 1)] {
            assert_eq!(kernel.ptx.matches("setp.lt.u32").count(), 2 * taps);
            assert_eq!(kernel.ptx.matches(", 24704;").count(), taps);
            assert_eq!(kernel.ptx.matches(", 16384;").count(), taps);
        }
    }

    #[test]
    fn prefill_qk_reduction_tracks_the_scalar_tree_after_bf16_rounding() {
        fn warp_sum(mut lanes: [f32; 32]) -> f32 {
            for stride in [16, 8, 4, 2, 1] {
                for i in 0..stride {
                    lanes[i] += lanes[i + stride];
                }
            }
            lanes[0]
        }
        let mut seed = 0x1367_4fa2u32;
        let mut worst = 0.0f32;
        for head in 0..4096 {
            let values: [f32; 128] = std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let x = (seed as i32 as f32) * (1. / 134217728.);
                let y = if head % 31 == 0 {
                    0.
                } else {
                    x / (1. + (-x).exp())
                };
                let bits = y.to_bits();
                f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff_0000)
            });
            let sq = values.map(|x| x * x);
            let [a, b, c, d] = [0, 32, 64, 96].map(|i| warp_sum(sq[i..i + 32].try_into().unwrap()));
            let scalar = ((a + b) + (c + d) + EPSILON).sqrt().recip();
            let partials = std::array::from_fn(|lane| {
                let i = lane * 4;
                (sq[i] + sq[i + 1]) + (sq[i + 2] + sq[i + 3])
            });
            let sum = warp_sum(partials);
            let [even, odd] = [0, 1].map(|parity| {
                let mut lanes: [_; 16] = std::array::from_fn(|i| partials[2 * i + parity]);
                for stride in [8, 4, 2, 1] {
                    for i in 0..stride {
                        lanes[i] += lanes[i + stride];
                    }
                }
                lanes[0]
            });
            assert_eq!((even + odd).to_bits(), sum.to_bits(), "head {head}");
            let vector = (sum + EPSILON).sqrt().recip();
            for x in values {
                let error = (x * scalar - x * vector).abs();
                assert!(error <= 2e-7, "head {head}: {error}");
                worst = worst.max(error);
            }
        }
        eprintln!("maximum Q/K reduction difference: {worst:e}");
    }
}
