use crate::{common::*, conv_history};
use serde_json::json;

// Stop each strided view at the last byte of its layer in the last slot.
const CHUNKS_PER_SLOT: u32 = SLOT_STRIDE_BYTES / 8192;
const MATRIX_CHUNKS: u32 = (SLOT_COUNT - 1) * CHUNKS_PER_SLOT + 256;

pub fn kernels() -> Vec<Kernel> {
    vec![
        conv_decode(),
        conv_prefill(),
        conv_silu(),
        conv_history::load("gdn_conv_load", 3),
        conv_history::commit("gdn_conv_commit", 3),
        matrix_load(),
        matrix_commit(),
        qk_norm(),
        recurrent(false),
        recurrent(true),
        gates(false),
        output(false, false),
        output(true, false),
        output(false, true),
    ]
}

fn conv_decode() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_decode");
    let shape = ["tokens", "8192"];
    let raw = s.bf16(&mut k, "raw", &shape, "in");
    let weight = s.bf16(&mut k, "weight", &["8192", "4"], "in");
    let slots = s.destinations(&mut k, "slot_ids", &["tokens"], 32768, true);
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let history = s.state(&mut k, "history", "bf16", &["slots", "3", "8192"], 65536.);
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let bound = s.dim(&mut k, "slots", 2, 32768);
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
    let a = s.bf16(&mut k, "a", &shape, "in");
    let b = s.bf16(&mut k, "b", &shape, "in");
    let a_log = s.buffer(&mut k, "a_log", "bf16", &["32"], "in", Some((-16., 16.)));
    let dt_bias = s.bf16(&mut k, "dt_bias", &["32"], "in");
    let decay = s.buffer(&mut k, coefficient, "f32", &shape, "out", None);
    let beta = s.buffer(&mut k, "beta", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let h = k.tid_x();
    let i = k.mad_lo_u32_imm(t, 32, h);
    let av = load(&mut k, a, i);
    let bv = load(&mut k, b, i);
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

fn output(prefill: bool, materialize: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if materialize {
        "gdn_output_bf16"
    } else if prefill {
        "gdn_output_prefill"
    } else {
        "gdn_output"
    });
    let shape = ["tokens", "32", "128"];
    let physical = if prefill {
        ["32768", "32", "128"]
    } else {
        shape
    };
    let o = s.buffer(&mut k, "o", "f32", &shape, "in", Some((-1e12, 1e12)));
    let z = s.bf16(
        &mut k,
        if prefill { "z_table" } else { "z" },
        &physical,
        "in",
    );
    let rows = prefill.then(|| s.destinations(&mut k, "rows", &["tokens"], 32768, false));
    let weight = s.bf16(&mut k, "weight", &["128"], "in");
    let y = s.bf16(
        &mut k,
        "y",
        &physical,
        if prefill { "in_out" } else { "out" },
    );
    s.tokens(&mut k);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let row = k.mad_lo_u32_imm(t, 32, h);
    let packed = rows.map_or(t, |p| id_at(&mut k, p, t));
    let head = k.mad_lo_u32_imm(packed, 32, h);
    let tid = reduction_thread(&mut k);
    let i = k.mad_lo_u32_imm(row, 128, tid);
    let v = load_f32(&mut k, o, i);
    // The attention output is BF16 at the RMSNorm input. Keep the normalization,
    // learned weight and sigmoid product in FP32 until the output store.
    let (v, input) = if materialize {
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
    let zv = load(&mut k, z, idx);
    let g = sigmoid(&mut k, zv);
    let prod = k.mul_f32(weighted, g);
    store(&mut k, y, idx, prod);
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
    s.finish(
        k,
        if prefill { "prefill" } else { "stage" },
        ["32", "tokens", "1"],
        128,
    )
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

fn conv_prefill() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_conv_prefill");
    let shape = ["tokens", "8192"];
    let rows = s.bf16(&mut k, "rows", &["65536", "8192"], "in");
    let weight = s.bf16(&mut k, "weight", &["8192", "4"], "in");
    let taps = s.ids(&mut k, "taps", &["tokens", "4"], 65536);
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let mut acc = k.const_f32(0.);
    s.math = vec![
        gather("window", "rows", "taps"),
        json!({"op":"transpose","out":"wt","input":"weight","perm":[1,0]}),
    ];
    for j in 0..4 {
        let tap = k.const_u32(j);
        let idx = k.mad_lo_u32_imm(t, 4, tap);
        let row = id_at(&mut k, taps, idx);
        let p = k.global_addr_2d(rows, row, 16384, col, 2);
        let x = k.ld_global_bf16_as_f32(p);
        let w = k.global_addr_2d(weight, col, 8, tap, 2);
        let coeff = k.ld_global_bf16_as_f32(w);
        acc = k.fma_f32(x, coeff, acc);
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
    let dst = k.global_addr_2d(out, t, 32768, col, 4);
    k.st_global_f32(dst, acc);
    s.math.extend([
        pw("a", "add", &["p0", "p1"]),
        pw("b", "add", &["a", "p2"]),
        pw("conv", "add", &["b", "p3"]),
    ]);
    s.finish(k, "prefill", ["tokens", "32", "1"], 256)
}

fn qk_norm() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_qk_norm");
    let qkv = s.bf16(&mut k, "qkv", &["tokens", "64", "128"], "in");
    let out = s.buffer(&mut k, "qk", "f32", &["tokens", "32", "128"], "out", None);
    s.tokens(&mut k);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let tid = reduction_thread(&mut k);
    let off = k.mad_lo_u32_imm(h, 128, tid);
    let src = k.global_addr_2d(qkv, t, 16384, off, 2);
    let x = k.ld_global_bf16_as_f32(src);
    let sq = k.mul_f32(x, x);
    let total = block_sum(&mut k, sq, 128);
    let var = k.add_f32_imm(total, EPSILON);
    let inv = k.rsqrt_approx_f32(var);
    let norm = k.mul_f32(x, inv);
    let dst = k.global_addr_2d(out, t, 16384, off, 4);
    k.st_global_f32(dst, norm);
    s.math = vec![
        slice("x", "qkv", 1, 0, 32),
        pw("sq", "mul", &["x", "x"]),
        json!({"op":"reduce","kind":"sum","out":"sum","input":"sq","axis":2,"keepdims":true}),
        constant("var", "add", "sum", f64::from(EPSILON)),
        pw("inv", "rsqrt", &["var"]),
        pw("qk", "mul", &["x", "inv"]),
    ];
    s.finish(k, "stage", ["32", "tokens", "1"], 128)
}

fn recurrent(prefill: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if prefill {
        "gdn_recurrent_prefill"
    } else {
        "gdn_recurrent_decode"
    });
    let n = if prefill { "32768" } else { "tokens" };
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
    let rows = prefill.then(|| s.destinations(&mut k, "rows", &["tokens"], 32768, false));
    let slots = s.destinations(&mut k, "slot_ids", &["tokens"], 32, true);
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let state = s.state(&mut k, "matrix", "f32", &["32", "32", "128", "128"], 65536.);
    let out = s.buffer(&mut k, "o", "f32", &["tokens", "32", "128"], "out", None);
    s.tokens(&mut k);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    let j = k.tid_x();
    let slot = id_at(&mut k, slots, t);
    let row = rows.map_or(t, |p| id_at(&mut k, p, t));
    let bh = k.mad_lo_u32_imm(row, 32, h);
    let out_row = k.mad_lo_u32_imm(t, 32, h);
    let dst = k.global_addr_2d(out, out_row, 512, j, 4);
    let valid = k.setp_ne_u32_imm(slot, 0);
    let zero = k.const_f32(0.);
    let scale = 1. / 128_f64.sqrt();
    let o = k.const_f32(0.);
    k.if_then(valid, |k| {
        let half = k.shr_u32_imm(h, 1);
        let qoff = k.mad_lo_u32_imm(half, 128, j);
        let qp = k.global_addr_2d(qk, row, 16384, qoff, 4);
        let kp = k.add_u64_imm(qp, 8192);
        let qv = k.ld_global_f32(qp);
        let qv = k.mul_f32_imm(qv, scale as f32);
        let kv = k.ld_global_f32(kp);
        let sq = k.declare_shared("sq", SmemAlign::B16, "f32", 4, 128);
        let sk = k.declare_shared("sk", SmemAlign::B16, "f32", 4, 128);
        let sq = k.smem_base(&sq);
        let sk = k.smem_base(&sk);
        let qa = k.mad_lo_u32_imm(j, 4, sq);
        let ka = k.mad_lo_u32_imm(j, 4, sk);
        k.st_shared_f32(qa, qv);
        k.st_shared_f32(ka, kv);
        k.bar_sync();
        let vi = k.mad_lo_u32_imm(h, 128, j);
        let vp = k.global_addr_2d(qkv, row, 16384, vi, 2);
        let vp = k.add_u64_imm(vp, 8192);
        let v = k.ld_global_bf16_as_f32(vp);
        let d = load_f32(k, decay, bh);
        let pos = id_at(k, positions, t);
        let fresh = k.setp_eq_u32_imm(pos, 0);
        k.if_then(fresh, |k| k.assign_f32(d, zero));
        let b = load_f32(k, beta, bh);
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
                let addrs: [_; 8] = std::array::from_fn(|u| k.add_u64_imm(a, 512 * u as u64));
                let values = addrs.map(|addr| k.ld_global_f32(addr));
                let next = std::array::from_fn::<_, 8, _>(|u| {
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
                });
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
    });
    k.st_global_f32(dst, o);
    if prefill {
        for name in ["qk", "qkv", "decay", "beta"] {
            s.math.push(gather(name, &source(name), "rows"));
        }
    }
    s.math.extend([
        gather("state", "matrix", "slot_ids"),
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
        constant("query","scale","q",scale),
        pw("products","mul",&["k","decayed"]),
        json!({"op":"reduce","kind":"sum","out":"proj","input":"products","axis":2,"keepdims":false}),
        pw("err","sub",&["v","proj"]),
        reshape("b","beta",&["tokens","32","1"]),
        pw("delta","mul",&["b","err"]),
        reshape("row","delta",&["tokens","32","1","128"]),
        pw("update","mul",&["k","row"]),
        pw("next","add",&["decayed","update"]),
        scatter("matrix","slot_ids","next",true),
        pw("oprod","mul",&["query","next"]),
        json!({"op":"reduce","kind":"sum","out":"readout","input":"oprod","axis":2,"keepdims":false}),
        reshape("valid","slot_ids",&["tokens","1","1"]),
        masked("o","valid","readout"),
    ]);
    s.finish(
        k,
        if prefill { "prefill" } else { "decode" },
        ["32", "tokens", "1"],
        128,
    )
}

fn matrix_load() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_matrix_load");
    let state = s.buffer(
        &mut k,
        "state",
        "f32",
        &[&MATRIX_CHUNKS.to_string(), "2048"],
        "in",
        Some((-65536., 65536.)),
    );
    let ids = s.ids(&mut k, "sources", &["chunks"], MATRIX_CHUNKS);
    let matrix = s.buffer(&mut k, "matrix", "f32", &["chunks", "2048"], "out", None);
    s.dim(&mut k, "chunks", 1, 8192);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let id = id_at(&mut k, ids, t);
    let valid = k.setp_ne_u32_imm(id, 0);
    let dst = k.global_addr_2d(matrix, t, 8192, tid, 16);
    let row = std::array::from_fn(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(state, id, 8192, tid, 16);
        for (dst, x) in row.into_iter().zip(k.ld_global_v4_f32(src, 0)) {
            k.assign_f32(dst, x);
        }
    });
    k.st_global_v4_f32(dst, 0, row);
    s.math = vec![
        gather("prev", "state", "sources"),
        reshape("valid", "sources", &["chunks", "1"]),
        masked("matrix", "valid", "prev"),
    ];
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
    let ids = s.destinations(&mut k, "destinations", &["chunks"], MATRIX_CHUNKS, true);
    let state = s.state(
        &mut k,
        "state",
        "f32",
        &[&MATRIX_CHUNKS.to_string(), "2048"],
        65536.,
    );
    s.dim(&mut k, "chunks", 1, 8192);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let id = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(id, 0);
    k.return_if(null);
    let src = k.global_addr_2d(matrix, t, 8192, tid, 16);
    let dst = k.global_addr_2d(state, id, 8192, tid, 16);
    let row = k.ld_global_v4_f32(src, 0);
    k.st_global_v4_f32(dst, 0, row);
    s.math = vec![scatter("state", "destinations", "matrix", true)];
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}
