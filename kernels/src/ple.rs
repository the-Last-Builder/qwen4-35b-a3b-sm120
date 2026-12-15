use crate::{common::*, conv_history};
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![
        ngram_gather(),
        gate(false),
        gate(true),
        conv_history::load("ple_conv_load", 9),
        conv_window(),
        convolution(),
        conv_history::commit("ple_conv_commit", 9),
        epilogue(false),
        epilogue(true),
    ]
}

fn ngram_gather() -> Kernel {
    let (mut s, mut k) = OpSpec::new("ple_ngram_gather");
    let table = s.buffer(&mut k, "table", "e4m3", &["160003584", "128"], "in", None);
    let rows = s.ids(&mut k, "rows", &["tokens", "16"], 160003584);
    let scale = s.bf16(&mut k, "scale", &["1"], "in");
    let out = s.bf16(&mut k, "embedding", &["tokens", "2048"], "out");
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let head = k.ctaid_y();
    let lane = k.tid_x();
    let index = k.global_addr_2d(rows, t, 64, head, 4);
    let row = k.ld_global_u32(index);
    let scale = k.ld_global_bf16_as_f32(scale);
    // Table offsets can exceed 4 GiB; form both products wide.
    let src = k.global_addr_2d(table, row, 128, lane, 4);
    let word = k.ld_global_u32(src);
    let [a, b, c, d] = k.unpack_e4m3x4_to_f32(word);
    let dst = k.global_addr_2d(out, t, 4096, head, 256);
    let dst = k.global_addr_1d(dst, lane, 8);
    for (offset, lo, hi) in [(0, a, b), (4, c, d)] {
        let lo = k.mul_f32(lo, scale);
        let hi = k.mul_f32(hi, scale);
        let pair = k.cvt_rn_bf16x2_f32(hi, lo);
        let addr = k.add_u64_imm(dst, offset);
        k.st_global_b32(addr, pair);
    }
    s.math = vec![
        gather("selected", "table", "rows"),
        pw("scaled", "mul", &["selected", "scale"]),
        pw("rounded", "cast_bf16", &["scaled"]),
        reshape("embedding", "rounded", &["tokens", "2048"]),
    ];
    s.finish(k, "indexed", ["tokens", "16", "1"], 32)
}

fn gate(materialize: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if materialize {
        "ple_gate_bf16"
    } else {
        "ple_gate"
    });
    let boundary = |k: &mut KernelBuilder, v| if materialize { round_bf16(k, v) } else { v };
    let shape = ["tokens", "4", "2048"];
    let key = s.bf16(&mut k, "key", &shape, "in");
    let query = s.bf16(&mut k, "query", &shape, "in");
    let value = s.bf16(&mut k, "value", &["tokens", "1", "2048"], "in");
    let out = s.bf16(&mut k, "gate", &["4*tokens", "2048"], "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let token = k.shr_u32_imm(row, 2);
    let tid = reduction_thread(&mut k);
    let start = k.mad_lo_u32_imm(row, HIDDEN, tid);
    let mut dot = k.const_f32(0.);
    for chunk in 0..8 {
        let i = k.add_u32_imm(start, chunk * 256);
        let a = load(&mut k, key, i);
        let b = load(&mut k, query, i);
        dot = if materialize {
            let product = k.mul_f32(a, b);
            let product = round_bf16(&mut k, product);
            k.add_f32(dot, product)
        } else {
            k.fma_f32(a, b, dot)
        };
    }
    let sum = block_sum(&mut k, dot, 256);
    let sum = boundary(&mut k, sum);
    let inv = 1. / (HIDDEN as f64).sqrt();
    let d = k.mul_f32_imm(sum, inv as f32);
    let d = boundary(&mut k, d);
    let eps = k.const_f32(EPSILON);
    let abs = k.abs_f32(d);
    let clamped = k.max_f32(abs, eps);
    let mag = k.sqrt_rn_f32(clamped);
    let mag = boundary(&mut k, mag);
    let zero = k.const_f32(0.);
    let negative = k.setp_lt_f32(d, zero);
    let indicator = k.selp_f32_imm(1., zero, negative);
    let minus_two = k.const_f32(-2.);
    let one = k.const_f32(1.);
    let sign = k.fma_f32(indicator, minus_two, one);
    let sign = if materialize {
        let equal = k.setp_eq_f32(d, zero);
        let eq = k.selp_f32_imm(1., zero, equal);
        k.sub_f32(sign, eq)
    } else {
        sign
    };
    let signed = k.mul_f32(sign, mag);
    let g = sigmoid(&mut k, signed);
    let g = boundary(&mut k, g);
    let vp = k.global_addr_2d(value, token, 4096, tid, 16);
    let dst = k.global_addr_2d(out, row, 4096, tid, 16);
    let values = load8(&mut k, vp, 0).map(|v| k.mul_f32(g, v));
    store8(&mut k, dst, 0, values);
    if materialize {
        s.math = vec![
            pw("mul", "mul", &["key", "query"]),
            pw("products", "cast_bf16", &["mul"]),
            json!({"op":"reduce","kind":"sum","out":"sum","input":"products","axis":2,"keepdims":true}),
            pw("dot", "cast_bf16", &["sum"]),
            constant("scaled", "scale", "dot", inv),
            pw("d", "cast_bf16", &["scaled"]),
            pw("abs", "abs", &["d"]),
            constant("clamped", "max", "abs", f64::from(EPSILON)),
            pw("root", "sqrt", &["clamped"]),
            pw("magnitude", "cast_bf16", &["root"]),
            constant("neg", "cmp_lt", "d", 0.),
            constant("delta", "scale", "neg", -2.),
            constant("unit", "add", "delta", 1.),
            constant("eq", "cmp_eq", "d", 0.),
            pw("sign", "sub", &["unit", "eq"]),
            pw("signed", "mul", &["sign", "magnitude"]),
            pw("sigmoid", "sigmoid", &["signed"]),
            pw("g", "cast_bf16", &["sigmoid"]),
            pw("product", "mul", &["g", "value"]),
            pw("rounded", "cast_bf16", &["product"]),
            reshape("gate", "rounded", &["4*tokens", "2048"]),
        ];
        return s.finish(k, "stage", ["4*tokens", "1", "1"], 256);
    }
    s.math = vec![
        pw("products", "mul", &["key", "query"]),
        json!({"op":"reduce","kind":"sum","out":"dot","input":"products","axis":2,"keepdims":true}),
        constant("d", "scale", "dot", inv),
        pw("abs", "abs", &["d"]),
        constant("clamped", "max", "abs", f64::from(EPSILON)),
        pw("magnitude", "sqrt", &["clamped"]),
        constant("neg", "cmp_lt", "d", 0.),
        constant("delta", "scale", "neg", -2.),
        constant("sign", "add", "delta", 1.),
        pw("signed", "mul", &["sign", "magnitude"]),
        pw("g", "sigmoid", &["signed"]),
        pw("product", "mul", &["g", "value"]),
        pw("rounded", "cast_bf16", &["product"]),
        reshape("gate", "rounded", &["4*tokens", "2048"]),
    ];
    s.reference(k, "4*tokens")
}

// Read the immutable history snapshot and current chunk through one row view.
fn conv_window() -> Kernel {
    let (mut s, mut k) = OpSpec::new("ple_conv_window");
    let rows = s.bf16(&mut k, "rows", &["row_cap", "8192"], "in");
    let taps = s.ids(&mut k, "taps", &["tokens", "9"], 2 * MAX_TOKENS);
    let windows = s.bf16(&mut k, "windows", &["tokens", "9", "8192"], "out");
    s.tokens(&mut k);
    let row_cap = s.dim(&mut k, "row_cap", 1, 2 * MAX_TOKENS);
    let t = k.ctaid_x();
    let j = k.ctaid_y();
    let half = k.ctaid_z();
    let tid = k.tid_x();
    let index = k.mad_lo_u32_imm(t, 9, j);
    let row = id_at(&mut k, taps, index);
    let vector = k.mad_lo_u32_imm(half, 512, tid);
    let values = guarded_load8(&mut k, rows, row, row_cap, 16384, vector);
    let dst = k.global_addr_2d(windows, index, 16384, vector, 16);
    store8(&mut k, dst, 0, values);
    s.math.extend(padded_table("padded", "rows"));
    s.math.push(gather("windows", "padded", "taps"));
    s.finish(k, "window", ["tokens", "9", "2"], 512)
}

// Stateless convolution stage. Window rows are the unmodified nine previous
// normalized activations, oldest first; current is supplied separately.
fn convolution() -> Kernel {
    let (mut s, mut k) = OpSpec::new("ple_dilated_conv");
    let shape = ["tokens", "8192"];
    let norm = s.bf16(&mut k, "norm", &shape, "in");
    let weight = s.bf16(&mut k, "weight", &["8192", "4"], "in");
    let history = s.bf16(&mut k, "history", &["tokens", "9", "8192"], "in");
    let out = s.buffer(&mut k, "conv", "f32", &shape, "out", None);
    s.tokens(&mut k);
    let token = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let i = k.mad_lo_u32_imm(token, 8192, col);
    let hist = k.global_addr_2d(history, token, 9 * 16384, col, 2);
    let mut conv = k.const_f32(0.);
    s.math
        .push(json!({"op":"transpose","out":"wt","input":"weight","perm":[1,0]}));
    for j in 0..4u32 {
        let tap = k.const_u32(j);
        let w_index = k.global_addr_2d(weight, col, 8, tap, 2);
        let w = k.ld_global_bf16_as_f32(w_index);
        let x = if j == 3 {
            load(&mut k, norm, i)
        } else {
            let p = k.add_u64_imm(hist, u64::from(j) * 3 * 16384);
            k.ld_global_bf16_as_f32(p)
        };
        conv = if j == 0 {
            k.mul_f32(x, w)
        } else {
            k.fma_f32(x, w, conv)
        };
        let input = if j == 3 {
            "norm".to_owned()
        } else {
            let view = format!("hist{j}");
            let tap = format!("tap{j}");
            s.math.push(json!({"op":"slice","input":"history","out":view,"axis":1,"start":(3*j).to_string(),"end":(3*j+1).to_string()}));
            s.math.push(reshape(&tap, &view, &shape));
            tap
        };
        let coeff = format!("coeff{j}");
        let product = format!("prod{j}");
        s.math.push(json!({"op":"slice","input":"wt","out":coeff,"axis":0,"start":j.to_string(),"end":(j+1).to_string()}));
        s.math.push(pw(&product, "mul", &[&input, &coeff]));
    }
    let dst = k.global_addr_2d(out, token, 32768, col, 4);
    k.st_global_f32(dst, conv);
    s.math.extend([
        pw("a", "add", &["prod0", "prod1"]),
        pw("b", "add", &["a", "prod2"]),
        pw("conv", "add", &["b", "prod3"]),
    ]);
    s.finish(k, "window", ["tokens", "32", "1"], 256)
}

fn epilogue(materialize: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if materialize {
        "ple_silu_add_bf16"
    } else {
        "ple_silu_add"
    });
    let shape = ["32*tokens", "256"];
    let gate = s.bf16(&mut k, "gate", &shape, "in");
    let conv = s.buffer(
        &mut k,
        "conv",
        "f32",
        &shape,
        "in",
        Some((-17179869184., 17179869184.)),
    );
    let h = s.bf16(&mut k, "h", &shape, "in_out");
    s.tokens(&mut k);
    let i = linear_index(&mut k);
    let p = k.global_addr_1d(conv, i, 4);
    let v = k.ld_global_f32(p);
    let v = if materialize {
        round_bf16(&mut k, v)
    } else {
        v
    };
    let activated = silu(&mut k, v);
    let activated = if materialize {
        round_bf16(&mut k, activated)
    } else {
        activated
    };
    let cur = load(&mut k, gate, i);
    let old = load(&mut k, h, i);
    let update = k.add_f32(cur, activated);
    let update = if materialize {
        round_bf16(&mut k, update)
    } else {
        update
    };
    let result = k.add_f32(old, update);
    store(&mut k, h, i, result);
    if materialize {
        s.math.extend([
            pw("convolution", "cast_bf16", &["conv"]),
            pw("silu", "silu", &["convolution"]),
            pw("activated", "cast_bf16", &["silu"]),
            pw("sum", "add", &["gate", "activated"]),
            pw("delta", "cast_bf16", &["sum"]),
        ]);
    } else {
        s.math.extend([
            pw("activated", "silu", &["conv"]),
            pw("delta", "add", &["gate", "activated"]),
        ]);
    }
    s.math.extend([
        pw("result", "add", &["h", "delta"]),
        pw("h", "cast_bf16", &["result"]),
    ]);
    s.finish(k, "stage", ["32*tokens", "1", "1"], 256)
}
