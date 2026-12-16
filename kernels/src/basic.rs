use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![
        embed(true),
        embed(false),
        expand(),
        norm(2048, 4),
        norm(2048, 1),
        norm(8192, 1),
        norm(256, 1),
        activation(true),
        activation(false),
        add_gated(),
        gather_tail(),
        argmax(),
    ]
}

fn embed(replicate: bool) -> Kernel {
    let op = if replicate { "embed" } else { "embed_lookup" };
    let (mut s, mut k) = OpSpec::new(op);
    let ids = s.buffer(
        &mut k,
        "ids",
        "u32",
        &["tokens"],
        "in",
        Some((0., f64::from(VOCAB - 1))),
    );
    let weight = s.bf16(&mut k, "weight", &["248320", "2048"], "in");
    let out_name = if replicate { "h" } else { "out" };
    let shape: &[&str] = if replicate {
        &["4*tokens", "2048"]
    } else {
        &["tokens", "2048"]
    };
    let out = s.bf16(&mut k, out_name, shape, "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let token = if replicate {
        k.shr_u32_imm(row, 2)
    } else {
        row
    };
    let p = k.global_addr_1d(ids, token, 4);
    let id = k.ld_global_u32(p);
    let tid = k.tid_x();
    let src = k.global_addr_2d(weight, id, 4096, tid, 16);
    let dst = k.global_addr_2d(out, row, 4096, tid, 16);
    let values = k.ld_global_v4_b32(src, 0);
    k.st_global_v4_b32(dst, 0, values);
    s.math
        .push(json!({"op":"gather","out":"embedding","table":"weight","indices":"ids"}));
    if replicate {
        s.math.extend(expand_math("embedding", "expanded"));
        s.math.push(reshape(out_name, "expanded", shape));
        s.reference(k, "4*tokens")
    } else {
        s.math.push(reshape("out", "embedding", shape));
        s.finish(k, "stage", ["tokens", "1", "1"], 256)
    }
}

fn expand_math(input: &str, out: &str) -> [serde_json::Value; 2] {
    [
        reshape("one", input, &["tokens", "1", "2048"]),
        json!({"op":"concat","out":out,"inputs":["one","one","one","one"],"axis":1}),
    ]
}

fn expand() -> Kernel {
    let (mut s, mut k) = OpSpec::new("expand_4stream");
    let x = s.bf16(&mut k, "x", &["tokens", "2048"], "in");
    let out = s.bf16(&mut k, "out", &["tokens", "8192"], "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let src = k.global_addr_2d(x, row, 4096, tid, 16);
    let dst = k.global_addr_2d(out, row, 16384, tid, 16);
    let values = k.ld_global_v4_b32(src, 0);
    for c in 0..4 {
        k.st_global_v4_b32(dst, c * 4096, values);
    }
    s.math.extend(expand_math("x", "expanded"));
    s.math.push(reshape("out", "expanded", &["tokens", "8192"]));
    s.finish(k, "stage", ["tokens", "1", "1"], 256)
}

fn norm(width: u32, groups: u32) -> Kernel {
    let threads = if width == 8192 { 1024 } else { 256 };
    let op = if groups == 4 {
        "hc_norm".to_owned()
    } else {
        format!("rmsnorm_1pw_{width}")
    };
    let (mut s, mut k) = OpSpec::new(&op);
    let size = width.to_string();
    let count = groups.to_string();
    let shape = ["tokens", &count, &size];
    let x = s.bf16(&mut k, "x", &shape, "in");
    let weight = s.bf16(&mut k, "weight", &shape[1..], "in");
    let y = s.bf16(&mut k, "y", &shape, "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let tid = reduction_thread(&mut k);
    let group = k.and_b32_imm(row, groups - 1);
    let src = k.global_addr_2d(x, row, 2 * width, tid, 2);
    let w = k.global_addr_2d(weight, group, 2 * width, tid, 2);
    let dst = k.global_addr_2d(y, row, 2 * width, tid, 2);
    let mut ss = k.const_f32(0.);
    let mut values = vec![];
    for chunk in 0..width / threads {
        let ptr = k.add_u64_imm(src, u64::from(2 * threads * chunk));
        let v = k.ld_global_bf16_as_f32(ptr);
        ss = k.fma_f32(v, v, ss);
        values.push(v);
    }
    let total = block_sum(&mut k, ss, threads);
    let scale = k.const_f32(1. / width as f32);
    let eps = k.const_f32(EPSILON);
    let var = k.fma_f32(total, scale, eps);
    let inv = k.rsqrt_approx_f32(var);
    for (chunk, v) in values.into_iter().enumerate() {
        let offset = u64::from(2 * threads) * chunk as u64;
        let ptr = k.add_u64_imm(w, offset);
        let wt = k.ld_global_bf16_as_f32(ptr);
        let coeff = k.add_f32_imm(wt, 1.);
        let normalized = k.mul_f32(v, inv);
        let result = k.mul_f32(normalized, coeff);
        let ptr = k.add_u64_imm(dst, offset);
        k.st_global_f32_as_bf16(ptr, result);
    }
    s.math = vec![
        json!({"op":"reduce","out":"var","kind":"mean_sq","input":"x","axis":2,"keepdims":true,"eps":f64::from(EPSILON)}),
        pw("inv", "rsqrt", &["var"]),
        pw("scaled", "mul", &["x", "inv"]),
        constant("coeff", "add", "weight", 1.),
        pw("prod", "mul", &["scaled", "coeff"]),
        pw("y", "cast_bf16", &["prod"]),
    ];
    if groups == 4 {
        s.reference(k, "4*tokens")
    } else {
        s.finish(k, "stage", ["tokens", "1", "1"], threads)
    }
}

fn activation(swiglu: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if swiglu { "swiglu" } else { "hc_silu" });
    if swiglu {
        let projected = s.bf16(&mut k, "projected", &["tokens", "1280"], "in");
        let act = s.bf16(&mut k, "act", &["tokens", "512"], "out");
        s.tokens(&mut k);
        let t = k.ctaid_x();
        let tile = k.ctaid_y();
        let tid = k.tid_x();
        let col = k.mad_lo_u32_imm(tile, 256, tid);
        let gate = k.global_addr_2d(projected, t, 2560, col, 2);
        let up = k.add_u64_imm(gate, 1024);
        let g = k.ld_global_bf16_as_f32(gate);
        let u = k.ld_global_bf16_as_f32(up);
        let activated = silu(&mut k, g);
        let result = k.mul_f32(activated, u);
        let dst = k.global_addr_2d(act, t, 1024, col, 2);
        k.st_global_f32_as_bf16(dst, result);
        s.math = vec![
            slice("gate", "projected", 1, 0, 512),
            slice("up", "projected", 1, 512, 1024),
            pw("activated", "silu", &["gate"]),
            pw("prod", "mul", &["activated", "up"]),
            pw("act", "cast_bf16", &["prod"]),
        ];
        s.finish(k, "stage", ["tokens", "2", "1"], 256)
    } else {
        let x = s.bf16(&mut k, "x", &["tokens", "256"], "in_out");
        s.tokens(&mut k);
        let i = linear_index(&mut k);
        let v = load(&mut k, x, i);
        let scaled = k.mul_f32_imm(v, 0.25);
        let result = silu(&mut k, scaled);
        store(&mut k, x, i, result);
        s.math = vec![
            constant("scaled", "scale", "x", 0.25),
            pw("activated", "silu", &["scaled"]),
            pw("x", "cast_bf16", &["activated"]),
        ];
        s.reference(k, "tokens")
    }
}

pub fn add_gated() -> Kernel {
    let (mut s, mut k) = OpSpec::new("add_sigmoid_gated");
    let shape = ["tokens", "8", "256"];
    let routed = s.bf16(&mut k, "routed", &shape, "in");
    let shared = s.bf16(&mut k, "shared", &shape, "in");
    let gate = s.bf16(&mut k, "sg", &["tokens", "1", "1"], "in");
    let y = s.bf16(&mut k, "y", &["8*tokens", "256"], "out");
    s.tokens(&mut k);
    let i = linear_index(&mut k);
    let block = k.ctaid_x();
    let token = k.shr_u32_imm(block, 3);
    let v = load(&mut k, gate, token);
    let g = sigmoid(&mut k, v);
    let a = load(&mut k, routed, i);
    let b = load(&mut k, shared, i);
    let result = k.fma_f32(g, b, a);
    store(&mut k, y, i, result);
    s.math = vec![
        pw("g", "sigmoid", &["sg"]),
        pw("term", "mul", &["g", "shared"]),
        pw("sum", "add", &["routed", "term"]),
        pw("rounded", "cast_bf16", &["sum"]),
        reshape("y", "rounded", &["8*tokens", "256"]),
    ];
    s.finish(k, "stage", ["8*tokens", "1", "1"], 256)
}

fn gather_tail() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gather_tail_rows");
    let x = s.bf16(&mut k, "x", &["max_rows", "2048"], "in");
    let indices = s.buffer(
        &mut k,
        "tail_indices",
        "u32",
        &["seqs"],
        "in",
        Some((0., f64::from(MAX_TOKENS - 1))),
    );
    let tail = s.bf16(&mut k, "tail", &["seqs", "2048"], "out");
    s.dim(&mut k, "seqs", 1, MAX_TOKENS);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let seq = k.ctaid_x();
    let tid = k.tid_x();
    let p = k.global_addr_1d(indices, seq, 4);
    let index = k.ld_global_u32(p);
    let values = guarded_load8(&mut k, x, index, max_rows, 4096, tid);
    let dst = k.global_addr_2d(tail, seq, 4096, tid, 16);
    store8(&mut k, dst, 0, values);
    s.math.extend(padded_table("padded", "x"));
    s.math.push(gather("tail", "padded", "tail_indices"));
    s.finish(k, "indexed", ["seqs", "1", "1"], 256)
}

fn argmax() -> Kernel {
    let (mut s, mut k) = OpSpec::new("logits_argmax");
    let shape = ["seqs", "248320"];
    let raw = s.bf16(&mut k, "raw", &shape, "in");
    let logits = s.buffer(&mut k, "logits", "f32", &shape, "out", None);
    let sampled = s.buffer(&mut k, "sampled", "u32", &["seqs", "1"], "out", None);
    s.dim(&mut k, "seqs", 1, MAX_TOKENS);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let end = k.const_u32(VOCAB);
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, end, 256, |k, base| {
        let col = k.add_u32(base, tid);
        let src = k.global_addr_2d(raw, row, 2 * VOCAB, col, 2);
        let dst = k.global_addr_2d(logits, row, 4 * VOCAB, col, 4);
        let v = k.ld_global_bf16_as_f32(src);
        k.st_global_f32(dst, v);
    });
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let best = k.const_f32(-f32::MAX);
        let index = k.const_u32(0);
        let iv = k.const_u32(0);
        k.while_lt_u32_step(iv, end, 1, |k, col| {
            let src = k.global_addr_2d(raw, row, 2 * VOCAB, col, 2);
            let v = k.ld_global_bf16_as_f32(src);
            let wins = k.setp_gt_f32(v, best);
            k.selp_u32_into(index, col, index, wins);
            let updated = k.selp_f32(v, best, wins);
            k.assign_f32(best, updated);
        });
        let dst = k.global_addr_1d(sampled, row, 4);
        k.st_global_u32(dst, index);
    });
    s.math = vec![
        pw("logits", "cast_f32", &["raw"]),
        json!({"op":"top_k","out_indices":"sampled","input":"raw","k":"1","axis":1,"largest":true}),
    ];
    s.reference(k, "seqs")
}
