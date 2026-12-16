use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![
        quantize(Quantize::Direct),
        quantize(Quantize::Packed),
        quantize(Quantize::SwiGlu),
        reduce(),
        merge(),
    ]
}

#[derive(Clone, Copy, PartialEq)]
enum Quantize {
    Direct,
    Packed,
    SwiGlu,
}

// Dynamic per-token, per-K-block scaling, not MXFP8. Both workspaces
// contain identical E4M3 values; only the scalar path widens them to BF16.
fn quantize(mode: Quantize) -> Kernel {
    let packed = mode != Quantize::Direct;
    let fused = mode == Quantize::SwiGlu;
    let (mut s, mut k) = OpSpec::new(match mode {
        Quantize::Direct => "moe_fp8_quant_act_bf16",
        Quantize::Packed => "moe_fp8_quant_act_e4m3",
        Quantize::SwiGlu => "moe_group_swiglu",
    });
    let rows = if fused { "8*tiles" } else { "tokens" };
    let shape = [rows, "16", "128"];
    let x = s.bf16(&mut k, if fused { "gate" } else { "x" }, &shape, "in");
    let up = fused.then(|| s.bf16(&mut k, "up", &shape, "in"));
    let q = s.buffer(
        &mut k,
        "x_q",
        if packed { "e4m3" } else { "bf16" },
        &shape,
        "out",
        None,
    );
    let scales = s.buffer(&mut k, "x_scale", "f32", &[rows, "16", "1"], "out", None);
    if fused {
        s.dim(&mut k, "tiles", 1, crate::moe_mma::MAX_ROWS_M64 / 32);
    } else if packed {
        s.dim(&mut k, "tokens", 1, MAX_BATCH_TOKENS);
    } else {
        s.tokens(&mut k);
    }
    let token = k.ctaid_x();
    let block = k.ctaid_y();
    let lane = k.laneid();
    let block = if packed {
        let warp = k.warpid();
        k.mad_lo_u32_imm(block, 4, warp)
    } else {
        block
    };
    let row = k.mad_lo_u32_imm(token, 16, block);
    // SwiGLU reads and stores a contiguous pair per lane in each half of the
    // same 128-column scale block, rather than striding by two pairs.
    let col = k.mul_lo_u32_imm(lane, if fused { 2 } else { 4 });
    let start = k.mad_lo_u32_imm(row, 128, col);
    let offsets = if fused { [0, 1, 64, 65] } else { [0, 1, 2, 3] };
    let indices = offsets.map(|offset| k.add_u32_imm(start, offset));
    let vals = if packed {
        let mut pair = |base, i| {
            let p = k.global_addr_1d(base, i, 2);
            let word = k.ld_global_u32(p);
            k.unpack_bf16x2_to_f32(word)
        };
        let (a, b) = pair(x, indices[0]);
        let (c, d) = pair(x, indices[2]);
        let values = [a, b, c, d];
        if let Some(up) = up {
            let (a, b) = pair(up, indices[0]);
            let (c, d) = pair(up, indices[2]);
            let up = [a, b, c, d];
            let [a, b, c, d] = std::array::from_fn(|i| {
                let g = silu(&mut k, values[i]);
                k.mul_f32(g, up[i])
            });
            let ab = k.cvt_rn_bf16x2_f32(b, a);
            let cd = k.cvt_rn_bf16x2_f32(d, c);
            let (a, b) = k.unpack_bf16x2_to_f32(ab);
            let (c, d) = k.unpack_bf16x2_to_f32(cd);
            [a, b, c, d]
        } else {
            values
        }
    } else {
        indices.map(|i| load(&mut k, x, i))
    };
    let mut amax = k.abs_f32(vals[0]);
    for &v in &vals[1..] {
        let a = k.abs_f32(v);
        amax = k.max_f32(amax, a);
    }
    for d in [16, 8, 4, 2, 1] {
        let peer = k.shfl_bfly_f32(amax, d);
        amax = k.max_f32(amax, peer);
    }
    let eps = k.const_f32(1e-10);
    let limit = k.const_f32(448.);
    let clamped = k.max_f32(amax, eps);
    let scale = k.div_rn_f32(clamped, limit);
    let inv = k.rcp_rn_f32(scale);
    if packed {
        // Two typed stores retain the finite E4M3 pair bounds through verification.
        let [a, b, c, d] = vals.map(|v| k.mul_f32(v, inv));
        let p = k.global_addr_1d(q, start, 1);
        k.st_global_f32x2_as_e4m3x2(p, b, a);
        let p = k.add_u64_imm(p, if fused { 64 } else { 2 });
        k.st_global_f32x2_as_e4m3x2(p, d, c);
    } else {
        for i in [0, 2] {
            let lo = k.mul_f32(vals[i], inv);
            let hi = k.mul_f32(vals[i + 1], inv);
            let (a, b) = k.round_e4m3x2_f32(hi, lo);
            store(&mut k, q, indices[i], a);
            store(&mut k, q, indices[i + 1], b);
        }
    }
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let p = k.global_addr_1d(scales, row, 4);
        k.st_global_f32(p, scale);
    });
    // Factor max over 128 columns into max over 32 groups of four.
    if fused {
        s.math.extend([
            pw("activated", "silu", &["gate"]),
            pw("product", "mul", &["activated", "up"]),
            pw("x", "cast_bf16", &["product"]),
            reshape("pairs", "x", &[rows, "16", "2", "32", "2"]),
            json!({"op":"transpose","out":"lanes","input":"pairs","perm":[0,1,3,2,4]}),
            reshape("groups", "lanes", &[rows, "16", "32", "4"]),
        ]);
    } else {
        s.math
            .push(reshape("groups", "x", &[rows, "16", "32", "4"]));
    }
    s.math.push(pw("magnitudes", "abs", &["groups"]));
    for j in 0..4 {
        s.math.push(json!({"op":"slice","input":"magnitudes","out":format!("m{j}"),"axis":3,"start":j.to_string(),"end":(j+1).to_string()}));
    }
    s.math.extend([
        pw("max01", "max", &["m0", "m1"]),
        pw("max012", "max", &["max01", "m2"]),
        pw("local", "max", &["max012", "m3"]),
        json!({"op":"reduce","kind":"max","input":"local","out":"amax","axis":2}),
        constant("clamped", "max", "amax", f64::from(1e-10f32)),
        constant("scale", "div", "clamped", 448.),
        pw("x_scale", "cast_f32", &["scale"]),
    ]);
    if packed {
        s.math.push(pw("x_q", "div", &["x", "scale"]));
    } else {
        s.math.extend([
            pw("scaled", "div", &["x", "scale"]),
            pw("x_q", "cast_bf16", &["scaled"]),
        ]);
    }
    if packed {
        s.finish(k, "stage", [rows, "4", "1"], 128)
    } else {
        s.finish(k, "stage", [rows, "16", "1"], 32)
    }
}

fn reduce() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_fp8_reduce_topk_bf16");
    let ids = s.buffer(
        &mut k,
        "ids",
        "u32",
        &["tokens", "8"],
        "in",
        Some((0., 255.)),
    );
    let w = s.buffer(&mut k, "wts", "f32", &["tokens", "8"], "in", Some((0., 1.)));
    let partial = s.buffer(
        &mut k,
        "partial",
        "bf16",
        &["tokens", "8", "2048"],
        "in",
        Some((-65536., 65536.)),
    );
    let out = s.bf16(&mut k, "out", &["tokens", "2048"], "out");
    s.tokens(&mut k);
    let start = s.dim(&mut k, "exp_start", 0, 255);
    let count = s.dim(&mut k, "exp_count", 1, 256);
    let start = k.cvt_rn_f32_u32(start);
    let count = k.cvt_rn_f32_u32(count);
    let end = k.add_f32(start, count);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let token = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let mut sum = k.const_f32(0.);
    for slot in 0..8 {
        let rank = k.const_u32(slot);
        let idx = k.mad_lo_u32_imm(token, 8, rank);
        let id_addr = k.global_addr_1d(ids, idx, 4);
        let id = k.ld_global_u32(id_addr);
        let id = k.cvt_rn_f32_u32(id);
        let lower = k.setp_ge_f32(id, start);
        let upper = k.setp_lt_f32(id, end);
        let a = k.selp_f32(one, zero, lower);
        let b = k.selp_f32(one, zero, upper);
        let mask = k.mul_f32(a, b);
        let valid = k.setp_ne_f32(mask, zero);
        let p = k.global_addr_2d(partial, idx, 4096, col, 2);
        let raw = k.ld_global_bf16_as_f32(p);
        // A non-local slot is stale. Select zero before the FMA, never multiply by a mask.
        let value = k.selp_f32(raw, zero, valid);
        let addr = k.global_addr_1d(w, idx, 4);
        let wt = k.ld_global_f32(addr);
        sum = k.fma_f32(wt, value, sum);
    }
    let dst = k.global_addr_2d(out, token, 4096, col, 2);
    k.st_global_f32_as_bf16(dst, sum);
    s.math = vec![
        pw("end", "add", &["exp_start", "exp_count"]),
        pw("ge", "cmp_le", &["exp_start", "ids"]),
        pw("lt", "cmp_lt", &["ids", "end"]),
        pw("owned", "mul", &["ge", "lt"]),
        reshape("mask", "owned", &["tokens", "8", "1"]),
        reshape("w", "wts", &["tokens", "8", "1"]),
        json!({"op":"pointwise","out":"local","func":"where","inputs":["mask","partial"],"const_f64":0.}),
        pw("product", "mul", &["w", "local"]),
        json!({"op":"reduce","kind":"sum","input":"product","out":"total","axis":1}),
        pw("out", "cast_bf16", &["total"]),
    ];
    s.finish(k, "stage", ["tokens", "8", "1"], 256)
}

pub(super) fn routed_sum(
    k: &mut KernelBuilder,
    token: Reg32,
    col: Reg32,
    routed: Reg64,
    weights: Reg64,
) -> RegF32 {
    let mut sum = k.const_f32(0.);
    for slot in 0..8 {
        let rank = k.const_u32(slot);
        let idx = k.mad_lo_u32_imm(token, 8, rank);
        let wt = load(k, weights, idx);
        let addr = k.global_addr_2d(routed, idx, 4096, col, 2);
        let v = k.ld_global_bf16_as_f32(addr);
        sum = k.fma_f32(wt, v, sum);
    }
    round_bf16(k, sum)
}

pub(super) fn merge() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_merge");
    let shape = ["tokens", "8", "256"];
    let routed = s.bf16(&mut k, "routed", &["tokens", "8", "8", "256"], "in");
    let weights = s.buffer(
        &mut k,
        "weights",
        "bf16",
        &["tokens", "8", "1", "1"],
        "in",
        Some((0., 1.)),
    );
    let shared = s.bf16(&mut k, "shared", &shape, "in");
    let sg = s.bf16(&mut k, "shared_gate", &["tokens", "1", "1"], "in");
    let y = s.bf16(&mut k, "y", &["8*tokens", "256"], "out");
    s.tokens(&mut k);
    let block = k.ctaid_x();
    let token = k.shr_u32_imm(block, 3);
    let tile = k.and_b32_imm(block, 7);
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let total = routed_sum(&mut k, token, col, routed, weights);
    let pre = load(&mut k, sg, token);
    let g = sigmoid(&mut k, pre);
    let i = k.mad_lo_u32_imm(block, 256, tid);
    let v = load(&mut k, shared, i);
    let result = k.fma_f32(g, v, total);
    store(&mut k, y, i, result);
    s.math = vec![
        pw("product", "mul", &["weights", "routed"]),
        json!({"op":"reduce","kind":"sum","input":"product","out":"total","axis":1}),
        pw("rounded", "cast_bf16", &["total"]),
        pw("gate", "sigmoid", &["shared_gate"]),
        pw("contribution", "mul", &["gate", "shared"]),
        pw("sum", "add", &["rounded", "contribution"]),
        pw("result", "cast_bf16", &["sum"]),
        reshape("y", "result", &["8*tokens", "256"]),
    ];
    s.reference(k, "8*tokens")
}
