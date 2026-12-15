use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![mix(), combine(false), combine(true)]
}

fn mix() -> Kernel {
    let (mut s, mut k) = OpSpec::new("hc_mix");
    let shape = ["tokens", "4", "8", "256"];
    let norm = s.bf16(&mut k, "norm", &shape, "in");
    let up = s.bf16(&mut k, "up", &shape, "in");
    let out = s.bf16(&mut k, "x", &["8*tokens", "256"], "out");
    s.tokens(&mut k);
    let block = k.ctaid_x();
    let token = k.shr_u32_imm(block, 3);
    let tile = k.and_b32_imm(block, 7);
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let mut sum = k.const_f32(0.);
    let base = k.mad_lo_u32_imm(token, 4 * HIDDEN, col);
    for stream in 0..4 {
        let i = k.add_u32_imm(base, stream * HIDDEN);
        let a = load(&mut k, up, i);
        let b = load(&mut k, norm, i);
        let g = sigmoid(&mut k, a);
        sum = k.fma_f32(g, b, sum);
    }
    let quarter = k.mul_f32_imm(sum, 0.25);
    let idx = k.mad_lo_u32_imm(block, 256, tid);
    store(&mut k, out, idx, quarter);
    s.math = vec![
        pw("gate", "sigmoid", &["up"]),
        pw("product", "mul", &["gate", "norm"]),
        json!({"op":"reduce","input":"product","kind":"sum","axis":1,"out":"total"}),
        constant("scaled", "scale", "total", 0.25),
        pw("rounded", "cast_bf16", &["scaled"]),
        reshape("x", "rounded", &["8*tokens", "256"]),
    ];
    s.reference(k, "8*tokens")
}

fn combine(fused: bool) -> Kernel {
    let op = if fused {
        "fused_gated_shared_hc_combine"
    } else {
        "hc_add"
    };
    let (mut s, mut k) = OpSpec::new(op);
    let row = ["tokens", "8", "256"];
    let shared = fused.then(|| {
        let routed = s.bf16(&mut k, "routed", &row, "in");
        let shared = s.bf16(&mut k, "shared", &row, "in");
        let sg = s.bf16(&mut k, "sg", &["tokens", "1", "1"], "in");
        (routed, shared, sg)
    });
    let h = s.bf16(&mut k, "h", &["32*tokens", "256"], "in_out");
    let (source, gated) = match shared {
        Some((routed, shared, sg)) => (routed, Some((shared, sg))),
        None => (s.bf16(&mut k, "y", &["8*tokens", "256"], "in"), None),
    };
    let inject = s.bf16(&mut k, "inject", &["tokens", "4"], "in");
    s.tokens(&mut k);
    let block = k.ctaid_x();
    let row = k.shr_u32_imm(block, 3);
    let stream = k.and_b32_imm(row, 3);
    let token = k.shr_u32_imm(block, 5);
    let tile = k.and_b32_imm(block, 7);
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let idx = k.mad_lo_u32_imm(token, HIDDEN, col);
    let hidx = k.mad_lo_u32_imm(block, 256, tid);
    let a = load(&mut k, source, idx);
    let value = match gated {
        Some((shared, sg)) => {
            let b = load(&mut k, shared, idx);
            let v = load(&mut k, sg, token);
            let g = sigmoid(&mut k, v);
            let v = k.fma_f32(g, b, a);
            round_bf16(&mut k, v)
        }
        None => a,
    };
    let addr = k.global_addr_2d(inject, token, 8, stream, 2);
    let x = k.ld_global_bf16_as_f32(addr);
    let scaled = k.mul_f32_imm(x, 0.25);
    let gate = sigmoid(&mut k, scaled);
    let beta = k.mul_f32_imm(gate, 2.);
    let prev = load(&mut k, h, hidx);
    let result = k.fma_f32(beta, value, prev);
    store(&mut k, h, hidx, result);
    if fused {
        let add = crate::basic::add_gated();
        let inject = combine(false);
        let request = json!({"fused_op_name":op,"cast_elision":"preserve","live_outputs":["h"],"stages":[
            {"spec":add.spec,"args":{"routed":"routed","shared":"shared","sg":"sg","y":"y","tokens":"tokens"}},
            {"spec":inject.spec,"args":{"h":"h","y":"y","inject":"inject","tokens":"tokens"}}
        ]});
        let mut kernel = s.finish(k, "fused", ["32*tokens", "1", "1"], 256);
        kernel.fusion = Some(request);
        kernel
    } else {
        s.math = vec![
            reshape("inj", "inject", &["tokens", "4", "1", "1"]),
            constant("scaled", "scale", "inj", 0.25),
            pw("gate", "sigmoid", &["scaled"]),
            constant("beta", "scale", "gate", 2.),
            reshape("value", "y", &["tokens", "1", "8", "256"]),
            pw("update", "mul", &["beta", "value"]),
            reshape("prior", "h", &["tokens", "4", "8", "256"]),
            pw("next", "add", &["prior", "update"]),
            pw("rounded", "cast_bf16", &["next"]),
            reshape("h", "rounded", &["32*tokens", "256"]),
        ];
        s.reference(k, "32*tokens")
    }
}
