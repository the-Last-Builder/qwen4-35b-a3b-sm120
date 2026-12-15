use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![mix(), add(), fused_combine()]
}

fn mix() -> Kernel {
    let (mut s, mut k) = OpSpec::new("hc_mix");
    let shape = ["tokens", "4", "8", "256"];
    let norm = s.bf16(&mut k, "norm", &shape, "in");
    let up = s.bf16(&mut k, "up", &shape, "in");
    let out = s.bf16(&mut k, "x", &["8*tokens", "256"], "out");
    s.tokens(&mut k);
    let token = k.ctaid_x();
    let warp = k.warpid();
    let lane = k.laneid();
    let tile = k.mad_lo_u32_imm(token, 32, warp);
    let up = k.global_addr_2d(up, tile, 512, lane, 16);
    let norm = k.global_addr_2d(norm, tile, 512, lane, 16);
    let mut sums = [k.const_f32(0.); 8];
    for stream in 0..4 {
        let offset = (stream * HIDDEN * 2) as i32;
        let a = load8(&mut k, up, offset);
        let b = load8(&mut k, norm, offset);
        for i in 0..8 {
            let g = sigmoid(&mut k, a[i]);
            sums[i] = k.fma_f32(g, b[i], sums[i]);
        }
    }
    let quarter = sums.map(|v| k.mul_f32_imm(v, 0.25));
    let tile = k.mad_lo_u32_imm(token, 8, warp);
    let dst = k.global_addr_2d(out, tile, 512, lane, 16);
    store8(&mut k, dst, 0, quarter);
    s.math = vec![
        pw("gate", "sigmoid", &["up"]),
        pw("product", "mul", &["gate", "norm"]),
        json!({"op":"reduce","input":"product","kind":"sum","axis":1,"out":"total"}),
        constant("scaled", "scale", "total", 0.25),
        pw("rounded", "cast_bf16", &["scaled"]),
        reshape("x", "rounded", &["8*tokens", "256"]),
    ];
    s.reference(k, "tokens")
}

// The fused producer exposes eight 256-channel tiles per stream; the standalone
// kernel views the same contiguous bytes as one 2048-channel row.
fn add_spec(tiled: bool) -> (OpSpec, KernelBuilder, [Reg64; 3]) {
    let (mut s, mut k) = OpSpec::new("hc_add");
    let (h_shape, y_shape) = if tiled {
        (["32*tokens", "256"], ["8*tokens", "256"])
    } else {
        (["4*tokens", "2048"], ["tokens", "2048"])
    };
    let h = s.bf16(&mut k, "h", &h_shape, "in_out");
    let y = s.bf16(&mut k, "y", &y_shape, "in");
    let inject = s.bf16(&mut k, "inject", &["tokens", "4"], "in");
    s.tokens(&mut k);
    let inj: &[_] = if tiled {
        &["tokens", "4", "1", "1"]
    } else {
        &["tokens", "4", "1"]
    };
    let value: &[_] = if tiled {
        &["tokens", "1", "8", "256"]
    } else {
        &["tokens", "1", "2048"]
    };
    let prior: &[_] = if tiled {
        &["tokens", "4", "8", "256"]
    } else {
        &["tokens", "4", "2048"]
    };
    s.math = vec![
        reshape("inj", "inject", inj),
        constant("scaled", "scale", "inj", 0.25),
        pw("gate", "sigmoid", &["scaled"]),
        constant("beta", "scale", "gate", 2.),
        reshape("value", "y", value),
        pw("update", "mul", &["beta", "value"]),
        reshape("prior", "h", prior),
        pw("next", "add", &["prior", "update"]),
        pw("rounded", "cast_bf16", &["next"]),
        reshape("h", "rounded", &h_shape),
    ];
    (s, k, [h, y, inject])
}

fn add() -> Kernel {
    let (s, mut k, [h, y, inject]) = add_spec(false);
    // One CTA owns a full stream. Its injection coefficient is uniform across all lanes.
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let token = k.shr_u32_imm(row, 2);
    let stream = k.and_b32_imm(row, 3);
    let dst = k.global_addr_2d(h, row, HIDDEN * 2, tid, 16);
    let src = k.global_addr_2d(y, token, HIDDEN * 2, tid, 16);
    let inj = k.global_addr_2d(inject, token, 8, stream, 2);
    let x = k.ld_global_bf16_as_f32(inj);
    let prev = load8(&mut k, dst, 0);
    let value = load8(&mut k, src, 0);
    let scaled = k.mul_f32_imm(x, 0.25);
    let gate = sigmoid(&mut k, scaled);
    let beta = k.mul_f32_imm(gate, 2.);
    let result = std::array::from_fn(|i| k.fma_f32(beta, value[i], prev[i]));
    store8(&mut k, dst, 0, result);
    s.reference(k, "4*tokens")
}

fn fused_combine() -> Kernel {
    let op = "fused_gated_shared_hc_combine";
    let (mut s, mut k) = OpSpec::new(op);
    let row = ["tokens", "8", "256"];
    let routed = s.bf16(&mut k, "routed", &row, "in");
    let shared = s.bf16(&mut k, "shared", &row, "in");
    let sg = s.bf16(&mut k, "sg", &["tokens", "1", "1"], "in");
    let h = s.bf16(&mut k, "h", &["32*tokens", "256"], "in_out");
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
    let a = load(&mut k, routed, idx);
    let b = load(&mut k, shared, idx);
    let v = load(&mut k, sg, token);
    let g = sigmoid(&mut k, v);
    let v = k.fma_f32(g, b, a);
    let value = round_bf16(&mut k, v);
    let addr = k.global_addr_2d(inject, token, 8, stream, 2);
    let x = k.ld_global_bf16_as_f32(addr);
    let scaled = k.mul_f32_imm(x, 0.25);
    let gate = sigmoid(&mut k, scaled);
    let beta = k.mul_f32_imm(gate, 2.);
    let prev = load(&mut k, h, hidx);
    let result = k.fma_f32(beta, value, prev);
    store(&mut k, h, hidx, result);
    let (inject, _, _) = add_spec(true);
    let add = crate::basic::add_gated();
    let request = json!({"fused_op_name":op,"cast_elision":"preserve","live_outputs":["h"],"stages":[
        {"spec":add.spec,"args":{"routed":"routed","shared":"shared","sg":"sg","y":"y","tokens":"tokens"}},
        {"spec":inject,"args":{"h":"h","y":"y","inject":"inject","tokens":"tokens"}}
    ]});
    let mut kernel = s.finish(k, "fused", ["32*tokens", "1", "1"], 256);
    kernel.fusion = Some(request);
    kernel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_vectorizes_all_channels_and_keeps_the_injection_scalar() {
        for (kernel, grid, loads, scalars) in [(add(), "4*tokens", 2, 1), (mix(), "tokens", 8, 0)] {
            assert_eq!(kernel.launch.grid, [grid, "1", "1"]);
            assert_eq!(kernel.launch.block, [256, 1, 1]);
            assert_eq!(kernel.ptx.matches("ld.global.v4.b32").count(), loads);
            assert_eq!(kernel.ptx.matches("ld.global.b16").count(), scalars);
            assert_eq!(kernel.ptx.matches("st.global.v4.b32").count(), 1);
            assert!(!kernel.ptx.contains("st.global.b16"));
        }
    }
}
