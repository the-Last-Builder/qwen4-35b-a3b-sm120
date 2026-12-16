use crate::common::*;
use serde_json::json;

mod up_mix;

pub fn kernels() -> Vec<Kernel> {
    vec![
        mix(false),
        mix(true),
        up_mix::kernel(),
        silu_inject(false),
        silu_inject(true),
        add(),
        fused_combine(),
        norm(Norm::Standalone),
        norm(Norm::Decode),
        norm(Norm::Prefill),
        merge_add(),
    ]
}

fn mix(prefill: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if prefill { "hc_mix_prefill" } else { "hc_mix" });
    let shape = ["tokens", "4", "2048"];
    let norm = s.bf16(&mut k, "norm", &shape, "in");
    let up = s.bf16(&mut k, "up", &shape, "in");
    let out = s.bf16(&mut k, "x", &["tokens", "2048"], "out");
    s.tokens(&mut k);
    s.math = vec![
        pw("gate", "sigmoid", &["up"]),
        pw("product", "mul", &["gate", "norm"]),
        json!({"op":"reduce","input":"product","kind":"sum","axis":1,"out":"total"}),
        constant("scaled", "scale", "total", 0.25),
        pw("x", "cast_bf16", &["scaled"]),
    ];
    let token = k.ctaid_x();
    if prefill {
        // A full token per CTA, with eight adjacent channels per thread.
        let tid = k.tid_x();
        let up = k.global_addr_2d(up, token, 8 * HIDDEN, tid, 16);
        let norm = k.global_addr_2d(norm, token, 8 * HIDDEN, tid, 16);
        let mut sums = [k.const_f32(0.); 8];
        let mut up_pairs = k.ld_global_v4_b32(up, 0);
        let mut norm_pairs = k.ld_global_v4_b32(norm, 0);
        for stream in 0..4 {
            let a = unpack8(&mut k, up_pairs);
            let b = unpack8(&mut k, norm_pairs);
            // Issue independent split exponentials before the precise reciprocals.
            let den = a.map(|v| sigmoid_denominator(&mut k, v));
            for i in 0..8 {
                // Overlap the next packed loads with the last two channels.
                if i == 6 && stream < 3 {
                    let offset = ((stream + 1) * HIDDEN * 2) as i32;
                    up_pairs = k.ld_global_v4_b32(up, offset);
                    norm_pairs = k.ld_global_v4_b32(norm, offset);
                }
                let gate = k.rcp_rn_f32(den[i]);
                sums[i] = k.fma_f32(gate, b[i], sums[i]);
            }
        }
        let quarter = sums.map(|v| k.mul_f32_imm(v, 0.25));
        let dst = k.global_addr_2d(out, token, 2 * HIDDEN, tid, 16);
        store8(&mut k, dst, 0, quarter);
        return s.finish(k, "prefill", ["tokens", "1", "1"], 256);
    }
    // One channel per thread keeps the four-sigmoid dependency chain short.
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 128, tid);
    let base = k.mad_lo_u32_imm(token, 4 * HIDDEN, col);
    let mut sum = k.const_f32(0.);
    for stream in 0..4 {
        let i = k.add_u32_imm(base, stream * HIDDEN);
        let a = load(&mut k, up, i);
        let b = load(&mut k, norm, i);
        let g = sigmoid(&mut k, a);
        sum = k.fma_f32(g, b, sum);
    }
    let quarter = k.mul_f32_imm(sum, 0.25);
    let idx = k.mad_lo_u32_imm(token, HIDDEN, col);
    store(&mut k, out, idx, quarter);
    s.finish(k, "decode_opt", ["tokens", "16", "1"], 128)
}

// The final mixer has no injection and uses the in-place hc_silu instead.
fn silu_inject(prefill: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if prefill {
        "hc_silu_inject_prefill"
    } else {
        "hc_silu_inject"
    });
    let projected = s.bf16(&mut k, "projected", &["tokens", "260"], "in");
    let low = s.bf16(&mut k, "low", &["tokens", "256"], "out");
    let inject = if prefill {
        s.buffer(&mut k, "beta", "f32", &["tokens", "4"], "out", None)
    } else {
        s.bf16(&mut k, "inject", &["tokens", "4"], "out")
    };
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let p = k.global_addr_2d(projected, t, 520, tid, 2);
    let x = k.ld_global_bf16_as_f32(p);
    let scaled = k.mul_f32_imm(x, 0.25);
    let result = silu(&mut k, scaled);
    let dst = k.global_addr_2d(low, t, 512, tid, 2);
    k.st_global_f32_as_bf16(dst, result);
    let first = k.setp_lt_u32_imm(tid, 4);
    k.if_then(first, |k| {
        let src = k.add_u64_imm(p, 512);
        let value = k.ld_global_bf16_as_f32(src);
        if prefill {
            // One exact FP32 coefficient per stream, shared by all 256 consumers.
            let beta = injection_beta(k, value);
            let dst = k.global_addr_2d(inject, t, 16, tid, 4);
            k.st_global_f32(dst, beta);
        } else {
            let dst = k.global_addr_2d(inject, t, 8, tid, 2);
            k.st_global_f32_as_bf16(dst, value);
        }
    });
    s.math = vec![
        slice("down", "projected", 1, 0, 256),
        constant("scaled", "scale", "down", 0.25),
        pw("activated", "silu", &["scaled"]),
        pw("low", "cast_bf16", &["activated"]),
        slice("inject", "projected", 1, 256, 260),
    ];
    if prefill {
        s.math.extend([
            constant("quarter", "scale", "inject", 0.25),
            pw("gate", "sigmoid", &["quarter"]),
            constant("beta", "scale", "gate", 2.),
        ]);
    }
    s.finish(k, "fused", ["tokens", "1", "1"], 256)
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
    let beta = injection_beta(&mut k, x);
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
    let beta = injection_beta(&mut k, x);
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

fn injection_beta(k: &mut KernelBuilder, x: RegF32) -> RegF32 {
    let scaled = k.mul_f32_imm(x, 0.25);
    let gate = sigmoid(k, scaled);
    k.mul_f32_imm(gate, 2.)
}

enum Norm {
    Standalone,
    Decode,
    Prefill,
}

fn norm(mode: Norm) -> Kernel {
    let (mut s, mut k) = OpSpec::new(match mode {
        Norm::Standalone => "hc_norm_v4",
        Norm::Decode => "fused_hc_add_norm",
        Norm::Prefill => "fused_hc_add_norm_prefill",
    });
    let fused = !matches!(mode, Norm::Standalone);
    let vector = !matches!(mode, Norm::Decode);
    let shape = ["tokens", "4", "2048"];
    let (input, update) = if fused {
        let h = s.bf16(&mut k, "h", &shape, "in_out");
        let y = s.bf16(&mut k, "y", &["tokens", "2048"], "in");
        let inject = if vector {
            s.buffer(
                &mut k,
                "beta",
                "f32",
                &["tokens", "4"],
                "in",
                Some((0., 2.)),
            )
        } else {
            s.bf16(&mut k, "inject", &["tokens", "4"], "in")
        };
        (h, Some((y, inject)))
    } else {
        (s.bf16(&mut k, "x", &shape, "in"), None)
    };
    let weight = s.bf16(&mut k, "weight", &shape[1..], "in");
    let output = if fused { "norm" } else { "y" };
    let out = s.bf16(&mut k, output, &shape, "out");
    s.tokens(&mut k);
    let block = k.ctaid_x();
    let tid = reduction_thread(&mut k);
    // Explicit stream and token axes keep the broadcast indices affine in the RMS proof.
    let token = matches!(mode, Norm::Prefill).then(|| k.ctaid_y());
    let (row, group) = if let Some(t) = token {
        (k.mad_lo_u32_imm(t, 4, block), block)
    } else {
        (block, k.and_b32_imm(block, 3))
    };
    let stride = if vector { 16 } else { 2 };
    let src = k.global_addr_2d(input, row, 4096, tid, stride);
    let w = k.global_addr_2d(weight, group, 4096, tid, stride);
    let dst = k.global_addr_2d(out, row, 4096, tid, stride);
    let values = if let Some((y, inject)) = update {
        let t = token.unwrap_or_else(|| k.shr_u32_imm(row, 2));
        let y = k.global_addr_2d(y, t, 4096, tid, stride);
        let gain = if vector {
            s.math.push(reshape("gain", "beta", &["tokens", "4", "1"]));
            "gain"
        } else {
            s.math.extend([
                reshape("inj", "inject", &["tokens", "4", "1"]),
                constant("quarter", "scale", "inj", 0.25),
                pw("gate", "sigmoid", &["quarter"]),
                constant("beta", "scale", "gate", 2.),
            ]);
            "beta"
        };
        s.math.extend([
            reshape("value", "y", &["tokens", "1", "2048"]),
            pw("update", "mul", &[gain, "value"]),
            pw("next", "add", &["h", "update"]),
            pw("rounded", "cast_bf16", &["next"]),
            reshape("h", "rounded", &shape),
        ]);
        if vector {
            let prev = load8(&mut k, src, 0);
            let value = load8(&mut k, y, 0);
            let beta = load_f32(&mut k, inject, row);
            let pairs = std::array::from_fn(|i| {
                let lo = k.fma_f32(beta, value[2 * i], prev[2 * i]);
                let hi = k.fma_f32(beta, value[2 * i + 1], prev[2 * i + 1]);
                k.cvt_rn_bf16x2_f32(hi, lo)
            });
            k.st_global_v4_b32(src, 0, pairs);
            // RMS consumes the exact BF16 bits stored in h, without rereading it.
            unpack8(&mut k, pairs)
        } else {
            // Decode retains its short sigmoid and strided FMA tree.
            let p = k.global_addr_2d(inject, t, 8, group, 2);
            let x = k.ld_global_bf16_as_f32(p);
            let scaled = k.mul_f32_imm(x, 0.25);
            let exponent = k.mul_f32_imm(scaled, -std::f32::consts::LOG2_E);
            let e = k.ex2_approx_f32(exponent);
            let den = k.add_f32_imm(e, 1.);
            let gate = k.rcp_rn_f32(den);
            let beta = k.mul_f32_imm(gate, 2.);
            std::array::from_fn(|chunk| {
                let offset = 512 * chunk as u64;
                let p = k.add_u64_imm(src, offset);
                let q = k.add_u64_imm(y, offset);
                let prev = k.ld_global_bf16_as_f32(p);
                let v = k.ld_global_bf16_as_f32(q);
                let result = k.fma_f32(beta, v, prev);
                k.st_global_f32_as_bf16(p, result);
                round_bf16(&mut k, result)
            })
        }
    } else {
        load8(&mut k, src, 0)
    };
    let mut ss = k.const_f32(0.);
    for v in values {
        ss = k.fma_f32(v, v, ss);
    }
    let total = block_sum(&mut k, ss, 256);
    let scale = k.const_f32(1. / 2048.);
    let eps = k.const_f32(EPSILON);
    let var = k.fma_f32(total, scale, eps);
    let inv = k.rsqrt_approx_f32(var);
    let weights = if vector {
        load8(&mut k, w, 0)
    } else {
        std::array::from_fn(|chunk| {
            let ptr = k.add_u64_imm(w, 512 * chunk as u64);
            k.ld_global_bf16_as_f32(ptr)
        })
    };
    let result = std::array::from_fn(|i| {
        let coeff = k.add_f32_imm(weights[i], 1.);
        let v = k.mul_f32(values[i], inv);
        k.mul_f32(v, coeff)
    });
    if vector {
        store8(&mut k, dst, 0, result);
    } else {
        for (chunk, v) in result.into_iter().enumerate() {
            let p = k.add_u64_imm(dst, 512 * chunk as u64);
            k.st_global_f32_as_bf16(p, v);
        }
    }
    let x = if fused { "rounded" } else { "x" };
    if vector {
        vector_mean_square(&mut s, x);
    } else {
        s.math.push(json!({"op":"reduce","out":"var","kind":"mean_sq","input":x,"axis":2,"keepdims":true,"eps":f64::from(EPSILON)}));
    }
    s.math.extend([
        pw("inv", "rsqrt", &["var"]),
        pw("scaled", "mul", &[x, "inv"]),
        constant("coeff", "add", "weight", 1.),
        pw("prod", "mul", &["scaled", "coeff"]),
        pw(output, "cast_bf16", &["prod"]),
    ]);
    let grid = if token.is_some() {
        ["4", "tokens", "1"]
    } else {
        ["4*tokens", "1", "1"]
    };
    s.finish(k, if fused { "fused" } else { "decode_opt" }, grid, 256)
}

fn merge_add() -> Kernel {
    let op = "fused_moe_merge_hc_add";
    let (mut s, mut k) = OpSpec::new(op);
    let routed = s.bf16(&mut k, "routed", &["tokens", "8", "8", "256"], "in");
    let weights = s.buffer(
        &mut k,
        "weights",
        "bf16",
        &["tokens", "8", "1", "1"],
        "in",
        Some((0., 1.)),
    );
    let shared = s.bf16(&mut k, "shared", &["tokens", "8", "256"], "in");
    let sg = s.bf16(&mut k, "shared_gate", &["tokens", "1", "1"], "in");
    let h = s.bf16(&mut k, "h", &["32*tokens", "256"], "in_out");
    let inject = s.bf16(&mut k, "inject", &["tokens", "4"], "in");
    s.tokens(&mut k);
    let token = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let col = k.mad_lo_u32_imm(tile, 256, tid);
    let total = crate::moe_stages::routed_sum(&mut k, token, col, routed, weights);
    let pre = load(&mut k, sg, token);
    let gate = sigmoid(&mut k, pre);
    let i = k.mad_lo_u32_imm(token, HIDDEN, col);
    let v = load(&mut k, shared, i);
    let merged = k.fma_f32(gate, v, total);
    let y = round_bf16(&mut k, merged);
    // A single top-eight reduction supplies all four streams.
    for stream in 0..4 {
        let group = k.const_u32(stream);
        let row = k.mad_lo_u32_imm(token, 4, group);
        let ptr = k.global_addr_2d(inject, token, 8, group, 2);
        let x = k.ld_global_bf16_as_f32(ptr);
        let beta = injection_beta(&mut k, x);
        let p = k.global_addr_2d(h, row, 4096, col, 2);
        let prev = k.ld_global_bf16_as_f32(p);
        let updated = k.fma_f32(beta, y, prev);
        k.st_global_f32_as_bf16(p, updated);
    }
    let mut kernel = s.finish(k, "fused", ["tokens", "8", "1"], 256);
    kernel.fusion = Some(
        json!({"fused_op_name":op,"cast_elision":"preserve","live_outputs":["h"],"stages":[
            {"spec":crate::moe_stages::merge().spec,"args":{"routed":"routed","weights":"weights","shared":"shared","shared_gate":"shared_gate","y":"y","tokens":"tokens"}},
            {"spec":add_spec(true).0,"args":{"h":"h","y":"y","inject":"inject","tokens":"tokens"}}
        ]}),
    );
    kernel
}

// Mirror the eight contiguous columns per lane and the reference's
// shuffle-down merge of the eight warp sums in the mathematical DAG.
fn vector_mean_square(s: &mut OpSpec, input: &str) {
    s.math.extend([
        reshape("groups", input, &["tokens", "4", "256", "8"]),
        pw("sq", "mul", &["groups", "groups"]),
        slice("acc0", "sq", 3, 0, 1),
    ]);
    for i in 1..8 {
        let term = format!("term{i}");
        s.math.push(slice(&term, "sq", 3, i, i + 1));
        s.math.push(pw(
            &format!("acc{i}"),
            "add",
            &[&format!("acc{}", i - 1), &term],
        ));
    }
    s.math
        .push(reshape("local", "acc7", &["tokens", "4", "256"]));
    for i in 0..8 {
        let warp = format!("warp{i}");
        s.math.push(slice(&warp, "local", 2, 32 * i, 32 * (i + 1)));
        s.math.push(json!({"op":"reduce", "axis":2, "kind":"sum", "input":warp, "out":format!("sum{i}"), "keepdims":true}));
    }
    for i in 0..4 {
        s.math.push(pw(
            &format!("pair{i}"),
            "add",
            &[&format!("sum{i}"), &format!("sum{}", i + 4)],
        ));
    }
    s.math.extend([
        pw("even", "add", &["pair0", "pair2"]),
        pw("odd", "add", &["pair1", "pair3"]),
        pw("total", "add", &["even", "odd"]),
        constant("mean", "scale", "total", 1. / 2048.),
        constant("var", "add", "mean", f64::from(EPSILON)),
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hc_add_vectorizes_channels_and_keeps_the_injection_scalar() {
        let k = add();
        assert_eq!(k.launch.grid, ["4*tokens", "1", "1"]);
        assert_eq!(k.launch.block, [256, 1, 1]);
        assert_eq!(k.ptx.matches("ld.global.v4.b32").count(), 2);
        assert_eq!(k.ptx.matches("ld.global.b16").count(), 1);
        assert_eq!(k.ptx.matches("st.global.v4.b32").count(), 1);
        assert!(!k.ptx.contains("st.global.b16"));
    }

    #[test]
    fn hc_silu_inject_prefill_emits_one_precise_fp32_beta_per_stream() {
        let k = silu_inject(true);
        let decode = silu_inject(false);
        assert!(k.spec.math.starts_with(&decode.spec.math));
        assert!(k.spec.math.ends_with(&[
            constant("quarter", "scale", "inject", 0.25),
            pw("gate", "sigmoid", &["quarter"]),
            constant("beta", "scale", "gate", 2.),
        ]));
        let beta = &k.spec.params[2];
        assert_eq!(beta["name"], "beta");
        assert_eq!(beta["dtype"], "f32");
        assert_eq!(beta["shape"], json!(["tokens", "4"]));
        assert_eq!(k.ptx.matches("st.global.f32").count(), 1);
        for op in ["fma.rm.f32", "ex2.approx.ftz.f32", "rcp.rn.f32"] {
            assert_eq!(k.ptx.matches(op).count(), 2);
        }
    }

    #[test]
    fn fused_hc_add_norm_prefill_normalizes_the_stored_bf16_vectors() {
        let k = norm(Norm::Prefill);
        let beta = &k.spec.params[2];
        assert_eq!(beta["name"], "beta");
        assert_eq!(beta["dtype"], "f32");
        assert_eq!(beta["shape"], json!(["tokens", "4"]));
        assert_eq!(beta["value_range"], json!({"min":0.,"max":2.}));
        assert_eq!(k.spec.dims["tokens"]["max"], MAX_TOKENS);
        assert_eq!(k.launch.grid, ["4", "tokens", "1"]);
        assert_eq!(k.launch.block, [256, 1, 1]);
        assert!(k.spec.math.contains(&pw("rounded", "cast_bf16", &["next"])));
        assert!(
            k.spec
                .math
                .contains(&reshape("h", "rounded", &["tokens", "4", "2048"]))
        );
        assert!(
            k.spec
                .math
                .contains(&reshape("groups", "rounded", &["tokens", "4", "256", "8"]))
        );
        let (update, rms) = k.ptx.split_once("st.global.v4.b32").unwrap();
        assert_eq!(update.matches("ld.global.v4.b32").count(), 2);
        assert_eq!(update.matches("ld.global.f32").count(), 1);
        assert_eq!(update.matches("cvt.rn.bf16x2.f32").count(), 4);
        assert_eq!(update.matches("fma.rn.f32").count(), 8);
        assert!(!k.ptx.contains("ex2."));
        assert_eq!(rms.matches("ld.global.v4.b32").count(), 1);
        assert_eq!(rms.matches("st.global.v4.b32").count(), 1);
        assert!(!k.ptx.contains("st.global.b16"));
    }

    #[test]
    fn hc_mix_prefill_vectorizes_the_same_four_stream_mix() {
        let k = mix(true);
        let decode = mix(false);
        assert_eq!(k.spec.params, decode.spec.params);
        assert_eq!(k.spec.math, decode.spec.math);
        assert_eq!(k.launch.grid, ["tokens", "1", "1"]);
        assert_eq!(k.launch.block, [256, 1, 1]);
        assert_eq!(k.ptx.matches("ld.global.v4.b32").count(), 8);
        assert_eq!(k.ptx.matches("st.global.v4.b32").count(), 1);
        for op in ["fma.rm.f32", "ex2.approx.ftz.f32", "rcp.rn.f32"] {
            assert_eq!(k.ptx.matches(op).count(), 32);
        }
        let (first, _) = k.ptx.split_once("rcp.rn.f32").unwrap();
        assert_eq!(first.matches("ex2.approx.ftz.f32").count(), 8);
        let mut reciprocals = 0;
        let mut loads = Vec::new();
        for line in k.ptx.lines() {
            if line.contains("ld.global.v4.b32") {
                loads.push(reciprocals);
            }
            reciprocals += usize::from(line.contains("rcp.rn.f32"));
        }
        assert_eq!(loads, [0, 0, 6, 6, 14, 14, 22, 22]);
    }

    #[test]
    fn hc_mix_assigns_one_channel_and_four_precise_sigmoids_per_thread() {
        let k = mix(false);
        assert_eq!(k.launch.grid, ["tokens", "16", "1"]);
        assert_eq!(k.launch.block, [128, 1, 1]);
        assert_eq!(k.ptx.matches("ld.global.b16").count(), 8);
        assert_eq!(k.ptx.matches("st.global.b16").count(), 1);
        for op in ["fma.rm.f32", "ex2.approx.ftz.f32", "rcp.rn.f32"] {
            assert_eq!(k.ptx.matches(op).count(), 4);
        }
    }
}
