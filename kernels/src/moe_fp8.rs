use crate::common::*;
use serde_json::json;

#[derive(Clone, Copy, PartialEq)]
enum Projection {
    Static,
    Dynamic,
    Decode,
}

pub fn kernels() -> Vec<Kernel> {
    [Projection::Static, Projection::Dynamic, Projection::Decode]
        .into_iter()
        .flat_map(|mode| [gate_up(mode), down(mode)])
        .collect()
}

fn gate_up(mode: Projection) -> Kernel {
    let dynamic = mode != Projection::Static;
    let (mut s, mut k) = OpSpec::new(match mode {
        Projection::Static => "moe_gate_up",
        Projection::Dynamic => "moe_fp8_gate_up",
        Projection::Decode => "moe_fp8_gate_up_decode",
    });
    let x = s.bf16(&mut k, "x", &["tokens", "2048"], "in");
    let experts = s.ids(&mut k, "experts", &["tokens", "8"], 256);
    s.math.push(reshape(
        "blocks",
        "x",
        &["tokens", "1", "1", "1", "16", "128"],
    ));
    let scale = dynamic.then(|| {
        s.math.push(reshape(
            "activation_scales",
            "x_scale",
            &["tokens", "1", "1", "1", "16"],
        ));
        s.buffer(
            &mut k,
            "x_scale",
            "f32",
            &["tokens", "16"],
            "in",
            Some((0., 147.)),
        )
    });
    let gate = weights(&mut s, &mut k, "gate", 512, HIDDEN, "g", dynamic);
    let up = weights(&mut s, &mut k, "up", 512, HIDDEN, "u", dynamic);
    let act = s.bf16(&mut k, "act", &["tokens", "8", "512"], "out");
    s.tokens(&mut k);
    let ([g, u], i) = match (mode, scale) {
        (Projection::Decode, Some(scale)) => {
            project_decode(&mut k, x, scale, experts, [gate, up], 512, HIDDEN)
        }
        _ => project(&mut k, x, experts, [gate, up], (512, HIDDEN), false, scale),
    };
    let g = round_bf16(&mut k, g);
    let u = round_bf16(&mut k, u);
    let activated = silu(&mut k, g);
    let product = k.mul_f32(activated, u);
    store(&mut k, act, i, product);
    s.math.extend([
        pw("activated", "silu", &["g"]),
        pw("product", "mul", &["activated", "u"]),
        pw("act", "cast_bf16", &["product"]),
    ]);
    let (variant, threads) = if mode == Projection::Decode {
        ("decode", 256)
    } else {
        ("fused", 32)
    };
    s.finish(k, variant, ["tokens", "8", "16"], threads)
}

fn down(mode: Projection) -> Kernel {
    let dynamic = mode != Projection::Static;
    let (mut s, mut k) = OpSpec::new(match mode {
        Projection::Static => "moe_down",
        Projection::Dynamic => "moe_fp8_down",
        Projection::Decode => "moe_fp8_down_decode",
    });
    let act = s.bf16(&mut k, "act", &["tokens", "8", "512"], "in");
    let experts = s.ids(&mut k, "experts", &["tokens", "8"], 256);
    s.math.push(reshape(
        "blocks",
        "act",
        &["tokens", "8", "1", "1", "4", "128"],
    ));
    let scale = dynamic.then(|| {
        s.math.push(reshape(
            "activation_scales",
            "act_scale",
            &["tokens", "8", "1", "1", "4"],
        ));
        s.buffer(
            &mut k,
            "act_scale",
            "f32",
            &["tokens", "8", "4"],
            "in",
            Some((0., 147.)),
        )
    });
    let down = weights(&mut s, &mut k, "down", HIDDEN, 512, "routed", dynamic);
    let routed = s.bf16(&mut k, "routed", &["tokens", "8", "2048"], "out");
    s.tokens(&mut k);
    let ([sum], i) = match (mode, scale) {
        (Projection::Decode, Some(scale)) => {
            project_decode(&mut k, act, scale, experts, [down], HIDDEN, 512)
        }
        _ => project(&mut k, act, experts, [down], (HIDDEN, 512), true, scale),
    };
    store(&mut k, routed, i, sum);
    let (variant, threads) = if mode == Projection::Decode {
        ("decode", 256)
    } else {
        ("stage", 32)
    };
    s.finish(k, variant, ["tokens", "8", "64"], threads)
}

// An expert has one FP32 scale for each 128 x 128 tile. Reduce the K axis
// inside the tile first, then scale and sum in increasing block order.
fn weights(
    s: &mut OpSpec,
    k: &mut KernelBuilder,
    name: &str,
    rows: u32,
    width: u32,
    rounded: &str,
    dynamic: bool,
) -> (Reg64, Reg64) {
    let groups = (rows / 128).to_string();
    let blocks = (width / 128).to_string();
    let rows = rows.to_string();
    let w = s.buffer(
        k,
        name,
        "e4m3",
        &["256", &rows, &width.to_string()],
        "in",
        None,
    );
    let scale = format!("{name}_scale");
    let scales = s.buffer(
        k,
        &scale,
        "f32",
        &["256", &groups, &blocks],
        "in",
        Some((0., 65536.)),
    );
    let node = |part: &str| format!("{name}_{part}");
    let vectors = node("vectors");
    s.math.extend([
        gather(&node("weights"), name, "experts"),
        gather(&node("factors"), &scale, "experts"),
        reshape(
            &node("tiles"),
            &node("weights"),
            &["tokens", "8", &groups, "128", &blocks, "128"],
        ),
        reshape(
            &node("broadcast"),
            &node("factors"),
            &["tokens", "8", &groups, "1", &blocks],
        ),
        pw(&node("products"), "mul", &[&node("tiles"), "blocks"]),
        reshape(
            &vectors,
            &node("products"),
            &["tokens", "8", &groups, "128", &blocks, "8", "16"],
        ),
    ]);
    // Spell out the 16 byte lanes of each vector. Keeping this axis explicit
    // makes the per-rank activation coordinates visible inside both reductions.
    let mut sum = node("lane0");
    s.math.push(slice(&sum, &vectors, 6, 0, 1));
    for j in 1..16 {
        let lane = format!("{name}_lane{j}");
        let next = format!("{name}_sum{j}");
        s.math.push(slice(&lane, &vectors, 6, j, j + 1));
        s.math.push(pw(&next, "add", &[&sum, &lane]));
        sum = next;
    }
    let mut factor = node("broadcast");
    if dynamic {
        let combined = node("combined_scale");
        s.math
            .push(pw(&combined, "mul", &[&factor, "activation_scales"]));
        factor = combined;
    }
    s.math.extend([
        reshape(
            &node("sums"),
            &sum,
            &["tokens", "8", &groups, "128", &blocks, "8"],
        ),
        json!({"op":"reduce","kind":"sum","out":node("partials"),"input":node("sums"),"axis":-1}),
        pw(&node("scaled"), "mul", &[&node("partials"), &factor]),
        json!({"op":"reduce","kind":"sum","out":node("totals"),"input":node("scaled"),"axis":-1}),
        reshape(&node("rows"), &node("totals"), &["tokens", "8", &rows]),
        pw(rounded, "cast_bf16", &[&node("rows")]),
    ]);
    (w, scales)
}

fn project<const N: usize>(
    k: &mut KernelBuilder,
    x: Reg64,
    experts: Reg64,
    weights: [(Reg64, Reg64); N],
    (rows, width): (u32, u32),
    per_rank_input: bool,
    activation_scale: Option<Reg64>,
) -> ([RegF32; N], Reg32) {
    let token = k.ctaid_x();
    let rank = k.ctaid_y();
    let tile = k.ctaid_z();
    let lane = k.tid_x();
    let index = k.mad_lo_u32_imm(token, 8, rank);
    let expert = id_at(k, experts, index);
    let row = k.mad_lo_u32_imm(tile, 32, lane);
    let group = k.shr_u32_imm(tile, 2);
    let input = if per_rank_input { index } else { token };
    let x = k.global_addr_1d(x, input, width * 2);
    let blocks = width / 128;
    let bases = weights.map(|(w, scales)| {
        let w = k.global_addr_2d(w, expert, rows * width, row, width);
        let s = k.global_addr_2d(scales, expert, (rows / 128) * blocks * 4, group, blocks * 4);
        (w, s)
    });
    let sums = bases.map(|_| k.const_f32(0.));
    let b = k.const_u32(0);
    let end = k.const_u32(blocks);
    k.while_lt_u32_step(b, end, 1, |k, b| {
        let partials = bases.map(|_| k.const_f32(0.));
        let j = k.const_u32(0);
        let end = k.const_u32(8);
        k.while_lt_u32_step(j, end, 1, |k, j| {
            let j = k.mul_lo_u32_imm(j, 16);
            let words = bases.map(|(w, _)| {
                let p = k.global_addr_2d(w, b, 128, j, 1);
                k.ld_global_v4_b32(p, 0)
            });
            let xp = k.global_addr_2d(x, b, 256, j, 2);
            let lo = k.ld_global_v4_b32(xp, 0);
            let hi = k.ld_global_v4_b32(xp, 16);
            for (i, pairs) in lo
                .as_chunks::<2>()
                .0
                .iter()
                .chain(hi.as_chunks::<2>().0)
                .enumerate()
            {
                let values = words.map(|v| k.unpack_e4m3x4_to_f32(v[i]));
                for (pair, offset) in pairs.iter().zip([0, 2]) {
                    let (a, b) = k.unpack_bf16x2_to_f32(*pair);
                    for (p, v) in partials.into_iter().zip(values) {
                        k.fma_f32_into(p, a, v[offset], p);
                        k.fma_f32_into(p, b, v[offset + 1], p);
                    }
                }
            }
        });
        let activation = activation_scale.map(|p| {
            let at = k.mad_lo_u32_imm(input, blocks, b);
            load_f32(k, p, at)
        });
        for n in 0..N {
            let weight = load_f32(k, bases[n].1, b);
            let scale = activation.map_or(weight, |a| k.mul_f32(weight, a));
            k.fma_f32_into(sums[n], partials[n], scale, sums[n]);
        }
    });
    (sums, k.mad_lo_u32_imm(index, rows, row))
}

fn project_decode<const N: usize>(
    k: &mut KernelBuilder,
    x: Reg64,
    scale: Reg64,
    experts: Reg64,
    weights: [(Reg64, Reg64); N],
    rows: u32,
    width: u32,
) -> ([RegF32; N], Reg32) {
    let token = k.ctaid_x();
    let rank = k.ctaid_y();
    let tile = k.ctaid_z();
    let tid = k.tid_x();
    let lane = k.laneid();
    // Keep the lane coordinate affine inside the eight-lane reduction.
    let base = k.shr_u32_imm(lane, 3);
    let base = k.mul_lo_u32_imm(base, 8);
    let sub = k.sub_u32(lane, base);
    let which = k.shr_u32_imm(tid, 3);
    let index = k.mad_lo_u32_imm(token, 8, rank);
    let expert = id_at(k, experts, index);
    let row = k.mad_lo_u32_imm(tile, 32, which);
    let group = k.shr_u32_imm(tile, 2);
    let input = if width == HIDDEN { token } else { index };
    let blocks = width / 128;
    let x = k.global_addr_1d(x, input, width * 2);
    let bases = weights.map(|(w, scales)| {
        let w = k.global_addr_2d(w, expert, rows * width, row, width);
        let s = k.global_addr_2d(scales, expert, (rows / 128) * blocks * 4, group, blocks * 4);
        (w, s)
    });
    let scales = k.declare_shared("scales", SmemAlign::B4, "f32", 4, blocks);
    let scales = k.smem_base(&scales);
    let first = k.setp_eq_u32_imm(tid, 0);
    k.if_then(first, |k| {
        let src = k.global_addr_1d(scale, input, blocks * 4);
        for j in 0..blocks / 4 {
            let values = k.ld_global_v4_f32(src, (16 * j) as i32);
            for (i, v) in values.into_iter().enumerate() {
                let dst = k.add_u32_imm(scales, 16 * j + 4 * i as u32);
                k.st_shared_f32(dst, v);
            }
        }
    });
    let planes = stage_bf16_stripe(k, x, tid, width, 0);
    let count = planes.len() as u32;
    k.bar_sync();
    let sums = bases.map(|_| k.const_f32(0.));
    let zero = k.const_f32(0.);
    let b = k.const_u32(0);
    let end = k.const_u32(blocks);
    k.while_lt_u32_step(b, end, 1, |k, b| {
        let words = bases.map(|(w, _)| {
            let p = k.global_addr_2d(w, b, 128, sub, 16);
            k.ld_global_v4_b32(p, 0)
        });
        let j = k.mad_lo_u32_imm(b, 8, sub);
        let j = k.mul_lo_u32_imm(j, 16 / count);
        let partials = words.map(|_| k.const_f32(0.));
        for i in 0..4 {
            let weights = words.map(|v| k.unpack_e4m3x4_to_f32(v[i]));
            for l in 0..4 {
                let element = i * 4 + l;
                let col = k.add_u32_imm(j, element as u32 / count);
                let addr = k.mad_lo_u32_imm(col, 4, planes[element % count as usize]);
                let a = k.ld_shared_f32(addr);
                for (p, v) in partials.into_iter().zip(weights) {
                    k.fma_f32_into(p, a, v[l], p);
                }
            }
        }
        let addr = k.mad_lo_u32_imm(b, 4, scales);
        let activation = k.ld_shared_f32(addr);
        for n in 0..N {
            let mut partial = partials[n];
            for offset in [4, 2, 1] {
                let other = k.shfl_bfly_f32(partial, offset);
                partial = k.add_f32(partial, other);
                // End the shuffle temporary's lifetime inside the loop. Only the
                // scaled sums are loop-carried, not the bound lane of a prior block.
                k.assign_f32(other, zero);
            }
            let weight = load_f32(k, bases[n].1, b);
            let factor = k.mul_f32(weight, activation);
            k.fma_f32_into(sums[n], partial, factor, sums[n]);
        }
    });
    // Pin each low lane bit so the output coverage proof has a unique writer.
    for bit in 0..3 {
        let shifted = if bit == 0 {
            lane
        } else {
            k.shr_u32_imm(lane, bit)
        };
        let set = k.and_b32_imm(shifted, 1);
        let skip = k.setp_ne_u32_imm(set, 0);
        k.return_if(skip);
    }
    (sums, k.mad_lo_u32_imm(index, rows, row))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_preserves_expert_abi_and_block_scale_math() {
        for (build, projections) in [(gate_up as fn(Projection) -> Kernel, 2), (down, 1)] {
            let reference = build(Projection::Dynamic);
            let decode = build(Projection::Decode);
            assert_eq!(decode.spec.params, reference.spec.params);
            assert_eq!(decode.spec.dims, reference.spec.dims);
            assert_eq!(decode.spec.math, reference.spec.math);
            assert_eq!(decode.launch.grid, reference.launch.grid);
            assert_eq!(decode.launch.block, [256, 1, 1]);
            let (stage, dot) = decode.ptx.split_once("bar.sync 0;").unwrap();
            assert_eq!(
                stage.matches("ld.global.v4.f32").count(),
                if projections == 2 { 4 } else { 1 }
            );
            assert_eq!(dot.matches("ld.global.v4.b32").count(), projections);
            assert_eq!(dot.matches("ld.shared.f32").count(), 17);
            assert_eq!(dot.matches("ld.global.f32").count(), projections);
            let distances: Vec<_> = dot
                .lines()
                .filter(|line| line.contains("shfl.sync.bfly.b32"))
                .map(|line| line.split(", ").nth(2).unwrap().parse::<usize>().unwrap())
                .collect();
            assert_eq!(distances, [4, 2, 1].repeat(projections));
        }
    }

    #[test]
    fn decode_subwarp_matches_serial_fp8_block_dots_on_cpu() {
        // These signed E4M3 values widen exactly to BF16 and give exact FP32
        // block sums, isolating indexing and scale order from reassociation noise.
        let values = [-3.5_f32, -1.75, -0.125, 0., 0.0625, 0.75, 1.5, 2.25];
        for width in [512, 2048] {
            let lanes = width / 256;
            let x: Vec<_> = (0..width).map(|i| values[(i * 5 + i / 17) % 8]).collect();
            let shared: Vec<_> = (0..lanes)
                .map(|plane| {
                    x.iter()
                        .skip(plane)
                        .step_by(lanes)
                        .copied()
                        .collect::<Vec<_>>()
                })
                .collect();
            for row in 0..32 {
                let mut serial = 0.;
                let mut parallel = 0.;
                for block in 0..width / 128 {
                    let w = |i: usize| values[(i * 3 + i / 13 + row) % 8];
                    let start = block * 128;
                    let reference = (start..start + 128).fold(0., |sum, i| x[i].mul_add(w(i), sum));
                    let mut partial: [f32; 8] = std::array::from_fn(|lane| {
                        let base = start + 16 * lane;
                        (base..base + 16)
                            .fold(0., |sum, i| shared[i % lanes][i / lanes].mul_add(w(i), sum))
                    });
                    for d in [4, 2, 1] {
                        partial = std::array::from_fn(|i| partial[i] + partial[i ^ d]);
                    }
                    assert_eq!(partial, [reference; 8]);
                    let x_scale = (block + 1) as f32 / 13.;
                    let w_scale = (block % 3) as f32 / 7.;
                    serial = reference.mul_add(w_scale * x_scale, serial);
                    parallel = partial[0].mul_add(w_scale * x_scale, parallel);
                }
                assert_eq!(parallel.to_bits(), serial.to_bits());
            }
        }
    }
}
