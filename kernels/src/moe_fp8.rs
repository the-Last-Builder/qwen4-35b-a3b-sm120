use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    vec![gate_up(false), down(false), gate_up(true), down(true)]
}

fn gate_up(dynamic: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if dynamic {
        "moe_fp8_gate_up"
    } else {
        "moe_gate_up"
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
    let ([g, u], i) = project(&mut k, x, experts, [gate, up], (512, HIDDEN), false, scale);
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
    s.finish(k, "fused", ["tokens", "8", "16"], 32)
}

fn down(dynamic: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if dynamic { "moe_fp8_down" } else { "moe_down" });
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
    let ([sum], i) = project(&mut k, act, experts, [down], (HIDDEN, 512), true, scale);
    store(&mut k, routed, i, sum);
    s.finish(k, "stage", ["tokens", "8", "64"], 32)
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
