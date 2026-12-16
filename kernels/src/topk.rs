use crate::common::*;
use crate::qsa::INDEX_ROWS;
use serde_json::json;

const MAX_GROUPS: u32 = 262_144;
const BUDGET: u32 = 512;

pub fn kernels() -> Vec<Kernel> {
    let mut kernels = vec![gather_tail(), argmax(), route(), score(false), select(None)];
    kernels.extend([512, 1024, 2048, 4096].map(|width| select(Some(width))));
    kernels
}

// Row max_rows is a virtual zero row, not an allocation or a readable address.
fn gather_tail() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gather_tail_masked");
    let x = s.bf16(&mut k, "x", &["max_rows", "2048"], "in");
    let indices = s.ids(&mut k, "tail_indices", &["seqs"], MAX_TOKENS + 1);
    let tail = s.bf16(&mut k, "tail", &["seqs", "2048"], "out");
    s.dim(&mut k, "seqs", 1, MAX_TOKENS);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let seq = k.ctaid_x();
    let tid = k.tid_x();
    let index = id_at(&mut k, indices, seq);
    let values = guarded_load8(&mut k, x, index, max_rows, 4096, tid);
    let dst = k.global_addr_2d(tail, seq, 4096, tid, 16);
    store8(&mut k, dst, 0, values);
    s.math.extend(padded_table("padded", "x"));
    s.math.push(gather("tail", "padded", "tail_indices"));
    s.finish(k, "indexed", ["seqs", "1", "1"], 256)
}

// After strided scans, lane order no longer implies index order on ties.
fn warp_argmax(
    k: &mut KernelBuilder,
    mut best: RegF32,
    mut index: Reg32,
    distances: &[u32],
) -> (RegF32, Reg32) {
    for &d in distances {
        let other = k.shfl_bfly_f32(best, d);
        let id = k.shfl_bfly_u32(index, d);
        let wins = k.setp_gt_f32(other, best);
        let tie = k.setp_eq_f32(other, best);
        let lower = k.min_u32(index, id);
        let retained = k.selp_u32(lower, index, tie);
        index = k.selp_u32(id, retained, wins);
        best = k.max_f32(best, other);
    }
    (best, index)
}

fn argmax() -> Kernel {
    let (mut s, mut k) = OpSpec::new("logits_argmax_parallel");
    let shape = ["seqs", "248320"];
    let raw = s.bf16(&mut k, "raw", &shape, "in");
    let logits = s.buffer(&mut k, "logits", "f32", &shape, "out", None);
    let sampled = s.buffer(&mut k, "sampled", "u32", &["seqs", "1"], "out", None);
    s.dim(&mut k, "seqs", 1, MAX_TOKENS);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    // Keep the vector copy independent of the strided, one-candidate-per-lane
    // ArgMax proof. The final 2560 values occupy 320 complete vectors.
    let vector = k.mul_lo_u32_imm(tid, 8);
    let end = k.const_u32(VOCAB);
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, end, 4096, |k, base| {
        let col = k.add_u32(base, vector);
        let valid = k.setp_lt_u32_imm(col, VOCAB);
        k.if_then(valid, |k| {
            let src = k.global_addr_2d(raw, row, 2 * VOCAB, col, 2);
            let dst = k.global_addr_2d(logits, row, 4 * VOCAB, col, 4);
            let [a, b, c, d, e, f, g, h] = load8(k, src, 0);
            k.st_global_v4_f32(dst, 0, [a, b, c, d]);
            k.st_global_v4_f32(dst, 16, [e, f, g, h]);
        });
    });
    let iv = k.const_u32(0);
    let best = k.const_f32(-f32::MAX);
    let index = k.const_u32(0);
    k.while_lt_u32_step(iv, end, 512, |k, base| {
        let col = k.add_u32(base, tid);
        let src = k.global_addr_2d(raw, row, 2 * VOCAB, col, 2);
        let v = k.ld_global_bf16_as_f32(src);
        let wins = k.setp_gt_f32(v, best);
        k.selp_u32_into(index, col, index, wins);
        let updated = k.max_f32(best, v);
        k.assign_f32(best, updated);
    });
    let (best, index) = warp_argmax(&mut k, best, index, &[16, 8, 4, 2, 1]);
    let lane = k.laneid();
    let warp = k.shr_u32_imm(tid, 5);
    let values = k.declare_shared("values", SmemAlign::B4, "f32", 4, 16);
    let indices = k.declare_shared("indices", SmemAlign::B4, "u32", 4, 16);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let offset = k.mul_lo_u32_imm(warp, 4);
        let a = k.add_u32(values, offset);
        let b = k.add_u32(indices, offset);
        k.st_shared_f32(a, best);
        k.st_shared_u32(b, index);
    });
    k.bar_sync();
    let slot = k.and_b32_imm(lane, 15);
    let offset = k.mul_lo_u32_imm(slot, 4);
    let a = k.add_u32(values, offset);
    let b = k.add_u32(indices, offset);
    let best = k.ld_shared_f32(a);
    let index = k.ld_shared_u32(b);
    let (_, winner) = warp_argmax(&mut k, best, index, &[8, 4, 2, 1]);
    let first = k.setp_eq_u32_imm(tid, 0);
    k.if_then(first, |k| {
        let dst = k.global_addr_1d(sampled, row, 4);
        k.st_global_u32(dst, winner);
    });
    s.math = vec![
        pw("logits", "cast_f32", &["raw"]),
        json!({"op":"top_k","out_indices":"sampled","input":"raw","k":"1","axis":1,"largest":true}),
    ];
    s.finish(k, "parallel", ["seqs", "1", "1"], 512)
}

fn bitonic_sort(
    k: &mut KernelBuilder,
    tid: Reg32,
    values: Reg32,
    indices: Reg32,
    width: u32,
    threads: u32,
) {
    k.bar_sync();
    let mut size = 2;
    while size <= width {
        let mut stride = size / 2;
        while stride != 0 {
            for tile in 0..width / (2 * threads) {
                // Insert a zero bit into the pair number to obtain the lower endpoint.
                let start = tile * threads;
                let base = start + (start & !(stride - 1));
                let hi = k.shr_u32_imm(tid, stride.trailing_zeros());
                // Express the low five bits in the lane basis, but avoid
                // coupling a separate quotient and remainder across warps.
                let local = if stride < 64 {
                    let lo = k.and_b32_imm(tid, stride - 1);
                    k.mad_lo_u32_imm(hi, 2 * stride, lo)
                } else {
                    k.mad_lo_u32_imm(hi, stride, tid)
                };
                let a = k.add_u32_imm(local, base);
                let av = k.mad_lo_u32_imm(a, 4, values);
                let ai = k.mad_lo_u32_imm(a, 4, indices);
                let bv = k.add_u32_imm(av, stride * 4);
                let bi = k.add_u32_imm(ai, stride * 4);
                let x = k.ld_shared_f32(av);
                let i = k.ld_shared_u32(ai);
                let y = k.ld_shared_f32(bv);
                let j = k.ld_shared_u32(bi);
                let gt = k.setp_gt_f32(x, y);
                let eq = k.setp_eq_f32(x, y);
                let lt = k.setp_lt_u32(i, j);
                let tie = k.and_pred(eq, lt);
                let better = k.or_pred(gt, tie);
                // The inserted zero shifts the direction bit from size/2
                // in the pair number to size in the element index.
                let bit = k.and_b32_imm(tid, size - 1);
                let desc = if start & (size / 2) == 0 {
                    k.setp_lt_u32_imm(bit, size / 2)
                } else {
                    k.setp_eq_u32_imm(bit, size / 2)
                };
                let swap = k.xor_pred(better, desc);
                let first = k.selp_f32(y, x, swap);
                let first_id = k.selp_u32(j, i, swap);
                let last = k.selp_f32(x, y, swap);
                let last_id = k.selp_u32(i, j, swap);
                k.st_shared_f32(av, first);
                k.st_shared_u32(ai, first_id);
                k.st_shared_f32(bv, last);
                k.st_shared_u32(bi, last_id);
            }
            k.bar_sync();
            stride /= 2;
        }
        size *= 2;
    }
}

fn shifted_exp(k: &mut KernelBuilder, x: RegF32, maximum: RegF32, zero: RegF32) -> RegF32 {
    let gap = k.sub_f32(maximum, x);
    let gap = k.max_f32(gap, zero);
    let shift = k.neg_f32(gap);
    let scaled = k.mul_f32_imm(shift, std::f32::consts::LOG2_E);
    let exp = k.ex2_approx_f32(scaled);
    k.max_f32(exp, zero)
}

fn route() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_route");
    let projected = s.bf16(&mut k, "projected", &["tokens", "1280"], "in");
    let scores = k.add_u64_imm(projected, 2048);
    let experts = s.buffer(&mut k, "experts", "u32", &["tokens", "8"], "out", None);
    let weights = s.bf16(&mut k, "weights", &["tokens", "8"], "out");
    s.tokens(&mut k);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let lane = k.laneid();
    let zero = k.const_f32(0.0);
    // Each warp independently reduces eight coalesced stripes. All four
    // warps then use the same normalizer to publish disjoint probabilities.
    let inputs: [_; 8] = std::array::from_fn(|stripe| {
        let col = k.add_u32_imm(lane, stripe as u32 * 32);
        let ptr = k.global_addr_2d(scores, row, 2560, col, 2);
        k.ld_global_bf16_as_f32(ptr)
    });
    let mut maximum = inputs[0];
    for &x in &inputs[1..] {
        maximum = k.max_f32(maximum, x);
    }
    for d in [16, 8, 4, 2, 1] {
        let peer = k.shfl_bfly_f32(maximum, d);
        maximum = k.max_f32(maximum, peer);
    }
    let mut total = shifted_exp(&mut k, inputs[0], maximum, zero);
    for &x in &inputs[1..] {
        let exp = shifted_exp(&mut k, x, maximum, zero);
        total = k.add_f32(total, exp);
    }
    let total = k.warp_reduce_sum_f32(total);
    let one = k.const_f32(1.0);
    let denom = k.max_f32(total, one);
    let inv = k.rcp_rn_f32(denom);
    let values = k.declare_shared("values", SmemAlign::B4, "f32", 4, 256);
    let indices = k.declare_shared("indices", SmemAlign::B4, "u32", 4, 256);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    for start in [0, 128] {
        let col = k.add_u32_imm(tid, start);
        let ptr = k.global_addr_2d(scores, row, 2560, col, 2);
        let x = k.ld_global_bf16_as_f32(ptr);
        let exp = shifted_exp(&mut k, x, maximum, zero);
        let prob = k.mul_f32(exp, inv);
        let v = k.mad_lo_u32_imm(col, 4, values);
        let i = k.mad_lo_u32_imm(col, 4, indices);
        k.st_shared_f32(v, prob);
        k.st_shared_u32(i, col);
    }
    bitonic_sort(&mut k, tid, values, indices, 256, 128);
    let active = k.setp_lt_u32_imm(tid, 8);
    k.if_then(active, |k| {
        let mut sum = k.ld_shared_f32(values);
        sum = k.max_f32(sum, zero);
        for rank in 1..8 {
            let ptr = k.add_u32_imm(values, rank * 4);
            let prob = k.ld_shared_f32(ptr);
            let prob = k.max_f32(prob, zero);
            sum = k.add_f32(sum, prob);
        }
        let floor = k.const_f32(1.0 / 512.);
        let mass = k.max_f32(sum, floor);
        let v = k.mad_lo_u32_imm(tid, 4, values);
        let i = k.mad_lo_u32_imm(tid, 4, indices);
        let prob = k.ld_shared_f32(v);
        let prob = k.max_f32(prob, zero);
        let id = k.ld_shared_u32(i);
        let weight = k.div_rn_f32(prob, mass);
        let a = k.global_addr_2d(experts, row, 32, tid, 4);
        let b = k.global_addr_2d(weights, row, 16, tid, 2);
        k.st_global_u32(a, id);
        k.st_global_f32_as_bf16(b, weight);
    });
    s.math = vec![
        slice("scores", "projected", 1, 1024, 1280),
        json!({"op":"reduce","out":"maximum","kind":"max","input":"scores","axis":1,"keepdims":true}),
        pw("gap", "sub", &["maximum", "scores"]),
        constant("nonnegative", "max", "gap", 0.),
        pw("shift", "neg", &["nonnegative"]),
        pw("exponentials", "exp", &["shift"]),
        constant("terms", "max", "exponentials", 0.),
        json!({"op":"reduce","out":"total","kind":"sum","input":"terms","axis":1,"keepdims":true}),
        constant("denom", "max", "total", 1.),
        pw("prob", "div", &["terms", "denom"]),
        json!({"op":"top_k","out_values":"selected","out_indices":"experts","input":"prob","k":"8","axis":1,"largest":true}),
        constant("chosen", "max", "selected", 0.),
        slice("mass0", "chosen", 1, 0, 1),
    ];
    for j in 1..8 {
        let prev = format!("mass{}", j - 1);
        let rank = format!("p{j}");
        s.math.push(slice(&rank, "chosen", 1, j, j + 1));
        s.math.push(pw(&format!("mass{j}"), "add", &[&prev, &rank]));
    }
    s.math.extend([
        constant("normalizer", "max", "mass7", 1. / 512.),
        pw("normalized", "div", &["chosen", "normalizer"]),
        pw("weights", "cast_bf16", &["normalized"]),
    ]);
    s.finish(k, "parallel", ["tokens", "1", "1"], 128)
}

// Each eight-lane subgroup reads two contiguous 128-byte stripes per head.
fn score_stripes(k: &mut KernelBuilder, ptr: Reg64, offset: i32) -> [RegF32; 16] {
    let lo = load8(k, ptr, offset);
    let hi = load8(k, ptr, offset + 128);
    std::array::from_fn(|i| if i < 8 { lo[i] } else { hi[i - 8] })
}

pub(super) fn score(fast: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if fast {
        "qsa_index_score_fast"
    } else {
        "qsa_index_score"
    });
    let iq = s.bf16(&mut k, "iq", &["tokens", "1", "4", "128"], "in");
    let positions = s.ids(&mut k, "positions", &["tokens", "1"], 4 * MAX_GROUPS);
    let seqs = s.ids(&mut k, "token_seq_indices", &["tokens"], MAX_SEQ_SLOTS);
    let rows = s.ids(
        &mut k,
        "i_rows",
        &["seq_slots", "max_groups"],
        INDEX_ROWS.max(),
    );
    let plane = s.bf16(&mut k, "plane", &[&INDEX_ROWS.shape(), "128"], "in");
    let ranks = s.ids(&mut k, "ranks", &["max_groups"], MAX_GROUPS);
    let scores = s.buffer(
        &mut k,
        "scores",
        "f32",
        &["tokens", "max_groups"],
        "out",
        None,
    );
    s.tokens(&mut k);
    let width = s.dim(&mut k, "max_groups", BUDGET, MAX_GROUPS);
    let bound = INDEX_ROWS.bind(&mut s, &mut k);
    let seq_slots = s.dim(&mut k, "seq_slots", 2, MAX_SEQ_SLOTS);
    let tile = k.ctaid_x();
    let t = k.ctaid_y();
    let lane = k.laneid();
    let (g, index) = if fast {
        let tid = k.tid_x();
        let group = k.shr_u32_imm(tid, 3);
        let g = k.mad_lo_u32_imm(tile, 16, group);
        // All four subgroups must reach the full-mask shuffles on a tail.
        let last = k.sub_s32_imm(width, 1);
        (g, k.min_u32(g, last))
    } else {
        (tile, tile)
    };
    let p = id_at(&mut k, positions, t);
    let length = k.add_u32_imm(p, 1);
    let n = k.shr_u32_imm(length, 2);
    let rank = id_at(&mut k, ranks, index);
    let stride = k.mul_lo_u32_imm(width, 4);
    let start = k.mad_wide_u32(t, stride, scores);
    let out = k.global_addr_1d(start, g, 4);
    let leader = if fast {
        // Pin the low bits separately for the output coverage proof.
        let low = k.and_b32_imm(lane, 1);
        let mut leader = k.setp_eq_u32_imm(low, 0);
        for shift in 1..3 {
            let shifted = k.shr_u32_imm(lane, shift);
            let bit = k.and_b32_imm(shifted, 1);
            let clear = k.setp_eq_u32_imm(bit, 0);
            leader = k.and_pred(leader, clear);
        }
        leader
    } else {
        k.setp_eq_u32_imm(lane, 0)
    };
    let invalid = k.setp_ge_u32(rank, n);
    let value = k.const_f32(0.);
    let scale = 128_f32.sqrt().recip();
    let evaluate = |k: &mut KernelBuilder| {
        let seq = id_at(k, seqs, t);
        let sequence_rows = k.mad_wide_u32(seq, stride, rows);
        let in_table = k.setp_lt_u32(seq, seq_slots);
        let first = (!fast).then(|| k.setp_lt_u32_imm(lane, 16));
        let dots: [_; 4] = std::array::from_fn(|_| k.const_f32(0.));
        let zero = k.const_f32(0.);
        if let Some(first) = first {
            k.if_then(first, |k| {
                let xs = [(); 8].map(|_| k.const_f32(0.));
                k.if_then(in_table, |k| {
                    let row = id_at(k, sequence_rows, g);
                    let in_plane = k.setp_lt_u32(row, bound);
                    k.if_then(in_plane, |k| {
                        let key = k.global_addr_2d(plane, row, 256, lane, 16);
                        for (dst, x) in xs.into_iter().zip(load8(k, key, 0)) {
                            k.assign_f32(dst, x);
                        }
                    });
                });
                let query = k.global_addr_2d(iq, t, 1024, lane, 16);
                for (h, acc) in dots.into_iter().enumerate() {
                    let qs = load8(k, query, h as i32 * 256);
                    let mut dot = zero;
                    for (q, x) in qs.into_iter().zip(xs) {
                        dot = k.fma_f32(q, x, dot);
                    }
                    k.assign_f32(acc, dot);
                }
            });
        } else {
            // Express the stripe number in bytes to keep the channel term
            // affine in laneid throughout the symbolic shuffle reduction.
            let bytes = k.mul_lo_u32_imm(lane, 16);
            let stripe = k.shr_u32_imm(bytes, 7);
            let base = k.mul_lo_u32_imm(stripe, 8);
            let local = k.sub_u32(lane, base);
            let xs = [(); 16].map(|_| k.const_f32(0.));
            let valid = k.setp_lt_u32(rank, n);
            let active = k.and_pred(valid, in_table);
            k.if_then(active, |k| {
                let row = id_at(k, sequence_rows, index);
                let in_plane = k.setp_lt_u32(row, bound);
                k.if_then(in_plane, |k| {
                    let key = k.global_addr_2d(plane, row, 256, local, 16);
                    for (dst, x) in xs.into_iter().zip(score_stripes(k, key, 0)) {
                        k.assign_f32(dst, x);
                    }
                });
            });
            // A fully masked warp need not fetch the four query heads. Keep
            // all lanes live through the same full-mask exchanges on tails.
            k.maxnreg(48);
            let query = k.global_addr_2d(iq, t, 1024, local, 16);
            for (h, acc) in dots.into_iter().enumerate() {
                let qs = [(); 16].map(|_| k.const_f32(0.));
                k.if_then(valid, |k| {
                    for (dst, x) in qs.into_iter().zip(score_stripes(k, query, h as i32 * 256)) {
                        k.assign_f32(dst, x);
                    }
                });
                for (q, x) in qs.into_iter().zip(xs) {
                    k.fma_f32_into(acc, q, x, acc);
                }
            }
        }
        let mut total = zero;
        for acc in dots {
            let dot = if fast {
                let mut sum = acc;
                for distance in [4, 2, 1] {
                    let peer = k.shfl_bfly_f32(sum, distance);
                    sum = k.add_f32(sum, peer);
                }
                sum
            } else {
                k.warp_reduce_sum_f32(acc)
            };
            let relu = k.max_f32(dot, zero);
            total = k.add_f32(total, relu);
        }
        k.mul_f32_imm(total, scale)
    };
    if fast {
        let scaled = evaluate(&mut k);
        let tail = k.setp_ge_u32(g, width);
        k.return_if(tail);
        let pad = k.const_f32(-1.);
        let selected = k.selp_f32(pad, scaled, invalid);
        k.assign_f32(value, selected);
    } else {
        k.if_else(
            invalid,
            |k| {
                let pad = k.const_f32(-1.);
                k.assign_f32(value, pad);
            },
            |k| {
                let scaled = evaluate(k);
                k.assign_f32(value, scaled);
            },
        );
    }
    k.if_then(leader, |k| k.st_global_f32(out, value));
    let mut mask = pw("scores", "where", &["valid", "scaled"]);
    mask["const_f64"] = json!(-1.);
    s.math.extend(padded_table("padded_plane", "plane"));
    s.math.extend([gather("table", "padded_plane", "i_rows")]);
    s.math.extend(padded_table("padded_table", "table"));
    s.math.extend([
        constant("length", "add", "positions", 1.),
        constant("n", "floor_div", "length", 4.),
        pw("valid", "cmp_lt", &["ranks", "n"]),
        gather("keys", "padded_table", "token_seq_indices"),
        reshape("key", "keys", &["tokens", "max_groups", "1", "128"]),
        pw("product", "mul", &["iq", "key"]),
    ]);
    let (product, lanes, channels) = if fast {
        s.math.extend([
            reshape(
                "stripes",
                "product",
                &["tokens", "max_groups", "4", "2", "8", "8"],
            ),
            json!({"op":"transpose","input":"stripes","out":"ordered","perm":[0,1,2,4,3,5]}),
        ]);
        ("ordered", "8", 16)
    } else {
        ("product", "16", 8)
    };
    s.math.extend([
        reshape(
            "vectors",
            product,
            &["tokens", "max_groups", "4", lanes, &channels.to_string()],
        ),
        slice("sum0", "vectors", 4, 0, 1),
    ]);
    for d in 1..channels {
        let lane = format!("element{d}");
        s.math.push(slice(&lane, "vectors", 4, d, d + 1));
        s.math.push(pw(
            &format!("sum{d}"),
            "add",
            &[&format!("sum{}", d - 1), &lane],
        ));
    }
    s.math.push(reshape(
        "sums",
        &format!("sum{}", channels - 1),
        &["tokens", "max_groups", "4", lanes],
    ));
    let sums = if fast {
        "sums"
    } else {
        s.math.extend([
            constant("zero_lanes", "scale", "sums", 0.),
            json!({"op":"concat","out":"padded","inputs":["sums","zero_lanes"],"axis":3}),
        ]);
        "padded"
    };
    s.math.extend([
        json!({"op":"reduce","kind":"sum","out":"dots","input":sums,"axis":3}),
        constant("relu", "max", "dots", 0.),
        slice("h0", "relu", 2, 0, 1),
        slice("h1", "relu", 2, 1, 2),
        slice("h2", "relu", 2, 2, 3),
        slice("h3", "relu", 2, 3, 4),
        pw("pair", "add", &["h0", "h1"]),
        pw("triple", "add", &["pair", "h2"]),
        pw("heads", "add", &["triple", "h3"]),
        reshape("total", "heads", &["tokens", "max_groups"]),
        constant("scaled", "scale", "total", f64::from(scale)),
        mask,
    ]);
    if fast {
        s.finish(k, "paged", ["cdiv(max_groups, 16)", "tokens", "1"], 128)
    } else {
        s.finish(k, "paged", ["max_groups", "tokens", "1"], 32)
    }
}

fn rank_row(
    k: &mut KernelBuilder,
    tid: Reg32,
    scores: Reg64,
    row: Reg32,
    width: u32,
    threads: u32,
) -> (Reg32, Reg32) {
    let values = k.declare_shared("values", SmemAlign::B4, "f32", 4, width);
    let indices = k.declare_shared("indices", SmemAlign::B4, "u32", 4, width);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    for tile in 0..width / threads {
        let col = k.add_u32_imm(tid, tile * threads);
        let src = k.global_addr_2d(scores, row, width * 4, col, 4);
        let score = k.ld_global_f32(src);
        let v = k.mad_lo_u32_imm(col, 4, values);
        let i = k.mad_lo_u32_imm(col, 4, indices);
        k.st_shared_f32(v, score);
        k.st_shared_u32(i, col);
    }
    bitonic_sort(k, tid, values, indices, width, threads);
    if threads > 512 {
        let k_const = k.const_u32(512);
        let skip = k.setp_ge_u32(tid, k_const);
        k.return_if(skip);
    }
    (values, indices)
}

pub fn longctx_kernels() -> Vec<Kernel> {
    let mut kernels = vec![tile_4096()];
    for width in [1024, 2048, 4096] {
        kernels.extend([merge(width), gather_ids(width)]);
    }
    kernels
}

fn tile_4096() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_topk_tile_4096");
    let scores = s.buffer(
        &mut k,
        "scores",
        "f32",
        &["tokens", "tiles", "4096"],
        "in",
        Some((-1., 2.0e11)),
    );
    let bases = s.ids(&mut k, "tile_bases", &["tiles", "1"], 31 * 4096 + 1);
    let out = ["tokens", "tiles", "512"];
    let vals = s.buffer(&mut k, "tile_vals", "f32", &out, "out", None);
    let ids = s.buffer(&mut k, "tile_ids", "u32", &out, "out", None);
    s.tokens(&mut k);
    let tiles = s.dim(&mut k, "tiles", 2, 32);
    let tile = k.ctaid_x();
    let token = k.ctaid_y();
    let tid = k.tid_x();
    // A packed score batch can exceed 4 GiB. Combine both CTA offsets in
    // bytes with a wide multiply-add before adding the buffer address.
    let stride = k.mul_lo_u32_imm(tiles, 4096 * 4);
    let start = k.mul_wide_u32_imm(tile, 4096 * 4);
    let offset = k.mad_wide_u32(token, stride, start);
    let scores = k.add_u64(scores, offset);
    let zero = k.const_u32(0);
    let (values, indices) = rank_row(&mut k, tid, scores, zero, 4096, 1024);
    let v = k.mad_lo_u32_imm(tid, 4, values);
    let i = k.mad_lo_u32_imm(tid, 4, indices);
    let value = k.ld_shared_f32(v);
    let local = k.ld_shared_u32(i);
    let base = id_at(&mut k, bases, tile);
    let id = k.add_u32(base, local);
    let row = k.mad_lo_u32(token, tiles, tile);
    let dst = k.global_addr_2d(vals, row, BUDGET * 4, tid, 4);
    k.st_global_f32(dst, value);
    let dst = k.global_addr_2d(ids, row, BUDGET * 4, tid, 4);
    k.st_global_u32(dst, id);
    s.math = vec![
        json!({"op":"top_k","out_values":"tile_vals","out_indices":"local","input":"scores","k":"512","axis":2,"largest":true}),
        pw("tile_ids", "add", &["tile_bases", "local"]),
    ];
    s.finish(k, "hierarchical", ["tiles", "tokens", "1"], 1024)
}

// On equal scores, concatenating sorted runs from ascending, disjoint ID
// ranges makes lower input position equivalent to lower original group ID.
fn merge(width: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(&format!("qsa_topk_merge_{width}"));
    let width_str = width.to_string();
    let input = ["rows", &width_str];
    let vals = s.buffer(
        &mut k,
        "tile_vals",
        "f32",
        &input,
        "in",
        Some((-1., 2.0e11)),
    );
    let out = ["rows", "512"];
    let merged = s.buffer(&mut k, "merged_vals", "f32", &out, "out", None);
    let ranked = s.buffer(&mut k, "ranked", "u32", &out, "out", None);
    s.dim(&mut k, "rows", 1, MAX_TOKENS * 4);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let threads = 1024.min(width / 2);
    let (values, indices) = rank_row(&mut k, tid, vals, row, width, threads);
    let v = k.mad_lo_u32_imm(tid, 4, values);
    let i = k.mad_lo_u32_imm(tid, 4, indices);
    let value = k.ld_shared_f32(v);
    let index = k.ld_shared_u32(i);
    let dst = k.global_addr_2d(merged, row, BUDGET * 4, tid, 4);
    k.st_global_f32(dst, value);
    let dst = k.global_addr_2d(ranked, row, BUDGET * 4, tid, 4);
    k.st_global_u32(dst, index);
    s.math.push(json!({"op":"top_k","out_values":"merged_vals","out_indices":"ranked","input":"tile_vals","k":"512","axis":1,"largest":true}));
    s.finish(k, "hierarchical", ["rows", "1", "1"], threads)
}

// The gather certificate needs a bounded integer input, not a shared-memory
// TopK expression. Materialize the positions at the merge launch boundary.
fn gather_ids(width: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(&format!("qsa_topk_gather_{width}"));
    let ids = s.ids(&mut k, "tile_ids", &["rows", &width.to_string()], 131_072);
    let out = ["rows", "512"];
    let ranked = s.ids(&mut k, "ranked", &out, width);
    let groups = s.buffer(&mut k, "groups", "u32", &out, "out", None);
    s.dim(&mut k, "rows", 1, MAX_TOKENS * 4);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let slot = k.mad_lo_u32_imm(row, BUDGET, tid);
    let index = id_at(&mut k, ranked, slot);
    let src = k.global_addr_2d(ids, row, width * 4, index, 4);
    let id = k.ld_global_u32(src);
    let dst = k.global_addr_1d(groups, slot, 4);
    k.st_global_u32(dst, id);
    s.math.push(json!({"op":"gather","out":"groups","table":"tile_ids","indices":"ranked","axis":1,"batch_dims":1}));
    s.finish(k, "hierarchical", ["rows", "1", "1"], BUDGET)
}

fn select(fixed_width: Option<u32>) -> Kernel {
    let name = match fixed_width {
        Some(width) => format!("qsa_topk_select_{width}"),
        None => "qsa_topk_select".to_owned(),
    };
    let (mut s, mut k) = OpSpec::new(&name);
    // Valid scores are bounded by 4 * 128 * 65536^2 / sqrt(128) < 2e11.
    // -1 strictly loses to a valid zero, including ties at the cutoff.
    let scores = s.buffer(
        &mut k,
        "scores",
        "f32",
        &["tokens", "max_groups"],
        "in",
        Some((-1., 2.0e11)),
    );
    let positions = s.ids(&mut k, "positions", &["tokens", "1"], 4 * MAX_GROUPS);
    let ranks = s.ids(&mut k, "ranks", &["512"], BUDGET);
    let groups = s.buffer(&mut k, "groups", "u32", &["tokens", "512"], "out", None);
    s.tokens(&mut k);
    s.math = vec![
        constant("length", "add", "positions", 1.),
        constant("n", "floor_div", "length", 4.),
        constant("dense", "cmp_lt", "n", 513.),
        pw("valid", "cmp_lt", &["ranks", "n"]),
        masked("prefix", "valid", "ranks"),
        json!({"op":"top_k","out_indices":"ranked","input":"scores","k":"512","axis":1,"largest":true}),
        pw("groups", "where", &["dense", "prefix", "ranked"]),
    ];
    if let Some(width) = fixed_width {
        s.dim(&mut k, "max_groups", width, width);
        let threads = 1024.min(width / 2);
        let row = k.ctaid_x();
        let tid = k.tid_x();
        let ptr = k.global_addr_1d(positions, row, 4);
        let pos = k.ld_global_u32(ptr);
        let len = k.add_u32_imm(pos, 1);
        let n = k.shr_u32_imm(len, 2);
        let dense = k.setp_lt_u32_imm(n, 513);
        k.if_then(dense, |k| {
            let zero = k.const_u32(0);
            let active = k.setp_lt_u32_imm(tid, 512);
            k.if_then(active, |k| {
                for tile in 0..512 / threads.min(512) {
                    let col = k.add_u32_imm(tid, tile * threads);
                    let src = k.global_addr_1d(ranks, col, 4);
                    let rank = k.ld_global_u32(src);
                    let valid = k.setp_lt_u32(rank, n);
                    let id = k.selp_u32(rank, zero, valid);
                    let dst = k.global_addr_2d(groups, row, 2048, col, 4);
                    k.st_global_u32(dst, id);
                }
            });
        });
        k.return_if(dense);
        let (_, indices) = rank_row(&mut k, tid, scores, row, width, threads);
        for tile in 0..512 / threads.min(512) {
            let col = k.add_u32_imm(tid, tile * threads);
            let ptr = k.mad_lo_u32_imm(col, 4, indices);
            let id = k.ld_shared_u32(ptr);
            let dst = k.global_addr_2d(groups, row, 2048, col, 4);
            k.st_global_u32(dst, id);
        }
        return s.finish(k, "parallel", ["tokens", "1", "1"], threads);
    }

    // Other context limits can cap the stride at a non-power of two or above 4096.
    let width = s.dim(&mut k, "max_groups", BUDGET, MAX_GROUPS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let values = k.declare_shared("best_val", SmemAlign::B4, "f32", 4, BUDGET);
    let indices = k.declare_shared("best_idx", SmemAlign::B4, "u32", 4, BUDGET);
    let values = k.smem_base(&values);
    let indices = k.smem_base(&indices);
    let v = k.mad_lo_u32_imm(tid, 4, values);
    let i = k.mad_lo_u32_imm(tid, 4, indices);
    let neg_inf = k.const_f32(f32::NEG_INFINITY);
    let zero = k.const_u32(0);
    k.st_shared_f32(v, neg_inf);
    k.st_shared_u32(i, zero);
    k.bar_sync();
    let p = id_at(&mut k, positions, t);
    let length = k.add_u32_imm(p, 1);
    let n = k.shr_u32_imm(length, 2);
    let dense = k.setp_lt_u32_imm(n, BUDGET + 1);
    k.if_then(dense, |k| {
        let rank = id_at(k, ranks, tid);
        let valid = k.setp_lt_u32(rank, n);
        let id = k.selp_u32(rank, zero, valid);
        let dst = k.global_addr_2d(groups, t, BUDGET * 4, tid, 4);
        k.st_global_u32(dst, id);
    });
    k.return_if(dense);
    let skip = k.setp_ne_u32_imm(tid, 0);
    k.return_if(skip);
    let stride = k.mul_lo_u32_imm(width, 4);
    let start = k.mad_wide_u32(t, stride, scores);
    let budget = k.const_u32(BUDGET);
    // A single writer visits columns in order. Shifting backward preserves
    // older (lower-index) winners whenever a score ties an existing slot.
    let outer = k.const_u32(0);
    k.while_lt_u32_step(outer, width, 1, |k, g| {
        let score = load_f32(k, start, g);
        let inner = k.const_u32(0);
        k.while_lt_u32_step(inner, budget, 1, |k, step| {
            let last = k.const_u32(BUDGET - 1);
            let j = k.sub_u32(last, step);
            let a = k.mad_lo_u32_imm(j, 4, values);
            let b = k.mad_lo_u32_imm(j, 4, indices);
            let prev = k.ld_shared_f32(a);
            let id = k.ld_shared_u32(b);
            let wins = k.setp_gt_f32(score, prev);
            k.if_then(wins, |k| {
                let shift = k.setp_ne_u32_imm(step, 0);
                k.if_then(shift, |k| {
                    let next_a = k.add_u32_imm(a, 4);
                    let next_b = k.add_u32_imm(b, 4);
                    k.st_shared_f32(next_a, prev);
                    k.st_shared_u32(next_b, id);
                });
                k.st_shared_f32(a, score);
                k.st_shared_u32(b, g);
            });
        });
    });
    let rank = k.const_u32(0);
    k.while_lt_u32_step(rank, budget, 1, |k, j| {
        let b = k.mad_lo_u32_imm(j, 4, indices);
        let id = k.ld_shared_u32(b);
        let dst = k.global_addr_2d(groups, t, BUDGET * 4, j, 4);
        k.st_global_u32(dst, id);
    });
    s.finish(k, "ranked", ["tokens", "1", "1"], BUDGET)
}

#[cfg(test)]
mod tests {
    use super::*;

    // CPU bitonic network over local positions. Original IDs participate only
    // in the gather, not in the comparison used to choose winning positions.
    fn bitonic_positions(values: &[f32]) -> Vec<usize> {
        assert!(matches!(values.len(), 1024 | 2048 | 4096));
        let mut order: Vec<_> = (0..values.len()).collect();
        let mut size = 2;
        while size <= order.len() {
            let mut stride = size / 2;
            while stride > 0 {
                for a in 0..order.len() {
                    let b = a ^ stride;
                    if a < b {
                        let (i, j) = (order[a], order[b]);
                        let better = values[i] > values[j] || (values[i] == values[j] && i < j);
                        if better != (a & size == 0) {
                            order.swap(a, b);
                        }
                    }
                }
                stride /= 2;
            }
            size *= 2;
        }
        order.truncate(BUDGET as usize);
        order
    }

    fn check_hierarchy(scores: &[f32]) {
        let mut values = Vec::new();
        let mut ids = Vec::new();
        let (tiles, tail) = scores.as_chunks::<4096>();
        assert!(tail.is_empty());
        for (tile, row) in tiles.iter().enumerate() {
            for i in bitonic_positions(row) {
                values.push(row[i]);
                ids.push(tile * 4096 + i);
            }
        }
        while values.len() > BUDGET as usize {
            // Equal values need not be adjacent across runs. Treat +/-0 as
            // one key, matching PTX setp.eq.f32 rather than f32::total_cmp.
            let mut last = std::collections::BTreeMap::new();
            for (&value, &id) in values.iter().zip(&ids) {
                let key = if value == 0. { 0 } else { value.to_bits() };
                assert!(last.insert(key, id).is_none_or(|prev| prev < id));
            }
            let width = values.len().min(4096);
            let mut merged = Vec::new();
            let mut groups = Vec::new();
            for (row, table) in values.chunks_exact(width).zip(ids.chunks_exact(width)) {
                for index in bitonic_positions(row) {
                    merged.push(row[index]);
                    groups.push(table[index]);
                }
            }
            (values, ids) = (merged, groups);
        }
        let mut expected: Vec<_> = (0..scores.len()).collect();
        expected
            .sort_unstable_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap().then(a.cmp(&b)));
        assert_eq!(ids, expected[..512], "groups={}", scores.len());
        for (&value, &id) in values.iter().zip(&ids) {
            assert_eq!(value.to_bits(), scores[id].to_bits());
        }
    }

    #[test]
    fn qsa_topk_tile_merge_and_gather_match_global_order_on_cutoff_ties() {
        for groups in [8192, 16384, 32768, 65536, 131072] {
            let zeros: Vec<_> = (0..groups)
                .map(|i| if i % 2 == 0 { -0. } else { 0. })
                .collect();
            check_hierarchy(&zeros);
            // An odd multiplier permutes the power-of-two domain. Scatter 383
            // winners and 512 tied runners-up across the tile boundaries.
            let mixed: Vec<_> = (0..groups)
                .map(|i| match (i * 2053 + 17) % groups {
                    0..383 => 2.0e11,
                    383..895 => 1.,
                    p if p % 67 == 0 => -1.,
                    _ => 0.,
                })
                .collect();
            check_hierarchy(&mixed);
            let mut last_tile = vec![-1.; groups];
            last_tile[groups - 4096..].fill(0.);
            check_hierarchy(&last_tile);
        }
    }

    #[test]
    fn gather_tail_masked_adds_only_a_virtual_zero_row() {
        let k = gather_tail();
        let x = &k.spec.params[0];
        let indices = &k.spec.params[1];
        assert_eq!(x["shape"], json!(["max_rows", "2048"]));
        assert_eq!(indices["value_range"]["max"], f64::from(MAX_TOKENS));
        assert!(
            k.spec
                .math
                .contains(&constant("padded_zero", "scale", "padded_first", 0.))
        );
        assert_eq!(k.spec.math[2]["inputs"], json!(["x", "padded_zero"]));
        assert_eq!(k.spec.math[3], gather("tail", "padded", "tail_indices"));
    }

    #[test]
    fn logits_argmax_parallel_keeps_the_reference_contract_and_paired_tree() {
        let reference = crate::basic::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "logits_argmax")
            .unwrap();
        let k = argmax();
        assert_eq!(k.spec.params, reference.spec.params);
        assert_eq!(k.spec.math, reference.spec.math);
        assert_eq!(k.launch.block, [512, 1, 1]);
        assert_eq!(k.launch.grid, reference.launch.grid);
        assert_eq!(k.ptx.matches("ld.global.v4.b32").count(), 1);
        assert_eq!(k.ptx.matches("st.global.v4.f32").count(), 2);
        assert_eq!(k.ptx.matches("ld.global.b16").count(), 1);
        let distances: Vec<_> = k
            .ptx
            .lines()
            .filter(|line| line.contains("shfl.sync.bfly.b32"))
            .map(|line| line.split(", ").nth(2).unwrap().parse::<u32>().unwrap())
            .collect();
        assert_eq!(
            distances,
            [16, 16, 8, 8, 4, 4, 2, 2, 1, 1, 8, 8, 4, 4, 2, 2, 1, 1]
        );
        assert_eq!(k.ptx.matches("min.u32").count(), 9);
    }

    #[test]
    fn moe_route_ranks_probabilities_before_renormalization_and_rounding() {
        let k = route();
        assert_eq!(k.launch.block, [128, 1, 1]);
        assert_eq!(k.ptx.matches("bar.sync 0;").count(), 37);
        assert_eq!(k.ptx.matches("ex2.approx.f32").count(), 10);
        assert_eq!(k.ptx.matches("rcp.rn.f32").count(), 1);
        assert_eq!(k.ptx.matches("setp.gt.f32").count(), 36);
        assert_eq!(k.ptx.matches("div.rn.f32").count(), 1);
        let ranked = k
            .spec
            .math
            .iter()
            .find(|node| node["op"] == "top_k")
            .unwrap();
        assert_eq!(ranked["input"], "prob");
        assert_eq!(ranked["out_indices"], "experts");
        assert_eq!(ranked["k"], "8");
        assert_eq!(
            k.spec.math.last().unwrap(),
            &pw("weights", "cast_bf16", &["normalized"])
        );
    }

    #[test]
    fn qsa_index_score_fast_shares_a_warp_between_four_groups() {
        let baseline = score(false);
        let fast = score(true);
        assert_eq!(fast.spec.params, baseline.spec.params);
        assert_eq!(fast.spec.dims, baseline.spec.dims);
        // Only the grouping of the 128-channel reduction changes.
        let outside_dot = |k: &Kernel| {
            let math = &k.spec.math;
            let start = math
                .iter()
                .position(|node| node["out"] == "product")
                .unwrap();
            let end = math.iter().position(|node| node["out"] == "relu").unwrap();
            [&math[..=start], &math[end..]].concat()
        };
        assert_eq!(outside_dot(&fast), outside_dot(&baseline));
        assert_eq!(fast.launch.grid, ["cdiv(max_groups, 16)", "tokens", "1"]);
        assert_eq!(fast.launch.block, [128, 1, 1]);
        assert!(!fast.ptx.contains("bar.sync"));
        assert!(!fast.ptx.contains(".shared"));
        assert_eq!(fast.ptx.matches("ld.global.v4.b32").count(), 10);
        assert_eq!(fast.ptx.matches("fma.rn.f32").count(), 64);
        let distances: Vec<_> = fast
            .ptx
            .lines()
            .filter(|line| line.contains("shfl.sync.bfly.b32"))
            .map(|line| line.split(", ").nth(2).unwrap())
            .collect();
        assert_eq!(distances, ["4", "2", "1"].repeat(4));
    }

    #[test]
    fn qsa_index_score_fast_matches_dense_dots_and_partial_group_masks() {
        // Signed BF16 values with varying exponents exercise FP32 reassociation.
        let sample = |i: usize| {
            let x = (i as u32).wrapping_mul(2_654_435_761);
            (x as i32 >> 24) as f32 * 2f32.powi(-7 - ((x >> 8) & 7) as i32)
        };
        let mut error = 0f32;
        for width in (512usize..528).chain([1024]) {
            // The mask uses the supplied ranks, not the output coordinates.
            let ranks: Vec<_> = (0..width).map(|g| (g + 7) % width).collect();
            let rows: Vec<_> = (0..2 * width).map(|i| (i * 19 + 3) % 2649).collect();
            for (seq, pos, pages_m1) in [
                (1, 0, 0),
                (0, 31, 0),
                (1, 2050, 1),
                (0, 4095, 1),
                (2, 4095, 1),
            ] {
                let limit = 2640 * pages_m1 + 8;
                let n = (pos + 1) / 4;
                let query: [[f32; 128]; 4] = std::array::from_fn(|h| {
                    std::array::from_fn(|d| sample(512 * pos + 128 * h + d))
                });
                let key = |row: usize, d: usize| sample(128 * row + d + 47);
                let mut scores = vec![f32::NAN; width];
                for tile in 0..width.div_ceil(16) {
                    for warp in 0..4 {
                        let first = 16 * tile + 4 * warp;
                        let mut totals = [0f32; 4];
                        for head in query {
                            let mut lanes = [0f32; 32];
                            for (lane, dot) in lanes.iter_mut().enumerate() {
                                let g = (first + lane / 8).min(width - 1);
                                if ranks[g] >= n || seq >= 2 {
                                    continue;
                                }
                                let row = rows[seq * width + g];
                                if row < limit {
                                    for stripe in [0, 64] {
                                        for j in 0..8 {
                                            let d = stripe + 8 * (lane % 8) + j;
                                            *dot = head[d].mul_add(key(row, d), *dot);
                                        }
                                    }
                                }
                            }
                            for distance in [4, 2, 1] {
                                let prev = lanes;
                                for (i, dot) in lanes.iter_mut().enumerate() {
                                    *dot += prev[i ^ distance];
                                }
                            }
                            for (group, total) in totals.iter_mut().enumerate() {
                                *total += lanes[group * 8].max(0.);
                            }
                        }
                        for (group, total) in totals.into_iter().enumerate() {
                            let g = first + group;
                            if g < width {
                                assert!(scores[g].is_nan());
                                scores[g] = if ranks[g] < n {
                                    total * 128_f32.sqrt().recip()
                                } else {
                                    -1.
                                };
                            }
                        }
                    }
                }
                for (g, score) in scores.into_iter().enumerate() {
                    assert!(score.is_finite());
                    if ranks[g] >= n {
                        assert_eq!(score, -1.);
                    } else if let Some(&row) = rows.get(seq * width + g).filter(|&&r| r < limit) {
                        let expected = query
                            .iter()
                            .map(|head| {
                                head.iter()
                                    .enumerate()
                                    .map(|(d, q)| q * key(row, d))
                                    .sum::<f32>()
                                    .max(0.)
                            })
                            .sum::<f32>()
                            * 128_f32.sqrt().recip();
                        error = error.max((score - expected).abs());
                    } else {
                        assert_eq!(score, 0.);
                    }
                }
            }
        }
        assert!(error < 1e-6, "max_abs={error:.9e}");
        println!("QSA score parity: max_abs={error:.9e}");
    }

    #[test]
    fn qsa_index_score_and_select_share_the_masked_workspace() {
        let producer = score(false);
        let consumer = select(None);
        assert_eq!(producer.ptx.matches("ld.global.v4.b32").count(), 5);
        assert_eq!(producer.ptx.matches("fma.rn.f32").count(), 32);
        assert_eq!(producer.ptx.matches("shfl.sync.bfly.b32").count(), 20);
        for (name, dim) in &consumer.spec.dims {
            assert_eq!(producer.spec.dims[name], *dim);
        }
        let out = producer
            .spec
            .params
            .iter()
            .find(|p| p["name"] == "scores")
            .unwrap();
        let input = &consumer.spec.params[0];
        for key in ["name", "dtype", "shape"] {
            assert_eq!(out[key], input[key]);
        }
        assert_eq!(producer.spec.math.last().unwrap()["const_f64"], -1.);
        assert_eq!(
            consumer.spec.math.last().unwrap(),
            &pw("groups", "where", &["dense", "prefix", "ranked"])
        );
        assert!(
            consumer
                .spec
                .math
                .contains(&masked("prefix", "valid", "ranks"))
        );
        assert_eq!(consumer.launch.block, [BUDGET, 1, 1]);
        assert_eq!(consumer.ptx.matches("setp.gt.f32").count(), 1);
        for width in [512u32, 1024, 2048, 4096] {
            let parallel = select(Some(width));
            assert_eq!(parallel.spec.params, consumer.spec.params);
            assert_eq!(parallel.spec.math, consumer.spec.math);
            assert_eq!(parallel.spec.dims["max_groups"], json!({"eq":width}));
            assert_eq!(parallel.launch.block, [(width / 2).min(1024), 1, 1]);
            let stages = width.ilog2() * (width.ilog2() + 1) / 2;
            assert_eq!(
                parallel.ptx.matches("bar.sync 0;").count(),
                (stages + 1) as usize
            );
        }
    }
}
