use crate::common::*;
use crate::qsa::INDEX_ROWS;
use serde_json::json;

const MAX_GROUPS: u32 = 262_144;
const BUDGET: u32 = 512;

pub fn kernels() -> Vec<Kernel> {
    vec![gather_tail(), argmax(), route(), score(), select()]
}

// Row MAX_TOKENS is a virtual zero row, not an allocation or a readable address.
fn gather_tail() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gather_tail_masked");
    let x = s.bf16(&mut k, "x", &["32768", "2048"], "in");
    let indices = s.ids(&mut k, "tail_indices", &["seqs"], MAX_TOKENS + 1);
    let tail = s.bf16(&mut k, "tail", &["seqs", "2048"], "out");
    s.dim(&mut k, "seqs", 1, MAX_TOKENS);
    let seq = k.ctaid_x();
    let tid = k.tid_x();
    let index = id_at(&mut k, indices, seq);
    let valid = k.setp_lt_u32_imm(index, MAX_TOKENS);
    let values = std::array::from_fn(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(x, index, 4096, tid, 16);
        for (dst, v) in values.into_iter().zip(load8(k, src, 0)) {
            k.assign_f32(dst, v);
        }
    });
    let dst = k.global_addr_2d(tail, seq, 4096, tid, 16);
    store8(&mut k, dst, 0, values);
    s.math = vec![
        slice("first", "x", 0, 0, 1),
        constant("zero", "scale", "first", 0.),
        json!({"op":"concat","out":"padded","inputs":["x","zero"],"axis":0}),
        gather("tail", "padded", "tail_indices"),
    ];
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

// The gap and exponential are nonnegative. Keep this bound on the complete
// range-reduced product so its scale stays inside the expert reduction.
fn shifted_exp(k: &mut KernelBuilder, x: RegF32, maximum: RegF32) -> RegF32 {
    let gap = k.sub_f32(maximum, x);
    let zero = k.const_f32(0.);
    let nonnegative = k.max_f32(gap, zero);
    let (frac, scale) = exp_neg_parts(k, nonnegative);
    let term = k.mul_f32(frac, scale);
    k.max_f32(term, zero)
}

fn route() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_route");
    let scores = s.bf16(&mut k, "scores", &["tokens", "256"], "in");
    let experts = s.buffer(&mut k, "experts", "u32", &["tokens", "8"], "out", None);
    let weights = s.bf16(&mut k, "weights", &["tokens", "8"], "out");
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let skip = k.setp_ne_u32_imm(tid, 0);
    k.return_if(skip);
    let row = k.global_addr_1d(scores, t, 512);
    let count = k.const_u32(256);
    let maximum = k.ld_global_bf16_as_f32(row);
    let iv = k.const_u32(1);
    k.while_lt_u32_step(iv, count, 1, |k, expert| {
        let x = load(k, row, expert);
        let next = k.max_f32(maximum, x);
        k.assign_f32(maximum, next);
    });
    let total = k.const_f32(0.);
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, count, 1, |k, expert| {
        let x = load(k, row, expert);
        let term = shifted_exp(k, x, maximum);
        k.add_f32_into(total, total, term);
    });
    // At least one term is exactly exp(0) = 1, even when others underflow.
    let one = k.const_f32(1.);
    let denom = k.max_f32(total, one);
    let inv = k.rcp_rn_f32(denom);
    let slots: [_; 8] = std::array::from_fn(|_| (k.const_f32(f32::NEG_INFINITY), k.const_u32(0)));
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, count, 1, |k, expert| {
        let x = load(k, row, expert);
        let term = shifted_exp(k, x, maximum);
        let prob = k.mul_f32(term, inv);
        // Compare with the old list, then shift in descending rank order.
        let wins = slots.map(|(v, _)| k.setp_gt_f32(prob, v));
        for j in (0..8).rev() {
            let (v, id) = slots[j];
            let mut next = k.selp_f32(prob, v, wins[j]);
            k.selp_u32_into(id, expert, id, wins[j]);
            if j > 0 {
                let (prev, prev_id) = slots[j - 1];
                next = k.selp_f32(prev, next, wins[j - 1]);
                k.selp_u32_into(id, prev_id, id, wins[j - 1]);
            }
            k.assign_f32(v, next);
        }
    });
    let zero = k.const_f32(0.);
    let slots = slots.map(|(v, id)| (k.max_f32(v, zero), id));
    let mut sum = slots[0].0;
    for &(v, _) in &slots[1..] {
        sum = k.add_f32(sum, v);
    }
    // The best probability alone is >= 1/256 in real arithmetic. The
    // weaker floor leaves rounding margin and proves division is safe.
    let floor = k.const_f32(1. / 512.);
    let sum = k.max_f32(sum, floor);
    let out_ids = k.global_addr_1d(experts, t, 32);
    let out_weights = k.global_addr_1d(weights, t, 16);
    for (j, (v, id)) in slots.into_iter().enumerate() {
        let weight = k.div_rn_f32(v, sum);
        let dest = k.add_u64_imm(out_ids, j as u64 * 4);
        k.st_global_u32(dest, id);
        let dest = k.add_u64_imm(out_weights, j as u64 * 2);
        k.st_global_f32_as_bf16(dest, weight);
    }
    s.math = vec![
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
    s.reference(k, "tokens")
}

// Sixteen lanes each load eight contiguous BF16 elements. The other lanes
// contribute zero and rejoin before the full-warp reduction for each head.
fn score() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_index_score");
    let iq = s.bf16(&mut k, "iq", &["tokens", "1", "4", "128"], "in");
    let positions = s.ids(&mut k, "positions", &["tokens", "1"], 4 * MAX_GROUPS);
    let seqs = s.ids(&mut k, "token_seq_indices", &["tokens"], SLOT_COUNT);
    let rows = s.ids(&mut k, "i_rows", &["32", "max_groups"], INDEX_ROWS);
    let plane = s.bf16(&mut k, "plane", &[&INDEX_ROWS.to_string(), "128"], "in");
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
    let g = k.ctaid_x();
    let t = k.ctaid_y();
    let lane = k.laneid();
    let p = id_at(&mut k, positions, t);
    let length = k.add_u32_imm(p, 1);
    let n = k.shr_u32_imm(length, 2);
    let rank = id_at(&mut k, ranks, g);
    let stride = k.mul_lo_u32_imm(width, 4);
    let start = k.mad_wide_u32(t, stride, scores);
    let out = k.global_addr_1d(start, g, 4);
    let leader = k.setp_eq_u32_imm(lane, 0);
    let invalid = k.setp_ge_u32(rank, n);
    let value = k.const_f32(0.);
    let scale = 128_f32.sqrt().recip();
    k.if_else(
        invalid,
        |k| {
            let pad = k.const_f32(-1.);
            k.assign_f32(value, pad);
        },
        |k| {
            let seq = id_at(k, seqs, t);
            let sequence_rows = k.mad_wide_u32(seq, stride, rows);
            let row = id_at(k, sequence_rows, g);
            let first = k.setp_lt_u32_imm(lane, 16);
            let dots: [_; 4] = std::array::from_fn(|_| k.const_f32(0.));
            let zero = k.const_f32(0.);
            k.if_then(first, |k| {
                let key = k.global_addr_2d(plane, row, 256, lane, 16);
                let query = k.global_addr_2d(iq, t, 1024, lane, 16);
                let xs = load8(k, key, 0);
                for (h, acc) in dots.into_iter().enumerate() {
                    let qs = load8(k, query, h as i32 * 256);
                    let mut dot = zero;
                    for (q, x) in qs.into_iter().zip(xs) {
                        dot = k.fma_f32(q, x, dot);
                    }
                    k.assign_f32(acc, dot);
                }
            });
            let mut total = zero;
            for acc in dots {
                let dot = k.warp_reduce_sum_f32(acc);
                let relu = k.max_f32(dot, zero);
                total = k.add_f32(total, relu);
            }
            let scaled = k.mul_f32_imm(total, scale);
            k.assign_f32(value, scaled);
        },
    );
    k.if_then(leader, |k| k.st_global_f32(out, value));
    let mut mask = pw("scores", "where", &["valid", "scaled"]);
    mask["const_f64"] = json!(-1.);
    s.math = vec![
        constant("length", "add", "positions", 1.),
        constant("n", "floor_div", "length", 4.),
        pw("valid", "cmp_lt", &["ranks", "n"]),
        gather("table", "plane", "i_rows"),
        gather("keys", "table", "token_seq_indices"),
        reshape("key", "keys", &["tokens", "max_groups", "1", "128"]),
        pw("product", "mul", &["iq", "key"]),
        reshape(
            "vectors",
            "product",
            &["tokens", "max_groups", "4", "16", "8"],
        ),
        slice("sum0", "vectors", 4, 0, 1),
    ];
    for d in 1..8 {
        let lane = format!("element{d}");
        s.math.push(slice(&lane, "vectors", 4, d, d + 1));
        s.math.push(pw(
            &format!("sum{d}"),
            "add",
            &[&format!("sum{}", d - 1), &lane],
        ));
    }
    s.math.extend([
        reshape("sums", "sum7", &["tokens", "max_groups", "4", "16"]),
        constant("zero_lanes", "scale", "sums", 0.),
        json!({"op":"concat","out":"padded","inputs":["sums","zero_lanes"],"axis":3}),
        json!({"op":"reduce","kind":"sum","out":"dots","input":"padded","axis":3}),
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
    s.finish(k, "paged", ["max_groups", "tokens", "1"], 32)
}

fn select() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_topk_select");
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
    s.math = vec![
        constant("length", "add", "positions", 1.),
        constant("n", "floor_div", "length", 4.),
        constant("dense", "cmp_lt", "n", 513.),
        pw("valid", "cmp_lt", &["ranks", "n"]),
        masked("prefix", "valid", "ranks"),
        json!({"op":"top_k","out_indices":"ranked","input":"scores","k":"512","axis":1,"largest":true}),
        pw("groups", "where", &["dense", "prefix", "ranked"]),
    ];
    s.finish(k, "ranked", ["tokens", "1", "1"], BUDGET)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gather_tail_masked_adds_only_a_virtual_zero_row() {
        let k = gather_tail();
        let x = &k.spec.params[0];
        let indices = &k.spec.params[1];
        assert_eq!(x["shape"], json!(["32768", "2048"]));
        assert_eq!(indices["value_range"]["max"], f64::from(MAX_TOKENS));
        assert!(
            k.spec
                .math
                .contains(&constant("zero", "scale", "first", 0.))
        );
        assert_eq!(k.spec.math[2]["inputs"], json!(["x", "zero"]));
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
        for opcode in [
            "fma.rm.f32",
            "shl.b32",
            "ex2.approx.ftz.f32",
            "0fbfb8aa3b",
            "0fb2a57060",
        ] {
            assert_eq!(k.ptx.matches(opcode).count(), 2, "{opcode}");
        }
        assert_eq!(k.ptx.matches("rcp.rn.f32").count(), 1);
        assert_eq!(k.ptx.matches("setp.gt.f32").count(), 8);
        assert_eq!(k.ptx.matches("div.rn.f32").count(), 8);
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
    fn qsa_index_score_and_select_share_the_masked_workspace() {
        let producer = score();
        let consumer = select();
        assert_eq!(producer.ptx.matches("ld.global.v4.b32").count(), 5);
        assert_eq!(producer.ptx.matches("fma.rn.f32").count(), 32);
        assert_eq!(producer.ptx.matches("shfl.sync.bfly.b32").count(), 20);
        assert_eq!(producer.spec.dims, consumer.spec.dims);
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
    }
}
