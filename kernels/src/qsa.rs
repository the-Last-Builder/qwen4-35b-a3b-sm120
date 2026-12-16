use crate::common::*;
use serde_json::json;
use verikernel_dsl::{MmaAcc, MmaLaneCoords};

#[cfg(test)]
mod tests;

// Q + gate, K, V, and index QK share one row, including indexed prefill.
const PROJECTION_BYTES: u32 = 9856 * 2;
const KV_ROWS: StridedRows = StridedRows::paged(1024, 64);
const KV_GROUPS: StridedRows = StridedRows::paged(4096, 8);
pub(super) const INDEX_ROWS: StridedRows = StridedRows::paged(256, 8);
const TAIL_ROWS: StridedRows = StridedRows::per_seq(512, 1);

pub fn kernels() -> Vec<Kernel> {
    vec![
        attention(false),
        pack(),
        attention(true),
        reduce_gate(),
        gate(false),
        gate(true),
        rope_trig_eval(),
        rope(Head::Query),
        rope(Head::Key),
        rope(Head::IndexQuery),
        rope(Head::IndexKey),
        kv_scatter(),
        ik_scatter(),
        score_gather(None),
        score_gather(Some(512)),
        score_gather(Some(1024)),
        score_gather(Some(2048)),
        score_gather(Some(4096)),
        index_decode(),
        index_prefill(),
        index_commit(),
    ]
}

// A virtual page is four tokens of one plane. K and V point at their own
// offsets within the same layer, so the sparse table is shared between them.
fn attention(split: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if split {
        "qsa_attention_split"
    } else {
        "qsa_attention"
    });
    let batch = if split { "16*tokens" } else { "tokens" };
    let shape = [batch, "16", "1", "256"];
    let groups = KV_GROUPS.shape();
    let kv = [groups.as_str(), "4", "2", "256"];
    let q = s.bf16(&mut k, "q", &shape, "in");
    let key = s.bf16(&mut k, "k", &kv, "in");
    let value = s.bf16(&mut k, "v", &kv, "in");
    let table = s.ids(
        &mut k,
        "selected",
        &[batch, if split { "33" } else { "513" }],
        KV_GROUPS.max(),
    );
    let lens = s.buffer(
        &mut k,
        "kv_lens",
        "u32",
        &[batch],
        "in",
        Some((1., if split { 132. } else { 2051. })),
    );
    let out = s.buffer(&mut k, "out", "f32", &shape, "out", None);
    let lse = split.then(|| s.buffer(&mut k, "lse", "f32", &[batch, "16", "1"], "out", None));
    if split {
        s.dim(&mut k, "tokens", 1, MAX_SEQ_SLOTS);
    } else {
        s.tokens(&mut k);
    }
    let bound = KV_GROUPS.bind(&mut s, &mut k);
    let last_page = k.sub_s32_imm(bound, 1);
    s.math.push(json!({"op":"attention","out":"out","q":"q","k":"k","v":"v","scale":0.0625,"causal":false,"page_table":"selected","kv_lens":"kv_lens"}));
    let Some(lse) = lse else {
        prefill_attention(&mut k, q, [key, value], table, lens, out, last_page);
        return s.finish(k, "paged", ["2", "tokens", "1"], 128);
    };
    let kv_head = k.ctaid_x();
    let token = k.ctaid_y();
    let rank = k.ctaid_z();
    let t = k.mad_lo_u32_imm(token, 16, rank);
    let warp = k.warpid();
    let lane = k.laneid();
    let head = k.mad_lo_u32_imm(kv_head, 8, warp);
    let row = k.mad_lo_u32_imm(t, 16, head);
    let keys = id_at(&mut k, lens, t);
    let query = k.global_addr_2d(q, row, 512, lane, 16);
    let qs = load8(&mut k, query, 0);
    let base = k.mad_lo_u32_imm(kv_head, 32, lane);
    let m = k.const_f32(-1.0e30);
    let l = k.const_f32(0.);
    let acc = qs.map(|_| k.const_f32(0.));
    // Warps 0..4 fetch K, 4..8 fetch V. Each writes four 32-word
    // stripes so all eight query warps can read the same tile bank-wise.
    let tiles = k.declare_shared("tiles", SmemAlign::B4, "u32", 4, 1024);
    let tiles = k.smem_base(&tiles);
    let dst = k.mad_lo_u32_imm(warp, 128, lane);
    let dst = k.mad_lo_u32_imm(dst, 4, tiles);
    let src = k.mad_lo_u32_imm(lane, 4, tiles);
    let slot = k.and_b32_imm(warp, 3);
    let is_key = k.setp_lt_u32_imm(warp, 4);
    let last = k.sub_s32_imm(keys, 1);
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, keys, 4, |k, j| {
        let group = k.shr_u32_imm(j, 2);
        let entry = k.mad_lo_u32_imm(t, 33, group);
        let page = id_at(k, table, entry);
        let page = k.min_u32(page, last_page);
        let rank = k.add_u32(j, slot);
        // Keep producers active on tails, but never read an unfilled row.
        let bounded = k.min_u32(rank, last);
        let offset = k.and_b32_imm(bounded, 3);
        let id = k.mad_lo_u32_imm(page, 4, offset);
        let stage = |k: &mut KernelBuilder, ptr| {
            let p = k.global_addr_2d(ptr, id, 1024, base, 16);
            for (i, pair) in k.ld_global_v4_b32(p, 0).into_iter().enumerate() {
                let a = k.add_u32_imm(dst, i as u32 * 128);
                k.st_shared_u32(a, pair);
            }
        };
        k.if_else(is_key, |k| stage(k, key), |k| stage(k, value));
        k.bar_sync();
        for pos in 0..4 {
            let rank = k.add_u32_imm(j, pos);
            let valid = k.setp_lt_u32(rank, keys);
            k.if_then(valid, |k| {
                let mut read = |plane| {
                    let pairs: [_; 4] = std::array::from_fn(|i| {
                        let a = k.add_u32_imm(src, plane + pos * 512 + i as u32 * 128);
                        let pair = k.ld_shared_u32(a);
                        let (lo, hi) = k.unpack_bf16x2_to_f32(pair);
                        [lo, hi]
                    });
                    std::array::from_fn::<_, 8, _>(|i| pairs[i / 2][i % 2])
                };
                let ks = read(0);
                let vs = read(2048);
                let mut dot = k.const_f32(0.);
                for (q, x) in qs.into_iter().zip(ks) {
                    dot = k.fma_f32(q, x, dot);
                }
                let sum = k.warp_reduce_sum_f32(dot);
                let score = k.mul_f32_imm(sum, std::f32::consts::LOG2_E / 16.);
                let next = k.max_f32(m, score);
                let rescale = k.sub_f32(m, next);
                let alpha = k.ex2_approx_f32(rescale);
                let shift = k.sub_f32(score, next);
                let prob = k.ex2_approx_f32(shift);
                k.fma_f32_into(l, l, alpha, prob);
                for (v, a) in vs.into_iter().zip(acc) {
                    let term = k.mul_f32(prob, v);
                    k.fma_f32_into(a, a, alpha, term);
                }
                k.assign_f32(m, next);
            });
        }
        k.bar_sync();
    });
    let dst = k.global_addr_2d(out, row, 1024, lane, 32);
    for half in 0..2 {
        let y = std::array::from_fn(|i| k.div_rn_f32(acc[4 * half + i], l));
        k.st_global_v4_f32(dst, 16 * half as i32, y);
    }
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let log = k.lg2_approx_f32(l);
        let log_sum = k.add_f32(m, log);
        let result = k.mul_f32_imm(log_sum, std::f32::consts::LN_2);
        store_f32(k, lse, row, result);
    });
    s.math[0]["out_lse"] = json!("lse");
    s.finish(k, "paged", ["2", "tokens", "16"], 256)
}

// Every warp evaluates the same eight query heads, but owns a disjoint
// 64-channel stripe of the result. The upper eight MMA rows duplicate Q.
fn prefill_attention(
    k: &mut KernelBuilder,
    q: Reg64,
    kv: [Reg64; 2],
    table: Reg64,
    lens: Reg64,
    out: Reg64,
    last_page: Reg32,
) {
    const PITCH: u32 = 512 + 16;
    const PLANE: u32 = 16 * PITCH;
    // Four resident CTAs fit at this register budget. On CUDA 13.0 it
    // also keeps three independent K fragments in flight without spills.
    k.maxnreg(128);
    let kv_head = k.ctaid_x();
    let token = k.ctaid_y();
    let warp = k.warpid();
    let lane = k.laneid();
    let MmaLaneCoords { gid, tid4 } = MmaLaneCoords::from_lane(k, lane);
    let head = k.mad_lo_u32_imm(kv_head, 8, gid);
    let row = k.mad_lo_u32_imm(token, 16, head);
    let keys = id_at(k, lens, token);
    let last = k.sub_s32_imm(keys, 1);
    let query = k.global_addr_2d(q, row, 512, tid4, 4);
    let qs: [_; 16] = std::array::from_fn(|step| {
        let [lo, hi] = [0, 16].map(|half| {
            let ptr = k.add_u64_imm(query, 32 * step as u64 + half);
            k.ld_global_u32(ptr)
        });
        [lo, lo, hi, hi]
    });
    // A 16-byte pad rotates the eight row addresses of each ldmatrix
    // through disjoint four-bank groups. Copies touch only the 512 data bytes.
    let tile = k.declare_shared("tile", SmemAlign::B16, "b8", 1, 2 * PLANE);
    let tile = k.smem_base(&tile);
    let dst = k.mad_lo_u32_imm(warp, PITCH, tile);
    let dst = k.mad_lo_u32_imm(lane, 16, dst);
    // Only the page index and physical row change between tiles.
    let pages = k.global_addr_1d(table, token, 513 * 4);
    let base = k.mad_lo_u32_imm(kv_head, 32, lane);
    let kv = kv.map(|ptr| k.global_addr_1d(ptr, base, 16));
    let bytes = k.const_u32(16);
    let row16 = k.and_b32_imm(lane, 15);
    let row8 = k.and_b32_imm(lane, 7);
    let half = k.shr_u32_imm(row16, 3);
    let ks = k.mad_lo_u32_imm(row8, PITCH, tile);
    let ks = k.mad_lo_u32_imm(half, 16, ks);
    let vs = k.mad_lo_u32_imm(row16, PITCH, tile);
    let vs = k.mad_lo_u32_imm(warp, 128, vs);
    let pair = k.mul_lo_u32_imm(tid4, 2);
    let mask = k.const_f32(-1.0e30);
    let m = k.const_f32(-1.0e30);
    let l = k.const_f32(0.);
    let mut acc: [_; 8] = std::array::from_fn(|_| MmaAcc::zero(k));
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, keys, 16, |k, j| {
        let first = k.add_u32(j, warp);
        for group in 0..4 {
            // Clamp before looking up the page, including whole missing
            // groups on the final tile. The score mask excludes duplicates.
            let rank = k.add_u32_imm(first, 4 * group);
            let rank = k.min_u32(rank, last);
            let index = k.shr_u32_imm(rank, 2);
            let page = id_at(k, pages, index);
            let page = k.min_u32(page, last_page);
            let offset = k.and_b32_imm(rank, 3);
            let id = k.mad_lo_u32_imm(page, 4, offset);
            for (plane, src) in kv.into_iter().enumerate() {
                let ptr = k.global_addr_1d(src, id, 1024);
                let addr = k.add_u32_imm(dst, 4 * group * PITCH + plane as u32 * PLANE);
                k.cp_async_16b_zfill(addr, ptr, bytes);
            }
        }
        k.cp_async_commit_group();
        k.cp_async_wait_group(0);
        k.bar_sync();

        let mut dots = [MmaAcc::zero(k), MmaAcc::zero(k)];
        for (step, a) in qs.into_iter().enumerate() {
            for (half, dot) in dots.iter_mut().enumerate() {
                let ptr = k.add_u32_imm(ks, half as u32 * 8 * PITCH + step as u32 * 32);
                let b = k.ldmatrix_x2_b16(ptr);
                dot.mma_bf16(k, a, b);
            }
        }
        let from = k.add_u32(j, pair);
        let scores: [_; 4] = std::array::from_fn(|i| {
            let dot = dots[i / 2].regs()[i % 2];
            let score = k.mul_f32_imm(dot, std::f32::consts::LOG2_E / 16.);
            let rank = k.add_u32_imm(from, (8 * (i / 2) + i % 2) as u32);
            let valid = k.setp_lt_u32(rank, keys);
            k.selp_f32(score, mask, valid)
        });
        // Within each quad, t4 owns positions 2*t4 + {0,1,8,9}.
        let lo = k.max_f32(scores[0], scores[1]);
        let hi = k.max_f32(scores[2], scores[3]);
        let mut maximum = k.max_f32(lo, hi);
        for distance in [2, 1] {
            let peer = k.shfl_bfly_f32(maximum, distance);
            maximum = k.max_f32(maximum, peer);
        }
        let next = k.max_f32(m, maximum);
        let gap = k.sub_f32(m, next);
        let alpha = k.ex2_approx_ftz_f32(gap);
        let p = scores.map(|s| {
            let gap = k.sub_f32(s, next);
            k.ex2_approx_ftz_f32(gap)
        });
        let lo = k.add_f32(p[0], p[1]);
        let hi = k.add_f32(p[2], p[3]);
        let mut mass = k.add_f32(lo, hi);
        for distance in [2, 1] {
            let peer = k.shfl_bfly_f32(mass, distance);
            mass = k.add_f32(mass, peer);
        }
        k.fma_f32_into(l, l, alpha, mass);
        let lo = k.cvt_rn_bf16x2_f32(p[1], p[0]);
        let hi = k.cvt_rn_bf16x2_f32(p[3], p[2]);
        for (i, tile) in acc.iter_mut().enumerate() {
            let ptr = k.add_u32_imm(vs, PLANE + i as u32 * 16);
            let b = k.ldmatrix_x2_trans_b16(ptr);
            // MMA rows 8..16 are independent, never read by the epilogue.
            // Only rescale the two live FP32 accumulators per lane.
            for &x in &tile.regs()[..2] {
                k.mul_f32_into(x, x, alpha);
            }
            tile.mma_bf16(k, [lo, lo, hi, hi], b);
        }
        k.assign_f32(m, next);
        k.bar_sync();
    });
    let col = k.mad_lo_u32_imm(warp, 64, pair);
    let dst = k.global_addr_2d(out, row, 1024, col, 4);
    for (i, tile) in acc.iter().enumerate() {
        for (offset, &x) in tile.regs()[..2].iter().enumerate() {
            let addr = k.add_u64_imm(dst, (i * 32 + offset * 4) as u64);
            let y = k.div_rn_f32(x, l);
            k.st_global_f32(addr, y);
        }
    }
}

// Each split is an independent, nonempty paged attention batch entry. Materialize
// its Q row and gather its virtual page list with one CTA per (token, split).
fn pack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_attention_pack");
    let q = s.bf16(&mut k, "q", &["tokens", "1", "4096"], "in");
    let selected = s.ids(&mut k, "selected", &["tokens", "513"], KV_GROUPS.max());
    let indices = s.ids(&mut k, "indices", &["tokens", "16", "33"], 513);
    let queries = s.bf16(&mut k, "queries", &["tokens", "16", "4096"], "out");
    let pages = s.buffer(&mut k, "pages", "u32", &["tokens", "16", "33"], "out", None);
    s.dim(&mut k, "tokens", 1, MAX_SEQ_SLOTS);
    let row = k.ctaid_x();
    let t = k.shr_u32_imm(row, 4);
    let d = k.tid_x();
    let src = k.global_addr_2d(q, t, 8192, d, 16);
    let dst = k.global_addr_2d(queries, row, 8192, d, 16);
    let v = k.ld_global_v4_b32(src, 0);
    k.st_global_v4_b32(dst, 0, v);
    let valid = k.setp_lt_u32_imm(d, 33);
    k.if_then(valid, |k| {
        let i = k.mad_lo_u32_imm(row, 33, d);
        let rank = id_at(k, indices, i);
        let src = k.mad_lo_u32_imm(t, 513, rank);
        let page = id_at(k, selected, src);
        let dst = k.global_addr_1d(pages, i, 4);
        k.st_global_u32(dst, page);
    });
    s.math = vec![
        json!({"op":"concat","out":"queries","inputs":vec!["q";16],"axis":1}),
        json!({"op":"gather","out":"pages","table":"selected","indices":"indices","axis":1,"batch_dims":1}),
    ];
    s.finish(k, "decode", ["16*tokens", "1", "1"], 512)
}

// The split producer returns normalized vectors and natural-log partition sums.
// Exclude empty splits both from the maximum and from the weighted reduction.
fn reduce_gate() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_attention_reduce_gate");
    let parts = s.buffer(
        &mut k,
        "parts",
        "f32",
        &["tokens", "16", "16", "256"],
        "in",
        Some((-131072., 131072.)),
    );
    let lse = s.buffer(
        &mut k,
        "lse",
        "f32",
        &["tokens", "16", "16", "1"],
        "in",
        Some((-1e11, 1e11)),
    );
    let active = s.ids(&mut k, "active", &["tokens", "16", "1", "1"], 2);
    let projected = s.bf16(&mut k, "projected", &["tokens", "9856"], "in");
    let y = s.bf16(&mut k, "y", &["tokens", "16", "256"], "out");
    s.dim(&mut k, "tokens", 1, MAX_BATCH_SEQS);
    let count = s.dim(&mut k, "splits", 1, 16);
    let h = k.ctaid_x();
    let t = k.ctaid_y();
    // Keep the 256-thread launch ABI. One warp covers the full head with
    // two FP32 vectors and one packed BF16 gate vector per lane.
    let warp = k.warpid();
    let skip = k.setp_ne_u32_imm(warp, 0);
    k.return_if(skip);
    let lane = k.laneid();
    let row = k.mad_lo_u32_imm(t, 16, h);
    let zero = k.const_f32(0.);
    let pad = k.const_f32(-1e20);
    let item = |k: &mut KernelBuilder, j| {
        let split = k.mad_lo_u32_imm(t, 16, j);
        let idx = k.mad_lo_u32_imm(split, 16, h);
        let mask = id_at(k, active, split);
        let valid = k.setp_ne_u32_imm(mask, 0);
        let x = load_f32(k, lse, idx);
        (idx, valid, k.selp_f32(x, pad, valid))
    };
    let maximum = k.const_f32(-1e20);
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, count, 1, |k, j| {
        let (_, _, x) = item(k, j);
        let next = k.max_f32(maximum, x);
        k.assign_f32(maximum, next);
    });
    let mass = k.const_f32(0.);
    let sums = [(); 8].map(|_| k.const_f32(0.));
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, count, 1, |k, j| {
        let (idx, valid, x) = item(k, j);
        let gap = k.sub_f32(maximum, x);
        let gap = k.max_f32(gap, zero);
        let shift = k.neg_f32(gap);
        let shift = k.mul_f32_imm(shift, std::f32::consts::LOG2_E);
        let p = k.ex2_approx_f32(shift);
        let w = k.selp_f32(p, zero, valid);
        let src = k.global_addr_2d(parts, idx, 1024, lane, 32);
        for (i, chunk) in sums.as_chunks::<4>().0.iter().enumerate() {
            let values = k.ld_global_v4_f32(src, i as i32 * 16);
            for (&sum, v) in chunk.iter().zip(values) {
                k.fma_f32_into(sum, v, w, sum);
            }
        }
        k.add_f32_into(mass, mass, w);
    });
    // A nonempty set has a maximum with weight one.
    let one = k.const_f32(1.);
    let denom = k.max_f32(mass, one);
    let token = k.global_addr_1d(projected, t, PROJECTION_BYTES);
    let gate = k.global_addr_2d(token, h, 1024, lane, 16);
    let z = load8(&mut k, gate, 512);
    let product = std::array::from_fn(|i| {
        let x = k.div_rn_f32(sums[i], denom);
        let x = round_bf16(&mut k, x);
        let g = sigmoid(&mut k, z[i]);
        k.mul_f32(x, g)
    });
    let dst = k.global_addr_2d(y, row, 512, lane, 16);
    store8(&mut k, dst, 0, product);
    for input in ["parts", "lse", "active"] {
        s.math.push(json!({"op":"slice","out":format!("{input}_used"),"input":input,"axis":1,"start":"0","end":"splits"}));
    }
    let mut valid = pw("valid_lse", "where", &["active_used", "lse_used"]);
    valid["const_f64"] = json!(f64::from(-1e20f32));
    s.math.extend([
        valid,
        json!({"op":"reduce","out":"maximum","kind":"max","input":"valid_lse","axis":1,"keepdims":true}),
        pw("gap", "sub", &["maximum", "valid_lse"]),
        constant("nonnegative", "max", "gap", 0.),
        pw("shift", "neg", &["nonnegative"]),
        pw("exps", "exp", &["shift"]),
        masked("weights", "active_used", "exps"),
        pw("terms", "mul", &["parts_used", "weights"]),
        json!({"op":"reduce","out":"mass","kind":"sum","input":"weights","axis":1}),
        json!({"op":"reduce","out":"sum","kind":"sum","input":"terms","axis":1}),
        constant("denom", "max", "mass", 1.),
        pw("normalized", "div", &["sum", "denom"]),
        pw("attn", "cast_bf16", &["normalized"]),
        slice("qg_flat", "projected", 1, 0, 8192),
        reshape("qg", "qg_flat", &["tokens", "16", "512"]),
        slice("z", "qg", 2, 256, 512),
        pw("g", "sigmoid", &["z"]),
        pw("product", "mul", &["attn", "g"]),
        pw("y", "cast_bf16", &["product"]),
    ]);
    s.finish(k, "fused", ["16", "tokens", "1"], 256)
}

fn gate(materialize: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if materialize {
        "qsa_attention_gate_bf16"
    } else {
        "qsa_attention_gate"
    });
    let shape = ["16*tokens", "256"];
    // Prefill contracts BF16 probabilities against V but divides by the
    // FP32 mass, so its result can slightly exceed the largest V component.
    let limit = if materialize { 131072. } else { 65536. };
    let out = s.buffer(&mut k, "out", "f32", &shape, "in", Some((-limit, limit)));
    let qg = if materialize {
        s.math.extend([
            slice("qg_flat", "projected", 1, 0, 8192),
            reshape("qg", "qg_flat", &["16*tokens", "512"]),
        ]);
        s.bf16(&mut k, "projected", &["tokens", "9856"], "in")
    } else {
        s.bf16(&mut k, "qg", &["16*tokens", "512"], "in")
    };
    let y = s.bf16(&mut k, "y", &shape, "out");
    s.tokens(&mut k);
    let i = linear_index(&mut k);
    let row = k.ctaid_x();
    let tid = k.tid_x();
    let off = k.add_u32_imm(tid, 256);
    let gate = if materialize {
        let token = k.shr_u32_imm(row, 4);
        let h = k.and_b32_imm(row, 15);
        let col = k.mad_lo_u32_imm(h, 512, off);
        k.mad_lo_u32_imm(token, 9856, col)
    } else {
        k.mad_lo_u32_imm(row, 512, off)
    };
    let z = load(&mut k, qg, gate);
    let g = sigmoid(&mut k, z);
    let x = load_f32(&mut k, out, i);
    let (x, input) = if materialize {
        s.math.push(pw("attention", "cast_bf16", &["out"]));
        (round_bf16(&mut k, x), "attention")
    } else {
        (x, "out")
    };
    let v = k.mul_f32(x, g);
    store(&mut k, y, i, v);
    s.math.extend([
        slice("z", "qg", 1, 256, 512),
        pw("g", "sigmoid", &["z"]),
        pw("product", "mul", &[input, "g"]),
        pw("y", "cast_bf16", &["product"]),
    ]);
    s.finish(k, "stage", ["16*tokens", "1", "1"], 256)
}

// The caller reduces the angles in FP64 before converting to FP32.
fn rope_trig_eval() -> Kernel {
    let (mut s, mut k) = OpSpec::new("rope_trig_eval");
    let angles = s.buffer(
        &mut k,
        "angles_rad",
        "f32",
        &["tokens", "32"],
        "in",
        Some((-6.3, 6.3)),
    );
    let trig = s.buffer(&mut k, "trig", "f32", &["tokens", "64"], "out", None);
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let lane = k.tid_x();
    let i = k.mad_lo_u32_imm(t, 32, lane);
    let angle = load_f32(&mut k, angles, i);
    let cos = k.cos_approx_f32(angle);
    let sin = k.sin_approx_f32(angle);
    let dst = k.global_addr_2d(trig, t, 256, lane, 4);
    k.st_global_f32(dst, cos);
    let dst = k.add_u64_imm(dst, 128);
    k.st_global_f32(dst, sin);
    s.math = vec![
        pw("cos", "cos", &["angles_rad"]),
        pw("sin", "sin", &["angles_rad"]),
        json!({"op":"concat","out":"trig","inputs":["cos","sin"],"axis":1}),
    ];
    s.finish(k, "stage", ["tokens", "1", "1"], 32)
}

enum Head {
    Query,
    Key,
    IndexQuery,
    IndexKey,
}

// One warp per head. The first two 32-wide stripes hold split-half
// partners, so each lane rotates its own pair without shared memory.
fn rope(head: Head) -> Kernel {
    let (kind, heads, width, offset, stride) = match head {
        Head::Query => ("q", 16, 256, 0, 512),
        Head::Key => ("k", 2, 256, 8192, 256),
        Head::IndexQuery => ("iq", 4, 128, 9216, 128),
        Head::IndexKey => ("ik", 1, 128, 0, 128),
    };
    let (mut s, mut k) = OpSpec::new(&format!("qsa_{kind}_rope"));
    let d = width.to_string();
    let count = heads.to_string();
    let norm_name = format!("{kind}_norm");
    let src = if matches!(head, Head::IndexKey) {
        s.bf16(&mut k, "mean", &["tokens", "1", "128"], "in")
    } else {
        s.math.extend([
            slice("flat", "projected", 1, offset, offset + heads * stride),
            reshape("heads", "flat", &["tokens", &count, &stride.to_string()]),
        ]);
        s.bf16(&mut k, "projected", &["tokens", "9856"], "in")
    };
    let weight = s.bf16(&mut k, &norm_name, &[&d], "in");
    let trig = s.buffer(
        &mut k,
        "trig",
        "f32",
        &["tokens", "64"],
        "in",
        Some((-1., 1.)),
    );
    let dst = s.bf16(&mut k, kind, &["tokens", &count, &d], "out");
    s.tokens(&mut k);
    let h = if heads == 1 {
        k.const_u32(0)
    } else {
        k.ctaid_x()
    };
    let t = if heads == 1 { k.ctaid_x() } else { k.ctaid_y() };
    let lane = k.tid_x();
    let base = if matches!(head, Head::IndexKey) {
        let row = k.mad_lo_u32_imm(t, 1, h);
        k.global_addr_2d(src, row, stride * 2, lane, 2)
    } else {
        let col = k.mad_lo_u32_imm(h, stride, lane);
        let start = k.global_addr_2d(src, t, PROJECTION_BYTES, col, 2);
        k.add_u64_imm(start, u64::from(offset * 2))
    };
    let trig_base = k.global_addr_2d(trig, t, 256, lane, 4);
    let sin_ptr = k.add_u64_imm(trig_base, 128);
    let mut cos = k.ld_global_f32(trig_base);
    let mut sin = k.ld_global_f32(sin_ptr);
    if matches!(head, Head::IndexKey) {
        cos = round_bf16(&mut k, cos);
        sin = round_bf16(&mut k, sin);
    }
    let mut xs = Vec::new();
    let mut ss = k.const_f32(0.);
    for j in 0..width / 32 {
        let p = k.add_u64_imm(base, 64 * u64::from(j));
        let x = k.ld_global_bf16_as_f32(p);
        ss = k.fma_f32(x, x, ss);
        xs.push(x);
    }
    let total = k.warp_reduce_sum_f32(ss);
    let scale = k.const_f32(1. / width as f32);
    let eps = k.const_f32(EPSILON);
    let var = k.fma_f32(total, scale, eps);
    let inv = k.rsqrt_approx_f32(var);
    for (j, x) in xs.iter_mut().enumerate() {
        let i = k.add_u32_imm(lane, 32 * j as u32);
        let w = load(&mut k, weight, i);
        let wt = k.add_f32_imm(w, 1.);
        let v = k.mul_f32(*x, inv);
        let norm = k.mul_f32(v, wt);
        *x = if j < 2 {
            round_bf16(&mut k, norm)
        } else {
            norm
        };
    }
    let (a, b) = (xs[0], xs[1]);
    let ac = k.mul_f32(a, cos);
    let bc = k.mul_f32(b, cos);
    let minus = k.neg_f32(b);
    xs[0] = k.fma_f32(minus, sin, ac);
    xs[1] = k.fma_f32(a, sin, bc);
    let out_row = k.mad_lo_u32_imm(t, heads, h);
    let out = k.global_addr_2d(dst, out_row, width * 2, lane, 2);
    for (j, x) in xs.into_iter().enumerate() {
        let p = k.add_u64_imm(out, 64 * j as u64);
        k.st_global_f32_as_bf16(p, x);
    }
    let x = match head {
        Head::Query => {
            s.math.push(slice("x", "heads", 2, 0, width));
            "x"
        }
        Head::Key | Head::IndexQuery => "heads",
        Head::IndexKey => "mean",
    };
    s.math.extend([
        json!({"op":"reduce","out":"var","kind":"mean_sq","input":x,"axis":2,"keepdims":true,"eps":f64::from(EPSILON)}),
        pw("inv","rsqrt",&["var"]),
        pw("unit","mul",&[x,"inv"]),
        constant("wt","add",&norm_name,1.),
        pw("weighted","mul",&["unit","wt"]),
        pw("norm","cast_bf16",&["weighted"]),
        slice("a","norm",2,0,32),
        slice("b","norm",2,32,64),
        slice("rest","norm",2,64,width),
        reshape("table","trig",&["tokens","1","64"]),
    ]);
    let trig = if matches!(head, Head::IndexKey) {
        s.math.push(pw("bf_trig", "cast_bf16", &["table"]));
        "bf_trig"
    } else {
        "table"
    };
    s.math.extend([
        slice("cos", trig, 2, 0, 32),
        slice("sin", trig, 2, 32, 64),
        pw("ac", "mul", &["a", "cos"]),
        pw("bc", "mul", &["b", "cos"]),
        pw("as", "mul", &["a", "sin"]),
        pw("bs", "mul", &["b", "sin"]),
        pw("lo", "sub", &["ac", "bs"]),
        pw("hi", "add", &["bc", "as"]),
        pw("left", "cast_bf16", &["lo"]),
        pw("right", "cast_bf16", &["hi"]),
        json!({"op":"concat","out":kind,"inputs":["left","right","rest"],"axis":2}),
    ]);
    let grid = if heads == 1 {
        ["tokens", "1", "1"]
    } else {
        [count.as_str(), "tokens", "1"]
    };
    s.finish(k, "stage", grid, 32)
}

fn kv_scatter() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_kv_scatter");
    let shape = ["tokens", "1", "512"];
    let key = s.bf16(&mut k, "k", &shape, "in");
    let value = s.bf16(&mut k, "projected", &["tokens", "9856"], "in");
    // Row zero is a real K row. Repeated padding uses the first code beyond
    // every physical plane, already skipped by the runtime bounds predicate.
    let null_row = KV_ROWS.max();
    let rows = s.ids(&mut k, "rows", &["tokens", "2"], null_row + 1);
    if let Some(param) = s.params.last_mut() {
        param["elem_invariant"] = json!({"kind":"unique_except", "value":null_row});
    }
    let kv = s.bf16(&mut k, "kv", &[&KV_ROWS.shape(), "512"], "in_out");
    s.tokens(&mut k);
    let bound = KV_ROWS.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    for (j, (base, stride, offset)) in [(key, 1024, 0), (value, PROJECTION_BYTES, 8704 * 2)]
        .into_iter()
        .enumerate()
    {
        let plane = k.const_u32(j as u32);
        let i = k.mad_lo_u32_imm(t, 2, plane);
        let row = id_at(&mut k, rows, i);
        let valid = k.setp_lt_u32(row, bound);
        k.if_then(valid, |k| {
            let src = k.global_addr_2d(base, t, stride, tid, 16);
            let dst = k.global_addr_2d(kv, row, 1024, tid, 16);
            let v = k.ld_global_v4_b32(src, offset);
            k.st_global_v4_b32(dst, 0, v);
        });
    }
    let mut write = scatter("kv", "rows", "pairs", false);
    write["null_index"] = json!(null_row);
    s.math = vec![
        slice("value", "projected", 1, 8704, 9216),
        reshape("v", "value", &shape),
        json!({"op":"concat","out":"pairs","inputs":["k","v"],"axis":1}),
        write,
    ];
    s.finish(k, "paged", ["tokens", "1", "1"], 64)
}

fn ik_scatter() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_ik_scatter");
    let ik = s.bf16(&mut k, "ik", &["max_rows", "128"], "in");
    let completed = s.ids(&mut k, "completed", &["groups"], MAX_TOKENS);
    let rows = s.destinations(&mut k, "rows", &["groups"], INDEX_ROWS.max(), false);
    let plane = s.bf16(&mut k, "plane", &[&INDEX_ROWS.shape(), "128"], "in_out");
    s.dim(&mut k, "groups", 1, MAX_TOKENS);
    let bound = INDEX_ROWS.bind(&mut s, &mut k);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let src = id_at(&mut k, completed, t);
    let dst = id_at(&mut k, rows, t);
    let skip = k.setp_ge_u32(dst, bound);
    k.return_if(skip);
    let valid = k.setp_lt_u32(src, max_rows);
    let from = k.global_addr_2d(ik, src, 256, tid, 2);
    let to = k.global_addr_2d(plane, dst, 256, tid, 2);
    let x = k.const_f32(0.);
    k.if_then(valid, |k| {
        let row = k.ld_global_bf16_as_f32(from);
        k.assign_f32(x, row);
    });
    k.st_global_f32_as_bf16(to, x);
    s.math.extend(padded_table("padded", "ik"));
    s.math.extend([
        gather("committed", "padded", "completed"),
        scatter("plane", "rows", "committed", false),
    ]);
    s.finish(k, "paged", ["groups", "1", "1"], 128)
}

// The ranked list is zero-padded. Insert the unfinished group after the
// valid ranks, not necessarily at rank 512 (dense and sparse rows may mix).
// The indirect load requires a static bound on group IDs. Match the short
// score buckets and retain a full-context kernel for longer sequences.
fn score_gather(bucket: Option<u32>) -> Kernel {
    let name = match bucket {
        Some(width) => format!("qsa_attn_score_gather_{width}"),
        None => "qsa_attn_score_gather".to_owned(),
    };
    let width = bucket.unwrap_or(262144);
    let (mut s, mut k) = OpSpec::new(&name);
    let table = s.ids(
        &mut k,
        "group_rows",
        &["seq_slots", &width.to_string()],
        KV_GROUPS.max(),
    );
    let seqs = s.ids(&mut k, "token_seq_indices", &["tokens"], MAX_SEQ_SLOTS);
    let groups = s.ids(&mut k, "groups", &["tokens", "512"], width);
    let ranks = s.ids(&mut k, "ranks", &["512"], 512);
    let counts = s.ids(&mut k, "counts", &["tokens", "1"], 513);
    let tails = s.ids(&mut k, "tails", &["tokens", "1"], KV_GROUPS.max());
    let selected = s.buffer(&mut k, "selected", "u32", &["tokens", "513"], "out", None);
    s.tokens(&mut k);
    let seq_slots = s.dim(&mut k, "seq_slots", 2, MAX_SEQ_SLOTS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let i = k.mad_lo_u32_imm(t, 512, tid);
    let id = id_at(&mut k, groups, i);
    let seq = id_at(&mut k, seqs, t);
    let ptr = k.global_addr_2d(table, seq, 4 * width, id, 4);
    let valid = k.setp_lt_u32(seq, seq_slots);
    let page = k.const_u32(0);
    k.if_then(valid, |k| {
        let group = k.ld_global_u32(ptr);
        k.assign_u32(page, group);
    });
    let rank = id_at(&mut k, ranks, tid);
    let count = id_at(&mut k, counts, t);
    let tail = id_at(&mut k, tails, t);
    let is_tail = k.setp_eq_u32(rank, count);
    let row = k.selp_u32(tail, page, is_tail);
    let out = k.global_addr_2d(selected, t, 2052, tid, 4);
    k.st_global_u32(out, row);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let p = k.add_u64_imm(out, 2048);
        k.st_global_u32(p, tail);
    });
    s.math.extend(padded_table("padded", "group_rows"));
    s.math.extend([
        gather("table", "padded", "token_seq_indices"),
        json!({"op":"gather","out":"ranked","table":"table","indices":"groups","axis":1,"batch_dims":1}),
        pw("is_tail", "cmp_eq", &["ranks", "counts"]),
        pw("prefix", "where", &["is_tail", "tails", "ranked"]),
        json!({"op":"concat","out":"selected","inputs":["prefix","tails"],"axis":1}),
    ]);
    s.finish(k, "paged", ["tokens", "1", "1"], 512)
}

fn index_decode() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_index_decode");
    let projected = s.bf16(&mut k, "projected", &["tokens", "9856"], "in");
    let positions = s.ids(&mut k, "positions", &["tokens"], 1048576);
    let ids = s.destinations(&mut k, "tail_rows", &["tokens"], TAIL_ROWS.max(), true);
    let tail = s.state(&mut k, "tail", "f32", &[&TAIL_ROWS.shape(), "128"], 262144.);
    let mean = s.bf16(&mut k, "mean", &["tokens", "128"], "out");
    s.tokens(&mut k);
    let bound = TAIL_ROWS.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let pos = id_at(&mut k, positions, t);
    let slot = id_at(&mut k, ids, t);
    let active = k.setp_ne_u32_imm(slot, 0);
    let rem = k.and_b32_imm(pos, 3);
    let carry = k.setp_ne_u32_imm(rem, 0);
    let sum = k.const_f32(0.);
    k.if_then(active, |k| {
        let ptr = k.global_addr_2d(tail, slot, 512, tid, 4);
        let valid = k.setp_lt_u32(slot, bound);
        let resume = k.and_pred(valid, carry);
        k.if_then(resume, |k| {
            let prev = k.ld_global_f32(ptr);
            k.assign_f32(sum, prev);
        });
        let src = k.global_addr_2d(projected, t, PROJECTION_BYTES, tid, 2);
        let ik = k.add_u64_imm(src, 9728 * 2);
        let v = k.ld_global_bf16_as_f32(ik);
        k.add_f32_into(sum, sum, v);
        k.if_then(valid, |k| k.st_global_f32(ptr, sum));
    });
    let dst = k.global_addr_2d(mean, t, 256, tid, 2);
    let avg = k.mul_f32_imm(sum, 0.25);
    k.st_global_f32_as_bf16(dst, avg);
    s.math.extend(padded_table("padded", "tail"));
    s.math.extend([
        gather("prev", "padded", "tail_rows"),
        reshape("pos", "positions", &["tokens", "1"]),
        constant("rem", "mod", "pos", 4.),
        constant("reset", "cmp_eq", "rem", 0.),
        constant("zero", "scale", "prev", 0.),
        pw("carry", "where", &["reset", "zero", "prev"]),
        slice("x", "projected", 1, 9728, 9856),
        pw("sum", "add", &["carry", "x"]),
        gather("old", "tail", "tail_rows"),
        pw("prior", "where", &["reset", "zero", "old"]),
        pw("next", "add", &["prior", "x"]),
        scatter("tail", "tail_rows", "next", true),
        reshape("active", "tail_rows", &["tokens", "1"]),
        masked("valid", "active", "sum"),
        constant("avg", "scale", "valid", 0.25),
        pw("mean", "cast_bf16", &["avg"]),
    ]);
    s.finish(k, "decode", ["tokens", "1", "1"], 128)
}

// One independent block per touched four-token group. Row max_rows is
// a virtual zero row for incomplete prefixes and suffixes.
fn index_prefill() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_index_prefill");
    let projected = s.bf16(&mut k, "projected", &["max_rows", "9856"], "in");
    let rows = s.ids(&mut k, "rows", &["groups", "4"], MAX_TOKENS + 1);
    let sources = s.ids(&mut k, "sources", &["groups"], TAIL_ROWS.max());
    let tail = s.buffer(
        &mut k,
        "tail",
        "f32",
        &[&TAIL_ROWS.shape(), "128"],
        "in",
        Some((-262144., 262144.)),
    );
    let sums = s.buffer(&mut k, "sums", "f32", &["groups", "128"], "out", None);
    let mean = s.bf16(&mut k, "mean", &["groups", "128"], "out");
    s.dim(&mut k, "groups", 1, MAX_TOKENS);
    let bound = TAIL_ROWS.bind(&mut s, &mut k);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let row = id_at(&mut k, sources, t);
    let carry = k.setp_ne_u32_imm(row, 0);
    let valid = k.setp_lt_u32(row, bound);
    let resume = k.and_pred(valid, carry);
    let mut sum = k.const_f32(0.);
    k.if_then(resume, |k| {
        let src = k.global_addr_2d(tail, row, 512, tid, 4);
        let prev = k.ld_global_f32(src);
        k.assign_f32(sum, prev);
    });
    s.math.extend(padded_table("padded_tail", "tail"));
    s.math.extend([
        gather("prev", "padded_tail", "sources"),
        reshape("valid", "sources", &["groups", "1"]),
        masked("carry", "valid", "prev"),
        slice("keys", "projected", 1, 9728, 9856),
    ]);
    s.math.extend(padded_table("padded_keys", "keys"));
    s.math.push(gather("values", "padded_keys", "rows"));
    let mut prior = String::from("carry");
    for j in 0..4 {
        let col = k.const_u32(j);
        let i = k.mad_lo_u32_imm(t, 4, col);
        let row = id_at(&mut k, rows, i);
        let src = k.global_addr_2d(projected, row, PROJECTION_BYTES, tid, 2);
        let ptr = k.add_u64_imm(src, 9728 * 2);
        let x = k.const_f32(0.);
        let valid = k.setp_lt_u32(row, max_rows);
        k.if_then(valid, |k| {
            let v = k.ld_global_bf16_as_f32(ptr);
            k.assign_f32(x, v);
        });
        sum = k.add_f32(sum, x);
        let view = format!("view{j}");
        let v = format!("v{j}");
        let next = if j == 3 {
            String::from("sums")
        } else {
            format!("sum{j}")
        };
        s.math.extend([
            slice(&view, "values", 1, j, j + 1),
            reshape(&v, &view, &["groups", "128"]),
            pw(&next, "add", &[&prior, &v]),
        ]);
        prior = next;
    }
    let dst = k.global_addr_2d(sums, t, 512, tid, 4);
    k.st_global_f32(dst, sum);
    let dst = k.global_addr_2d(mean, t, 256, tid, 2);
    let avg = k.mul_f32_imm(sum, 0.25);
    k.st_global_f32_as_bf16(dst, avg);
    s.math.extend([
        constant("avg", "scale", "sums", 0.25),
        pw("mean", "cast_bf16", &["avg"]),
    ]);
    s.finish(k, "prefill", ["groups", "1", "1"], 128)
}

fn index_commit() -> Kernel {
    let (mut s, mut k) = OpSpec::new("qsa_index_commit");
    let sums = s.buffer(
        &mut k,
        "sums",
        "f32",
        &["max_rows", "128"],
        "in",
        Some((-262144., 262144.)),
    );
    let last = s.ids(&mut k, "last", &["seqs"], MAX_TOKENS);
    let ids = s.destinations(&mut k, "tail_rows", &["seqs"], TAIL_ROWS.max(), true);
    let tail = s.state(&mut k, "tail", "f32", &[&TAIL_ROWS.shape(), "128"], 262144.);
    s.dim(&mut k, "seqs", 1, MAX_SEQ_SLOTS);
    let bound = TAIL_ROWS.bind(&mut s, &mut k);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let slot = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(slot, 0);
    k.return_if(null);
    let src = id_at(&mut k, last, t);
    let skip = k.setp_ge_u32(slot, bound);
    k.return_if(skip);
    let valid = k.setp_lt_u32(src, max_rows);
    let from = k.global_addr_2d(sums, src, 512, tid, 4);
    let to = k.global_addr_2d(tail, slot, 512, tid, 4);
    let x = k.const_f32(0.);
    k.if_then(valid, |k| {
        let row = k.ld_global_f32(from);
        k.assign_f32(x, row);
    });
    k.st_global_f32(to, x);
    s.math.extend(padded_table("padded", "sums"));
    s.math.extend([
        gather("final", "padded", "last"),
        scatter("tail", "tail_rows", "final", true),
    ]);
    s.finish(k, "prefill", ["seqs", "1", "1"], 128)
}
