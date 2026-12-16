//! Stable, device-only counting sort. Each 128-slot chunk covers 16 tokens.
//! All *_ids inputs other than routing data are immutable zero-based iotas.
//! Counts and row offsets are exact integers in FP32 (at most 73728).
use crate::common::*;
use crate::moe_mma::{MAX_ROWS, MAX_TILES};
use serde_json::json;

const MAX_CHUNKS: u32 = MAX_BATCH_TOKENS / 16;
const MAX_SLOTS: u32 = MAX_BATCH_TOKENS * 8;
const PAD_EXPERT: u32 = 256;

pub fn kernels() -> Vec<Kernel> {
    vec![
        pad_experts(),
        histogram(),
        prefix(),
        counts(),
        sizes(),
        offsets(),
        sort(),
        tiles(),
        clear(),
        pack(),
        unpack(),
        merge(),
    ]
}

// For C = ceil(T / 16), T >= 16, the spec's virtual suffix has T rows,
// more than enough for the 0..15 sentinel rows. Only real rows are loaded.
fn pad_experts() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_pad_experts_16");
    let experts = s.ids(&mut k, "experts", &["tokens", "8"], 256);
    let padded = s.buffer(
        &mut k,
        "experts_pad",
        "u32",
        &["chunks", "128"],
        "out",
        None,
    );
    let tokens = s.dim(&mut k, "tokens", 16, MAX_BATCH_TOKENS);
    s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let chunk = k.ctaid_x();
    let tid = k.tid_x();
    let slot = k.mad_lo_u32_imm(chunk, 128, tid);
    let row = k.shr_u32_imm(tid, 3);
    let token = k.mad_lo_u32_imm(chunk, 16, row);
    let rank = k.and_b32_imm(tid, 7);
    let valid = k.setp_lt_u32(token, tokens);
    let value = k.const_u32(PAD_EXPERT);
    k.if_then(valid, |k| {
        let addr = k.global_addr_2d(experts, token, 32, rank, 4);
        let id = k.ld_global_u32(addr);
        k.assign_u32(value, id);
    });
    let out = k.global_addr_1d(padded, slot, 4);
    k.st_global_u32(out, value);
    s.math = vec![
        constant("zeros", "scale", "experts", 0.),
        constant("sentinels", "add", "zeros", f64::from(PAD_EXPERT)),
        json!({"op":"concat","out":"padded","inputs":["experts","sentinels"],"axis":0}),
        json!({"op":"slice","out":"active","input":"padded","axis":0,"start":"0","end":"16*chunks"}),
        reshape("experts_pad", "active", &["chunks", "128"]),
    ];
    s.finish(k, "stage", ["chunks", "1", "1"], 128)
}

// One CTA per (chunk, expert), not one serial 128-slot scan per thread.
fn histogram() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_histogram");
    let experts = s.ids(&mut k, "experts", &["chunks", "128"], PAD_EXPERT + 1);
    let ids = s.ids(&mut k, "expert_ids", &["256"], 256);
    let hist = s.buffer(&mut k, "hist", "f32", &["chunks", "256"], "out", None);
    s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let chunk = k.ctaid_x();
    let expert = k.ctaid_y();
    let tid = reduction_thread(&mut k);
    let e = id_at(&mut k, ids, expert);
    let e = k.cvt_rn_f32_u32(e);
    let i = k.mad_lo_u32_imm(chunk, 128, tid);
    let id = id_at(&mut k, experts, i);
    let id = k.cvt_rn_f32_u32(id);
    let matches = k.setp_eq_f32(e, id);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let inc = k.selp_f32(one, zero, matches);
    let count = block_sum(&mut k, inc, 128);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let dst = k.mad_lo_u32_imm(chunk, 256, expert);
        // Re-establish a finite integer envelope after the shared reduction.
        let count = k.cvt_rni_s32_f32(count);
        let count = k.cvt_rn_f32_u32(count);
        store_f32(k, hist, dst, count);
    });
    s.math = vec![
        reshape("ids", "expert_ids", &["1", "256", "1"]),
        reshape("slots", "experts", &["chunks", "1", "128"]),
        pw("matches", "cmp_eq", &["ids", "slots"]),
        json!({"op":"reduce","input":"matches","out":"hist","axis":2,"kind":"sum"}),
    ];
    s.finish(k, "stage", ["chunks", "256", "1"], 128)
}

// prefix[c,e] = sum_{j<c} hist[j,e]. The triangular mask is evaluated
// on demand, not materialized or transferred from the host.
fn prefix() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_prefix");
    let hist = s.buffer(
        &mut k,
        "hist",
        "f32",
        &["chunks", "256"],
        "in",
        Some((0., 128.)),
    );
    let chunks = s.ids(&mut k, "chunk_ids", &["chunks"], MAX_CHUNKS);
    let dst = s.buffer(&mut k, "prefix", "f32", &["chunks", "256"], "out", None);
    let end = s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let chunk = k.ctaid_x();
    let tid = k.tid_x();
    let row = id_at(&mut k, chunks, chunk);
    let row = k.cvt_rn_f32_u32(row);
    let count = k.const_f32(0.);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, end, 1, |k, j| {
        let idx = k.mad_lo_u32_imm(j, 256, tid);
        let v = load_f32(k, hist, idx);
        let id = id_at(k, chunks, j);
        let id = k.cvt_rn_f32_u32(id);
        let earlier = k.setp_lt_f32(id, row);
        let inc = k.selp_f32(one, zero, earlier);
        k.fma_f32_into(count, inc, v, count);
    });
    let out = k.mad_lo_u32_imm(chunk, 256, tid);
    store_f32(&mut k, dst, out, count);
    s.math = vec![
        reshape("rows", "chunk_ids", &["chunks", "1"]),
        reshape("cols", "chunk_ids", &["1", "chunks"]),
        pw("earlier", "cmp_lt", &["cols", "rows"]),
        json!({"op":"contract","lhs":"earlier","rhs":"hist","out":"prefix"}),
    ];
    s.finish(k, "stage", ["chunks", "1", "1"], 256)
}

fn counts() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_counts");
    let hist = s.buffer(
        &mut k,
        "hist",
        "f32",
        &["chunks", "256"],
        "in",
        Some((0., 128.)),
    );
    let dst = s.buffer(&mut k, "counts", "u32", &["256"], "out", None);
    let end = s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let tid = k.tid_x();
    let count = k.const_f32(0.);
    let start = k.const_u32(0);
    k.while_lt_u32_step(start, end, 1, |k, j| {
        let idx = k.mad_lo_u32_imm(j, 256, tid);
        let v = load_f32(k, hist, idx);
        k.add_f32_into(count, v, count);
    });
    let p = k.global_addr_1d(dst, tid, 4);
    let count = k.cvt_rni_s32_f32(count);
    k.st_global_u32(p, count);
    s.math = vec![json!({"op":"reduce","input":"hist","out":"counts","axis":0,"kind":"sum"})];
    s.finish(k, "stage", ["1", "1", "1"], 256)
}

// ceil_tiles[n] = ceil(n / 32), including n=0 and all slots on one expert.
fn sizes() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_sizes");
    let entries = MAX_SLOTS + 1;
    let counts = s.ids(&mut k, "counts", &["256"], entries);
    let table = s.buffer(
        &mut k,
        "ceil_tiles",
        "f32",
        &[&entries.to_string()],
        "in",
        Some((0., 8192.)),
    );
    let sizes = s.buffer(&mut k, "sizes", "f32", &["256"], "out", None);
    let tid = k.tid_x();
    let count = id_at(&mut k, counts, tid);
    let tiles = load_f32(&mut k, table, count);
    store_f32(&mut k, sizes, tid, tiles);
    s.math = vec![gather("sizes", "ceil_tiles", "counts")];
    s.finish(k, "stage", ["1", "1", "1"], 256)
}

fn offsets() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_offsets");
    let sizes = s.buffer(&mut k, "sizes", "f32", &["256"], "in", Some((0., 8192.)));
    let ids = s.ids(&mut k, "expert_ids", &["256"], 256);
    let offsets = s.buffer(&mut k, "offsets", "f32", &["256"], "out", None);
    let ends = s.buffer(&mut k, "ends", "f32", &["256"], "out", None);
    let expert = k.ctaid_x();
    let tid = reduction_thread(&mut k);
    let row = id_at(&mut k, ids, expert);
    let row = k.cvt_rn_f32_u32(row);
    let tiles = load_f32(&mut k, sizes, tid);
    let id = id_at(&mut k, ids, tid);
    let id = k.cvt_rn_f32_u32(id);
    let lt = k.setp_lt_f32(id, row);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let inc = k.selp_f32(one, zero, lt);
    let term = k.mul_f32(inc, tiles);
    let lo = block_sum(&mut k, term, 256);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let size = load_f32(k, sizes, expert);
        let lo = k.cvt_rni_s32_f32(lo);
        let lo = k.cvt_rn_f32_u32(lo);
        let hi = k.add_f32(lo, size);
        store_f32(k, offsets, expert, lo);
        store_f32(k, ends, expert, hi);
    });
    s.math = vec![
        reshape("rows", "expert_ids", &["256", "1"]),
        reshape("cols", "expert_ids", &["1", "256"]),
        pw("lt", "cmp_lt", &["cols", "rows"]),
        pw("prior", "mul", &["lt", "sizes"]),
        json!({"op":"reduce","input":"prior","out":"offsets","axis":1,"kind":"sum"}),
        pw("ends", "add", &["offsets", "sizes"]),
    ];
    s.finish(k, "stage", ["256", "1", "1"], 256)
}

// For each slot, add its exclusive rank within the chunk to the matching
// expert's prior chunk count and padded starting row. No atomic allocation.
fn sort() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_sort");
    let experts = s.ids(&mut k, "experts", &["chunks", "128"], PAD_EXPERT + 1);
    let prefix = s.buffer(
        &mut k,
        "prefix",
        "f32",
        &["chunks", "256"],
        "in",
        Some((0., f64::from(MAX_SLOTS))),
    );
    let offsets = s.buffer(
        &mut k,
        "offsets",
        "f32",
        &["256"],
        "in",
        Some((0., f64::from(MAX_TILES))),
    );
    let ids = s.ids(&mut k, "slot_ids", &["128"], 128);
    let dst = s.buffer(
        &mut k,
        "destinations",
        "u32",
        &["chunks", "128"],
        "out",
        None,
    );
    s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let chunk = k.ctaid_x();
    let pos = k.ctaid_y();
    let tid = reduction_thread(&mut k);
    let slot = k.mad_lo_u32_imm(chunk, 128, pos);
    let e = id_at(&mut k, experts, slot);
    // The extra zero entries in the spec are virtual: neither 256-wide
    // table may be indexed by a sentinel, even before masking the result.
    let valid = k.setp_lt_u32_imm(e, PAD_EXPERT);
    let base = k.const_f32(0.);
    let across = k.const_f32(0.);
    k.if_then(valid, |k| {
        let offset = load_f32(k, offsets, e);
        let entry = k.mad_lo_u32_imm(chunk, 256, e);
        let prior = load_f32(k, prefix, entry);
        k.assign_f32(base, offset);
        k.assign_f32(across, prior);
    });
    let e = k.cvt_rn_f32_u32(e);
    let row = id_at(&mut k, ids, pos);
    let row = k.cvt_rn_f32_u32(row);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let i = k.mad_lo_u32_imm(chunk, 128, tid);
    let id = id_at(&mut k, experts, i);
    let id = k.cvt_rn_f32_u32(id);
    let earlier = id_at(&mut k, ids, tid);
    let earlier = k.cvt_rn_f32_u32(earlier);
    let lt = k.setp_lt_f32(earlier, row);
    let eq = k.setp_eq_f32(e, id);
    let a = k.selp_f32(one, zero, lt);
    let b = k.selp_f32(one, zero, eq);
    let term = k.mul_f32(a, b);
    let count = block_sum(&mut k, term, 128);
    let block = k.mul_f32_imm(base, 32.);
    let row = k.add_f32(block, across);
    let within = k.selp_f32(count, zero, valid);
    let row = k.add_f32(row, within);
    let id = k.cvt_rni_s32_f32(row);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let out = k.global_addr_1d(dst, slot, 4);
        k.st_global_u32(out, id);
    });
    s.math = vec![
        reshape("rows", "slot_ids", &["128", "1"]),
        reshape("cols", "slot_ids", &["1", "128"]),
        pw("lt", "cmp_lt", &["cols", "rows"]),
        reshape("lhs", "experts", &["chunks", "128", "1"]),
        reshape("rhs", "experts", &["chunks", "1", "128"]),
        pw("eq", "cmp_eq", &["lhs", "rhs"]),
        pw("matches", "mul", &["lt", "eq"]),
        json!({"op":"reduce","input":"matches","out":"count","axis":2,"kind":"sum"}),
        constant("valid", "cmp_lt", "experts", f64::from(PAD_EXPERT)),
        masked("within", "valid", "count"),
        slice("first_tile", "offsets", 0, 0, 1),
        constant("zero_tile", "scale", "first_tile", 0.),
        json!({"op":"concat","out":"padded_offsets","inputs":["offsets","zero_tile"],"axis":0}),
        slice("first_col", "prefix", 1, 0, 1),
        constant("zero_col", "scale", "first_col", 0.),
        json!({"op":"concat","out":"padded_prefix","inputs":["prefix","zero_col"],"axis":1}),
        gather("tile", "padded_offsets", "experts"),
        constant("base", "scale", "tile", 32.),
        json!({"op":"gather","table":"padded_prefix","indices":"experts","out":"across","axis":1,"batch_dims":1}),
        pw("start", "add", &["base", "across"]),
        pw("destinations", "add", &["start", "within"]),
    ];
    s.finish(k, "stage", ["chunks", "128", "1"], 128)
}

// Equal ends skip empty experts. All 256 ends are <= an unused tile ID,
// so the reduction produces the sentinel instead of a real expert.
fn tiles() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_tiles");
    let ends = s.buffer(
        &mut k,
        "ends",
        "f32",
        &["256"],
        "in",
        Some((0., f64::from(MAX_TILES))),
    );
    let ids = s.ids(&mut k, "tile_ids", &["tiles"], MAX_TILES);
    let dst = s.buffer(&mut k, "tile_expert_ids", "u32", &["tiles"], "out", None);
    s.dim(&mut k, "tiles", 1, MAX_TILES);
    let tile = k.ctaid_x();
    let tid = reduction_thread(&mut k);
    let row = id_at(&mut k, ids, tile);
    let row = k.cvt_rn_f32_u32(row);
    let end = load_f32(&mut k, ends, tid);
    let le = k.setp_ge_f32(row, end);
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let inc = k.selp_f32(one, zero, le);
    let count = block_sum(&mut k, inc, 256);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let id = k.cvt_rni_s32_f32(count);
        let out = k.global_addr_1d(dst, tile, 4);
        k.st_global_u32(out, id);
    });
    s.math = vec![
        reshape("rows", "tile_ids", &["tiles", "1"]),
        pw("le", "cmp_le", &["ends", "rows"]),
        json!({"op":"reduce","input":"le","out":"tile_expert_ids","axis":1,"kind":"sum"}),
    ];
    s.finish(k, "stage", ["tiles", "1", "1"], 256)
}

// Broadcast the three iota axes to specify a dense zero tensor. Integer
// multiplication by zero lets ptxas eliminate all index loads in this stage.
fn clear() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_clear");
    let tiles = s.ids(&mut k, "tile_ids", &["tiles", "1", "1"], MAX_TILES);
    let rows = s.ids(&mut k, "row_ids", &["1", "32", "1"], 32);
    let columns = s.ids(&mut k, "column_ids", &["1", "1", "2048"], 2048);
    let sorted = s.buffer(
        &mut k,
        "sorted",
        "e4m3",
        &["tiles", "32", "2048"],
        "out",
        None,
    );
    let scales = s.buffer(&mut k, "scales", "f32", &["32*tiles", "16"], "out", None);
    s.dim(&mut k, "tiles", 1, MAX_TILES);
    let tile = k.ctaid_x();
    let m = k.ctaid_y();
    let row = k.mad_lo_u32_imm(tile, 32, m);
    let tid = k.tid_x();
    let t = id_at(&mut k, tiles, tile);
    let r = id_at(&mut k, rows, m);
    let base = k.add_u32(t, r);
    let zero = |k: &mut KernelBuilder, col| {
        let c = id_at(k, columns, col);
        let n = k.add_u32(base, c);
        let n = k.mul_lo_u32_imm(n, 0);
        k.cvt_rn_f32_u32(n)
    };
    for offset in [0, 256, 512, 768] {
        let col = k.add_u32_imm(tid, offset);
        let p = k.global_addr_2d(sorted, row, 2048, col, 2);
        let lo = k.shl_b32_imm(col, 1);
        let hi = k.add_u32_imm(lo, 1);
        let a = zero(&mut k, lo);
        let b = zero(&mut k, hi);
        k.st_global_f32x2_as_e4m3x2(p, b, a);
    }
    let leader = k.setp_lt_u32_imm(tid, 16);
    k.if_then(leader, |k| {
        let dst = k.global_addr_2d(scales, row, 64, tid, 4);
        let z = zero(k, tid);
        k.st_global_f32(dst, z);
    });
    s.math = vec![
        pw("rows", "add", &["tile_ids", "row_ids"]),
        pw("all", "add", &["rows", "column_ids"]),
        constant("sorted", "scale", "all", 0.),
        slice("head", "sorted", 2, 0, 16),
        reshape("scales", "head", &["32*tiles", "16"]),
    ];
    s.finish(k, "stage", ["tiles", "32", "1"], 256)
}

// One CTA loads a token once, then broadcasts it to all eight expert rows.
// Adjacent lanes must store adjacent E4M3 pairs, not pairs 16 bytes apart.
fn pack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_pack_e4m3");
    let x = s.buffer(&mut k, "x", "e4m3", &["tokens", "1", "2048"], "in", None);
    let scale = s.buffer(
        &mut k,
        "scale",
        "f32",
        &["tokens", "1", "16"],
        "in",
        Some((0., 147.)),
    );
    let ids = s.destinations(&mut k, "destinations", &["tokens", "8"], MAX_ROWS, false);
    let sorted = s.buffer(
        &mut k,
        "sorted",
        "e4m3",
        &["padded_rows", "2048"],
        "in_out",
        None,
    );
    let scales = s.buffer(
        &mut k,
        "scales",
        "f32",
        &["padded_rows", "16"],
        "in_out",
        Some((0., 147.)),
    );
    s.tokens(&mut k);
    let padded_rows = s.dim(&mut k, "padded_rows", 1, MAX_ROWS);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let destinations = [0, 1, 2, 3, 4, 5, 6, 7].map(|rank| {
        let rank = k.const_u32(rank);
        let slot = k.mad_lo_u32_imm(t, 8, rank);
        id_at(&mut k, ids, slot)
    });
    // Exact widening keeps the proof and the StepGraph buffers typed as E4M3.
    let values = [0, 256, 512, 768].map(|off| {
        let col = k.add_u32_imm(tid, off);
        let p = k.global_addr_2d(x, t, 2048, col, 2);
        let (lo, hi) = k.ld_global_e4m3x2_as_f32(p);
        (col, lo, hi)
    });
    for dst in destinations {
        let valid = k.setp_lt_u32(dst, padded_rows);
        k.if_then(valid, |k| {
            for (col, lo, hi) in values {
                let q = k.global_addr_2d(sorted, dst, 2048, col, 2);
                k.st_global_f32x2_as_e4m3x2(q, hi, lo);
            }
        });
    }
    let active = k.setp_lt_u32_imm(tid, 16);
    k.if_then(active, |k| {
        let src = k.global_addr_2d(scale, t, 64, tid, 4);
        let val = k.ld_global_f32(src);
        for dst in destinations {
            let valid = k.setp_lt_u32(dst, padded_rows);
            k.if_then(valid, |k| {
                let out = k.global_addr_2d(scales, dst, 64, tid, 4);
                k.st_global_f32(out, val);
            });
        }
    });
    s.math = vec![
        json!({"op":"concat","out":"codes","axis":1,"inputs":vec!["x";8]}),
        json!({"op":"concat","out":"factors","axis":1,"inputs":vec!["scale";8]}),
        scatter("sorted", "destinations", "codes", false),
        scatter("scales", "destinations", "factors", false),
    ];
    s.finish(k, "stage", ["tokens", "1", "1"], 256)
}

fn unpack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_unpack_bf16");
    let sorted = s.bf16(&mut k, "sorted", &[&MAX_ROWS.to_string(), "2048"], "in");
    let ids = s.ids(&mut k, "destinations", &["tokens", "8"], MAX_ROWS);
    let routed = s.bf16(&mut k, "routed", &["tokens", "8", "2048"], "out");
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let rank = k.ctaid_y();
    let tid = k.tid_x();
    let slot = k.mad_lo_u32_imm(t, 8, rank);
    let src = id_at(&mut k, ids, slot);
    let p = k.global_addr_2d(sorted, src, 4096, tid, 16);
    let values = k.ld_global_v4_b32(p, 0);
    let q = k.global_addr_2d(routed, slot, 4096, tid, 16);
    k.st_global_v4_b32(q, 0, values);
    s.math.push(gather("routed", "sorted", "destinations"));
    s.finish(k, "stage", ["tokens", "8", "1"], 256)
}

// Prefill consumes the sorted down projection directly, without materializing
// another [tokens,8,2048] buffer. Retain rank order and both BF16 roundings.
fn merge() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_merge");
    let sorted = s.bf16(&mut k, "sorted", &[&MAX_ROWS.to_string(), "2048"], "in");
    let ids = s.ids(&mut k, "destinations", &["tokens", "8"], MAX_ROWS);
    let weights = s.buffer(
        &mut k,
        "weights",
        "bf16",
        &["tokens", "8", "1"],
        "in",
        Some((0., 1.)),
    );
    let shared = s.bf16(&mut k, "shared", &["tokens", "2048"], "in");
    let sg = s.bf16(&mut k, "shared_gate", &["tokens", "1"], "in");
    let y = s.bf16(&mut k, "y", &["tokens", "2048"], "out");
    s.tokens(&mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let mut sum = [(); 8].map(|_| k.const_f32(0.));
    for rank in 0..8 {
        let rank = k.const_u32(rank);
        let slot = k.mad_lo_u32_imm(t, 8, rank);
        let src = id_at(&mut k, ids, slot);
        let wt = load(&mut k, weights, slot);
        let p = k.global_addr_2d(sorted, src, 4096, tid, 16);
        let values = load8(&mut k, p, 0);
        for (acc, value) in sum.iter_mut().zip(values) {
            *acc = k.fma_f32(wt, value, *acc);
        }
    }
    let pre = load(&mut k, sg, t);
    let gate = sigmoid(&mut k, pre);
    let p = k.global_addr_2d(shared, t, 4096, tid, 16);
    let values = load8(&mut k, p, 0);
    let result = std::array::from_fn(|i| {
        let total = round_bf16(&mut k, sum[i]);
        k.fma_f32(gate, values[i], total)
    });
    let dst = k.global_addr_2d(y, t, 4096, tid, 16);
    store8(&mut k, dst, 0, result);
    s.math = vec![
        gather("routed", "sorted", "destinations"),
        pw("product", "mul", &["weights", "routed"]),
        json!({"op":"reduce","kind":"sum","input":"product","out":"total","axis":1}),
        pw("rounded", "cast_bf16", &["total"]),
        pw("gate", "sigmoid", &["shared_gate"]),
        pw("contribution", "mul", &["gate", "shared"]),
        pw("sum", "add", &["rounded", "contribution"]),
        pw("y", "cast_bf16", &["sum"]),
    ];
    s.finish(k, "stage", ["tokens", "1", "1"], 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Sparse exact E4M3 fixture. Five base-eight digits identify a token;
    // three more identify its expert. All other output columns are zero.
    fn digit(id: usize, column: usize) -> f32 {
        ((id >> (3 * column)) & 7) as f32 + 1.
    }

    fn bf16_bits(value: f32) -> u16 {
        assert_eq!(value.to_bits() & 0xffff, 0);
        (value.to_bits() >> 16) as u16
    }

    fn grouped_output(token: usize, expert: usize) -> [u16; 8] {
        // The leading one drives the gate; 448 fixes both block scales at
        // one. SiLU(32) rounds to 32, so the diagonal up weight cancels it.
        let mut x = [1.; 7];
        for (col, v) in x[1..6].iter_mut().enumerate() {
            *v = digit(token, col);
        }
        x[6] = 448.;
        let gate = 32. * x[0];
        let act = x.map(|v| gate / (1. + (-gate).exp()) * (v / 32.));
        assert_eq!(act[6], 448.);
        std::array::from_fn(|col| {
            bf16_bits(if col < 5 {
                act[col + 1]
            } else {
                act[0] * digit(expert, col - 5)
            })
        })
    }

    fn check_permutation(experts: &[usize]) {
        let tokens = experts.len() / 8;
        let chunks = tokens.div_ceil(16);
        let capacity = experts.len().min((experts.len() + 31 * 256).div_ceil(32));
        let mut padded = experts.to_vec();
        padded.resize(128 * chunks, PAD_EXPERT as usize);
        let (groups, tail) = padded.as_chunks::<128>();
        assert!(tail.is_empty());
        let mut counts = [0usize; 256];
        let mut prefix = Vec::new();
        for chunk in groups {
            prefix.push(counts);
            for &expert in chunk {
                if expert < 256 {
                    counts[expert] += 1;
                }
            }
        }
        let mut reference = [0usize; 256];
        for &expert in experts {
            reference[expert] += 1;
        }
        assert_eq!(counts, reference);
        let mut used = 0;
        let ends = counts.map(|n| {
            used += n.div_ceil(32);
            used
        });
        assert!(used <= capacity && capacity <= MAX_TILES as usize);
        let tiles: Vec<_> = (0..capacity)
            .map(|tile| ends.partition_point(|&end| end <= tile))
            .collect();
        assert!(tiles[..used].iter().all(|&id| id < 256));
        assert!(tiles[used..].iter().all(|&id| id == 256));
        let mut destinations = Vec::new();
        for (c, chunk) in groups.iter().enumerate() {
            for (j, &expert) in chunk.iter().enumerate() {
                let local = chunk[..j].iter().filter(|&&e| e == expert).count();
                let dst = if expert < 256 {
                    let offset = if expert == 0 { 0 } else { ends[expert - 1] };
                    offset * 32 + prefix[c][expert] + local
                } else {
                    0
                };
                destinations.push(dst);
            }
        }
        // Only the [T,8] prefix participates in pack and unpack. A real
        // route may itself own row zero, so padding cannot be scattered.
        let (real, tail) = destinations.split_at(tokens * 8);
        assert!(tail.iter().all(|&dst| dst == 0));
        let mut packed = vec![None; 32 * capacity];
        for (slot, &dst) in real.iter().enumerate() {
            assert!(dst < 32 * used);
            assert_eq!(tiles[dst / 32], experts[slot]);
            assert!(packed[dst].replace(slot).is_none());
        }
        let down: Vec<_> = packed
            .iter()
            .enumerate()
            .map(|(row, slot)| slot.map_or([0; 8], |i| grouped_output(i / 8, tiles[row / 32])))
            .collect();
        for (slot, &dst) in real.iter().enumerate() {
            assert_eq!(packed[dst], Some(slot));
            let direct = (experts[slot] << 15) | (slot / 8);
            let expected = std::array::from_fn(|col| bf16_bits(digit(direct, col)));
            assert_eq!(down[dst], expected, "T={tokens}, slot={slot}");
        }
        // One 128-bit output vector per token. The descending rank weights
        // and shared gate sigmoid(0) = 1/2 are exactly representable.
        for (token, ranks) in real.as_chunks::<8>().0.iter().enumerate() {
            let mut vector = [0.0f32; 8];
            for (rank, &dst) in ranks.iter().enumerate() {
                let weight = (8 - rank) as f32 / 64.;
                for (sum, bits) in vector.iter_mut().zip(down[dst]) {
                    let value = f32::from_bits(u32::from(bits) << 16);
                    *sum = weight.mul_add(value, *sum);
                }
            }
            for (col, sum) in vector.into_iter().enumerate() {
                let direct: f32 = (0..8)
                    .map(|rank| {
                        let id = (experts[token * 8 + rank] << 15) | token;
                        digit(id, col) * (8 - rank) as f32
                    })
                    .sum();
                let round = |v: f32| {
                    f32::from_bits((v.to_bits() + 0x7fff + ((v.to_bits() >> 16) & 1)) & 0xffff_0000)
                };
                let shared = col as f32 - 4.;
                let merged = round(0.5_f32.mul_add(shared, round(sum)));
                let expected = round(round(direct / 64.) + shared / 2.);
                assert_eq!(merged, expected, "T={tokens}, token={token}, col={col}");
            }
        }
        let mut expected: Vec<_> = (0..experts.len()).collect();
        expected.sort_by_key(|&i| experts[i]);
        assert!(packed.into_iter().flatten().eq(expected));
    }

    #[test]
    fn moe_pad_experts_16_preserves_real_routes_and_outputs_for_every_tail() {
        for tokens in (17..32).chain([458, 513, 1001, 1025, 2047, 4058, 4094, 4095, 8191]) {
            let ids: Vec<_> = (0..tokens * 8)
                .map(|i| (i / 8 * 31 + i % 8 * 17) % 256)
                .collect();
            check_permutation(&ids);
        }
        // The last real expert is not the sentinel, even in a one-expert batch.
        check_permutation(&[255; 17 * 8]);
    }

    #[test]
    fn moe_pad_experts_16_sentinel_is_excluded_from_real_expert_ids() {
        let pad = pad_experts();
        assert_eq!(pad.spec.params[0]["value_range"]["max"], 255.);
        assert_eq!(pad.spec.params[0]["shape"], json!(["tokens", "8"]));
        assert_eq!(pad.spec.params[1]["shape"], json!(["chunks", "128"]));
        assert!(
            pad.spec
                .math
                .contains(&constant("sentinels", "add", "zeros", 256.))
        );
        for op in [histogram(), sort()] {
            assert_eq!(op.spec.params[0]["value_range"]["max"], 256.);
            assert_eq!(op.spec.params[0]["shape"], pad.spec.params[1]["shape"]);
        }
        assert_eq!(histogram().spec.params[1]["value_range"]["max"], 255.);
        assert_eq!(pack().launch.grid, ["tokens", "1", "1"]);
        assert_eq!(unpack().launch.grid, ["tokens", "8", "1"]);
    }

    #[test]
    fn moe_group_sort_is_stable_for_empty_skewed_and_partial_tiles() {
        for tokens in [16, 24, 31, 32, 33, 64, 96, 1024, 4096, 8192] {
            let ids: Vec<_> = (0..tokens * 8)
                .map(|i| (i / 8 * 31 + i % 8 * 17 + i / 127) % 256)
                .collect();
            check_permutation(&ids);
        }
        // This also exercises the last entry in ceil_tiles, independently of
        // the router's guarantee that a token selects distinct experts.
        check_permutation(&vec![255; MAX_SLOTS as usize]);
    }

    #[test]
    fn moe_pack_e4m3_requires_unique_rows_and_preserves_the_fp8_abi() {
        let p = pack();
        assert_eq!(p.spec.params[2]["elem_invariant"]["kind"], "unique");
        assert_eq!(p.spec.params[0]["dtype"], "e4m3");
        assert_eq!(p.spec.params[3]["dtype"], "e4m3");
        assert_eq!(clear().spec.params[3]["dtype"], "e4m3");
        assert_eq!(p.launch.block, [256, 1, 1]);
        assert_eq!(p.ptx.matches("ld.global.b16").count(), 4);
        assert_eq!(p.ptx.matches("ld.global.f32").count(), 1);
        assert_eq!(p.ptx.matches("st.global.b16").count(), 32);
        assert_eq!(p.ptx.matches("st.global.f32").count(), 8);
        assert_eq!(p.ptx.matches("cvt.rn.f16x2.e4m3x2").count(), 4);
        assert_eq!(p.ptx.matches("cvt.rn.satfinite.e4m3x2.f32").count(), 32);
        let q = crate::moe_stages::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "moe_fp8_quant_act_e4m3")
            .unwrap();
        assert_eq!(q.spec.params[1]["dtype"], "e4m3");
        assert_eq!(q.ptx.matches("st.global.b16").count(), 2);
        assert_eq!(q.ptx.matches("shfl.sync.bfly.b32").count(), 5);
        assert_eq!(q.spec.dims["tokens"]["max"], MAX_BATCH_TOKENS);
        assert_eq!(q.launch.block[0], 128);
    }

    #[test]
    fn moe_group_swiglu_rounds_before_scaling_and_merge_gathers_whole_vectors() {
        let op = crate::moe_stages::kernels()
            .into_iter()
            .find(|k| k.spec.op_name == "moe_group_swiglu")
            .unwrap();
        assert_eq!(op.spec.math[2], pw("x", "cast_bf16", &["product"]));
        let (swiglu, quant) = op.ptx.split_once("abs.f32").unwrap();
        assert_eq!(swiglu.matches("cvt.rn.bf16x2.f32").count(), 4);
        assert_eq!(quant.matches("cvt.rn.satfinite.e4m3x2.f32").count(), 2);
        let unpack = unpack();
        assert!(!unpack.ptx.contains("cvt."));
        let merge = merge();
        assert_eq!(
            merge.spec.math[0],
            gather("routed", "sorted", "destinations")
        );
        for (op, loads) in [(unpack, 1), (merge, 9)] {
            assert_eq!(op.ptx.matches("ld.global.v4.b32").count(), loads);
            assert_eq!(op.ptx.matches("st.global.v4.b32").count(), 1);
        }
    }
}
