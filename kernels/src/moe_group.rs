//! Stable, device-only counting sort. Each 128-slot chunk covers 16 tokens.
//! All *_ids inputs other than routing data are immutable zero-based iotas.
//! Counts and row offsets are exact integers in FP32 (at most 81920).
use crate::common::*;
use crate::moe_mma::{MAX_ROWS, MAX_ROWS_M64, MAX_TILES, MAX_TILES_M64};
use serde_json::json;

const MAX_CHUNKS: u32 = MAX_BATCH_TOKENS / 16;
const MAX_SLOTS: u32 = MAX_BATCH_TOKENS * 8;
const GROUP: u32 = 16;
const MAX_GROUPS: u32 = MAX_CHUNKS / GROUP;
const PAD_EXPERT: u32 = 256;

pub fn kernels() -> Vec<Kernel> {
    vec![
        pad_experts(),
        histogram(),
        prefix(),
        counts(),
        sizes(),
        offsets(32),
        offsets(64),
        sort(32),
        sort(64),
        tiles(),
        init(32),
        init(64),
        clear(32),
        clear(64),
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

// Preserve the four contiguous elements in each lane through the reduction.
fn reduce_slots(s: &mut OpSpec, width: &str, out: &str) {
    s.math
        .push(reshape("lanes", "matches", &["chunks", width, "32", "4"]));
    for j in 0..4 {
        s.math.push(slice(&format!("v{j}"), "lanes", 3, j, j + 1));
    }
    s.math.extend([
        pw("pair", "add", &["v0", "v1"]),
        pw("triple", "add", &["pair", "v2"]),
        pw("local", "add", &["triple", "v3"]),
        reshape("terms", "local", &["chunks", width, "32"]),
        json!({"op":"reduce","input":"terms","out":out,"axis":2,"kind":"sum"}),
    ]);
}

// Each warp reads the chunk once and reuses it for four bins or four ranks.
fn slot_vector(k: &mut KernelBuilder, chunk: Reg32, experts: Reg64) -> [Reg32; 4] {
    let lane = k.laneid();
    let p = k.global_addr_2d(experts, chunk, 512, lane, 16);
    k.ld_global_v4_b32(p, 0)
}

fn histogram() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_histogram");
    let experts = s.ids(&mut k, "experts", &["chunks", "128"], PAD_EXPERT + 1);
    let ids = s.ids(&mut k, "expert_ids", &["256"], 256);
    let hist = s.buffer(&mut k, "hist", "f32", &["chunks", "256"], "out", None);
    s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let chunk = k.ctaid_x();
    let group = k.ctaid_y();
    let warp = k.warpid();
    let stripe = k.mad_lo_u32_imm(group, 4, warp);
    let p = k.global_addr_1d(ids, stripe, 16);
    let experts = slot_vector(&mut k, chunk, experts).map(|id| k.cvt_rn_f32_u32(id));
    let zero = k.const_f32(0.);
    let one = k.const_f32(1.);
    let counts = k.ld_global_v4_b32(p, 0).map(|e| {
        let e = k.cvt_rn_f32_u32(e);
        let mut count = zero;
        for id in experts {
            let matches = k.setp_eq_f32(e, id);
            let inc = k.selp_f32(one, zero, matches);
            count = k.add_f32(count, inc);
        }
        k.warp_reduce_sum_f32(count)
    });
    let lane = k.laneid();
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let dst = k.global_addr_2d(hist, chunk, 1024, stripe, 16);
        k.st_global_v4_f32(dst, 0, counts);
    });
    s.math = vec![
        reshape("ids", "expert_ids", &["1", "256", "1"]),
        reshape("slots", "experts", &["chunks", "1", "128"]),
        pw("matches", "cmp_eq", &["ids", "slots"]),
    ];
    reduce_slots(&mut s, "256", "hist");
    s.finish(k, "stage", ["chunks", "16", "1"], 128)
}

// Contiguous lanes own adjacent experts. Issue every independent load before
// the first store; interleaving them serializes memory accesses in native code.
fn scan(
    k: &mut KernelBuilder,
    input: Reg64,
    output: Reg64,
    end: Reg32,
    expert: Reg32,
    start: Reg32,
    rows: u32,
) -> RegF32 {
    let mut sum = k.const_f32(0.);
    let mut outputs = Vec::new();
    for i in 0..rows {
        let row = k.add_u32_imm(start, i);
        let idx = k.mad_lo_u32_imm(row, 256, expert);
        outputs.push((idx, sum));
        let valid = k.setp_lt_u32(row, end);
        let v = k.const_f32(0.);
        k.if_then(valid, |k| {
            let x = load_f32(k, input, idx);
            k.assign_f32(v, x);
        });
        sum = k.add_f32(sum, v);
    }
    for (idx, v) in outputs {
        store_f32(k, output, idx, v);
    }
    sum
}

// The OpSpec has no scan primitive. Concatenate the exclusive running sums,
// leaving the inclusive last sum for the next level or the expert count.
fn scan_math(s: &mut OpSpec, input: &str, axis: u32, rows: u32) {
    s.math.extend([
        slice("first", input, axis, 0, 1),
        constant("s0", "scale", "first", 0.),
    ]);
    let mut parts = Vec::new();
    for i in 0..rows {
        let bin = format!("h{i}");
        let part = format!("s{i}");
        s.math.push(slice(&bin, input, axis, i, i + 1));
        s.math
            .push(pw(&format!("s{}", i + 1), "add", &[&part, &bin]));
        parts.push(part);
    }
    s.math
        .push(json!({"op":"concat","out":"parts","axis":axis,"inputs":parts}));
}

// Scan each group of sixteen chunks independently, including a virtual
// zero suffix for the last (possibly partial) group.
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
    let local = s.buffer(&mut k, "local", "f32", &["groups", "4096"], "out", None);
    let sums = s.buffer(&mut k, "sums", "f32", &["groups", "256"], "out", None);
    let chunks = s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    s.dim(&mut k, "groups", 1, MAX_GROUPS);
    let g = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let e = k.mad_lo_u32_imm(tile, 32, tid);
    let start = k.mul_lo_u32_imm(g, GROUP);
    let sum = scan(&mut k, hist, local, chunks, e, start, GROUP);
    let idx = k.mad_lo_u32_imm(g, 256, e);
    store_f32(&mut k, sums, idx, sum);
    s.math.extend([
        slice("head", "hist", 0, 0, 1),
        constant("zero", "scale", "head", 0.),
        json!({"op":"concat","out":"tail","axis":0,"inputs":vec!["zero";15]}),
        json!({"op":"concat","out":"padded","axis":0,"inputs":["hist","tail"]}),
        json!({"op":"slice","out":"aligned","input":"padded","axis":0,"start":"0","end":"16*groups"}),
        reshape("bins", "aligned", &["groups", "16", "256"]),
    ]);
    scan_math(&mut s, "bins", 1, GROUP);
    s.math.extend([
        reshape("local", "parts", &["groups", "4096"]),
        reshape("sums", "s16", &["groups", "256"]),
    ]);
    s.finish(k, "stage", ["groups", "8", "1"], 32)
}

// Eight warps each scan the at most 32 subtotals for 32 contiguous experts.
// The final running sum is the expert count. Sort adds the two prefix levels.
fn counts() -> Kernel {
    let (mut s, mut k) = OpSpec::new("moe_group_counts");
    let sums = s.buffer(
        &mut k,
        "sums",
        "f32",
        &["groups", "256"],
        "in",
        Some((0., 2048.)),
    );
    let dst = s.buffer(&mut k, "bases", "f32", &["8192"], "out", None);
    let totals = s.buffer(&mut k, "counts", "u32", &["256"], "out", None);
    let groups = s.dim(&mut k, "groups", 1, MAX_GROUPS);
    let tile = k.ctaid_x();
    let tid = k.tid_x();
    let e = k.mad_lo_u32_imm(tile, 32, tid);
    let start = k.const_u32(0);
    let sum = scan(&mut k, sums, dst, groups, e, start, MAX_GROUPS);
    let out = k.global_addr_1d(totals, e, 4);
    let v = k.cvt_rni_s32_f32(sum);
    k.st_global_u32(out, v);
    s.math.extend([
        slice("head", "sums", 0, 0, 1),
        constant("zero", "scale", "head", 0.),
        json!({"op":"concat","out":"tail","axis":0,"inputs":vec!["zero";31]}),
        json!({"op":"concat","out":"padded","axis":0,"inputs":["sums","tail"]}),
    ]);
    scan_math(&mut s, "padded", 0, MAX_GROUPS);
    s.math.extend([
        reshape("bases", "parts", &["8192"]),
        reshape("counts", "s32", &["256"]),
    ]);
    s.finish(k, "stage", ["8", "1", "1"], 32)
}

// ceil_tiles[n] = ceil(n / tile_rows), including n=0 and all slots on one expert.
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

fn offsets(tile_rows: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if tile_rows == 64 {
        "moe_group_offsets_m64"
    } else {
        "moe_group_offsets"
    });
    let sizes = s.buffer(&mut k, "sizes", "f32", &["256"], "in", Some((0., 8192.)));
    let ids = s.ids(&mut k, "expert_ids", &["256"], 256);
    let counts = s.ids(&mut k, "counts", &["256"], MAX_SLOTS + 1);
    let m = tile_rows.to_string();
    let rows = s.ids(&mut k, "row_ids", &[&m], tile_rows);
    let pads = s.buffer(&mut k, "pad_rows", "u32", &["256", &m], "out", None);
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
    let size = load_f32(&mut k, sizes, expert);
    let lo = k.cvt_rni_s32_f32(lo);
    let lo = k.cvt_rn_f32_u32(lo);
    let hi = k.add_f32(lo, size);
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        store_f32(k, offsets, expert, lo);
        store_f32(k, ends, expert, hi);
    });
    // Emit one candidate per row in the last tile. Empty and full tiles
    // emit nothing but the null scatter index.
    let (slot, first) = if tile_rows == 64 {
        (tid, k.setp_lt_u32_imm(tid, tile_rows))
    } else {
        let lane = k.laneid();
        let warp = k.warpid();
        (lane, k.setp_eq_u32_imm(warp, 0))
    };
    k.if_then(first, |k| {
        let count = id_at(k, counts, expert);
        let count = k.cvt_rn_f32_u32(count);
        let r = id_at(k, rows, slot);
        let r = k.cvt_rn_f32_u32(r);
        let base = k.mul_f32_imm(lo, tile_rows as f32);
        let end = k.mul_f32_imm(size, tile_rows as f32);
        let index = k.add_f32(count, r);
        let row = k.add_f32(base, index);
        let pad = k.setp_lt_f32(index, end);
        let factor = k.selp_f32(one, zero, pad);
        let value = k.mul_f32(row, factor);
        let id = k.cvt_rni_s32_f32(value);
        let p = k.global_addr_2d(pads, expert, tile_rows * 4, slot, 4);
        k.st_global_u32(p, id);
    });
    s.math = vec![
        reshape("rows", "expert_ids", &["256", "1"]),
        reshape("cols", "expert_ids", &["1", "256"]),
        pw("lt", "cmp_lt", &["cols", "rows"]),
        pw("prior", "mul", &["lt", "sizes"]),
        json!({"op":"reduce","input":"prior","out":"offsets","axis":1,"kind":"sum"}),
        pw("ends", "add", &["offsets", "sizes"]),
        constant("base", "scale", "offsets", f64::from(tile_rows)),
        constant("bound", "scale", "sizes", f64::from(tile_rows)),
        reshape("bases", "base", &["256", "1"]),
        reshape("starts", "counts", &["256", "1"]),
        reshape("bounds", "bound", &["256", "1"]),
        pw("indices", "add", &["starts", "row_ids"]),
        pw("candidates", "add", &["bases", "indices"]),
        pw("valid", "cmp_lt", &["indices", "bounds"]),
        pw("pad_rows", "mul", &["candidates", "valid"]),
    ];
    s.finish(k, "stage", ["256", "1", "1"], 256)
}

// For each slot, add its exclusive rank within the chunk to the matching
// expert's prior chunk count and padded starting row. No atomic allocation.
fn sort(tile_rows: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if tile_rows == 64 {
        "moe_group_sort_m64"
    } else {
        "moe_group_sort"
    });
    let experts = s.ids(&mut k, "experts", &["chunks", "128"], PAD_EXPERT + 1);
    let prefix = s.buffer(
        &mut k,
        "prefix",
        "f32",
        &["chunks", "256"],
        "in",
        Some((0., f64::from(MAX_SLOTS))),
    );
    let bases = s.buffer(
        &mut k,
        "bases",
        "f32",
        &["32", "256"],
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
    let group = k.ctaid_y();
    let warp = k.warpid();
    let stripe = k.mad_lo_u32_imm(group, 4, warp);
    let tid = k.laneid();
    let addr = k.global_addr_1d(ids, tid, 16);
    let earlier = k.ld_global_v4_b32(addr, 0).map(|j| k.cvt_rn_f32_u32(j));
    let peers = slot_vector(&mut k, chunk, experts).map(|id| k.cvt_rn_f32_u32(id));
    let results = [0, 1, 2, 3].map(|off| {
        let off = k.const_u32(off);
        let pos = k.mad_lo_u32_imm(stripe, 4, off);
        let slot = k.mad_lo_u32_imm(chunk, 128, pos);
        let e = id_at(&mut k, experts, slot);
        // No 256-wide table may be indexed by the virtual sentinel.
        let valid = k.setp_lt_u32_imm(e, PAD_EXPERT);
        let base = k.const_f32(0.);
        let across = k.const_f32(0.);
        let coarse = k.const_f32(0.);
        k.if_then(valid, |k| {
            let offset = load_f32(k, offsets, e);
            let entry = k.mad_lo_u32_imm(chunk, 256, e);
            let prior = load_f32(k, prefix, entry);
            k.assign_f32(base, offset);
            k.assign_f32(across, prior);
            let group = k.shr_u32_imm(chunk, 4);
            let idx = k.mad_lo_u32_imm(group, 256, e);
            let extra = load_f32(k, bases, idx);
            k.assign_f32(coarse, extra);
        });
        let row = id_at(&mut k, ids, pos);
        let row = k.cvt_rn_f32_u32(row);
        let zero = k.const_f32(0.);
        let one = k.const_f32(1.);
        let mut count = zero;
        let expert = k.cvt_rn_f32_u32(e);
        for (id, j) in peers.into_iter().zip(earlier) {
            let lt = k.setp_lt_f32(j, row);
            let eq = k.setp_eq_f32(expert, id);
            let a = k.selp_f32(one, zero, lt);
            let b = k.selp_f32(one, zero, eq);
            count = k.fma_f32(a, b, count);
        }
        let count = k.warp_reduce_sum_f32(count);
        let block = k.mul_f32_imm(base, tile_rows as f32);
        let row = k.add_f32(block, across);
        let row = k.add_f32(row, coarse);
        let within = k.selp_f32(count, zero, valid);
        let row = k.add_f32(row, within);
        k.cvt_rni_s32_f32(row)
    });
    let leader = k.setp_eq_u32_imm(tid, 0);
    k.if_then(leader, |k| {
        let out = k.global_addr_2d(dst, chunk, 512, stripe, 16);
        k.st_global_v4_b32(out, 0, results);
    });
    s.math = vec![
        reshape("rows", "slot_ids", &["128", "1"]),
        reshape("cols", "slot_ids", &["1", "128"]),
        pw("lt", "cmp_lt", &["cols", "rows"]),
        reshape("lhs", "experts", &["chunks", "128", "1"]),
        reshape("rhs", "experts", &["chunks", "1", "128"]),
        pw("eq", "cmp_eq", &["lhs", "rhs"]),
        pw("matches", "mul", &["lt", "eq"]),
    ];
    reduce_slots(&mut s, "128", "count");
    s.math.extend([
        constant("valid", "cmp_lt", "experts", f64::from(PAD_EXPERT)),
        masked("within", "valid", "count"),
        slice("first_tile", "offsets", 0, 0, 1),
        constant("zero_tile", "scale", "first_tile", 0.),
        json!({"op":"concat","out":"padded_offsets","inputs":["offsets","zero_tile"],"axis":0}),
        slice("first_col", "prefix", 1, 0, 1),
        constant("zero_col", "scale", "first_col", 0.),
        json!({"op":"concat","out":"padded_prefix","inputs":["prefix","zero_col"],"axis":1}),
        gather("tile", "padded_offsets", "experts"),
        constant("base", "scale", "tile", f64::from(tile_rows)),
        json!({"op":"gather","table":"padded_prefix","indices":"experts","out":"across","axis":1,"batch_dims":1}),
        reshape("groups", "bases", &["32", "1", "256"]),
        json!({"op":"concat","out":"repeated","inputs":vec!["groups";16],"axis":1}),
        reshape("expanded", "repeated", &["512", "256"]),
        json!({"op":"slice","out":"active","input":"expanded","axis":0,"start":"0","end":"chunks"}),
        json!({"op":"concat","out":"padded_bases","inputs":["active","zero_col"],"axis":1}),
        json!({"op":"gather","table":"padded_bases","indices":"experts","out":"coarse","axis":1,"batch_dims":1}),
        pw("partial", "add", &["base", "across"]),
        pw("start", "add", &["partial", "coarse"]),
        pw("destinations", "add", &["start", "within"]),
    ]);
    s.finish(k, "stage", ["chunks", "8", "1"], 128)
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

fn zero_row(
    k: &mut KernelBuilder,
    columns: Reg64,
    sorted: Reg64,
    scales: Reg64,
    row: Reg32,
    base: Reg32,
    tid: Reg32,
) {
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
        let a = zero(k, lo);
        let b = zero(k, hi);
        k.st_global_f32x2_as_e4m3x2(p, b, a);
    }
    let leader = k.setp_lt_u32_imm(tid, 16);
    k.if_then(leader, |k| {
        let dst = k.global_addr_2d(scales, row, 64, tid, 4);
        let z = zero(k, tid);
        k.st_global_f32(dst, z);
    });
}

// Broadcast the three iota axes to specify a dense zero tensor. Integer
// multiplication by zero lets ptxas eliminate all index loads in this stage.
fn init(tile_rows: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if tile_rows == 64 {
        "moe_group_init_m64"
    } else {
        "moe_group_init"
    });
    let m = tile_rows.to_string();
    let padded = format!("{m}*tiles");
    let max_tiles = if tile_rows == 64 {
        MAX_TILES_M64
    } else {
        MAX_TILES
    };
    let tiles = s.ids(&mut k, "tile_ids", &["tiles", "1", "1"], max_tiles);
    let rows = s.ids(&mut k, "row_ids", &["1", &m, "1"], tile_rows);
    let columns = s.ids(&mut k, "column_ids", &["1", "1", "2048"], 2048);
    let sorted = s.buffer(
        &mut k,
        "sorted",
        "e4m3",
        &["tiles", &m, "2048"],
        "out",
        None,
    );
    let scales = s.buffer(&mut k, "scales", "f32", &[&padded, "16"], "out", None);
    s.dim(&mut k, "tiles", 1, max_tiles);
    let tile = k.ctaid_x();
    let r = k.ctaid_y();
    let row = k.mad_lo_u32_imm(tile, tile_rows, r);
    let tid = k.tid_x();
    let t = id_at(&mut k, tiles, tile);
    let r = id_at(&mut k, rows, r);
    let base = k.add_u32(t, r);
    zero_row(&mut k, columns, sorted, scales, row, base, tid);
    s.math = vec![
        pw("rows", "add", &["tile_ids", "row_ids"]),
        pw("all", "add", &["rows", "column_ids"]),
        constant("sorted", "scale", "all", 0.),
        slice("head", "sorted", 2, 0, 16),
        reshape("scales", "head", &[&padded, "16"]),
    ];
    s.finish(k, "stage", ["tiles", &m, "1"], 256)
}

// The first layer initializes the storage. Later layers overwrite only unfilled
// rows of live tiles. Row zero is always a real route, never padding.
fn clear(tile_rows: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if tile_rows == 64 {
        "moe_group_clear_m64"
    } else {
        "moe_group_clear"
    });
    let m = tile_rows.to_string();
    let max_rows = if tile_rows == 64 {
        MAX_ROWS_M64
    } else {
        MAX_ROWS
    };
    let pads = s.destinations(&mut k, "pad_rows", &["256", &m], max_rows, true);
    let columns = s.ids(&mut k, "column_ids", &["1", "1", "2048"], 2048);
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
    let end = s.dim(&mut k, "padded_rows", 1, max_rows);
    let expert = k.ctaid_x();
    let slot = k.ctaid_y();
    let i = k.mad_lo_u32_imm(expert, tile_rows, slot);
    let row = id_at(&mut k, pads, i);
    let nonzero = k.setp_ne_u32_imm(row, 0);
    let bounded = k.setp_lt_u32(row, end);
    let valid = k.and_pred(nonzero, bounded);
    let tid = k.tid_x();
    k.if_then(valid, |k| {
        zero_row(k, columns, sorted, scales, row, row, tid)
    });
    s.math = vec![
        reshape("rows", "pad_rows", &["256", &m, "1"]),
        pw("all", "add", &["rows", "column_ids"]),
        constant("zeros", "scale", "all", 0.),
        slice("head", "zeros", 2, 0, 16),
        scatter("sorted", "pad_rows", "zeros", true),
        scatter("scales", "pad_rows", "head", true),
    ];
    s.finish(k, "stage", ["256", &m, "1"], 256)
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
    let ids = s.destinations(
        &mut k,
        "destinations",
        &["tokens", "8"],
        MAX_ROWS_M64,
        false,
    );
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
    let padded_rows = s.dim(&mut k, "padded_rows", 1, MAX_ROWS_M64);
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
    let sorted = s.bf16(&mut k, "sorted", &[&MAX_ROWS_M64.to_string(), "2048"], "in");
    let ids = s.ids(&mut k, "destinations", &["tokens", "8"], MAX_ROWS_M64);
    let weights = s.buffer(
        &mut k,
        "weights",
        "bf16",
        &["tokens", "8"],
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
    let p = k.global_addr_1d(weights, t, 16);
    let factors = load8(&mut k, p, 0);
    for (rank, wt) in (0..8).zip(factors) {
        let rank = k.const_u32(rank);
        let slot = k.mad_lo_u32_imm(t, 8, rank);
        let src = id_at(&mut k, ids, slot);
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
    for pair in sum.as_chunks_mut::<2>().0 {
        let bits = k.cvt_rn_bf16x2_f32(pair[1], pair[0]);
        (pair[0], pair[1]) = k.unpack_bf16x2_to_f32(bits);
    }
    let result = std::array::from_fn(|i| k.fma_f32(gate, values[i], sum[i]));
    let dst = k.global_addr_2d(y, t, 4096, tid, 16);
    store8(&mut k, dst, 0, result);
    s.math = vec![
        gather("routed", "sorted", "destinations"),
        reshape("factors", "weights", &["tokens", "8", "1"]),
        pw("product", "mul", &["factors", "routed"]),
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
        for tile_rows in [32, 64] {
            check_tiled_permutation(experts, tile_rows);
        }
    }

    fn check_tiled_permutation(experts: &[usize], tile_rows: usize) {
        let tokens = experts.len() / 8;
        let chunks = tokens.div_ceil(16);
        let capacity = experts
            .len()
            .min((experts.len() + (tile_rows - 1) * 256).div_ceil(tile_rows));
        let mut padded = experts.to_vec();
        padded.resize(128 * chunks, PAD_EXPERT as usize);
        let (groups, tail) = padded.as_chunks::<128>();
        assert!(tail.is_empty());
        let mut counts = [0usize; 256];
        let mut bases = Vec::new();
        let mut prefix = Vec::new();
        for group in groups.chunks(GROUP as usize) {
            bases.push(counts);
            let mut sums = [0usize; 256];
            for chunk in group {
                prefix.push(sums);
                for &expert in chunk {
                    if expert < 256 {
                        sums[expert] += 1;
                    }
                }
            }
            for (total, subtotal) in counts.iter_mut().zip(sums) {
                *total += subtotal;
            }
        }
        let mut reference = [0usize; 256];
        for &expert in experts {
            reference[expert] += 1;
        }
        assert_eq!(counts, reference);
        let mut used = 0;
        let ends = counts.map(|n| {
            used += n.div_ceil(tile_rows);
            used
        });
        let max_tiles = if tile_rows == 64 {
            MAX_TILES_M64
        } else {
            MAX_TILES
        };
        assert!(used <= capacity && capacity <= max_tiles as usize);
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
                    offset * tile_rows
                        + bases[c / GROUP as usize][expert]
                        + prefix[c][expert]
                        + local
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
        let mut packed = vec![None; tile_rows * capacity];
        for (slot, &dst) in real.iter().enumerate() {
            assert!(dst < tile_rows * used);
            assert_eq!(tiles[dst / tile_rows], experts[slot]);
            assert!(packed[dst].replace(slot).is_none());
        }
        // A previously used row may now be padding. Mark exactly the rows
        // that sparse clear will change, starting from an arbitrary old tile.
        let mut cleared = vec![false; tile_rows * capacity];
        for (e, count) in counts.into_iter().enumerate() {
            let size = count.div_ceil(tile_rows);
            let base = tile_rows * (ends[e] - size);
            for lane in 0..tile_rows {
                let index = count + lane;
                let row = (base + index) * usize::from(index < size * tile_rows);
                if row != 0 {
                    assert_eq!(tiles[row / tile_rows], e);
                    assert!(!std::mem::replace(&mut cleared[row], true));
                }
            }
        }
        for (row, &slot) in packed.iter().enumerate() {
            assert_eq!(cleared[row], row < tile_rows * used && slot.is_none());
        }
        let down: Vec<_> = packed
            .iter()
            .enumerate()
            .map(|(row, slot)| {
                slot.map_or([0; 8], |i| grouped_output(i / 8, tiles[row / tile_rows]))
            })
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
        for op in [histogram(), sort(32), sort(64)] {
            assert_eq!(op.spec.params[0]["value_range"]["max"], 256.);
            assert_eq!(op.spec.params[0]["shape"], pad.spec.params[1]["shape"]);
        }
        assert_eq!(histogram().spec.params[1]["value_range"]["max"], 255.);
        assert_eq!(pack().launch.grid, ["tokens", "1", "1"]);
        assert_eq!(unpack().launch.grid, ["tokens", "8", "1"]);
    }

    #[test]
    fn moe_group_sort_is_stable_for_empty_skewed_and_partial_tiles() {
        for tokens in [
            16, 24, 31, 32, 33, 64, 96, 255, 256, 257, 511, 512, 1024, 4096, 4097, 8192,
        ] {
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
    fn moe_group_offsets_cover_the_maximum_padding_at_full_capacity() {
        // 255 experts with 257 routes and one with one route: every expert
        // needs a last tile with exactly one real row at both tile sizes.
        let mut ids: Vec<_> = (0..65_535).map(|slot| slot % 255).collect();
        ids.push(255);
        check_permutation(&ids);
    }

    #[test]
    fn moe_group_prefix_and_counts_issue_bounded_loads_before_stores() {
        for (op, rows, grid) in [
            (prefix(), GROUP, ["groups", "8", "1"]),
            (counts(), MAX_GROUPS, ["8", "1", "1"]),
        ] {
            assert_eq!(op.launch.grid, grid);
            assert_eq!(op.launch.block, [32, 1, 1]);
            let (loads, stores) = op.ptx.split_once("st.global").unwrap();
            assert_eq!(loads.matches("ld.global.f32").count(), rows as usize);
            assert!(!stores.contains("ld.global"));
            assert!(!op.ptx.contains("L_LOOP_"));
        }
        for op in [histogram(), sort(32), sort(64)] {
            assert_eq!(op.ptx.matches("ld.global.v4.b32").count(), 2);
            assert_eq!(op.ptx.matches("st.global.v4.").count(), 1);
            assert!(!op.ptx.contains("bar.sync"));
            assert!(!op.ptx.contains(".shared"));
        }
    }

    #[test]
    fn moe_group_clear_skips_null_rows_for_both_scatter_outputs() {
        for rows in [32, 64] {
            let op = clear(rows);
            assert_eq!(
                op.spec.params[0]["elem_invariant"],
                json!({"kind":"unique_except","value":0})
            );
            assert_eq!(
                op.spec.params[0]["shape"],
                offsets(rows).spec.params[4]["shape"]
            );
            assert_eq!(op.launch.grid, ["256", &rows.to_string(), "1"]);
            for (index, name) in [(2, "sorted"), (3, "scales")] {
                assert_eq!(op.spec.params[index]["access"], "in_out");
                assert_eq!(
                    op.spec.params[index]["shape"],
                    pack().spec.params[index + 1]["shape"]
                );
                let output = op.spec.math.iter().find(|m| m["out"] == name).unwrap();
                assert_eq!(output["op"], "scatter");
                assert_eq!(output["null_index"], 0);
            }
        }
    }

    #[test]
    fn moe_pack_e4m3_requires_unique_rows_and_preserves_the_fp8_abi() {
        let p = pack();
        assert_eq!(p.spec.params[2]["elem_invariant"]["kind"], "unique");
        assert_eq!(p.spec.params[0]["dtype"], "e4m3");
        assert_eq!(p.spec.params[3]["dtype"], "e4m3");
        for rows in [32, 64] {
            assert_eq!(init(rows).spec.params[3]["dtype"], "e4m3");
            assert_eq!(clear(rows).spec.params[2]["dtype"], "e4m3");
        }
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
        assert_eq!(swiglu.matches("cvt.rn.bf16x2.f32").count(), 2);
        assert_eq!(op.spec.math[4]["perm"], json!([0, 1, 3, 2, 4]));
        let mut seen = [false; 128];
        for lane in 0..32 {
            for offset in [0, 1, 64, 65] {
                assert!(!std::mem::replace(&mut seen[2 * lane + offset], true));
            }
        }
        assert!(seen.iter().all(|&v| v));
        assert_eq!(quant.matches("cvt.rn.satfinite.e4m3x2.f32").count(), 2);
        let unpack = unpack();
        assert!(!unpack.ptx.contains("cvt."));
        let merge = merge();
        assert_eq!(
            merge.spec.math[0],
            gather("routed", "sorted", "destinations")
        );
        assert_eq!(merge.ptx.matches("cvt.rn.bf16x2.f32").count(), 8);
        assert_eq!(merge.ptx.matches("ld.global.b16").count(), 1);
        for (op, loads) in [(unpack, 1), (merge, 10)] {
            assert_eq!(op.ptx.matches("ld.global.v4.b32").count(), loads);
            assert_eq!(op.ptx.matches("st.global.v4.b32").count(), 1);
        }
    }
}
