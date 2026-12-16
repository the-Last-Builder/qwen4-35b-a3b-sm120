//! Batched BF16 products. Each 32 x 32 panel is one cooperative 16-byte
//! copy per thread; a warp computes two adjacent 16 x 8 fragments.
use super::*;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

const SW: SwizzleLayout = SwizzleLayout::Xor64B;
const THREADS: u32 = 128;
type Pair = [MmaAcc; 2];

fn addr(k: &mut KernelBuilder, panel: &SmemRegion, row: Reg32, col: Reg32) -> Reg32 {
    let base = k.smem_base(panel);
    let r = k.mul_lo_u32_imm(row, SW.row_bytes());
    let p = k.add_u32(base, r);
    let p = k.add_u32(p, col);
    let sw = k.and_b32_imm(row, SW.row_mask());
    let sw = k.shl_b32_imm(sw, 4);
    k.xor_b32(p, sw)
}

struct Tile {
    copy_r: Reg32,
    copy_c: Reg32,
    m: Reg32,
    n: Reg32,
    low: Reg32,
    high: Reg32,
    row: Reg32,
    col: Reg32,
}

impl Tile {
    fn new(k: &mut KernelBuilder, r: Reg32, c: Reg32) -> Self {
        let warp = k.warpid();
        let lane = k.laneid();
        let lo = k.and_b32_imm(lane, 7);
        let hi = k.shr_u32_imm(lane, 3);
        let copy_r = k.mad_lo_u32_imm(warp, 8, lo);
        let copy_c = k.shl_b32_imm(hi, 4);
        let wm = k.shr_u32_imm(warp, 1);
        let wn = k.and_b32_imm(warp, 1);
        let m = k.mul_lo_u32_imm(wm, 16);
        let n = k.mul_lo_u32_imm(wn, 16);
        let low = k.and_b32_imm(lane, 15);
        let high = k.shr_u32_imm(lane, 4);
        let high = k.shl_b32_imm(high, 4);
        let gid = k.shr_u32_imm(lane, 2);
        let pair = k.and_b32_imm(lane, 3);
        let row = k.add_u32(r, m);
        let row = k.add_u32(row, gid);
        let col = k.add_u32(c, n);
        let col = k.mad_lo_u32_imm(pair, 2, col);
        Self {
            copy_r,
            copy_c,
            m,
            n,
            low,
            high,
            row,
            col,
        }
    }

    fn copy(
        &self,
        k: &mut KernelBuilder,
        name: &str,
        src: Reg64,
        row: Reg32,
        col: Reg32,
        width: u32,
    ) -> SmemRegion {
        let panel = k.declare_shared(name, SW.align(), "b8", 1, 32 * SW.row_bytes());
        let dst = addr(k, &panel, self.copy_r, self.copy_c);
        let row = k.add_u32(row, self.copy_r);
        let col = k.mad_lo_u32_imm(col, 2, self.copy_c);
        let p = k.global_addr_2d(src, row, width * 2, col, 1);
        let bytes = k.const_u32(16);
        k.cp_async_16b_zfill(dst, p, bytes);
        panel
    }

    fn lhs(&self, k: &mut KernelBuilder, panel: &SmemRegion, step: u32) -> [Reg32; 4] {
        let row = k.add_u32(self.m, self.low);
        let col = k.add_u32_imm(self.high, step * 32);
        let p = addr(k, panel, row, col);
        k.ldmatrix_x4_b16(p)
    }

    // B is stored as [N,K]. Each horizontal pair feeds one MMA.
    fn rhs(&self, k: &mut KernelBuilder, panel: &SmemRegion, step: u32) -> [Reg32; 4] {
        let row = k.add_u32(self.low, self.n);
        let col = k.add_u32_imm(self.high, step * 32);
        let p = addr(k, panel, row, col);
        let [x, y, z, w] = k.ldmatrix_x4_b16(p);
        [x, z, y, w]
    }

    fn pairs(
        &self,
        k: &mut KernelBuilder,
        acc: Pair,
        mut f: impl FnMut(&mut KernelBuilder, Reg32, Reg32, [RegF32; 2]),
    ) {
        for (i, part) in acc.into_iter().enumerate() {
            let col = k.add_u32_imm(self.col, 8 * i as u32);
            let [a, b, c, d] = part.regs();
            f(k, self.row, col, [a, b]);
            let row = k.add_u32_imm(self.row, 8);
            f(k, row, col, [c, d]);
        }
    }
}

fn accumulate(k: &mut KernelBuilder, dst: &mut Pair, a: [Reg32; 4], b: [Reg32; 4]) {
    dst[0].mma_bf16(k, a, [b[0], b[1]]);
    dst[1].mma_bf16(k, a, [b[2], b[3]]);
}

fn store_pair(k: &mut KernelBuilder, p: Reg64, [lo, hi]: [RegF32; 2]) {
    let pair = k.cvt_rn_bf16x2_f32(hi, lo);
    k.st_global_b32(p, pair);
}

fn store_fp32(k: &mut KernelBuilder, p: Reg64, [lo, hi]: [RegF32; 2]) {
    k.st_global_f32(p, lo);
    let p = k.add_u64_imm(p, 4);
    k.st_global_f32(p, hi);
}

pub(super) fn gram() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_gram_mma");
    let [q, key] =
        ["q_chunk", "k_chunk"].map(|name| s.bf16(&mut k, name, &["1024*chunks", "128"], "in"));
    let logs = s.buffer(
        &mut k,
        "prefix",
        "f32",
        &["32*chunks", "64"],
        "in",
        Some((-2e14, 0.)),
    );
    let beta = s.buffer(
        &mut k,
        "beta_chunk",
        "f32",
        &["32*chunks", "64"],
        "in",
        Some((0., 1.)),
    );
    let ranks = s.ids(&mut k, "ranks", &["64"], 64);
    let kk = output(&mut s, &mut k, "a_kk", &["32*chunks", "64", "64"]);
    let qk = s.bf16(&mut k, "a_qk", &["32*chunks", "64", "64"], "out");
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let row = k.ctaid_y();
    let col = k.ctaid_z();
    let pair = k.shr_u32_imm(bh, 1);
    let token = k.mul_lo_u32_imm(row, 32);
    let r = k.mad_lo_u32_imm(bh, 64, token);
    let c = k.mul_lo_u32_imm(col, 32);
    let start = k.mad_lo_u32_imm(pair, 64, token);
    let n = k.mad_lo_u32_imm(pair, 64, c);
    let tile = Tile::new(&mut k, r, c);
    // Commit each K=64 half separately: the first two panels can feed
    // HMMA while the second group is still in flight.
    let stages = [0, 1, 2, 3].map(|i| {
        let col = k.const_u32(i * 32);
        let panels = [(key, start), (q, start), (key, n)];
        let panels = std::array::from_fn::<_, 3, _>(|j| {
            tile.copy(
                &mut k,
                &format!("p{i}_{j}"),
                panels[j].0,
                panels[j].1,
                col,
                128,
            )
        });
        if i % 2 == 1 {
            k.cp_async_commit_group();
        }
        panels
    });
    let mut acc: [Pair; 2] = std::array::from_fn(|_| std::array::from_fn(|_| MmaAcc::zero(&mut k)));
    for (i, [a, q, b]) in stages.iter().enumerate() {
        if i % 2 == 0 {
            k.cp_async_wait_group(1 - i as u32 / 2);
            k.bar_sync();
        }
        for j in 0..2 {
            let bf = tile.rhs(&mut k, b, j);
            for (sum, lhs) in acc.iter_mut().zip([a, q]) {
                let af = tile.lhs(&mut k, lhs, j);
                accumulate(&mut k, sum, af, bf);
            }
        }
    }
    let zero = k.const_f32(0.);
    for (frag, part) in acc[0].into_iter().enumerate() {
        let a = part.regs();
        let b = acc[1][frag].regs();
        for i in 0..2 {
            let r = k.add_u32_imm(tile.row, i * 8);
            let t = k.and_b32_imm(r, 63);
            let row = id_at(&mut k, ranks, t);
            let t_idx = k.mad_lo_u32_imm(bh, 64, t);
            let gt = load_f32(&mut k, logs, t_idx);
            let coeff = load_f32(&mut k, beta, t_idx);
            let c = k.add_u32_imm(tile.col, 8 * frag as u32);
            let mut mask = [zero; 2];
            let mut attention = [zero; 2];
            for j in 0..2 {
                let s = k.add_u32_imm(c, j);
                let col = id_at(&mut k, ranks, s);
                let idx = k.mad_lo_u32_imm(bh, 64, s);
                let gs = load_f32(&mut k, logs, idx);
                let diff = k.sub_f32(gt, gs);
                let safe = k.min_f32(diff, zero);
                let d = gdn::exp(&mut k, safe);
                let bd = k.mul_f32(coeff, d);
                let x = k.mul_f32(bd, a[(2 * i + j) as usize]);
                let y = k.mul_f32(d, b[(2 * i + j) as usize]);
                let strict = k.setp_gt_u32(row, col);
                let causal = k.setp_ge_u32(row, col);
                mask[j as usize] = k.selp_f32(x, zero, strict);
                attention[j as usize] = k.selp_f32(y, zero, causal);
            }
            let p = k.global_addr_2d(kk, r, 256, c, 4);
            store_fp32(&mut k, p, mask);
            let p = k.global_addr_2d(qk, r, 128, c, 2);
            store_pair(&mut k, p, attention);
        }
    }
    s.math = vec![
        reshape("q", "q_chunk", &["16*chunks", "64", "128"]),
        reshape("k", "k_chunk", &["16*chunks", "64", "128"]),
        product("kk_pair", "k", "k"),
        product("qk_pair", "q", "k"),
        reshape("kk", "kk_pair", &["16*chunks", "1", "64", "64"]),
        reshape("qk", "qk_pair", &["16*chunks", "1", "64", "64"]),
        reshape("row", "ranks", &["64", "1"]),
        pw("strict", "cmp_lt", &["ranks", "row"]),
        pw("causal", "cmp_le", &["ranks", "row"]),
        reshape("gt", "prefix", &["16*chunks", "2", "64", "1"]),
        reshape("gs", "prefix", &["16*chunks", "2", "1", "64"]),
        pw("diff", "sub", &["gt", "gs"]),
        constant("safe", "min", "diff", 0.),
        pw("d", "exp", &["safe"]),
        reshape("b", "beta_chunk", &["16*chunks", "2", "64", "1"]),
        pw("bd", "mul", &["b", "d"]),
        pw("x", "mul", &["bd", "kk"]),
        pw("y", "mul", &["d", "qk"]),
        masked("strict_kk", "strict", "x"),
        masked("causal_qk", "causal", "y"),
        pw("rounded", "cast_bf16", &["causal_qk"]),
        reshape("a_kk", "strict_kk", &["32*chunks", "64", "64"]),
        reshape("a_qk", "rounded", &["32*chunks", "64", "64"]),
    ];
    s.finish(k, "prefill", ["32*chunks", "2", "2"], THREADS)
}

fn product(out: &str, a: &str, b: &str) -> Value {
    json!({"op":"contract","lhs":a,"rhs":b,"out":out,"transpose_rhs":true})
}

pub(super) fn transform() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_transform_mma");
    let inv = s.bf16(&mut k, "inverse", &["2048*chunks", "64"], "in");
    let [wr, ur] =
        ["w_raw", "u_raw"].map(|name| s.bf16(&mut k, name, &["4096*chunks", "64"], "in"));
    let w = s.bf16(&mut k, "w", &["2048*chunks", "128"], "out");
    let u = s.bf16(&mut k, "u", &["2048*chunks", "128"], "out");
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let block = k.ctaid_x();
    let n = k.ctaid_y();
    let bh = k.shr_u32_imm(block, 1);
    let r = k.mul_lo_u32_imm(block, 32);
    let c = k.mul_lo_u32_imm(n, 32);
    let col = k.mad_lo_u32_imm(bh, 128, c);
    let tile = Tile::new(&mut k, r, c);
    let stages = [0, 1].map(|i| {
        let p = k.const_u32(i * 32);
        let a = tile.copy(&mut k, &format!("inv{i}"), inv, r, p, 64);
        let x = tile.copy(&mut k, &format!("w{i}"), wr, col, p, 64);
        let y = tile.copy(&mut k, &format!("u{i}"), ur, col, p, 64);
        k.cp_async_commit_group();
        (a, x, y)
    });
    let mut acc: [Pair; 2] = std::array::from_fn(|_| std::array::from_fn(|_| MmaAcc::zero(&mut k)));
    for (i, (inv, w, u)) in stages.iter().enumerate() {
        k.cp_async_wait_group(1 - i as u32);
        k.bar_sync();
        for j in 0..2 {
            let af = tile.lhs(&mut k, inv, j);
            for (sum, rhs) in acc.iter_mut().zip([w, u]) {
                let bf = tile.rhs(&mut k, rhs, j);
                accumulate(&mut k, sum, af, bf);
            }
        }
    }
    tile.pairs(&mut k, acc[0], |k, r, c, pair| {
        let p = k.global_addr_2d(w, r, 256, c, 2);
        store_pair(k, p, pair);
    });
    tile.pairs(&mut k, acc[1], |k, r, c, pair| {
        let p = k.global_addr_2d(u, r, 256, c, 2);
        store_pair(k, p, pair);
    });
    let raw = ["32*chunks", "128", "64"];
    let result = ["2048*chunks", "128"];
    s.math = vec![
        reshape("inv", "inverse", &["32*chunks", "64", "64"]),
        reshape("wr", "w_raw", &raw),
        reshape("ur", "u_raw", &raw),
        product("weights", "inv", "wr"),
        product("values", "inv", "ur"),
        pw("rounded", "cast_bf16", &["weights"]),
        reshape("w", "rounded", &result),
        pw("rounded_u", "cast_bf16", &["values"]),
        reshape("u", "rounded_u", &result),
    ];
    s.finish(k, "prefill", ["64*chunks", "4", "1"], THREADS)
}

// At the final inverse level, A_21 is a single dense 32 x 32 slice.
// Unpack both diagonal blocks once and reuse each left entry across 32 rows.
pub(super) fn inverse_product() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_inverse_product");
    let heads = "32*chunks";
    let panel = [heads, "32", "32"];
    let a = input(&mut s, &mut k, "a_kk", &[heads, "64", "64"], 1.1);
    let diag = input(&mut s, &mut k, "diag", &[heads, "16", "32", "4"], 2.);
    let [left, right, mid] = ["left_rows", "right_rows", "mid"]
        .map(|name| output(&mut s, &mut k, name, &[heads, "1024"]));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let h = k.ctaid_x();
    let tid = k.tid_x();
    let scalar = k.mul_lo_u32_imm(tid, 4);
    let r = k.shr_u32_imm(scalar, 7);
    let c = k.and_b32_imm(tid, 31);
    let col = k.and_b32_imm(scalar, 63);
    let w = k.and_b32_imm(scalar, 127);
    let lo = k.shr_u32_imm(w, 6);
    let idx = k.mad_lo_u32_imm(h, 16, r);
    let base = k.global_addr_2d(diag, idx, 512, col, 4);
    let base = k.global_addr_1d(base, lo, 4);
    let [l, rhs, dst] = [left, right, mid].map(|p| k.global_addr_2d(p, h, 4096, tid, 4));
    let shared = [0, 1, 2, 3].map(|i| {
        let p = k.add_u64_imm(base, (i % 2) * 4096 + (i / 2) * 8);
        let q = k.add_u64_imm(p, 256);
        let x = k.ld_global_f32(p);
        let y = k.ld_global_f32(q);
        let lp = k.add_u64_imm(l, i * 1024);
        let rp = k.add_u64_imm(rhs, i * 1024);
        k.st_global_f32(lp, x);
        k.st_global_f32(rp, y);
        let region = k.declare_shared(format!("left{i}"), SmemAlign::B16, "f32", 4, 256);
        let sm = k.smem_base(&region);
        let p = k.mad_lo_u32_imm(tid, 4, sm);
        k.st_shared_f32(p, x);
        sm
    });
    k.bar_sync();
    let a = k.global_addr_2d(a, h, 16384, r, 256);
    let mut sums = [(); 4].map(|_| k.const_f32(0.));
    for j in 0..32 {
        let addr = k.mad_lo_u32_imm(c, 4, shared[j / 8]);
        let addr = k.add_u32_imm(addr, (j % 8) as u32 * 128);
        let y = k.ld_shared_f32(addr);
        for (i, acc) in sums.iter_mut().enumerate() {
            let p = k.add_u64_imm(a, 8192 + 2048 * i as u64 + 4 * j as u64);
            let x = k.ld_global_f32(p);
            *acc = k.fma_f32(x, y, *acc);
        }
    }
    for (i, x) in sums.into_iter().enumerate() {
        let p = k.add_u64_imm(dst, 1024 * i as u64);
        k.st_global_f32(p, x);
    }
    s.math = vec![
        slice("bottom", "a_kk", 1, 32, 64),
        slice("lower", "bottom", 2, 0, 32),
        reshape("prev", "diag", &[heads, "16", "2", "16", "2", "2"]),
        json!({"op":"transpose","input":"prev","out":"sides","perm":[0,2,4,1,5,3]}),
        reshape("blocks", "sides", &[heads, "2", "32", "32"]),
        slice("l", "blocks", 1, 0, 1),
        slice("r", "blocks", 1, 1, 2),
        reshape("left", "l", &panel),
        reshape("right", "r", &panel),
        contract("tmp", "lower", "left"),
        reshape("left_rows", "left", &[heads, "1024"]),
        reshape("right_rows", "right", &[heads, "1024"]),
        reshape("mid", "tmp", &[heads, "1024"]),
    ];
    s.finish(k, "prefill", [heads, "1", "1"], 256)
}

pub(super) fn inverse() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_inverse");
    let heads = "32*chunks";
    let panel = [heads, "32", "32"];
    let [mid, left, right] = [("mid", 128.), ("left_rows", 2.), ("right_rows", 2.)]
        .map(|(name, bound)| input(&mut s, &mut k, name, &panel, bound));
    let out = s.bf16(&mut k, "inverse", &[heads, "2", "32", "64"], "out");
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let h = k.ctaid_x();
    let band = k.ctaid_y();
    let half = k.ctaid_z();
    let tid = k.tid_x();
    let row = k.shr_u32_imm(tid, 5);
    let row = k.mad_lo_u32_imm(band, 8, row);
    let col = k.and_b32_imm(tid, 31);
    let r = k.mad_lo_u32_imm(h, 32, row);
    let first = k.const_f32(0.);
    let last = k.const_f32(0.);
    let bottom = k.setp_ne_u32_imm(half, 0);
    k.if_else(
        bottom,
        |k| {
            let a = k.global_addr_1d(right, r, 128);
            let b = k.global_addr_2d(mid, h, 4096, col, 4);
            let mut sum = k.const_f32(0.);
            for i in 0..32 {
                let p = k.add_u64_imm(a, 4 * i);
                let q = k.add_u64_imm(b, 128 * i);
                let x = k.ld_global_f32(p);
                let y = k.ld_global_f32(q);
                sum = k.fma_f32(x, y, sum);
            }
            let x = k.neg_f32(sum);
            k.assign_f32(first, x);
            let y = load_f32(k, a, col);
            k.assign_f32(last, y);
        },
        |k| {
            let p = k.global_addr_2d(left, r, 128, col, 4);
            let x = k.ld_global_f32(p);
            k.assign_f32(first, x);
        },
    );
    let b = k.mad_lo_u32_imm(h, 2, half);
    let r = k.mad_lo_u32_imm(b, 32, row);
    let p = k.global_addr_2d(out, r, 128, col, 2);
    let q = k.add_u64_imm(p, 64);
    k.st_global_f32_as_bf16(p, first);
    k.st_global_f32_as_bf16(q, last);
    s.math = vec![
        contract("delta", "right_rows", "mid"),
        pw("lower", "neg", &["delta"]),
        constant("zero", "scale", "left_rows", 0.),
        json!({"op":"concat","out":"top","inputs":["left_rows","zero"],"axis":2}),
        json!({"op":"concat","out":"bottom","inputs":["lower","right_rows"],"axis":2}),
        json!({"op":"concat","out":"full","inputs":["top","bottom"],"axis":1}),
        pw("rounded", "cast_bf16", &["full"]),
        reshape("inverse", "rounded", &[heads, "2", "32", "64"]),
    ];
    s.finish(k, "prefill", [heads, "4", "2"], 256)
}
