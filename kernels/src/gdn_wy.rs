use crate::{common::*, gdn};
use serde_json::{Value, json};

const C: u32 = 64;
const COMPACT_SLOTS: u32 = 32;
const CHUNKS: u32 = MAX_BATCH_TOKENS / C + COMPACT_SLOTS;
const MAX_CHUNKS: u32 = MAX_TOKENS / C + MAX_SEQ_SLOTS;
const HALVES: [u32; 6] = [1, 2, 4, 8, 16, 32];
const FUSED_HALF: u32 = 8;

pub fn kernels() -> Vec<Kernel> {
    let mut kernels = vec![
        gdn::gates(true),
        prefix(),
        pack(false),
        gram(),
        scale_tril(),
    ];
    for n in HALVES {
        if n > FUSED_HALF {
            kernels.push(inverse(n, true));
        }
        kernels.push(inverse(n, false));
    }
    kernels.extend([
        transform(),
        matrix_transfer(false),
        matrix_transfer(true),
        state_step(StateStage::VNew),
        state_step(StateStage::Output),
        state_step(StateStage::Update),
        unpack(),
    ]);
    kernels
}

fn contract(out: &str, lhs: &str, rhs: &str) -> Value {
    json!({"op":"contract", "out":out, "lhs":lhs, "rhs":rhs, "transpose_rhs":false})
}

// Each lane owns one column in one of 32/n independent pairs of n x n blocks.
// A v4 store interleaves the four quadrants [left, 0, -right @ mid, right].
// Small levels recompute mid = lower @ left in registers; larger levels share
// mid across rows via a separate launch, avoiding cubic work per output row.
fn inverse(n: u32, product: bool) -> Kernel {
    let width = 2 * n;
    let blocks = C / width;
    let b = blocks.to_string();

    let d = n.to_string();
    let heads = "32*chunks";
    let half = n / 2;
    let h = half.to_string();
    let shape = if n == 1 {
        vec![heads, "32", "4"]
    } else {
        vec![heads, &d, "32", "4"]
    };
    let suffix = if product { "_product" } else { "" };
    let (mut s, mut k) = OpSpec::new(&format!("gdn_wy_tril_inv{width}{suffix}"));
    let read_lower = product || n <= FUSED_HALF;
    let panel = [heads, &d, &b, &d];
    let a = if read_lower {
        input(&mut s, &mut k, "a_kk", &[heads, "4096"], 1.01)
    } else {
        input(&mut s, &mut k, "mid", &panel, 128.)
    };
    let indices = read_lower.then(|| s.ids(&mut k, "indices", &[&b, &d, &d], 4096));
    let diag =
        (n > 1 && read_lower).then(|| input(&mut s, &mut k, "diag", &[heads, &h, "32", "4"], 2.));
    let sides = (n > FUSED_HALF).then(|| {
        ["left_rows", "right_rows"].map(|name| {
            if product {
                output(&mut s, &mut k, name, &panel)
            } else {
                input(&mut s, &mut k, name, &panel, 2.)
            }
        })
    });
    let out = if product {
        output(&mut s, &mut k, "mid", &panel)
    } else {
        output(&mut s, &mut k, "inverse", &shape)
    };
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let t = k.tid_x();
    let block = k.shr_u32_imm(t, n.ilog2());
    let i = if n == 1 { k.const_u32(0) } else { k.ctaid_y() };
    let j = k.and_b32_imm(t, n - 1);

    let ap = if let Some(indices) = indices {
        s.math
            .push(json!({"op":"gather","table":"a_kk","indices":"indices","axis":1,"out":"lower"}));
        k.global_addr_1d(indices, block, 4 * n * n)
    } else {
        k.global_addr_1d(a, bh, 128 * n)
    };
    let zero = k.const_f32(0.);
    let row = if n == 1 {
        bh
    } else {
        k.mad_lo_u32_imm(bh, n, i)
    };
    let acc = k.const_f32(0.);
    let start = k.const_u32(0);
    let end = k.const_u32(n);
    let (l, r, acc) = if let Some(diag) = diag {
        let dp = k.global_addr_2d(diag, bh, 256 * n, block, 16 * n);
        let entry = |k: &mut KernelBuilder, r, c| {
            let row = k.and_b32_imm(r, half - 1);
            let col = k.and_b32_imm(c, half - 1);
            let bottom = k.shr_u32_imm(r, half.ilog2());
            let right = k.shr_u32_imm(c, half.ilog2());
            let quad = k.mad_lo_u32_imm(bottom, 2, right);
            let p = k.global_addr_2d(dp, row, 512, col, 16);
            k.global_addr_1d(p, quad, 4)
        };
        let p = entry(&mut k, i, j);
        let l = k.ld_global_f32(p);
        let p = k.add_u64_imm(p, u64::from(16 * half));
        let r = k.ld_global_f32(p);
        if let Some([left, right]) = sides {
            let lp = k.global_addr_2d(left, row, 128, t, 4);
            let rp = k.global_addr_2d(right, row, 128, t, 4);
            k.st_global_f32(lp, l);
            k.st_global_f32(rp, r);
            k.while_lt_u32_step(start, end, 1, |k, t| {
                let (x, y) = {
                    let ix = k.mad_lo_u32_imm(i, n, t);
                    let idx = id_at(k, ap, ix);
                    (k.global_addr_2d(a, bh, 16384, idx, 4), entry(k, t, j))
                };
                let x = k.ld_global_f32(x);
                let y = k.ld_global_f32(y);
                k.fma_f32_into(acc, x, y, acc);
            });
        } else {
            k.while_lt_u32_step(start, end, 1, |k, t| {
                let mut mid = k.const_f32(0.);
                for col in 0..n {
                    let col = k.const_u32(col);
                    let ix = k.mad_lo_u32_imm(t, n, col);
                    let idx = id_at(k, ap, ix);
                    let p = k.global_addr_2d(a, bh, 16384, idx, 4);
                    let x = k.ld_global_f32(p);
                    let p = entry(k, col, j);
                    let y = k.ld_global_f32(p);
                    mid = k.fma_f32(x, y, mid);
                }
                let p = entry(k, i, t);
                let p = k.add_u64_imm(p, u64::from(16 * half));
                let r = k.ld_global_f32(p);
                k.fma_f32_into(acc, r, mid, acc);
            });
        }
        s.math.extend([
            reshape("prev", "diag", &[heads, &h, &b, "2", &h, "2", "2"]),
            json!({"op":"transpose","input":"prev","out":"sides","perm":[0,2,3,5,1,6,4]}),
            reshape("blocks", "sides", &[heads, &b, "2", &d, &d]),
        ]);
        for (idx, name) in [(0, "left"), (1, "right")] {
            let part = format!("{name}_part");
            s.math.extend([
                slice(&part, "blocks", 2, idx, idx + 1),
                reshape(name, &part, &[heads, &b, &d, &d]),
            ]);
        }
        s.math.push(contract("tmp", "lower", "left"));
        if product {
            s.math.extend([
                json!({"op":"transpose","input":"left","out":"left_rows","perm":[0,2,1,3]}),
                json!({"op":"transpose","input":"right","out":"right_rows","perm":[0,2,1,3]}),
            ]);
        }
        (l, r, acc)
    } else if let Some([left, right]) = sides {
        let lp = k.global_addr_2d(left, row, 128, t, 4);
        let rp = k.global_addr_2d(right, row, 128, t, 4);
        let l = k.ld_global_f32(lp);
        let r = k.ld_global_f32(rp);
        let base = k.global_addr_2d(right, row, 128, block, 4 * n);
        k.while_lt_u32_step(start, end, 1, |k, p| {
            let x = load_f32(k, base, p);
            let p = k.global_addr_2d(ap, p, 128, t, 4);
            let y = k.ld_global_f32(p);
            k.fma_f32_into(acc, x, y, acc);
        });
        s.math.extend([
            json!({"op":"transpose","input":"left_rows","out":"left","perm":[0,2,1,3]}),
            json!({"op":"transpose","input":"right_rows","out":"right","perm":[0,2,1,3]}),
        ]);
        (l, r, acc)
    } else {
        let one = k.const_f32(1.);
        s.math.extend([
            constant("zeros", "scale", "lower", 0.),
            constant("left", "add", "zeros", 1.),
            constant("right", "add", "zeros", 1.),
        ]);
        let idx = k.ld_global_u32(ap);
        let p = k.global_addr_2d(a, bh, 16384, idx, 4);
        (one, one, k.ld_global_f32(p))
    };
    if product {
        let dst = k.global_addr_2d(out, row, 128, t, 4);
        k.st_global_f32(dst, acc);
        s.math
            .push(json!({"op":"transpose","input":"tmp","out":"mid","perm":[0,2,1,3]}));
    } else {
        let lower = k.neg_f32(acc);
        let dst = k.global_addr_2d(out, row, 512, t, 16);
        k.st_global_v4_f32(dst, 0, [l, zero, lower, r]);
        if n > FUSED_HALF {
            s.math
                .push(json!({"op":"transpose","input":"mid","out":"tmp","perm":[0,2,1,3]}));
        }
        if n > 1 {
            s.math.push(contract("prod", "right", "tmp"));
        }
        s.math.extend([
            pw("neg", "neg", &[if n > 1 { "prod" } else { "lower" }]),
            constant("zero", "scale", "left", 0.),
            json!({"op":"concat","out":"top","axis":3,"inputs":["left","zero"]}),
            json!({"op":"concat","out":"bottom","axis":3,"inputs":["neg","right"]}),
            json!({"op":"concat","out":"full","axis":2,"inputs":["top","bottom"]}),
            reshape("view", "full", &[heads, &b, "2", &d, "2", &d]),
            json!({"op":"transpose","input":"view","out":"trans","perm":[0,3,1,5,2,4]}),
            reshape("inverse", "trans", &shape),
        ]);
    }

    s.finish(k, "prefill", [heads, &d, "1"], 32)
}

const VECTORS: [&str; 4] = ["chunks", "32", "64", "128"];
const GRAM: [&str; 4] = ["chunks", "32", "64", "64"];
const GATES: [&str; 3] = ["chunks", "32", "64"];

fn input(s: &mut OpSpec, k: &mut KernelBuilder, name: &str, shape: &[&str], bound: f64) -> Reg64 {
    s.buffer(k, name, "f32", shape, "in", Some((-bound, bound)))
}

fn output(s: &mut OpSpec, k: &mut KernelBuilder, name: &str, shape: &[&str]) -> Reg64 {
    s.buffer(k, name, "f32", shape, "out", None)
}

// Multiplication by a fixed inclusive triangular matrix gives 64 independent
// rows, all accumulated in the same time order (including padded zeros).
fn prefix() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_prefix");
    let g = s.buffer(
        &mut k,
        "g",
        "f32",
        &["max_rows", "32"],
        "in",
        Some((-2e12, 0.)),
    );
    let beta = s.buffer(
        &mut k,
        "beta",
        "f32",
        &["max_rows", "32"],
        "in",
        Some((0., 1.)),
    );
    let rows = s.ids(&mut k, "chunk_rows", &["chunks", "64"], MAX_TOKENS + 1);
    let tril = s.buffer(&mut k, "tril", "f32", &["64", "64"], "in", Some((0., 1.)));
    let logs = output(&mut s, &mut k, "prefix", &GATES);
    let b = output(&mut s, &mut k, "beta_chunk", &GATES);
    let sentinel = s.ids(&mut k, "sentinel", &["1"], MAX_TOKENS + 1);
    let offset = k.const_u32(0);
    let tokens = id_at(&mut k, sentinel, offset);
    s.dim(&mut k, "chunks", 1, MAX_CHUNKS);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let c = k.ctaid_x();
    let t = k.ctaid_y();
    let h = k.tid_x();
    let it = k.mad_lo_u32_imm(c, 64, t);
    let row = id_at(&mut k, rows, it);
    let zero = k.const_f32(0.);
    let valid = k.setp_lt_u32(row, tokens);
    let p = k.global_addr_2d(beta, row, 128, h, 4);
    let x = k.const_f32(0.);
    let read = k.setp_lt_u32(row, max_rows);
    k.if_then(read, |k| {
        let value = k.ld_global_f32(p);
        k.assign_f32(x, value);
    });
    let bv = k.selp_f32(x, zero, valid);
    let sum = k.const_f32(0.);
    let start = k.const_u32(0);
    let end = k.const_u32(64);
    k.while_lt_u32_step(start, end, 1, |k, r| {
        let i = k.mad_lo_u32_imm(c, 64, r);
        let row = id_at(k, rows, i);
        let valid = k.setp_lt_u32(row, tokens);
        let p = k.global_addr_2d(g, row, 128, h, 4);
        let x = k.const_f32(0.);
        let read = k.setp_lt_u32(row, max_rows);
        k.if_then(read, |k| {
            let value = k.ld_global_f32(p);
            k.assign_f32(x, value);
        });
        let gv = k.selp_f32(x, zero, valid);
        let i = k.mad_lo_u32_imm(t, 64, r);
        let mask = load_f32(k, tril, i);
        k.fma_f32_into(sum, mask, gv, sum);
    });
    let bh = k.mad_lo_u32_imm(c, 32, h);
    let ix = k.mad_lo_u32_imm(bh, 64, t);
    store_f32(&mut k, logs, ix, sum);
    store_f32(&mut k, b, ix, bv);
    s.math.extend(padded_table("g_padded", "g"));
    s.math.extend(padded_table("beta_padded", "beta"));
    s.math.extend([
        pw("valid", "cmp_lt", &["chunk_rows", "sentinel"]),
        reshape("mask", "valid", &["chunks", "64", "1"]),
        gather("gs", "g_padded", "chunk_rows"),
        gather("bs", "beta_padded", "chunk_rows"),
        masked("padded", "mask", "gs"),
        masked("coeff", "mask", "bs"),
        contract("sums", "tril", "padded"),
        json!({"op":"transpose","input":"sums","out":"prefix","perm":[0,2,1]}),
        json!({"op":"transpose","input":"coeff","out":"beta_chunk","perm":[0,2,1]}),
    ]);
    s.finish(k, "prefill", ["chunks", "64", "1"], 32)
}

pub(super) fn pack(fast: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if fast {
        "gdn_wy_pack_chunk_fast"
    } else {
        "gdn_wy_pack_chunk"
    });
    let qk = input(
        &mut s,
        &mut k,
        "qk",
        &[&(MAX_BATCH_TOKENS + 1).to_string(), "32", "128"],
        1.01,
    );
    let qkv = s.bf16(
        &mut k,
        "qkv",
        &[&(MAX_BATCH_TOKENS + 1).to_string(), "64", "128"],
        "in",
    );
    let rows = s.ids(
        &mut k,
        "chunk_rows",
        &["chunks", "64"],
        MAX_BATCH_TOKENS + 1,
    );
    let logs = s.buffer(&mut k, "prefix", "f32", &GATES, "in", Some((-2e14, 0.)));
    let beta = s.buffer(&mut k, "beta_chunk", "f32", &GATES, "in", Some((0., 1.)));
    let outs =
        ["q_chunk", "k_chunk", "w_raw", "u_raw"].map(|name| output(&mut s, &mut k, name, &VECTORS));
    // Keep the two per-token factors instead of materializing another two
    // 128-wide copies of the Q/K vectors consumed by the depth kernel.
    let scales = if fast {
        ["q_decay", "k_decay"].map(|name| output(&mut s, &mut k, name, &GATES))
    } else {
        ["q_scaled", "k_scaled"].map(|name| output(&mut s, &mut k, name, &VECTORS))
    };
    let decay = output(&mut s, &mut k, "chunk_decay", &["chunks", "32"]);
    let sentinel = s.ids(&mut k, "sentinel", &["1"], MAX_BATCH_TOKENS + 1);
    let offset = k.const_u32(0);
    let tokens = id_at(&mut k, sentinel, offset);
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let c = k.ctaid_x();
    let h = k.ctaid_y();
    let tile = k.ctaid_z();
    let tid = k.tid_x();
    // A warp covers one complete row with contiguous four-float stores.
    let (t, j) = if fast {
        let r = k.shr_u32_imm(tid, 5);
        let lane = k.and_b32_imm(tid, 31);
        (k.mad_lo_u32_imm(tile, 8, r), k.mul_lo_u32_imm(lane, 4))
    } else {
        (tile, tid)
    };
    let it = k.mad_lo_u32_imm(c, 64, t);
    let row = id_at(&mut k, rows, it);
    let zero = k.const_f32(0.);
    let valid = k.setp_lt_u32(row, tokens);
    let scale = 1. / 128_f64.sqrt();
    let half = k.shr_u32_imm(h, 1);
    let qcol = k.mad_lo_u32_imm(half, 128, j);
    let qp = k.global_addr_2d(qk, row, 16384, qcol, 4);
    let kp = k.add_u64_imm(qp, 8192);
    let vcol = k.mad_lo_u32_imm(h, 128, j);
    let vp = k.global_addr_2d(qkv, row, 16384, vcol, 2);
    let vp = k.add_u64_imm(vp, 8192);
    let inputs = if fast {
        let xs = k.ld_global_v4_f32(qp, 0);
        let ys = k.ld_global_v4_f32(kp, 0);
        let values = [0, 4].map(|off| {
            let p = k.add_u64_imm(vp, off);
            let pair = k.ld_global_u32(p);
            let (lo, hi) = k.unpack_bf16x2_to_f32(pair);
            [lo, hi]
        });
        (0..4)
            .map(|i| (xs[i], ys[i], values[i / 2][i % 2]))
            .collect()
    } else {
        vec![(
            k.ld_global_f32(qp),
            k.ld_global_f32(kp),
            k.ld_global_bf16_as_f32(vp),
        )]
    };
    let rows: Vec<_> = inputs
        .into_iter()
        .map(|(x, y, z)| {
            let q = k.selp_f32(x, zero, valid);
            let key = k.selp_f32(y, zero, valid);
            let v = k.selp_f32(z, zero, valid);
            (k.mul_f32_imm(q, scale as f32), key, v)
        })
        .collect();
    let bh = k.mad_lo_u32_imm(c, 32, h);
    let i = k.mad_lo_u32_imm(bh, 64, t);
    let end = k.const_u32(63);
    let last = k.mad_lo_u32_imm(bh, 64, end);
    let g = load_f32(&mut k, logs, i);
    let total = load_f32(&mut k, logs, last);
    let b = load_f32(&mut k, beta, i);
    let d = gdn::exp(&mut k, g);
    let diff = k.sub_f32(total, g);
    let diff = k.min_f32(diff, zero);
    let suffix = gdn::exp(&mut k, diff);
    let bd = k.mul_f32(b, d);
    let packed: Vec<_> = rows
        .into_iter()
        .map(|(q, key, v)| {
            let w = k.mul_f32(bd, key);
            let u = k.mul_f32(b, v);
            let (qs, ks) = if fast {
                (d, suffix)
            } else {
                (k.mul_f32(d, q), k.mul_f32(suffix, key))
            };
            [q, key, w, u, qs, ks]
        })
        .collect();
    let dst = k.mad_lo_u32_imm(i, 128, j);
    for (n, out) in outs.into_iter().enumerate() {
        if fast {
            let ptr = k.global_addr_1d(out, dst, 4);
            k.st_global_v4_f32(ptr, 0, std::array::from_fn(|i| packed[i][n]));
        } else {
            store_f32(&mut k, out, dst, packed[0][n]);
        }
    }
    if fast {
        let lane = k.laneid();
        let first = k.setp_eq_u32_imm(lane, 0);
        k.if_then(first, |k| {
            store_f32(k, scales[0], i, packed[0][4]);
            store_f32(k, scales[1], i, packed[0][5]);
        });
    } else {
        store_f32(&mut k, scales[0], dst, packed[0][4]);
        store_f32(&mut k, scales[1], dst, packed[0][5]);
    }
    // Thread zero of the last tile owns the head decay. In a multi-row
    // tile it handles row 56, so use the last prefix rather than its own.
    let leader = k.setp_eq_u32_imm(tid, 0);
    let tail = k.setp_eq_u32_imm(tile, if fast { 7 } else { 63 });
    let write = k.and_pred(leader, tail);
    k.if_then(write, |k| {
        let value = if fast { gdn::exp(k, total) } else { d };
        store_f32(k, decay, bh, value);
    });
    s.math = vec![
        pw("valid", "cmp_lt", &["chunk_rows", "sentinel"]),
        reshape("mask", "valid", &["chunks", "64", "1", "1"]),
        gather("norm", "qk", "chunk_rows"),
        gather("raw", "qkv", "chunk_rows"),
        slice("values", "raw", 2, 32, 64),
        masked("vpad", "mask", "values"),
        json!({"op":"transpose","input":"vpad","out":"v","perm":[0,2,1,3]}),
    ];
    for (name, off, dst) in [("q", 0, "query"), ("k", 16, "k_chunk")] {
        let src = format!("{name}_src");
        let pad = format!("{name}_pad");
        let head = format!("{name}_head");
        let pair = format!("{name}_pair");
        let flat = format!("{name}_flat");
        s.math.extend([
            slice(&src, "norm", 2, off, off + 16),
            masked(&pad, "mask", &src),
            reshape(&head, &pad, &["chunks", "64", "16", "1", "128"]),
            json!({"op":"concat","inputs":[head,head],"axis":3,"out":pair}),
            reshape(&flat, &pair, &["chunks", "64", "32", "128"]),
            json!({"op":"transpose","input":flat,"out":dst,"perm":[0,2,1,3]}),
        ]);
    }
    s.math.extend([
        constant("q_chunk", "scale", "query", scale),
        slice("last", "prefix", 2, 63, 64),
        pw("delta", "sub", &["last", "prefix"]),
        constant("suffix", "min", "delta", 0.),
        pw("post", "exp", &["suffix"]),
        pw("d", "exp", &["prefix"]),
        pw("total", "exp", &["last"]),
        reshape("chunk_decay", "total", &["chunks", "32"]),
        pw("bd", "mul", &["beta_chunk", "d"]),
    ]);
    let products = [
        ("w_raw", "bd", "k_chunk"),
        ("u_raw", "beta_chunk", "v"),
        ("q_scaled", "d", "q_chunk"),
        ("k_scaled", "post", "k_chunk"),
    ];
    for (name, a, x) in products.into_iter().take(if fast { 2 } else { 4 }) {
        let coeff = format!("{name}_coeff");
        s.math.extend([
            reshape(&coeff, a, &["chunks", "32", "64", "1"]),
            pw(name, "mul", &[&coeff, x]),
        ]);
    }
    if fast {
        s.math.extend([
            reshape("q_decay", "d", &GATES),
            reshape("k_decay", "post", &GATES),
        ]);
    }
    s.finish(
        k,
        "prefill",
        ["chunks", "32", if fast { "8" } else { "64" }],
        if fast { THREADS } else { 128 },
    )
}

fn scale_tril() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_scale_tril");
    let [kk, qk] = ["kk", "qk"].map(|name| input(&mut s, &mut k, name, &GRAM, 2.));
    let logs = s.buffer(&mut k, "prefix", "f32", &GATES, "in", Some((-2e14, 0.)));
    let beta = s.buffer(&mut k, "beta_chunk", "f32", &GATES, "in", Some((0., 1.)));
    let ranks = s.ids(&mut k, "ranks", &["64"], 64);
    let [akk, aqk] = ["a_kk", "a_qk"].map(|name| output(&mut s, &mut k, name, &GRAM));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let t = k.ctaid_y();
    let j = k.tid_x();
    let i = k.mad_lo_u32_imm(bh, 64, t);
    let z = k.mad_lo_u32_imm(bh, 64, j);
    let dst = k.mad_lo_u32_imm(i, 64, j);
    let gt = load_f32(&mut k, logs, i);
    let gs = load_f32(&mut k, logs, z);
    let b = load_f32(&mut k, beta, i);
    let x = load_f32(&mut k, kk, dst);
    let y = load_f32(&mut k, qk, dst);
    let row = id_at(&mut k, ranks, t);
    let col = id_at(&mut k, ranks, j);
    let strict = k.setp_gt_u32(row, col);
    let causal = k.setp_ge_u32(row, col);
    // Noncausal entries are discarded, but their exponentials must still be finite.
    let diff = k.sub_f32(gt, gs);
    let zero = k.const_f32(0.);
    let diff = k.min_f32(diff, zero);
    let d = gdn::exp(&mut k, diff);
    let bd = k.mul_f32(b, d);
    let x = k.mul_f32(bd, x);
    let y = k.mul_f32(d, y);
    let x = k.selp_f32(x, zero, strict);
    let y = k.selp_f32(y, zero, causal);
    store_f32(&mut k, akk, dst, x);
    store_f32(&mut k, aqk, dst, y);
    s.math = vec![
        reshape("row", "ranks", &["64", "1"]),
        pw("strict", "cmp_lt", &["ranks", "row"]),
        pw("causal", "cmp_le", &["ranks", "row"]),
        reshape("gt", "prefix", &["chunks", "32", "64", "1"]),
        reshape("gs", "prefix", &["chunks", "32", "1", "64"]),
        pw("diff", "sub", &["gt", "gs"]),
        constant("safe", "min", "diff", 0.),
        pw("d", "exp", &["safe"]),
        reshape("b", "beta_chunk", &["chunks", "32", "64", "1"]),
        pw("bd", "mul", &["b", "d"]),
        pw("x", "mul", &["bd", "kk"]),
        pw("y", "mul", &["d", "qk"]),
        masked("a_kk", "strict", "x"),
        masked("a_qk", "causal", "y"),
    ];
    s.finish(k, "prefill", ["32*chunks", "64", "1"], 64)
}

// The functional lifter sees ordered rank-one updates in the tiled loops.
// Expose those same K slices in the exact-algebraic DAG. For the interleaved
// inverse, each 32-column half can instead be certified as one contraction.
// Neither representation introduces partial sums into the PTX FMA chain.
fn tiled_contract(
    s: &mut OpSpec,
    out: &str,
    lhs: &str,
    rhs: &str,
    depth: u32,
    width: u32,
    transpose_rhs: bool,
) {
    let mut sum = String::new();
    for start in (0..depth).step_by(width as usize) {
        let end = start + width;
        let a = format!("{out}_lhs_{start}");
        let b = format!("{out}_rhs_{start}");
        let product = format!("{out}_product_{start}");
        s.math.extend([
            slice(&a, lhs, 3, start, end),
            slice(&b, rhs, if transpose_rhs { 3 } else { 2 }, start, end),
            json!({"op":"contract", "out":product,"lhs":a,"rhs":b,"transpose_rhs":transpose_rhs}),
        ]);
        if start == 0 {
            sum = product;
        } else {
            let dst = if end == depth {
                out.to_owned()
            } else {
                format!("{out}_sum_{end}")
            };
            s.math.push(pw(&dst, "add", &[&sum, &product]));
            sum = dst;
        }
    }
}

const THREADS: u32 = 256;
type Fragment = [RegF32; 4];
type Tile = [Fragment; 4];

fn zero_tile(k: &mut KernelBuilder) -> Tile {
    std::array::from_fn(|_| std::array::from_fn(|_| k.const_f32(0.)))
}

fn outer(k: &mut KernelBuilder, acc: Tile, a: Fragment, b: Fragment) {
    for (row, x) in acc.into_iter().zip(a) {
        for (sum, y) in row.into_iter().zip(b) {
            k.fma_f32_into(sum, x, y, sum);
        }
    }
}

// Stage 256 vectors as four scalar planes. Each warp writes adjacent words
// in each plane, and a consumer can read one component without a bank stride.
fn panel(k: &mut KernelBuilder, name: &str) -> Reg32 {
    let region = k.declare_shared(name, SmemAlign::B16, "f32", 4, 4 * THREADS);
    k.smem_base(&region)
}

fn stage(k: &mut KernelBuilder, dst: Reg32, tid: Reg32, values: Fragment) {
    let base = k.mad_lo_u32_imm(tid, 4, dst);
    for (i, val) in values.into_iter().enumerate() {
        let addr = k.add_u32_imm(base, i as u32 * THREADS * 4);
        k.st_shared_f32(addr, val);
    }
}

fn fragment(k: &mut KernelBuilder, base: Reg32, offset: u32, stride: u32) -> Fragment {
    std::array::from_fn(|i| {
        let p = k.add_u32_imm(base, (offset + i as u32 * stride) * 4);
        k.ld_shared_f32(p)
    })
}

fn store_tile(k: &mut KernelBuilder, dst: Reg64, stride: i32, acc: Tile) {
    for (i, row) in acc.into_iter().enumerate() {
        k.st_global_v4_f32(dst, i as i32 * stride, row);
    }
}

fn gram() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_gram");
    let [q, key] = ["q_chunk", "k_chunk"].map(|name| input(&mut s, &mut k, name, &VECTORS, 1.01));
    // Flatten only the two innermost axes of tiled outputs so the coverage
    // proof can invert the four constant-offset vector stores per thread.
    let [kk, qk] = ["kk", "qk"].map(|name| output(&mut s, &mut k, name, &["chunks", "32", "4096"]));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let tid = k.tid_x();
    let row = k.shr_u32_imm(tid, 4);
    let col = k.and_b32_imm(tid, 15);
    // Use two 16-deep panels per barrier. A lane pair fetches one 32-byte
    // sector. For logical row 4*r+j and vector v the writer is
    // 64*j + 32*(v/2) + 2*r + v%2. Both operands can then broadcast their
    // four consecutive rows with no shared bank conflicts.
    let groups = k.mul_lo_u32_imm(tid, 4);
    let pair = k.and_b32_imm(groups, 127);
    let r = k.shr_u32_imm(pair, 3);
    let j = k.shr_u32_imm(groups, 8);
    let r = k.mad_lo_u32_imm(r, 4, j);
    let v = k.shr_u32_imm(groups, 7);
    let high = k.and_b32_imm(v, 1);
    let low = k.and_b32_imm(groups, 7);
    let offset = k.mad_lo_u32_imm(high, 8, low);
    let src = k.mad_lo_u32_imm(bh, 64, r);
    let [kp, qp] = [key, q].map(|p| k.global_addr_2d(p, src, 512, offset, 4));
    let panels = ["lo", "hi"].map(|name| {
        let ks = panel(&mut k, &format!("keys_{name}"));
        let qs = panel(&mut k, &format!("queries_{name}"));
        let kr = k.mad_lo_u32_imm(row, 8, ks);
        let qr = k.mad_lo_u32_imm(row, 8, qs);
        let kc = k.mad_lo_u32_imm(col, 8, ks);
        (ks, qs, kr, qr, kc)
    });
    let x = zero_tile(&mut k);
    let y = zero_tile(&mut k);
    let start = k.const_u32(0);
    let end = k.const_u32(4);
    k.while_lt_u32_step(start, end, 1, |k, p| {
        let kp = k.global_addr_1d(kp, p, 128);
        let qp = k.global_addr_1d(qp, p, 128);
        for (i, (ks, qs, ..)) in panels.into_iter().enumerate() {
            let offset = i as i32 * 64;
            let keys = k.ld_global_v4_f32(kp, offset);
            let queries = k.ld_global_v4_f32(qp, offset);
            stage(k, ks, tid, keys);
            stage(k, qs, tid, queries);
        }
        k.bar_sync();
        for (_, _, kr, qr, kc) in panels {
            for i in 0..16 {
                let off = i / 8 * 32 + i / 4 % 2 + (i % 4) * THREADS;
                let a = fragment(k, kr, off, 64);
                let b = fragment(k, qr, off, 64);
                let c = fragment(k, kc, off, 64);
                outer(k, x, a, c);
                outer(k, y, b, c);
            }
        }
        k.bar_sync();
    });
    let dst = k.mad_lo_u32_imm(bh, 16, row);
    for (out, acc) in [(kk, x), (qk, y)] {
        let p = k.global_addr_2d(out, dst, 1024, col, 16);
        store_tile(&mut k, p, 256, acc);
    }
    for (out, lhs) in [("kk", "k_chunk"), ("qk", "q_chunk")] {
        let product = format!("{out}_tile");
        tiled_contract(&mut s, &product, lhs, "k_chunk", 128, 1, true);
        s.math
            .push(reshape(out, &product, &["chunks", "32", "4096"]));
    }
    s.finish(k, "prefill", ["32*chunks", "1", "1"], THREADS)
}

fn transform() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_transform");
    let inv = input(
        &mut s,
        &mut k,
        "inverse",
        &["32*chunks", "32", "32", "4"],
        2.,
    );
    let wr = input(&mut s, &mut k, "w_raw", &VECTORS, 1.01);
    let ur = input(&mut s, &mut k, "u_raw", &VECTORS, 65536.);
    let [w, u] = ["w", "u"].map(|name| output(&mut s, &mut k, name, &["chunks", "32", "8192"]));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let half = k.ctaid_y();
    let tid = k.tid_x();
    let row = k.shr_u32_imm(tid, 4);
    let col = k.and_b32_imm(tid, 15);
    // Each inverse vector holds the same entry of all four 32x32 quadrants.
    // Store them in separate planes and consume both row halves in parallel.
    let inv = k.global_addr_1d(inv, bh, 16384);
    let inv = panel_ptr(&mut k, inv, tid, 32, 128);
    let ts = std::array::from_fn::<_, 4, _>(|i| {
        let smem = panel(&mut k, &format!("quadrants_{i}"));
        let quad = k.ld_global_v4_f32(inv, i as i32 * 128);
        stage(&mut k, smem, tid, quad);
        k.mad_lo_u32_imm(row, 32, smem)
    });
    let [ws, us] = ["weights", "values"].map(|name| panel(&mut k, name));
    let [wp, up] = [wr, ur].map(|p| {
        let src = k.global_addr_2d(p, bh, 32768, half, 256);
        panel_ptr(&mut k, src, tid, 64, 128)
    });
    let [wc, uc] = [ws, us].map(|p| k.mad_lo_u32_imm(col, 4, p));
    let x = zero_tile(&mut k);
    let y = zero_tile(&mut k);
    for p in 0..4 {
        let w = k.ld_global_v4_f32(wp, p * 8192);
        let u = k.ld_global_v4_f32(up, p * 8192);
        stage(&mut k, ws, tid, w);
        stage(&mut k, us, tid, u);
        k.bar_sync();
        for i in 0..16 {
            let t = ts[(p as usize % 2) * 2 + i / 8];
            let off = (p as u32 / 2 * THREADS + i as u32 % 8) * 4;
            let a = [0, 128, 2 * THREADS, 2 * THREADS + 128].map(|delta| {
                let ptr = k.add_u32_imm(t, off + 4 * delta);
                k.ld_shared_f32(ptr)
            });
            let w = fragment(&mut k, wc, i as u32 * 16, THREADS);
            let u = fragment(&mut k, uc, i as u32 * 16, THREADS);
            outer(&mut k, x, a, w);
            outer(&mut k, y, a, u);
        }
        if p != 3 {
            k.bar_sync();
        }
    }
    let row = k.mad_lo_u32_imm(bh, 64, row);
    let col = k.mad_lo_u32_imm(half, 16, col);
    for (out, acc) in [(w, x), (u, y)] {
        let dst = k.global_addr_2d(out, row, 512, col, 16);
        store_tile(&mut k, dst, 16 * 512, acc);
    }
    s.math = vec![
        reshape("quad", "inverse", &["32*chunks", "32", "32", "2", "2"]),
        json!({"op":"transpose","input":"quad","out":"blocks","perm":[0,3,1,4,2]}),
        reshape("t", "blocks", &GRAM),
    ];
    tiled_contract(&mut s, "wt", "t", "w_raw", 64, 32, false);
    s.math.push(reshape("w", "wt", &["chunks", "32", "8192"]));
    tiled_contract(&mut s, "ut", "t", "u_raw", 64, 32, false);
    s.math.push(reshape("u", "ut", &["chunks", "32", "8192"]));
    s.finish(k, "prefill", ["32*chunks", "2", "1"], THREADS)
}

// Split a vector's first scalar offset into coordinates in a row-major panel.
// Keep the indexing relative to tid.x so that each shared plane has one writer.
fn panel_ptr(k: &mut KernelBuilder, src: Reg64, tid: Reg32, width: u32, pitch: u32) -> Reg64 {
    let scalar = k.mul_lo_u32_imm(tid, 4);
    let r = k.shr_u32_imm(scalar, width.ilog2());
    let c = k.and_b32_imm(scalar, width - 1);
    k.global_addr_2d(src, r, pitch * 4, c, 4)
}

// A 64 x 64 output tile per CTA. Threads cover rows r, r+16, r+32, r+48
// and four adjacent columns; each half warp writes a contiguous 256 bytes.
struct Projection {
    tid: Reg32,
    row: Reg32,
    col: Reg32,
    panels: [(Reg32, Reg32); 2],
}

impl Projection {
    fn new(k: &mut KernelBuilder) -> Self {
        let tid = k.tid_x();
        Self {
            tid,
            row: k.shr_u32_imm(tid, 4),
            col: k.and_b32_imm(tid, 15),
            panels: ["lo", "hi"].map(|n| {
                (
                    panel(k, &format!("left_{n}")),
                    panel(k, &format!("right_{n}")),
                )
            }),
        }
    }

    fn contract(&self, k: &mut KernelBuilder, lhs: Reg64, rhs: Reg64, depth: u32, acc: Tile) {
        let a = panel_ptr(k, lhs, self.tid, 16, depth);
        let b = panel_ptr(k, rhs, self.tid, 64, 128);
        let readers = self.panels.map(|(left, right)| {
            let ar = k.mad_lo_u32_imm(self.row, 16, left);
            let bc = k.mad_lo_u32_imm(self.col, 4, right);
            (ar, bc)
        });
        let start = k.const_u32(0);
        let end = k.const_u32(depth / 32);
        k.while_lt_u32_step(start, end, 1, |k, p| {
            let a = k.global_addr_1d(a, p, 128);
            let b = k.global_addr_1d(b, p, 16384);
            for (i, (left, right)) in self.panels.into_iter().enumerate() {
                let slice = i as i32;
                let x = k.ld_global_v4_f32(a, slice * 64);
                let y = k.ld_global_v4_f32(b, slice * 8192);
                stage(k, left, self.tid, x);
                stage(k, right, self.tid, y);
            }
            k.bar_sync();
            for (ar, bc) in readers {
                for i in 0..16 {
                    let x = fragment(k, ar, i / 4 + (i % 4) * THREADS, 64);
                    let y = fragment(k, bc, i * 16, THREADS);
                    outer(k, acc, x, y);
                }
            }
            k.bar_sync();
        });
    }
}

// Physical state is row-major in 8 KiB transfer chunks. Permute the two
// inner tile axes once on entry/exit so a depth CTA can load and store its
// entire 128 x 16 slice with contiguous four-float accesses.
fn matrix_transfer(commit: bool) -> Kernel {
    let (mut s, mut k) = OpSpec::new(if commit {
        "gdn_wy_matrix_commit"
    } else {
        "gdn_wy_matrix_load"
    });
    let chunks = gdn::MATRIX_CHUNKS;
    let stride = chunks.shape();
    let physical = [stride.as_str(), "2048"];
    let tiles = ["heads", "8", "2048"];
    let (state, ids, matrix) = if commit {
        let matrix = input(&mut s, &mut k, "matrix", &tiles, 65536.);
        let ids = s.destinations(&mut k, "destinations", &["8*heads"], chunks.max(), true);
        let state = s.state(&mut k, "state", "f32", &physical, 65536.);
        (state, ids, matrix)
    } else {
        let state = input(&mut s, &mut k, "state", &physical, 65536.);
        let ids = s.ids(&mut k, "sources", &["8*heads"], chunks.max());
        let matrix = output(&mut s, &mut k, "matrix", &tiles);
        (state, ids, matrix)
    };
    s.dim(&mut k, "heads", 1, 32 * COMPACT_SLOTS);
    let bound = chunks.bind(&mut s, &mut k);
    let h = k.ctaid_x();
    let tile = k.ctaid_y();
    let tid = k.tid_x();
    let group = if commit { tile } else { k.shr_u32_imm(tid, 6) };
    let index = k.mad_lo_u32_imm(h, 8, group);
    let id = id_at(&mut k, ids, index);
    let active = k.setp_ne_u32_imm(id, 0);
    let fits = k.setp_lt_u32(id, bound);
    let valid = k.and_pred(active, fits);
    if commit {
        k.if_then(valid, |k| {
            let row = k.shr_u32_imm(tid, 5);
            let row = k.mad_lo_u32_imm(tile, 16, row);
            let z = k.shr_u32_imm(tid, 2);
            let z = k.and_b32_imm(z, 7);
            let lane = k.and_b32_imm(tid, 3);
            let vec = k.mad_lo_u32_imm(row, 4, lane);
            let slice = k.mad_lo_u32_imm(h, 8, z);
            let src = k.global_addr_2d(matrix, slice, 8192, vec, 16);
            let dst = k.global_addr_2d(state, id, 8192, tid, 16);
            let data = k.ld_global_v4_f32(src, 0);
            k.st_global_v4_f32(dst, 0, data);
        });
        s.math.extend([
            reshape("columns", "matrix", &["heads", "8", "128", "16"]),
            json!({"op":"transpose", "input":"columns", "out":"rows", "perm":[0,2,1,3]}),
            reshape("updates", "rows", &["8*heads", "2048"]),
            scatter("state", "destinations", "updates", true),
        ]);
    } else {
        let data = std::array::from_fn(|_| k.const_f32(0.));
        k.if_then(valid, |k| {
            let row = k.shr_u32_imm(tid, 2);
            let row = k.and_b32_imm(row, 15);
            let lane = k.and_b32_imm(tid, 3);
            let col = k.mad_lo_u32_imm(tile, 4, lane);
            let vec = k.mad_lo_u32_imm(row, 32, col);
            let src = k.global_addr_2d(state, id, 8192, vec, 16);
            for (dst, x) in data.into_iter().zip(k.ld_global_v4_f32(src, 0)) {
                k.assign_f32(dst, x);
            }
        });
        let dense = k.mad_lo_u32_imm(h, 8, tile);
        let dst = k.global_addr_2d(matrix, dense, 8192, tid, 16);
        k.st_global_v4_f32(dst, 0, data);
        s.math.extend(padded_table("padded", "state"));
        s.math.extend([
            gather("prev", "padded", "sources"),
            reshape("valid", "sources", &["8*heads", "1"]),
            masked("chunks", "valid", "prev"),
            reshape("rows", "chunks", &["heads", "128", "8", "16"]),
            json!({"op":"transpose", "input":"rows", "out":"columns", "perm":[0,2,1,3]}),
            reshape("matrix", "columns", &tiles),
        ]);
    }
    s.finish(k, "strided", ["heads", "8", "1"], 512)
}

// A separate region per component lets the functional proof recover the
// unique producing tid for every dynamic read in a 64-term reduction.
fn planes(k: &mut KernelBuilder, name: &str) -> [Reg32; 4] {
    std::array::from_fn(|i| {
        let r = k.declare_shared(format!("{name}_{i}"), SmemAlign::B16, "f32", 4, THREADS);
        k.smem_base(&r)
    })
}

fn read_planes(k: &mut KernelBuilder, writer: Reg32, planes: [Reg32; 4]) -> Fragment {
    planes.map(|p| {
        let ptr = k.mad_lo_u32_imm(writer, 4, p);
        k.ld_shared_f32(ptr)
    })
}

fn write_planes(k: &mut KernelBuilder, tid: Reg32, planes: [Reg32; 4], x: Fragment) {
    for (p, v) in planes.into_iter().zip(x) {
        let ptr = k.mad_lo_u32_imm(tid, 4, p);
        k.st_shared_f32(ptr, v);
    }
}

// One CTA owns 16 value columns through the entire chunk. Each thread
// updates the same two four-float state vectors that it loaded; projections
// read the shared copy, never another thread's mutable global addresses.
pub(super) fn chunk_step() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_chunk_step");
    let capacity = CHUNKS.to_string();
    let vectors = [capacity.as_str(), "32", "64", "128"];
    let gram = [capacity.as_str(), "32", "64", "64"];
    let factors = [capacity.as_str(), "32", "64"];
    let w = input(&mut s, &mut k, "w", &vectors, 256.);
    let u = input(&mut s, &mut k, "u", &vectors, 1e8);
    let q = input(&mut s, &mut k, "q_chunk", &vectors, 1.01);
    let key = input(&mut s, &mut k, "k_chunk", &vectors, 1.01);
    let a = input(&mut s, &mut k, "a_qk", &gram, 2.);
    let q_decay = input(&mut s, &mut k, "q_decay", &factors, 1.01);
    let k_decay = input(&mut s, &mut k, "k_decay", &factors, 1.01);
    let decay = input(&mut s, &mut k, "chunk_decay", &[&capacity, "32"], 2.);
    let chunks = s.ids(&mut k, "chunk_ids", &["seqs"], CHUNKS);
    let slots = s.destinations(&mut k, "slot_ids", &["seqs"], COMPACT_SLOTS, true);
    let reset = s.ids(&mut k, "reset_mask", &["seqs"], 2);
    let matrix = s.state(
        &mut k,
        "matrix",
        "f32",
        &["seq_slots", "32", "8", "2048"],
        65536.,
    );
    let out = output(&mut s, &mut k, "o_chunk", &["seqs", "32", "8192"]);
    s.dim(&mut k, "seqs", 1, COMPACT_SLOTS);
    let seq_slots = s.dim(&mut k, "seq_slots", 2, COMPACT_SLOTS);
    let seq = k.ctaid_x();
    let h = k.ctaid_y();
    let z = k.ctaid_z();
    let cid = id_at(&mut k, chunks, seq);
    let slot = id_at(&mut k, slots, seq);
    let clear = id_at(&mut k, reset, seq);
    let bh = k.mad_lo_u32_imm(cid, 32, h);
    let sh = k.mad_lo_u32_imm(seq, 32, h);
    let active = k.setp_ne_u32_imm(slot, 0);
    let fits = k.setp_lt_u32(slot, seq_slots);
    let valid = k.and_pred(active, fits);
    let tid = k.tid_x();
    // Keep row and lane in the tid.x basis for shared-writer substitution.
    let scalar = k.mul_lo_u32_imm(tid, 4);
    let row = k.shr_u32_imm(scalar, 4);
    let lane = k.and_b32_imm(scalar, 15);
    let lane = k.shr_u32_imm(lane, 2);
    let col = k.mad_lo_u32_imm(z, 4, lane);
    let zero = |k: &mut KernelBuilder| std::array::from_fn::<_, 4, _>(|_| k.const_f32(0.));
    let result = zero(&mut k);
    k.if_then(valid, |k| {
        let carry = k.setp_eq_u32_imm(clear, 0);
        let state = k.global_addr_2d(matrix, slot, 2097152, h, 65536);
        let entry = k.global_addr_2d(state, z, 8192, tid, 16);
        let r = k.mad_lo_u32_imm(bh, 64, row);
        let projected = zero(k);
        let prior = zero(k);
        let state_planes = ["low", "high"].map(|name| planes(k, name));
        let memory = [zero(k), zero(k)];
        k.if_then(carry, |k| {
            for (half, row) in memory.into_iter().enumerate() {
                let m = k.ld_global_v4_f32(entry, half as i32 * 4096);
                for (dst, x) in row.into_iter().zip(m) {
                    k.assign_f32(dst, x);
                }
            }
        });
        for (tile, data) in state_planes.into_iter().zip(memory) {
            write_planes(k, tid, tile, data);
        }
        k.bar_sync();
        k.if_then(carry, |k| {
            let qd = load_f32(k, q_decay, r);
            let wp = k.global_addr_1d(w, r, 512);
            let qp = k.global_addr_1d(q, r, 512);
            for (half, tile) in state_planes.into_iter().enumerate() {
                let start = k.const_u32(0);
                let end = k.const_u32(64);
                k.while_lt_u32_step(start, end, 1, |k, i| {
                    let j = k.add_u32_imm(i, half as u32 * 64);
                    let x = load_f32(k, wp, j);
                    let y = load_f32(k, qp, j);
                    let y = k.mul_f32(qd, y);
                    let writer = k.mad_lo_u32_imm(i, 4, lane);
                    let m = read_planes(k, writer, tile);
                    for (j, v) in m.into_iter().enumerate() {
                        k.fma_f32_into(projected[j], x, v, projected[j]);
                        k.fma_f32_into(prior[j], y, v, prior[j]);
                    }
                });
            }
        });
        let up = k.global_addr_2d(u, r, 512, col, 16);
        let u = k.ld_global_v4_f32(up, 0);
        let residual = planes(k, "residual");
        let values = std::array::from_fn(|j| k.sub_f32(u[j], projected[j]));
        write_planes(k, tid, residual, values);
        k.bar_sync();
        // One residual vector feeds three ordered sums: attention for row r
        // and the two state rows r and r + 64 of K^T @ V_new.
        let aqk = k.global_addr_1d(a, r, 256);
        let kp = k.global_addr_2d(key, bh, 32768, row, 4);
        let kd = k.global_addr_1d(k_decay, bh, 256);
        let delta = zero(k);
        let update = [zero(k), zero(k)];
        let start = k.const_u32(0);
        let end = k.const_u32(64);
        k.while_lt_u32_step(start, end, 1, |k, i| {
            let coeff = load_f32(k, aqk, i);
            let d = load_f32(k, kd, i);
            let key = k.global_addr_1d(kp, i, 512);
            let keys = [0, 256].map(|off| {
                let src = k.add_u64_imm(key, off);
                let v = k.ld_global_f32(src);
                k.mul_f32(d, v)
            });
            let writer = k.mad_lo_u32_imm(i, 4, lane);
            let values = read_planes(k, writer, residual);
            for (j, v) in values.into_iter().enumerate() {
                k.fma_f32_into(delta[j], coeff, v, delta[j]);
                for (acc, x) in update.into_iter().zip(keys) {
                    k.fma_f32_into(acc[j], x, v, acc[j]);
                }
            }
        });
        for i in 0..4 {
            k.add_f32_into(result[i], prior[i], delta[i]);
        }
        // Reload the old entries from shared after the contractions, not
        // from global, to avoid carrying eight registers through both loops.
        let d = load_f32(k, decay, bh);
        for half in 0..2 {
            let old = read_planes(k, tid, state_planes[half]);
            let next = std::array::from_fn(|j| {
                let x = k.mul_f32(d, old[j]);
                k.add_f32(x, update[half][j])
            });
            k.st_global_v4_f32(entry, half as i32 * 4096, next);
        }
    });
    let row = k.shr_u32_imm(tid, 2);
    let row = k.mad_lo_u32_imm(sh, 64, row);
    let dst = k.global_addr_2d(out, row, 512, col, 16);
    k.st_global_v4_f32(dst, 0, result);
    s.math = vec![
        gather("weights", "w", "chunk_ids"),
        gather("u_chunk", "u", "chunk_ids"),
        gather("q", "q_chunk", "chunk_ids"),
        gather("k", "k_chunk", "chunk_ids"),
        gather("attention", "a_qk", "chunk_ids"),
        gather("qd", "q_decay", "chunk_ids"),
        gather("kd", "k_decay", "chunk_ids"),
        gather("d", "chunk_decay", "chunk_ids"),
        reshape("q_scale", "qd", &["seqs", "32", "64", "1"]),
        reshape("k_scale", "kd", &["seqs", "32", "64", "1"]),
        pw("query", "mul", &["q_scale", "q"]),
        pw("keys", "mul", &["k_scale", "k"]),
        gather("matrix_tiles", "matrix", "slot_ids"),
        reshape("columns", "matrix_tiles", &["seqs", "32", "8", "128", "16"]),
        json!({"op":"transpose","input":"columns","out":"rows","perm":[0,1,3,2,4]}),
        reshape("prev", "rows", &["seqs", "32", "128", "128"]),
        reshape("valid", "slot_ids", &["seqs", "1", "1"]),
        reshape("reset", "reset_mask", &["seqs", "1", "1", "1"]),
        constant("carry", "cmp_eq", "reset", 0.),
    ];
    tiled_contract(&mut s, "wm", "weights", "prev", 128, 64, false);
    tiled_contract(&mut s, "qm", "query", "prev", 128, 64, false);
    s.math.extend([
        masked("projected", "carry", "wm"),
        masked("prior", "carry", "qm"),
        pw("err", "sub", &["u_chunk", "projected"]),
        contract("delta", "attention", "err"),
        pw("sum", "add", &["prior", "delta"]),
        reshape("decay", "d", &["seqs", "32", "1", "1"]),
        masked("old", "carry", "prev"),
        pw("decayed", "mul", &["decay", "old"]),
        json!({"op":"transpose","input":"keys","out":"kt","perm":[0,1,3,2]}),
        contract("update", "kt", "err"),
        pw("next_matrix", "add", &["decayed", "update"]),
        reshape("new_rows", "next_matrix", &["seqs", "32", "128", "8", "16"]),
        json!({"op":"transpose","input":"new_rows","out":"new_columns","perm":[0,1,3,2,4]}),
        reshape("next", "new_columns", &["seqs", "32", "8", "2048"]),
    ]);
    checked_result(
        &mut s, "checked", "sum", "matrix", "slot_ids", "seqs", "8192",
    );
    s.math.extend([
        masked("o_chunk", "valid", "checked"),
        scatter("matrix", "slot_ids", "next", true),
    ]);
    s.finish(k, "fused", ["seqs", "32", "8"], THREADS)
}

// State update maps a 32 x 128 strip in four coalesced eight-row bands.
// The state is flat per head so the scatter has a direct (CTA, thread) inverse.
fn update_state(
    k: &mut KernelBuilder,
    [x, y, v, entry]: [Reg64; 4],
    bh: Reg32,
    sh: Reg32,
    clear: Reg32,
    strip: Reg32,
    result: Tile,
) {
    let tid = k.tid_x();
    let row = k.shr_u32_imm(tid, 5);
    let col = k.and_b32_imm(tid, 31);
    let prior = zero_tile(k);
    let carry = k.setp_eq_u32_imm(clear, 0);
    k.if_then(carry, |k| {
        let d = load_f32(k, y, bh);
        for (i, r) in prior.into_iter().enumerate() {
            let old = k.ld_global_v4_f32(entry, i as i32 * 4096);
            for (dst, m) in r.into_iter().zip(old) {
                k.mul_f32_into(dst, d, m);
            }
        }
    });
    // Four eight-row strips fill a depth-32 tile. A warp fetches a contiguous
    // 128-byte K row; the same warp reads four V columns per thread.
    let panels = std::array::from_fn::<_, 4, _>(|i| {
        let keys = k.declare_shared(format!("keys_{i}"), SmemAlign::B16, "f32", 4, THREADS);
        let keys = k.smem_base(&keys);
        let vs = panel(k, &format!("values_{i}"));
        let kt = k.mad_lo_u32_imm(tid, 4, keys);
        let kr = k.mad_lo_u32_imm(row, 4, keys);
        let vc = k.mad_lo_u32_imm(col, 4, vs);
        (kt, vs, kr, vc)
    });
    let x = k.global_addr_2d(x, bh, 32768, strip, 128);
    let bytes = k.mul_lo_u32_imm(tid, 4);
    let r = k.shr_u32_imm(bytes, 7);
    let c = k.and_b32_imm(bytes, 127);
    let c = k.shr_u32_imm(c, 2);
    let xp = k.global_addr_2d(x, r, 512, c, 4);
    let vp = k.global_addr_2d(v, sh, 32768, tid, 16);
    let acc = zero_tile(k);
    let start = k.const_u32(0);
    let end = k.const_u32(2);
    k.while_lt_u32_step(start, end, 1, |k, p| {
        let xp = k.global_addr_1d(xp, p, 16384);
        let vp = k.global_addr_1d(vp, p, 16384);
        for (i, (kt, vs, ..)) in panels.into_iter().enumerate() {
            let vals = k.ld_global_v4_f32(vp, i as i32 * 4096);
            let key = k.add_u64_imm(xp, i as u64 * 4096);
            let key = k.ld_global_f32(key);
            k.st_shared_f32(kt, key);
            stage(k, vs, tid, vals);
        }
        k.bar_sync();
        for (_, _, kr, vc) in panels {
            for t in 0..8 {
                let a = fragment(k, kr, t * 32, 8);
                let b = fragment(k, vc, t * 32, THREADS);
                outer(k, acc, a, b);
            }
        }
        k.bar_sync();
    });
    for ((a, b), dst) in acc
        .into_iter()
        .flatten()
        .zip(prior.into_iter().flatten())
        .zip(result.into_iter().flatten())
    {
        k.add_f32_into(dst, b, a);
    }
}

enum StateStage {
    VNew,
    Output,
    Update,
}

// Only Update may mutate the slot. Both projections must finish against the
// old state; null slots and resets must not read stale matrix entries.
fn state_step(stage: StateStage) -> Kernel {
    let update = matches!(stage, StateStage::Update);
    let vnew = matches!(stage, StateStage::VNew);
    let capacity = "chunk_cap";
    let vectors = [capacity, "32", "64", "128"];
    let state = ["seq_slots", "32", "128", "128"];
    let step = ["seqs", "32", "64", "128"];
    let gram = [capacity, "32", "64", "64"];
    let decay = [capacity, "32"];
    let (op, name, aux, shape) = match stage {
        StateStage::VNew => ("vnew", "w", "u", &vectors[..]),
        StateStage::Output => ("out", "q_scaled", "a_qk", &gram[..]),
        StateStage::Update => ("state_update", "k_scaled", "chunk_decay", &decay[..]),
    };
    let (mut s, mut k) = OpSpec::new(&format!("gdn_wy_{op}"));
    let x = input(
        &mut s,
        &mut k,
        name,
        &vectors,
        if vnew { 256. } else { 1.01 },
    );
    let y = input(&mut s, &mut k, aux, shape, if vnew { 1e8 } else { 2. });
    let v = (!vnew).then(|| input(&mut s, &mut k, "v_new", &step, 1e10));
    let chunks = s.ids(&mut k, "chunk_ids", &["seqs"], MAX_CHUNKS);
    let slots = s.destinations(&mut k, "slot_ids", &["seqs"], MAX_SEQ_SLOTS, true);
    let reset = s.ids(&mut k, "reset_mask", &["seqs"], 2);
    let matrix = if update {
        s.state(
            &mut k,
            "matrix",
            "f32",
            &["seq_slots", "32", "16384"],
            65536.,
        )
    } else {
        input(&mut s, &mut k, "matrix", &state, 65536.)
    };
    let out = (!update).then(|| {
        output(
            &mut s,
            &mut k,
            if vnew { "v_new" } else { "o_chunk" },
            &["seqs", "32", "8192"],
        )
    });
    s.dim(&mut k, "seqs", 1, MAX_SEQ_SLOTS);
    let seq_slots = s.dim(&mut k, "seq_slots", 2, MAX_SEQ_SLOTS);
    let chunk_cap = s.dim(&mut k, "chunk_cap", 1, MAX_CHUNKS);
    let seq = k.ctaid_x();
    let h = k.ctaid_y();
    let z = k.ctaid_z();
    let cid = id_at(&mut k, chunks, seq);
    let slot = id_at(&mut k, slots, seq);
    let clear = id_at(&mut k, reset, seq);
    let bh = k.mad_lo_u32_imm(cid, 32, h);
    let sh = k.mad_lo_u32_imm(seq, 32, h);
    let active = k.setp_ne_u32_imm(slot, 0);
    let in_state = k.setp_lt_u32(slot, seq_slots);
    let in_chunk = k.setp_lt_u32(cid, chunk_cap);
    if let (true, Some(v)) = (update, v) {
        let write = k.and_pred(active, in_state);
        k.if_then(write, |k| {
            let state = k.global_addr_2d(matrix, slot, 2097152, h, 65536);
            let tid = k.tid_x();
            let entry = k.global_addr_2d(state, z, 16384, tid, 16);
            let result = zero_tile(k);
            k.if_then(in_chunk, |k| {
                update_state(k, [x, y, v, entry], bh, sh, clear, z, result);
            });
            store_tile(k, entry, 4096, result);
        });
    } else if let Some(out) = out {
        let tile = Projection::new(&mut k);
        let col = k.mad_lo_u32_imm(z, 16, tile.col);
        let result = zero_tile(&mut k);
        k.if_then(active, |k| {
            k.if_then(in_chunk, |k| {
                k.if_then(in_state, |k| {
                    let matrix = k.global_addr_2d(matrix, slot, 2097152, h, 65536);
                    let carry = k.setp_eq_u32_imm(clear, 0);
                    let prior = zero_tile(k);
                    let x = k.global_addr_1d(x, bh, 32768);
                    k.if_then(carry, |k| {
                        let m = k.global_addr_1d(matrix, z, 256);
                        tile.contract(k, x, m, 128, prior);
                    });
                    if let Some(v) = v {
                        let a = k.global_addr_1d(y, bh, 16384);
                        let vp = k.global_addr_2d(v, sh, 32768, z, 256);
                        let acc = zero_tile(k);
                        tile.contract(k, a, vp, 64, acc);
                        for ((dst, p), d) in result
                            .into_iter()
                            .flatten()
                            .zip(prior.into_iter().flatten())
                            .zip(acc.into_iter().flatten())
                        {
                            k.add_f32_into(dst, p, d);
                        }
                    } else {
                        let row = k.mad_lo_u32_imm(bh, 64, tile.row);
                        let ptr = k.global_addr_2d(y, row, 512, col, 16);
                        for (i, (dst, p)) in result.into_iter().zip(prior).enumerate() {
                            let u = k.ld_global_v4_f32(ptr, i as i32 * 16 * 512);
                            for ((d, v), m) in dst.into_iter().zip(u).zip(p) {
                                let val = k.sub_f32(v, m);
                                k.assign_f32(d, val);
                            }
                        }
                    }
                });
            });
        });
        let row = k.mad_lo_u32_imm(sh, 64, tile.row);
        let dst = k.global_addr_2d(out, row, 512, col, 16);
        store_tile(&mut k, dst, 16 * 512, result);
    }
    s.math.extend([
        gather("x", name, "chunk_ids"),
        gather("y", aux, "chunk_ids"),
        gather(
            if update { "prev_flat" } else { "prev" },
            "matrix",
            "slot_ids",
        ),
        reshape("valid", "slot_ids", &["seqs", "1", "1"]),
        reshape("reset", "reset_mask", &["seqs", "1", "1", "1"]),
        constant("carry", "cmp_eq", "reset", 0.),
    ]);
    if update {
        s.math.extend([
            reshape("prev", "prev_flat", &["seqs", "32", "128", "128"]),
            reshape("decay", "y", &["seqs", "32", "1", "1"]),
            pw("old", "mul", &["decay", "prev"]),
            json!({"op":"transpose","input":"x","out":"kt","perm":[0,1,3,2]}),
        ]);
        tiled_contract(&mut s, "delta", "kt", "v_new", 64, 1, false);
    } else {
        tiled_contract(&mut s, "old", "x", "prev", 128, 1, false);
        if !vnew {
            tiled_contract(&mut s, "delta", "y", "v_new", 64, 1, false);
        }
    }
    s.math.push(masked("prior", "carry", "old"));
    if vnew {
        s.math.push(pw("result", "sub", &["y", "prior"]));
    } else {
        s.math.push(pw("result", "add", &["prior", "delta"]));
    }
    if update {
        checked_result(
            &mut s,
            "sum_flat",
            "result",
            name,
            "chunk_ids",
            "seqs",
            "16384",
        );
        s.math.push(scatter("matrix", "slot_ids", "sum_flat", true));
    } else {
        checked_result(
            &mut s, "in_state", "result", "matrix", "slot_ids", "seqs", "8192",
        );
        checked_result(
            &mut s,
            "in_chunk",
            "in_state",
            name,
            "chunk_ids",
            "seqs",
            "8192",
        );
        s.math.push(masked(
            if vnew { "v_new" } else { "o_chunk" },
            "valid",
            "in_chunk",
        ));
    }
    s.finish(
        k,
        "prefill",
        ["seqs", "32", if update { "4" } else { "2" }],
        THREADS,
    )
}

fn unpack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_unpack_out");
    let o = input(
        &mut s,
        &mut k,
        "o_chunk",
        &["seqs", "32", "64", "128"],
        1e12,
    );
    let src = s.ids(&mut k, "source_rows", &["valid"], MAX_SEQ_SLOTS * C);
    let dst = s.destinations(&mut k, "rows", &["valid"], MAX_TOKENS, false);
    let packed = s.buffer(
        &mut k,
        "o",
        "f32",
        &["max_rows", "32", "128"],
        "in_out",
        Some((-1e12, 1e12)),
    );
    s.dim(&mut k, "valid", 1, MAX_SEQ_SLOTS * C);
    let seqs = s.dim(&mut k, "seqs", 1, MAX_SEQ_SLOTS);
    let max_rows = s.dim(&mut k, "max_rows", 1, MAX_TOKENS);
    let t = k.ctaid_x();
    let h = k.ctaid_y();
    let j = k.tid_x();
    let from = id_at(&mut k, src, t);
    let to = id_at(&mut k, dst, t);
    let skip = k.setp_ge_u32(to, max_rows);
    k.return_if(skip);
    let seq = k.shr_u32_imm(from, 6);
    let pos = k.and_b32_imm(from, 63);
    let head = k.mad_lo_u32_imm(seq, 32, h);
    let row = k.mad_lo_u32_imm(head, 64, pos);
    let p = k.global_addr_2d(o, row, 512, j, 4);
    let x = k.const_f32(0.);
    let read = k.setp_lt_u32(seq, seqs);
    k.if_then(read, |k| {
        let value = k.ld_global_f32(p);
        k.assign_f32(x, value);
    });
    let out = k.mad_lo_u32_imm(to, 32, h);
    let p = k.global_addr_2d(packed, out, 512, j, 4);
    k.st_global_f32(p, x);
    s.math = vec![
        json!({"op":"transpose","input":"o_chunk","out":"seq_rows","perm":[0,2,1,3]}),
        reshape("table", "seq_rows", &["64 * seqs", "32", "128"]),
    ];
    s.math.extend(padded_table("padded", "table"));
    s.math.extend([
        gather("values", "padded", "source_rows"),
        scatter("o", "rows", "values", false),
    ]);
    s.finish(k, "prefill", ["valid", "32", "1"], 128)
}

#[cfg(test)]
mod tests {
    use super::HALVES;
    const C: usize = super::C as usize;
    const D: usize = 128;
    type Row = [f32; D];

    #[derive(Clone)]
    struct Token {
        q: Row,
        k: Row,
        v: Row,
        g: f32,
        beta: f32,
    }

    fn dot(a: &Row, b: &Row) -> f32 {
        a.iter().zip(b).fold(0., |sum, (&x, &y)| x.mul_add(y, sum))
    }

    fn axpy(dst: &mut Row, coefficient: f32, src: &Row) {
        for (y, &x) in dst.iter_mut().zip(src) {
            *y = coefficient.mul_add(x, *y);
        }
    }

    // Independent reference: decay the whole state before the key projection,
    // update with a rank-one product and only then read with the query.
    fn sequential(tokens: &[Token], state: &mut [Row], reset: bool) -> Vec<Row> {
        if reset {
            state.fill([0.; D]);
        }
        tokens
            .iter()
            .map(|x| {
                let decay = x.g.exp();
                let mut proj = [0.; D];
                for (row, &ki) in state.iter_mut().zip(&x.k) {
                    for m in row.iter_mut() {
                        *m *= decay;
                    }
                    axpy(&mut proj, ki, row);
                }
                let delta = std::array::from_fn(|j| x.beta * (x.v[j] - proj[j]));
                let mut out = [0.; D];
                for ((row, &ki), &qi) in state.iter_mut().zip(&x.k).zip(&x.q) {
                    axpy(row, ki, &delta);
                    axpy(&mut out, qi, row);
                }
                out
            })
            .collect()
    }

    // Mirror the interleaved quadrant ABI, including the two split products.
    fn entry(packed: &[[f32; 4]], half: usize, block: usize, i: usize, j: usize) -> f32 {
        packed[32 * (i % half) + block * half + j % half][2 * (i / half) + j / half]
    }

    fn inverse(a: &[[f32; C]]) -> Vec<[f32; 4]> {
        let mut packed = Vec::new();
        for n in HALVES.map(|n| n as usize) {
            let mut left = vec![1.; 32 * n];
            let mut right = left.clone();
            let mut mid = vec![0.; 32 * n];
            for i in 0..n {
                for lane in 0..32 {
                    let (b, j) = (lane / n, lane % n);
                    let idx = i * 32 + lane;
                    if n > 1 {
                        left[idx] = entry(&packed, n / 2, 2 * b, i, j);
                        right[idx] = entry(&packed, n / 2, 2 * b + 1, i, j);
                    }
                }
            }
            for i in 0..n {
                for lane in 0..32 {
                    let start = 2 * n * (lane / n);
                    mid[i * 32 + lane] = (0..n).fold(0., |sum, p| {
                        a[start + n + i][start + p].mul_add(left[p * 32 + lane], sum)
                    });
                }
            }
            packed = (0..32 * n)
                .map(|idx| {
                    let base = idx / n * n;
                    let lower = (0..n).fold(0., |sum, p| {
                        right[base + p].mul_add(mid[32 * p + idx % 32], sum)
                    });
                    [left[idx], 0., -lower, right[idx]]
                })
                .collect();
        }
        packed
    }

    fn wy_chunk(valid: &[Token], state: &mut [Row], reset: bool) -> Vec<Row> {
        let mut padded = valid.to_vec();
        padded.resize(
            C,
            Token {
                q: [0.; D],
                k: [0.; D],
                v: [0.; D],
                g: 0.,
                beta: 0.,
            },
        );
        let mut sum = 0.;
        let prefix: Vec<_> = padded
            .iter()
            .map(|x| {
                sum += x.g;
                sum
            })
            .collect();
        let exp = |x: f32| (x * std::f32::consts::LOG2_E).exp2();
        let mut akk = vec![[0.; C]; C];
        let mut aqk = akk.clone();
        let mut wr = Vec::new();
        let mut ur = Vec::new();
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        for (t, x) in padded.iter().enumerate() {
            for (j, y) in padded.iter().enumerate().take(t + 1) {
                let d = exp(prefix[t] - prefix[j]);
                if t > j {
                    akk[t][j] = x.beta * d * dot(&x.k, &y.k);
                }
                aqk[t][j] = d * dot(&x.q, &y.k);
            }
            let d = exp(prefix[t]);
            let tail = exp(prefix[C - 1] - prefix[t]);
            wr.push(x.k.map(|v| x.beta * d * v));
            ur.push(x.v.map(|v| x.beta * v));
            qs.push(x.q.map(|v| d * v));
            ks.push(x.k.map(|v| tail * v));
        }
        let inv = inverse(&akk);
        let mut v_new = vec![[0.; D]; C];
        let mut out = vec![[0.; D]; C];
        for t in 0..C {
            let mut w = [0.; D];
            let mut u = [0.; D];
            for j in 0..C {
                let coeff = entry(&inv, C / 2, 0, t, j);
                axpy(&mut w, coeff, &wr[j]);
                axpy(&mut u, coeff, &ur[j]);
            }
            let mut projected = [0.; D];
            if !reset {
                for (i, row) in state.iter().enumerate() {
                    axpy(&mut projected, w[i], row);
                    axpy(&mut out[t], qs[t][i], row);
                }
            }
            v_new[t] = std::array::from_fn(|j| u[j] - projected[j]);
        }
        for (o, coeffs) in out.iter_mut().zip(&aqk) {
            let mut delta = [0.; D];
            for (&a, v) in coeffs.iter().zip(&v_new) {
                axpy(&mut delta, a, v);
            }
            for (x, y) in o.iter_mut().zip(delta) {
                *x += y;
            }
        }
        let decay = if reset { 0. } else { exp(prefix[C - 1]) };
        for (i, row) in state.iter_mut().enumerate() {
            let mut delta = [0.; D];
            for (k, v) in ks.iter().zip(&v_new) {
                axpy(&mut delta, k[i], v);
            }
            for (m, d) in row.iter_mut().zip(delta) {
                *m = *m * decay + d;
            }
        }
        assert!(out[valid.len()..].iter().flatten().all(|&v| v == 0.));
        out.truncate(valid.len());
        out
    }

    fn max_error(actual: &[Row], expected: &[Row]) -> f32 {
        assert_eq!(actual.len(), expected.len());
        actual
            .iter()
            .flatten()
            .zip(expected.iter().flatten())
            .map(|(x, y)| {
                assert!(x.is_finite() && y.is_finite());
                (x - y).abs()
            })
            .fold(0., f32::max)
    }

    #[test]
    fn gdn_wy_pack_chunk_fast_matches_scalar_packing_with_padding() {
        let fast = super::pack(true);
        let baseline = super::pack(false);
        assert_eq!(fast.spec.params[..9], baseline.spec.params[..9]);
        assert_eq!(fast.spec.params[11..], baseline.spec.params[11..]);
        for (param, name) in fast.spec.params[9..11].iter().zip(["q_decay", "k_decay"]) {
            assert_eq!(param["name"], name);
            assert_eq!(param["shape"], serde_json::json!(super::GATES));
        }
        assert_eq!(fast.spec.dims, baseline.spec.dims);
        assert_eq!(fast.spec.dims["chunks"]["max"], 96);
        assert_eq!(fast.spec.params[0]["shape"][0], "4097");
        assert_eq!(fast.spec.params[1]["shape"][0], "4097");
        assert_eq!(fast.launch.grid, ["chunks", "32", "8"]);
        assert_eq!(fast.launch.block, [256, 1, 1]);
        assert_eq!(fast.ptx.matches("ld.global.v4.f32").count(), 2);
        assert_eq!(fast.ptx.matches("st.global.v4.f32").count(), 4);

        let sample = |i: usize| ((i * 23 % 251) as f32 - 125.) / 128.;
        let exp = |x: f32| (x * std::f32::consts::LOG2_E).exp2();
        let mut error = 0f32;
        for valid in [1, 13, 63, 64] {
            let prefix = |t: usize| -(valid.min(t + 1) as f32) / 32.;
            let total = prefix(C - 1);
            for head in [0, 1, 14, 31] {
                let mut packed = vec![[f32::NAN; 4]; C * D];
                let mut factors = [[f32::NAN; 2]; C];
                for z in 0..8 {
                    for tid in 0..256 {
                        let t = z * 8 + tid / 32;
                        let row = t.min(valid);
                        let start = (tid % 32) * 4;
                        let q0 = row * 4096 + head / 2 * D + start;
                        let v0 = row * 8192 + 4096 + head * D + start;
                        let mask = |v| if row < valid { v } else { 0. };
                        let d = exp(prefix(t));
                        let suffix = exp((total - prefix(t)).min(0.));
                        let beta = (t + 1) as f32 / 64.;
                        if start == 0 {
                            factors[t] = [d, suffix];
                        }
                        for j in 0..4 {
                            let q = mask(sample(q0 + j)) * (1. / 128_f64.sqrt()) as f32;
                            let k = mask(sample(q0 + 2048 + j));
                            let v = mask(sample(v0 + j));
                            packed[t * D + start + j] = [q, k, beta * d * k, beta * v];
                        }
                    }
                }
                for (i, data) in packed.iter().enumerate() {
                    let (t, j) = (i / D, i % D);
                    let expected = if t < valid {
                        let q = sample((32 * t + head / 2) * D + j) * 128_f32.sqrt().recip();
                        let k = sample((32 * t + 16 + head / 2) * D + j);
                        let v = sample((64 * t + 32 + head) * D + j);
                        let beta = (t + 1) as f32 / 64.;
                        let d = prefix(t).exp();
                        [
                            q,
                            k,
                            beta * d * k,
                            beta * v,
                            d * q,
                            (total - prefix(t)).exp() * k,
                        ]
                    } else {
                        [0.; 6]
                    };
                    let [q, k, w, u] = *data;
                    let [d, suffix] = factors[t];
                    let actual = [q, k, w, u, d * q, suffix * k];
                    for (x, y) in actual.into_iter().zip(expected) {
                        assert!(x.is_finite());
                        error = error.max((x - y).abs());
                    }
                }
                error = error.max((exp(total) - total.exp()).abs());
            }
        }
        assert!(error < 1e-6);
        println!("WY pack parity: max_abs={error:.9e}");
    }

    #[test]
    fn gdn_wy_chunk_step_matches_separate_projections_and_state_update() {
        let kernel = super::chunk_step();
        assert_eq!(kernel.launch.grid, ["seqs", "32", "8"]);
        assert_eq!(kernel.launch.block, [256, 1, 1]);
        assert_eq!(
            kernel.spec.dims["seq_slots"],
            serde_json::json!({"min":2,"max":32})
        );
        assert_eq!(kernel.spec.params[8]["value_range"]["max"], 95.);
        assert_eq!(kernel.spec.params[9]["value_range"]["max"], 31.);
        assert_eq!(kernel.spec.params[11]["null_slot_protected"], true);
        assert_eq!(
            kernel.spec.params[11]["shape"],
            serde_json::json!(["seq_slots", "32", "8", "2048"])
        );
        assert_eq!(kernel.ptx.matches("ld.global.v4.f32").count(), 3);
        assert_eq!(kernel.ptx.matches("st.global.v4.f32").count(), 3);
        assert_eq!(kernel.ptx.matches("bar.sync").count(), 2);

        let mut seed = 0x9b56de9eu32;
        let mut row = || -> Row {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 8) as f32 / 8388608. - 1.) * 0.125
            })
        };
        let state: Vec<_> = (0..D).map(|_| row()).collect();
        let [w, u, q, k, a] = std::array::from_fn(|_| (0..C).map(|_| row()).collect::<Vec<_>>());
        let qd = |i: usize| 1. - i as f32 / 96.;
        let kd = |i: usize| (i + 1) as f32 / 64.;
        let decay = qd(C - 1);
        let mut error = 0f32;
        for (active, reset) in [(false, false), (false, true), (true, false), (true, true)] {
            // The separate projections materialize the residual before computing the output.
            let mut v = vec![[0.; D]; C];
            let mut o = v.clone();
            let mut next = state.clone();
            let mut got_o = v.clone();
            if active {
                for t in 0..C {
                    let mut proj = [0.; D];
                    if !reset {
                        for (i, m) in state.iter().enumerate() {
                            axpy(&mut proj, w[t][i], m);
                        }
                    }
                    v[t] = std::array::from_fn(|j| u[t][j] - proj[j]);
                }
                for t in 0..C {
                    if !reset {
                        for (i, m) in state.iter().enumerate() {
                            axpy(&mut o[t], qd(t) * q[t][i], m);
                        }
                    }
                    let mut delta = [0.; D];
                    for (&coeff, x) in a[t].iter().zip(&v) {
                        axpy(&mut delta, coeff, x);
                    }
                    for (p, d) in o[t].iter_mut().zip(delta) {
                        *p += d;
                    }
                }
                for (r, dst) in next.iter_mut().enumerate() {
                    let mut update = [0.; D];
                    for (i, values) in v.iter().enumerate() {
                        axpy(&mut update, kd(i) * k[i][r], values);
                    }
                    for (x, delta) in dst.iter_mut().zip(update) {
                        *x = if reset { delta } else { decay * *x + delta };
                    }
                }
            }
            // Apply the transfer kernels' distinct producer and consumer maps.
            let mut compact = vec![[f32::NAN; 4]; 8 * 512];
            for z in 0..8 {
                for tid in 0..512 {
                    let r = (tid / 64) * 16 + (tid / 4) % 16;
                    let col = z * 16 + 4 * (tid % 4);
                    compact[z * 512 + tid].copy_from_slice(&state[r][col..col + 4]);
                }
            }
            if active {
                for (z, slice) in compact.as_chunks_mut::<512>().0.iter_mut().enumerate() {
                    let mut residual = [[0.; 4]; 256];
                    for (tid, values) in residual.iter_mut().enumerate() {
                        let t = tid / 4;
                        for (j, value) in values.iter_mut().enumerate() {
                            let col = z * 16 + 4 * (tid % 4) + j;
                            let (mut wm, mut qm) = (0., 0.);
                            if !reset {
                                for i in 0..D {
                                    let m = slice[i * 4 + tid % 4][j];
                                    wm = w[t][i].mul_add(m, wm);
                                    qm = (qd(t) * q[t][i]).mul_add(m, qm);
                                }
                            }
                            *value = u[t][col] - wm;
                            got_o[t][col] = qm;
                        }
                    }
                    for tid in 0..256 {
                        let t = tid / 4;
                        for j in 0..4 {
                            let mut delta = 0.;
                            let mut updates = [0.; 2];
                            for i in 0..C {
                                let v = residual[4 * i + tid % 4][j];
                                delta = a[t][i].mul_add(v, delta);
                                for (half, update) in updates.iter_mut().enumerate() {
                                    *update = (kd(i) * k[i][t + half * C]).mul_add(v, *update);
                                }
                            }
                            got_o[t][z * 16 + 4 * (tid % 4) + j] += delta;
                            for (half, update) in updates.into_iter().enumerate() {
                                let x = &mut slice[tid + half * 256][j];
                                let old = if reset { 0. } else { *x };
                                *x = decay * old + update;
                            }
                        }
                    }
                }
            }
            let mut committed = vec![[f32::NAN; D]; D];
            for group in 0..8 {
                for tid in 0..512 {
                    let r = group * 16 + tid / 32;
                    let col = 4 * (tid % 32);
                    let src = (tid / 4 % 8) * 512 + 4 * r + tid % 4;
                    committed[r][col..col + 4].copy_from_slice(&compact[src]);
                }
            }
            error = error
                .max(max_error(&got_o, &o))
                .max(max_error(&committed, &next));
        }
        assert_eq!(error, 0.);
        println!("WY fused parity: max_abs={error:.9e}");
    }

    #[test]
    fn wy_matrix_kernels_stage_vectors_and_accumulate_in_fp32() {
        use super::{StateStage, gram, state_step, transform};
        for (kernel, grid) in [
            (gram(), ["32*chunks", "1", "1"]),
            (transform(), ["32*chunks", "2", "1"]),
            (super::chunk_step(), ["seqs", "32", "8"]),
            (state_step(StateStage::VNew), ["seqs", "32", "2"]),
            (state_step(StateStage::Output), ["seqs", "32", "2"]),
            (state_step(StateStage::Update), ["seqs", "32", "4"]),
        ] {
            assert_eq!(kernel.launch.grid, grid);
            assert_eq!(kernel.launch.block, [256, 1, 1]);
            for op in [
                "ld.global.v4.f32",
                "st.shared.f32",
                "bar.sync",
                "ld.shared.f32",
                "fma.rn.f32",
                "st.global.v4.f32",
            ] {
                assert!(
                    kernel.ptx.contains(op),
                    "{}: missing {op}",
                    kernel.launch.entry
                );
            }
            assert!(!kernel.ptx.contains("mma.sync"));
            assert!(!kernel.ptx.contains("bf16"));
        }
    }

    #[test]
    fn chunked_wy_matches_sequential_outputs_and_carry() {
        let mut seed = 0x41de1234u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 8388608. - 1.
        };
        let norm = |x: Row, scale: f32| {
            let inv = 1. / (dot(&x, &x) + 1e-6).sqrt();
            x.map(|v| v * inv * scale)
        };
        let tokens: Vec<_> = (0..2 * C + 13)
            .map(|t| {
                let q = norm(std::array::from_fn(|_| sample()), 1. / (D as f32).sqrt());
                let k = norm(
                    std::array::from_fn(|i| sample() + if i == t % 5 { 3. } else { 0. }),
                    1.,
                );
                let v = std::array::from_fn(|_| sample());
                let a = sample() * 3. - 3.;
                let g = -(0.4f32).exp() * a.exp().ln_1p();
                let beta = 1. / (1. + (-sample() * 4.).exp());
                Token { q, k, v, g, beta }
            })
            .collect();
        let initial: Vec<Row> = (0..D)
            .map(|_| std::array::from_fn(|_| sample() * 0.25))
            .collect();
        let mut output_error = 0f32;
        let mut state_error = 0f32;
        for len in [1, 7, 19, C - 1, C, 2 * C + 13] {
            for fresh in [false, true] {
                let mut actual = initial.clone();
                let mut expected = initial.clone();
                for (c, chunk) in tokens[..len].chunks(C).enumerate() {
                    let reset = fresh && c == 0;
                    let seq = sequential(chunk, &mut expected, reset);
                    let wy = wy_chunk(chunk, &mut actual, reset);
                    output_error = output_error.max(max_error(&wy, &seq));
                    state_error = state_error.max(max_error(&actual, &expected));
                    assert!(
                        output_error < 1e-6 && state_error < 1e-6,
                        "length={len} fresh={fresh} chunk={c} output={output_error} state={state_error}"
                    );
                }
            }
        }
        println!("WY parity: max_abs_output={output_error:.9e} max_abs_state={state_error:.9e}");
    }
}
