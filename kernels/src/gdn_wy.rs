use crate::{common::*, gdn};
use serde_json::{Value, json};

const C: u32 = 64;
const CHUNKS: u32 = MAX_TOKENS / C + SLOT_COUNT;
const HALVES: [u32; 6] = [1, 2, 4, 8, 16, 32];
const FUSED_HALF: u32 = 8;

pub fn kernels() -> Vec<Kernel> {
    let mut kernels = vec![gdn::gates(true), prefix(), pack(), gram(), scale_tril()];
    for n in HALVES {
        if n > FUSED_HALF {
            kernels.push(inverse(n, true));
        }
        kernels.push(inverse(n, false));
    }
    kernels.extend([
        transform(),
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
        &["32769", "32"],
        "in",
        Some((-2e12, 0.)),
    );
    let beta = s.buffer(
        &mut k,
        "beta",
        "f32",
        &["32769", "32"],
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
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let c = k.ctaid_x();
    let t = k.ctaid_y();
    let h = k.tid_x();
    let it = k.mad_lo_u32_imm(c, 64, t);
    let row = id_at(&mut k, rows, it);
    let zero = k.const_f32(0.);
    let valid = k.setp_lt_u32(row, tokens);
    let p = k.global_addr_2d(beta, row, 128, h, 4);
    let x = k.ld_global_f32(p);
    let bv = k.selp_f32(x, zero, valid);
    let sum = k.const_f32(0.);
    let start = k.const_u32(0);
    let end = k.const_u32(64);
    k.while_lt_u32_step(start, end, 1, |k, r| {
        let i = k.mad_lo_u32_imm(c, 64, r);
        let row = id_at(k, rows, i);
        let valid = k.setp_lt_u32(row, tokens);
        let p = k.global_addr_2d(g, row, 128, h, 4);
        let x = k.ld_global_f32(p);
        let gv = k.selp_f32(x, zero, valid);
        let i = k.mad_lo_u32_imm(t, 64, r);
        let mask = load_f32(k, tril, i);
        k.fma_f32_into(sum, mask, gv, sum);
    });
    let bh = k.mad_lo_u32_imm(c, 32, h);
    let ix = k.mad_lo_u32_imm(bh, 64, t);
    store_f32(&mut k, logs, ix, sum);
    store_f32(&mut k, b, ix, bv);
    s.math = vec![
        pw("valid", "cmp_lt", &["chunk_rows", "sentinel"]),
        reshape("mask", "valid", &["chunks", "64", "1"]),
        gather("gs", "g", "chunk_rows"),
        gather("bs", "beta", "chunk_rows"),
        masked("padded", "mask", "gs"),
        masked("coeff", "mask", "bs"),
        contract("sums", "tril", "padded"),
        json!({"op":"transpose","input":"sums","out":"prefix","perm":[0,2,1]}),
        json!({"op":"transpose","input":"coeff","out":"beta_chunk","perm":[0,2,1]}),
    ];
    s.finish(k, "prefill", ["chunks", "64", "1"], 32)
}

fn pack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_pack_chunk");
    let qk = input(&mut s, &mut k, "qk", &["32769", "32", "128"], 1.01);
    let qkv = s.bf16(&mut k, "qkv", &["32769", "64", "128"], "in");
    let rows = s.ids(&mut k, "chunk_rows", &["chunks", "64"], MAX_TOKENS + 1);
    let logs = s.buffer(&mut k, "prefix", "f32", &GATES, "in", Some((-2e14, 0.)));
    let beta = s.buffer(&mut k, "beta_chunk", "f32", &GATES, "in", Some((0., 1.)));
    let outs = [
        "q_chunk", "k_chunk", "w_raw", "u_raw", "q_scaled", "k_scaled",
    ]
    .map(|name| output(&mut s, &mut k, name, &VECTORS));
    let decay = output(&mut s, &mut k, "chunk_decay", &["chunks", "32"]);
    let sentinel = s.ids(&mut k, "sentinel", &["1"], MAX_TOKENS + 1);
    let offset = k.const_u32(0);
    let tokens = id_at(&mut k, sentinel, offset);
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let c = k.ctaid_x();
    let h = k.ctaid_y();
    let t = k.ctaid_z();
    let j = k.tid_x();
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
    let x = k.ld_global_f32(qp);
    let y = k.ld_global_f32(kp);
    let z = k.ld_global_bf16_as_f32(vp);
    let q = k.selp_f32(x, zero, valid);
    let key = k.selp_f32(y, zero, valid);
    let v = k.selp_f32(z, zero, valid);
    let q = k.mul_f32_imm(q, scale as f32);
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
    let w = k.mul_f32(b, d);
    let w = k.mul_f32(w, key);
    let u = k.mul_f32(b, v);
    let qs = k.mul_f32(d, q);
    let ks = k.mul_f32(suffix, key);
    let dst = k.mad_lo_u32_imm(i, 128, j);
    for (out, x) in outs.into_iter().zip([q, key, w, u, qs, ks]) {
        store_f32(&mut k, out, dst, x);
    }
    let leader = k.setp_eq_u32_imm(j, 0);
    let tail = k.setp_eq_u32_imm(t, 63);
    let write = k.and_pred(leader, tail);
    k.if_then(write, |k| store_f32(k, decay, bh, d));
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
    for (name, a, x) in [
        ("w_raw", "bd", "k_chunk"),
        ("u_raw", "beta_chunk", "v"),
        ("q_scaled", "d", "q_chunk"),
        ("k_scaled", "post", "k_chunk"),
    ] {
        let coeff = format!("{name}_coeff");
        s.math.extend([
            reshape(&coeff, a, &["chunks", "32", "64", "1"]),
            pw(name, "mul", &[&coeff, x]),
        ]);
    }
    s.finish(k, "prefill", ["chunks", "32", "64"], 128)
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

fn gram() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_gram");
    let [q, key] = ["q_chunk", "k_chunk"].map(|name| input(&mut s, &mut k, name, &VECTORS, 1.01));
    let [kk, qk] = ["kk", "qk"].map(|name| output(&mut s, &mut k, name, &GRAM));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let t = k.ctaid_y();
    let j = k.tid_x();
    let i = k.mad_lo_u32_imm(bh, 64, t);
    let z = k.mad_lo_u32_imm(bh, 64, j);
    let row = k.global_addr_1d(key, i, 512);
    let query = k.global_addr_1d(q, i, 512);
    let col = k.global_addr_1d(key, z, 512);
    let x = k.const_f32(0.);
    let y = k.const_f32(0.);
    let start = k.const_u32(0);
    let end = k.const_u32(128);
    k.while_lt_u32_step(start, end, 1, |k, p| {
        let a = load_f32(k, row, p);
        let b = load_f32(k, query, p);
        let c = load_f32(k, col, p);
        k.fma_f32_into(x, a, c, x);
        k.fma_f32_into(y, b, c, y);
    });
    let dst = k.mad_lo_u32_imm(i, 64, j);
    store_f32(&mut k, kk, dst, x);
    store_f32(&mut k, qk, dst, y);
    for (out, lhs) in [("kk", "k_chunk"), ("qk", "q_chunk")] {
        s.math.push(
            json!({"op":"contract","lhs":lhs,"rhs":"k_chunk","transpose_rhs":true,"out":out}),
        );
    }
    s.finish(k, "prefill", ["32*chunks", "64", "1"], 64)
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
    let [w, u] = ["w", "u"].map(|name| output(&mut s, &mut k, name, &VECTORS));
    s.dim(&mut k, "chunks", 1, CHUNKS);
    let bh = k.ctaid_x();
    let t = k.ctaid_y();
    let j = k.tid_x();
    let row = k.and_b32_imm(t, 31);
    let bottom = k.shr_u32_imm(t, 5);
    let ptr = k.global_addr_2d(inv, bh, 16384, row, 512);
    let ptr = k.global_addr_1d(ptr, bottom, 8);
    let w0 = k.global_addr_2d(wr, bh, 32768, j, 4);
    let u0 = k.global_addr_2d(ur, bh, 32768, j, 4);
    let x = k.const_f32(0.);
    let y = k.const_f32(0.);
    let start = k.const_u32(0);
    let end = k.const_u32(64);
    k.while_lt_u32_step(start, end, 1, |k, p| {
        let col = k.and_b32_imm(p, 31);
        let side = k.shr_u32_imm(p, 5);
        let a = k.global_addr_2d(ptr, col, 16, side, 4);
        let m = k.ld_global_f32(a);
        let b = k.global_addr_1d(w0, p, 512);
        let c = k.global_addr_1d(u0, p, 512);
        let w = k.ld_global_f32(b);
        let u = k.ld_global_f32(c);
        k.fma_f32_into(x, m, w, x);
        k.fma_f32_into(y, m, u, y);
    });
    let i = k.mad_lo_u32_imm(bh, 64, t);
    let dst = k.mad_lo_u32_imm(i, 128, j);
    store_f32(&mut k, w, dst, x);
    store_f32(&mut k, u, dst, y);
    s.math = vec![
        reshape("quad", "inverse", &["32*chunks", "32", "32", "2", "2"]),
        json!({"op":"transpose","input":"quad","out":"blocks","perm":[0,3,1,4,2]}),
        reshape("t", "blocks", &GRAM),
        contract("w", "t", "w_raw"),
        contract("u", "t", "u_raw"),
    ];
    s.finish(k, "prefill", ["32*chunks", "64", "1"], 128)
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
    let capacity = CHUNKS.to_string();
    let vectors = [capacity.as_str(), "32", "64", "128"];
    let state = ["32", "32", "128", "128"];
    let step = ["seqs", "32", "64", "128"];
    let gram = [capacity.as_str(), "32", "64", "64"];
    let decay = [capacity.as_str(), "32"];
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
    let chunks = s.ids(&mut k, "chunk_ids", &["seqs"], CHUNKS);
    let slots = s.destinations(&mut k, "slot_ids", &["seqs"], SLOT_COUNT, true);
    let reset = s.ids(&mut k, "reset_mask", &["seqs"], 2);
    let matrix = if update {
        s.state(&mut k, "matrix", "f32", &state, 65536.)
    } else {
        input(&mut s, &mut k, "matrix", &state, 65536.)
    };
    let out = (!update).then(|| {
        output(
            &mut s,
            &mut k,
            if vnew { "v_new" } else { "o_chunk" },
            &step,
        )
    });
    s.dim(&mut k, "seqs", 1, 32);
    let seq = k.ctaid_x();
    let h = k.ctaid_y();
    let t = k.ctaid_z();
    let j = k.tid_x();
    let cid = id_at(&mut k, chunks, seq);
    let slot = id_at(&mut k, slots, seq);
    let clear = id_at(&mut k, reset, seq);
    let bh = k.mad_lo_u32_imm(cid, 32, h);
    let sh = k.mad_lo_u32_imm(seq, 32, h);
    let active = k.setp_ne_u32_imm(slot, 0);
    let result = k.const_f32(0.);
    k.if_then(active, |k| {
        let state = k.global_addr_2d(matrix, slot, 2097152, h, 65536);
        let col = k.global_addr_1d(state, j, 4);
        let carry = k.setp_eq_u32_imm(clear, 0);
        let prior = k.const_f32(0.);
        let offset = k.mad_lo_u32_imm(bh, 64, t);
        if update {
            let entry = k.global_addr_1d(col, t, 512);
            k.if_then(carry, |k| {
                let d = load_f32(k, y, bh);
                let old = k.ld_global_f32(entry);
                k.mul_f32_into(prior, d, old);
            });
        } else {
            k.if_then(carry, |k| {
                let row = k.global_addr_1d(x, offset, 512);
                let start = k.const_u32(0);
                let end = k.const_u32(128);
                k.while_lt_u32_step(start, end, 1, |k, p| {
                    let a = load_f32(k, row, p);
                    let addr = k.global_addr_1d(col, p, 512);
                    let b = k.ld_global_f32(addr);
                    k.fma_f32_into(prior, a, b, prior);
                });
            });
        }
        if let Some(v) = v {
            let row = if update {
                k.global_addr_2d(x, bh, 32768, t, 4)
            } else {
                k.global_addr_1d(y, offset, 256)
            };
            let vp = k.global_addr_2d(v, sh, 32768, j, 4);
            let start = k.const_u32(0);
            let end = k.const_u32(64);
            let acc = k.const_f32(0.);
            k.while_lt_u32_step(start, end, 1, |k, p| {
                let addr = k.global_addr_1d(row, p, if update { 512 } else { 4 });
                let a = k.ld_global_f32(addr);
                let addr = k.global_addr_1d(vp, p, 512);
                let b = k.ld_global_f32(addr);
                k.fma_f32_into(acc, a, b, acc);
            });
            k.add_f32_into(result, prior, acc);
            if update {
                let entry = k.global_addr_1d(col, t, 512);
                k.st_global_f32(entry, result);
            }
        } else {
            let ptr = k.global_addr_2d(y, offset, 512, j, 4);
            let u = k.ld_global_f32(ptr);
            let val = k.sub_f32(u, prior);
            k.assign_f32(result, val);
        }
    });
    if let Some(out) = out {
        let row = k.mad_lo_u32_imm(sh, 64, t);
        let dst = k.global_addr_2d(out, row, 512, j, 4);
        k.st_global_f32(dst, result);
    }
    s.math = vec![
        gather("x", name, "chunk_ids"),
        gather("y", aux, "chunk_ids"),
        gather("prev", "matrix", "slot_ids"),
        reshape("valid", "slot_ids", &["seqs", "1", "1", "1"]),
        reshape("reset", "reset_mask", &["seqs", "1", "1", "1"]),
        constant("carry", "cmp_eq", "reset", 0.),
    ];
    if update {
        s.math.extend([
            reshape("decay", "y", &["seqs", "32", "1", "1"]),
            pw("old", "mul", &["decay", "prev"]),
            json!({"op":"transpose","input":"x","out":"kt","perm":[0,1,3,2]}),
            contract("delta", "kt", "v_new"),
        ]);
    } else {
        s.math.push(contract("old", "x", "prev"));
        if !vnew {
            s.math.push(contract("delta", "y", "v_new"));
        }
    }
    s.math.push(masked("prior", "carry", "old"));
    if vnew {
        s.math.extend([
            pw("err", "sub", &["y", "prior"]),
            masked("v_new", "valid", "err"),
        ]);
    } else {
        s.math.push(pw("sum", "add", &["prior", "delta"]));
        s.math.push(if update {
            scatter("matrix", "slot_ids", "sum", true)
        } else {
            masked("o_chunk", "valid", "sum")
        });
    }
    s.finish(
        k,
        "prefill",
        ["seqs", "32", if update { "128" } else { "64" }],
        128,
    )
}

fn unpack() -> Kernel {
    let (mut s, mut k) = OpSpec::new("gdn_wy_unpack_out");
    let o = input(&mut s, &mut k, "o_chunk", &["32", "32", "64", "128"], 1e12);
    let src = s.ids(&mut k, "source_rows", &["valid"], 2048);
    let dst = s.destinations(&mut k, "rows", &["valid"], MAX_TOKENS, false);
    let packed = s.buffer(
        &mut k,
        "o",
        "f32",
        &["32768", "32", "128"],
        "in_out",
        Some((-1e12, 1e12)),
    );
    s.dim(&mut k, "valid", 1, 2048);
    let t = k.ctaid_x();
    let h = k.ctaid_y();
    let j = k.tid_x();
    let from = id_at(&mut k, src, t);
    let to = id_at(&mut k, dst, t);
    let seq = k.shr_u32_imm(from, 6);
    let pos = k.and_b32_imm(from, 63);
    let head = k.mad_lo_u32_imm(seq, 32, h);
    let row = k.mad_lo_u32_imm(head, 64, pos);
    let p = k.global_addr_2d(o, row, 512, j, 4);
    let x = k.ld_global_f32(p);
    let out = k.mad_lo_u32_imm(to, 32, h);
    let p = k.global_addr_2d(packed, out, 512, j, 4);
    k.st_global_f32(p, x);
    s.math = vec![
        json!({"op":"transpose","input":"o_chunk","out":"seq_rows","perm":[0,2,1,3]}),
        reshape("table", "seq_rows", &["2048", "32", "128"]),
        gather("values", "table", "source_rows"),
        scatter("o", "rows", "values", false),
    ];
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
                        output_error < 1e-4 && state_error < 1e-4,
                        "length={len} fresh={fresh} chunk={c} output={output_error} state={state_error}"
                    );
                }
            }
        }
        println!("WY parity: max_abs_output={output_error:.9e} max_abs_state={state_error:.9e}");
    }
}
