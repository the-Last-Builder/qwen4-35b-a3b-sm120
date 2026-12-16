//! One CTA retains a [128,16] FP32 state strip across a sequence's chunks.
use super::*;
use verikernel_dsl::{MmaAcc, MmaLaneCoords};

fn dot(k: &mut KernelBuilder, base: Reg64, b: Reg32, width: u32) -> [MmaAcc; 2] {
    let mut d = [MmaAcc::zero(k), MmaAcc::zero(k)];
    for step in 0..width / 16 {
        let a = std::array::from_fn(|slot| {
            let off = step * 32 + (slot % 2) as u32 * 16 * width + (slot / 2) as u32 * 16;
            let addr = k.add_u64_imm(base, u64::from(off));
            k.ld_global_u32(addr)
        });
        for (n, acc) in d.iter_mut().enumerate() {
            let addr = k.add_u32_imm(b, step * 768 + n as u32 * 16);
            let rhs = k.ldmatrix_x2_trans_b16(addr);
            acc.mma_bf16(k, a, rhs);
        }
    }
    d
}

pub(super) fn chunked() -> Kernel {
    let (mut spec, mut k) = OpSpec::new("gdn_wy_chunked_mma");
    let vectors = ["chunks", "32", "64", "128"];
    let u = spec.buffer(&mut k, "u", "bf16", &vectors, "in", Some((-1., 1.)));
    let w = spec.buffer(&mut k, "w", "bf16", &vectors, "in", Some((-0.001, 0.001)));
    let q = spec.buffer(
        &mut k,
        "q",
        "bf16",
        &["chunks", "16", "64", "128"],
        "in",
        Some((-1., 1.)),
    );
    let a = spec.buffer(
        &mut k,
        "a",
        "bf16",
        &["chunks", "32", "64", "64"],
        "in",
        Some((-1., 1.)),
    );
    let kt = spec.buffer(
        &mut k,
        "kt",
        "bf16",
        &["chunks", "32", "128", "64"],
        "in",
        Some((-0.001, 0.001)),
    );
    let p = spec.buffer(
        &mut k,
        "p",
        "f32",
        &["chunks", "32", "64"],
        "in",
        Some((-16., 0.)),
    );
    let decay = spec.buffer(
        &mut k,
        "decay",
        "f32",
        &["chunks", "32"],
        "in",
        Some((0., 1.01)),
    );
    let starts = spec.buffer(&mut k, "starts", "u32", &["seqs"], "in", Some((0., 255.)));
    let counts = spec.buffer(&mut k, "counts", "u32", &["seqs"], "in", Some((1., 256.)));
    let state = spec.buffer(
        &mut k,
        "state",
        "f32",
        &["seqs", "32", "128", "128"],
        "in_out",
        Some((-1., 1.)),
    );
    let out = spec.bf16(&mut k, "out", &vectors, "out");
    spec.dim(&mut k, "chunks", 1, 256);
    spec.dim(&mut k, "seqs", 1, MAX_BATCH_SEQS);
    spec.math.push(json!({
        "op":"chunked_wy", "out":"out", "state_inout":"state", "u":"u", "w":"w",
        "q":"q", "a":"a", "k_tail_t":"kt", "p":"p", "decay":"decay",
        "seq_starts":"starts", "seq_counts":"counts"
    }));
    // A 48-byte pitch holds 16 BF16 values plus padding for transposed ldmatrix.
    let s_tile = k.declare_shared("s_tile", SmemAlign::B16, "b8", 1, 128 * 48);
    let v_tile = k.declare_shared("v_tile", SmemAlign::B16, "b8", 1, 64 * 48);
    let seq = k.ctaid_x();
    let h = k.ctaid_y();
    let strip = k.ctaid_z();
    let lane = k.laneid();
    let warp = k.warpid();
    let MmaLaneCoords { gid, tid4 } = MmaLaneCoords::from_lane(&mut k, lane);
    let row = k.mad_lo_u32_imm(warp, 16, gid);
    let pair = k.mul_lo_u32_imm(tid4, 2);
    let col = k.mad_lo_u32_imm(strip, 16, pair);
    let start_ptr = k.global_addr_1d(starts, seq, 4);
    let count_ptr = k.global_addr_1d(counts, seq, 4);
    let start = k.ld_global_u32(start_ptr);
    let count = k.ld_global_u32(count_ptr);
    let sh = k.mad_lo_u32_imm(seq, 32, h);
    let s_row = k.mad_lo_u32_imm(sh, 128, row);
    let s_base = k.global_addr_2d(state, s_row, 512, col, 4);
    let s_ptr: [[_; 4]; 4] = std::array::from_fn(|tile| {
        std::array::from_fn(|slot| {
            let r = tile / 2 * 64 + slot / 2 * 8;
            let d = tile % 2 * 8 + slot % 2;
            k.add_u64_imm(s_base, (r * 512 + d * 4) as u64)
        })
    });
    let s = s_ptr.map(|tile| tile.map(|ptr| k.ld_global_f32(ptr)));
    let ld_row = k.and_b32_imm(lane, 15);
    let [(sw, sr), (vw, vr)] = [s_tile, v_tile].map(|tile| {
        let base = k.smem_base(&tile);
        let writer = k.mad_lo_u32_imm(row, 48, base);
        (
            k.mad_lo_u32_imm(pair, 2, writer),
            k.mad_lo_u32_imm(ld_row, 48, base),
        )
    });
    let iv = k.const_u32(0);
    k.while_lt_u32_step(iv, count, 1, |k, iv| {
        let c = k.add_u32(start, iv);
        let ch = k.mad_lo_u32_imm(c, 32, h);
        let qh = k.shr_u32_imm(h, 1);
        let cq = k.mad_lo_u32_imm(c, 16, qh);
        let r = k.mad_lo_u32_imm(ch, 64, row);
        let qr = k.mad_lo_u32_imm(cq, 64, row);
        let kr = k.mad_lo_u32_imm(ch, 128, row);
        let decay_addr = k.global_addr_1d(decay, ch, 4);
        let decay = k.ld_global_f32(decay_addr);
        // Only the projections read rounded S; the loop carry never leaves FP32.
        for (tile, regs) in s.iter().enumerate() {
            for (half, pair) in regs.as_chunks::<2>().0.iter().enumerate() {
                let word = k.cvt_rn_bf16x2_f32(pair[1], pair[0]);
                let dst = k.add_u32_imm(sw, (tile / 2 * 3072 + tile % 2 * 16 + half * 384) as u32);
                k.st_shared_u32(dst, word);
            }
        }
        k.bar_sync();
        let wb = k.global_addr_2d(w, r, 256, pair, 2);
        let qb = k.global_addr_2d(q, qr, 256, pair, 2);
        let ws = dot(k, wb, sr, 128);
        let qs = dot(k, qb, sr, 128);
        let ub = k.global_addr_2d(u, r, 256, col, 2);
        let pb = k.global_addr_1d(p, r, 4);
        // Keep prior in registers and publish rounded V_new for both products.
        let prior: [[(RegF32, RegF32); 2]; 2] = std::array::from_fn(|n| {
            std::array::from_fn(|half| {
                let src = k.add_u64_imm(ub, (half * 2048 + n * 16) as u64);
                let word = k.ld_global_u32(src);
                let (lo, hi) = k.unpack_bf16x2_to_f32(word);
                let v0 = k.sub_f32(lo, ws[n].regs()[2 * half]);
                let v1 = k.sub_f32(hi, ws[n].regs()[2 * half + 1]);
                let v = k.cvt_rn_bf16x2_f32(v1, v0);
                let dst = k.add_u32_imm(vw, (n * 16 + half * 384) as u32);
                k.st_shared_u32(dst, v);
                let addr = k.add_u64_imm(pb, (half * 32) as u64);
                let prefix = k.ld_global_f32(addr);
                let log2 = k.mul_f32_imm(prefix, std::f32::consts::LOG2_E);
                let factor = k.ex2_approx_f32(log2);
                let lo = k.mul_f32(factor, qs[n].regs()[2 * half]);
                let hi = k.mul_f32(factor, qs[n].regs()[2 * half + 1]);
                let word = k.cvt_rn_bf16x2_f32(hi, lo);
                k.unpack_bf16x2_to_f32(word)
            })
        });
        k.bar_sync();
        let ab = k.global_addr_2d(a, r, 128, pair, 2);
        let av = dot(k, ab, vr, 64);
        let ob = k.global_addr_2d(out, r, 256, col, 2);
        for (n, tile) in prior.iter().enumerate() {
            for (half, &(lo, hi)) in tile.iter().enumerate() {
                let lo = k.add_f32(lo, av[n].regs()[2 * half]);
                let hi = k.add_f32(hi, av[n].regs()[2 * half + 1]);
                let word = k.cvt_rn_bf16x2_f32(hi, lo);
                let dst = k.add_u64_imm(ob, (half * 2048 + n * 16) as u64);
                k.st_global_u32(dst, word);
            }
        }
        let kb = k.global_addr_2d(kt, kr, 128, pair, 2);
        for block in 0..2 {
            let base = k.add_u64_imm(kb, block as u64 * 8192);
            let kv = dot(k, base, vr, 64);
            for (n, acc) in kv.iter().enumerate() {
                for (&reg, x) in s[block * 2 + n].iter().zip(acc.regs()) {
                    k.fma_f32_into(reg, decay, reg, x);
                }
            }
        }
        k.bar_sync();
    });
    for (ptr, value) in s_ptr.into_iter().flatten().zip(s.into_iter().flatten()) {
        k.st_global_f32(ptr, value);
    }
    spec.finish(k, "fused", ["seqs", "32", "8"], 128)
}
