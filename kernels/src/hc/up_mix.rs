//! Each CTA owns 64 tokens by 64 output channels. The four projection
//! slices share one activation tile and accumulate directly into the mix.
use super::*;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

const SW: SwizzleLayout = SwizzleLayout::Xor64B;

fn panel(k: &mut KernelBuilder, name: String) -> SmemRegion {
    k.declare_shared(name, SW.align(), "b8", 1, 64 * SW.row_bytes())
}

fn addr(k: &mut KernelBuilder, panel: &SmemRegion, row: Reg32, col: Reg32) -> Reg32 {
    let base = k.smem_base(panel);
    let offset = k.mad_lo_u32_imm(row, SW.row_bytes(), col);
    let p = k.add_u32(base, offset);
    let sw = k.and_b32_imm(row, SW.row_mask());
    let sw = k.shl_b32_imm(sw, 4);
    k.xor_b32(p, sw)
}

// Express the stream order explicitly. Each contract consumes the original
// row-major weight slice and feeds the sigmoid without a BF16 round trip.
fn math(s: &mut OpSpec) {
    let mut sum = String::new();
    for i in 0..4 {
        let name = |prefix: &str| format!("{prefix}{i}");
        s.math.extend([
            slice(&name("w"), "w_up", 0, i * HIDDEN, (i + 1) * HIDDEN),
            json!({"op":"contract", "lhs":"low_rank", "rhs":name("w"), "out":name("up"), "transpose_rhs":true}),
            pw(&name("gate"), "sigmoid", &[&name("up")]),
            slice(&name("stream"), "norm", 1, i, i + 1),
            reshape(&name("n"), &name("stream"), &["tokens", "2048"]),
            pw(&name("product"), "mul", &[&name("gate"), &name("n")]),
        ]);
        if i == 0 {
            sum = name("product");
        } else {
            s.math
                .push(pw(&name("sum"), "add", &[&sum, &name("product")]));
            sum = name("sum");
        }
    }
    s.math.extend([
        constant("scaled", "scale", &sum, 0.25),
        pw("x", "cast_bf16", &["scaled"]),
    ]);
}

pub(super) fn kernel() -> Kernel {
    let (mut s, mut k) = OpSpec::new("fused_hc_up_mix_prefill");
    let low = s.bf16(&mut k, "low_rank", &["tokens", "256"], "in");
    let weights = s.bf16(&mut k, "w_up", &["8192", "256"], "in");
    let norm = s.bf16(&mut k, "norm", &["tokens", "4", "2048"], "in");
    let x = s.bf16(&mut k, "x", &["tokens", "2048"], "out");
    let tokens = s.dim(&mut k, "tokens", 1, MAX_BATCH_TOKENS);
    math(&mut s);
    let m = k.ctaid_y();
    let n = k.ctaid_x();
    let m = k.mul_lo_u32_imm(m, 64);
    let n = k.mul_lo_u32_imm(n, 64);
    let warp = k.warpid();
    let lane = k.laneid();
    let lo = k.and_b32_imm(lane, 7);
    let hi = k.shr_u32_imm(lane, 3);
    let copy_row = k.mad_lo_u32_imm(warp, 8, lo);
    let copy_col = k.shl_b32_imm(hi, 4);
    let row = k.add_u32(m, copy_row);
    let col = k.add_u32(n, copy_row);
    let valid = k.setp_lt_u32(row, tokens);
    let bytes = k.const_u32(16);
    let zero = k.const_u32(0);
    let size = k.selp_u32(bytes, zero, valid);
    let a: [_; 8] = std::array::from_fn(|i| {
        let tile = panel(&mut k, format!("a{i}"));
        let dst = addr(&mut k, &tile, copy_row, copy_col);
        let offset = k.add_u32_imm(copy_col, i as u32 * 64);
        let src = k.global_addr_2d(low, row, 512, offset, 1);
        k.cp_async_16b_zfill(dst, src, size);
        tile
    });
    k.cp_async_commit_group();
    let b = [0, 1, 2, 3].map(|i| panel(&mut k, format!("b{i}")));
    // Two alternating 64-wide K stages. Enqueue the next stream before
    // its predecessor's gate, and wait for the last group only on drain.
    let prefetch = |k: &mut KernelBuilder, stage: usize| {
        let row = k.add_u32_imm(col, (stage / 4) as u32 * HIDDEN);
        for j in 0..2 {
            let tile = &b[2 * (stage % 2) + j];
            let dst = addr(k, tile, copy_row, copy_col);
            let offset = k.add_u32_imm(copy_col, ((stage % 4) * 128 + j * 64) as u32);
            let src = k.global_addr_2d(weights, row, 512, offset, 1);
            k.cp_async_16b_zfill(dst, src, bytes);
        }
        k.cp_async_commit_group();
    };
    prefetch(&mut k, 0);
    prefetch(&mut k, 1);
    // Four warp rows by two warp columns: each warp owns a 16 x 32 tile.
    // LDMATRIX.x4 reads two 8-row pieces at each of two K offsets.
    let wm = k.shr_u32_imm(warp, 1);
    let wn = k.and_b32_imm(warp, 1);
    let r = k.and_b32_imm(lane, 15);
    let c = k.shr_u32_imm(lane, 4);
    let c = k.shl_b32_imm(c, 4);
    let ar = k.mad_lo_u32_imm(wm, 16, r);
    let br = k.mad_lo_u32_imm(wn, 32, r);
    let group = k.shr_u32_imm(lane, 2);
    let pair = k.and_b32_imm(lane, 3);
    let row = k.mad_lo_u32_imm(wm, 16, m);
    let row = k.add_u32(row, group);
    let rows = [row, k.add_u32_imm(row, 8)];
    let col = k.mad_lo_u32_imm(wn, 32, n);
    let col = k.mad_lo_u32_imm(pair, 2, col);
    let cols = [0, 8, 16, 24].map(|i| k.add_u32_imm(col, i));
    let mut sums = [[k.const_f32(0.); 4]; 4];
    for stream in 0..4 {
        let mut dots: [_; 4] = std::array::from_fn(|_| MmaAcc::zero(&mut k));
        for part in 0..4 {
            let stage = 4 * stream + part;
            k.cp_async_wait_group(u32::from(stage != 15));
            k.bar_sync();
            for j in 0..2 {
                for step in [0, 32] {
                    let offset = k.add_u32_imm(c, step);
                    let pa = addr(&mut k, &a[2 * part + j], ar, offset);
                    let lhs = k.ldmatrix_x4_b16(pa);
                    for i in 0..2 {
                        let row = k.add_u32_imm(br, i * 16);
                        let pb = addr(&mut k, &b[2 * (part % 2) + j], row, offset);
                        // Pair matching rows across K halves of the [N,K] tile.
                        let [u, v, w, z] = k.ldmatrix_x4_b16(pb);
                        dots[2 * i as usize].mma_bf16(&mut k, lhs, [u, w]);
                        dots[2 * i as usize + 1].mma_bf16(&mut k, lhs, [v, z]);
                    }
                }
            }
            if stage < 14 {
                k.bar_sync();
                prefetch(&mut k, stage + 2);
            }
        }
        for (i, col) in cols.into_iter().enumerate() {
            let col = k.add_u32_imm(col, stream as u32 * HIDDEN);
            for (j, row) in rows.into_iter().enumerate() {
                let valid = k.setp_lt_u32(row, tokens);
                let p = k.global_addr_2d(norm, row, 16384, col, 2);
                let values = [(); 2].map(|_| k.const_f32(0.));
                k.if_then(valid, |k| {
                    let pair = k.ld_global_u32(p);
                    let (lo, hi) = k.unpack_bf16x2_to_f32(pair);
                    k.assign_f32(values[0], lo);
                    k.assign_f32(values[1], hi);
                });
                for (l, v) in values.into_iter().enumerate() {
                    let index = 2 * j + l;
                    let g = sigmoid(&mut k, dots[i].regs()[index]);
                    sums[i][index] = k.fma_f32(g, v, sums[i][index]);
                }
            }
        }
    }
    for (i, row) in rows.into_iter().enumerate() {
        let valid = k.setp_lt_u32(row, tokens);
        k.if_then(valid, |k| {
            for (col, vals) in cols.into_iter().zip(sums) {
                let p = k.global_addr_2d(x, row, 4096, col, 2);
                let lo = k.mul_f32_imm(vals[2 * i], 0.25);
                let hi = k.mul_f32_imm(vals[2 * i + 1], 0.25);
                let bits = k.cvt_rn_bf16x2_f32(hi, lo);
                k.st_global_b32(p, bits);
            }
        });
    }
    s.finish(k, "fused", ["32", "cdiv(tokens, 64)", "1"], 256)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fused_hc_up_mix_keeps_four_fp32_projections_in_registers() {
        let op = kernel();
        assert_eq!(op.launch.grid, ["32", "cdiv(tokens, 64)", "1"]);
        assert_eq!(op.launch.block, [256, 1, 1]);
        assert_eq!(json!(op.launch)["static_smem_bytes"], 49152);
        assert_eq!(op.spec.dims["tokens"], json!({"min":1,"max":8192}));
        assert_eq!(op.spec.params[1]["shape"], json!(["8192", "256"]));
        for i in 0..4 {
            assert!(op.spec.math.contains(&slice(
                &format!("w{i}"),
                "w_up",
                0,
                2048 * i,
                2048 * (i + 1)
            )));
            assert!(op.spec.math.contains(&pw(
                &format!("gate{i}"),
                "sigmoid",
                &[&format!("up{i}")]
            )));
        }
        let ptx = op.ptx;
        assert_eq!(ptx.matches("cp.async.cg.shared.global").count(), 8 + 4 * 8);
        assert_eq!(
            ptx.matches("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32")
                .count(),
            4 * 16 * 4
        );
        assert_eq!(ptx.matches("rcp.rn.f32").count(), 4 * 16);
        assert_eq!(ptx.matches("cvt.rn.bf16x2.f32").count(), 8);
        assert_eq!(ptx.matches("st.global").count(), 8);
        assert!(
            !ptx.split_once("rcp.rn.f32")
                .unwrap()
                .0
                .contains("cvt.rn.bf16")
        );
    }

    #[test]
    fn fused_hc_up_mix_fragments_cover_each_live_output_once() {
        for tokens in [1_usize, 15, 32, 63, 64, 65] {
            let mut writes = vec![0u8; tokens * 2048];
            for m in (0..tokens).step_by(64) {
                for n in (0..2048).step_by(64) {
                    for tid in 0..256 {
                        let (warp, lane) = (tid / 32, tid % 32);
                        for r in [0, 8] {
                            let row = m + (warp / 2) * 16 + lane / 4 + r;
                            if row < tokens {
                                for c in [0, 8, 16, 24] {
                                    let col = n + (warp % 2) * 32 + 2 * (lane % 4) + c;
                                    writes[row * 2048 + col] += 1;
                                    writes[row * 2048 + col + 1] += 1;
                                }
                            }
                        }
                    }
                }
            }
            assert!(writes.iter().all(|count| *count == 1));
        }
    }
}
