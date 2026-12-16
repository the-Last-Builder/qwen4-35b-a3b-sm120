//! One expert per 32-row tile. The paired projection reuses each activation
//! fragment for gate and up and writes only BF16-rounded SwiGLU.
use crate::common::*;
use serde_json::json;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

pub fn kernels() -> Vec<Kernel> {
    vec![
        projection(
            "moe_fp8_grouped_gate_up_swiglu_mma",
            512,
            HIDDEN,
            ["gate", "up"],
        ),
        projection("moe_fp8_grouped_down_mma", HIDDEN, 512, ["y"]),
    ]
}

const M: u32 = 32;
const N: u32 = 128;
const LAYOUT: SwizzleLayout = SwizzleLayout::Xor64B;
// A partial last tile costs fewer than M rows per nonempty expert.
pub const MAX_TILES: u32 = MAX_BATCH_TOKENS.div_ceil(16) * 4 + 256;
pub const MAX_ROWS: u32 = MAX_TILES * M;

// The physical weight matrix flattens expert and output row for cp.async.
// Restore those axes in the specification before gathering by expert.
fn projection_weights<const P: usize>(
    s: &mut OpSpec,
    k: &mut KernelBuilder,
    rows: u32,
    width: u32,
    names: [&str; P],
) -> [(Reg64, Reg64); P] {
    let blocks = width / 128;
    let b = blocks.to_string();
    let g = (rows / 128).to_string();
    let r = rows.to_string();
    let d = width.to_string();
    // Surplus tiles select a virtual zero bank, never physical expert 256.
    names.map(|output| {
        let label = |suffix: &str| {
            if P == 2 {
                format!("{output}_{suffix}")
            } else {
                suffix.to_string()
            }
        };
        let w = s.buffer(
            k,
            &label("w"),
            "e4m3",
            &[&(rows * 256).to_string(), &d],
            "in",
            None,
        );
        let ws = s.buffer(
            k,
            &label("w_scale"),
            "f32",
            &["256", &g, &b],
            "in",
            Some((0., 65536.)),
        );
        s.math
            .push(reshape(&label("experts"), &label("w"), &["256", &r, &d]));
        s.math
            .extend(padded_table(&label("weight_banks"), &label("experts")));
        s.math
            .extend(padded_table(&label("scale_banks"), &label("w_scale")));
        s.math.extend([
            gather(&label("weights"), &label("weight_banks"), "tile_expert_ids"),
            gather(&label("sw"), &label("scale_banks"), "tile_expert_ids"),
            reshape(
                &label("weight_scale"),
                &label("sw"),
                &["tiles", "1", &g, &b],
            ),
        ]);
        // Contract only within a scale block. Keeping the slice boundaries explicit
        // matches the four consecutive 32-wide reductions lifted from each block.
        let mut sum = String::new();
        for i in 0..blocks {
            let n = |part: &str| label(&format!("{part}_{i}"));
            s.math.extend([
                slice(&n("lhs"), "activation", 2, i * 128, (i + 1) * 128),
                slice(&n("rhs"), &label("weights"), 2, i * 128, (i + 1) * 128),
                json!({"op":"contract", "out":n("dots"), "lhs":n("lhs"),
                   "rhs":n("rhs"), "transpose_rhs":true}),
                reshape(&n("partial"), &n("dots"), &["tiles", "32", &g, "128"]),
                slice(&n("x_scale"), "sx", 3, i, i + 1),
                slice(&n("w_scale"), &label("weight_scale"), 3, i, i + 1),
                pw(&n("scale"), "mul", &[&n("x_scale"), &n("w_scale")]),
                pw(&n("scaled"), "mul", &[&n("partial"), &n("scale")]),
            ]);
            if i == 0 {
                sum = n("scaled");
            } else {
                s.math.push(pw(&n("sum"), "add", &[&sum, &n("scaled")]));
                sum = n("sum");
            }
        }
        s.math.extend([
            masked(&label("valid"), "mask", &sum),
            reshape(&label("flat"), &label("valid"), &["tiles*32", &r]),
            pw(output, "cast_bf16", &[&label("flat")]),
        ]);
        (w, ws)
    })
}

fn projection<const P: usize>(name: &str, rows: u32, width: u32, names: [&str; P]) -> Kernel {
    let (mut s, mut k) = OpSpec::new(name);
    // Two resident CTAs at either width: eight 32x16 warps for the pair,
    // sixteen 32x8 warps for down. Each warp covers all 32 rows.
    let paired = P == 2;
    let threads = if paired { 256 } else { 512 };
    let warp_cols = if paired { 16 } else { 8 };
    let n_fragments = warp_cols as usize / 8;
    k.maxnreg(if paired { 128 } else { 64 });
    let blocks = width / 128;
    let groups = rows / 128;
    let b = blocks.to_string();
    let r = rows.to_string();
    let d = width.to_string();
    let x = s.buffer(&mut k, "x", "e4m3", &["tiles*32", &d], "in", None);
    let ids = s.ids(&mut k, "tile_expert_ids", &["tiles"], 257);
    let xs = s.buffer(
        &mut k,
        "x_scale",
        "f32",
        &["tiles*32", &b],
        "in",
        Some((0., 147.)),
    );
    s.math = vec![
        reshape("activation", "x", &["tiles", "32", &d]),
        reshape("sx", "x_scale", &["tiles", "32", "1", &b]),
        constant("active", "cmp_lt", "tile_expert_ids", 256.),
        reshape("mask", "active", &["tiles", "1", "1", "1"]),
    ];
    let weights = projection_weights(&mut s, &mut k, rows, width, names);
    if paired {
        s.math.extend([
            pw("activated", "silu", &["gate"]),
            pw("product", "mul", &["activated", "up"]),
            pw("y", "cast_bf16", &["product"]),
        ]);
    }
    let y = s.bf16(&mut k, "y", &["tiles*32", &r], "out");
    s.dim(&mut k, "tiles", 1, MAX_TILES);
    let stages = [0, 1].map(|stage| {
        (
            k.declare_shared(
                format!("a{stage}"),
                LAYOUT.align(),
                "b8",
                1,
                M * LAYOUT.row_bytes(),
            ),
            names.map(|label| {
                k.declare_shared(
                    format!("b{stage}_{label}"),
                    LAYOUT.align(),
                    "b8",
                    1,
                    N * LAYOUT.row_bytes(),
                )
            }),
        )
    });
    let tid = k.tid_x();
    let lane = k.laneid();
    let warp = k.shr_u32_imm(tid, 5);

    let tile_n = k.ctaid_x();
    let tile_m = k.ctaid_y();
    let expert = id_at(&mut k, ids, tile_m);
    let m0 = k.mul_lo_u32_imm(tile_m, M);
    let n0 = k.mul_lo_u32_imm(tile_n, N);
    let w0 = k.mad_lo_u32_imm(expert, rows, n0);
    let ws = weights
        .map(|(_, ws)| k.global_addr_2d(ws, expert, groups * blocks * 4, tile_n, blocks * 4));
    // Each warp fetches eight complete 64-byte rows per copy instruction.
    let lo8 = k.and_b32_imm(lane, 7);
    let copy_row = k.mad_lo_u32_imm(warp, 8, lo8);
    let lane_hi = k.shr_u32_imm(lane, 3);
    let copy_col = k.shl_b32_imm(lane_hi, 4);

    // The two K halves of each B fragment must be adjacent in registers.
    let lo16 = k.and_b32_imm(lane, 15);
    let bit4 = k.shr_u32_imm(lane, 4);
    let bit3 = k.and_b32_imm(lane_hi, 1);
    let pair = if paired {
        k.mad_lo_u32_imm(bit4, 8, lo8)
    } else {
        lo8
    };
    let b_row = k.mad_lo_u32_imm(warp, warp_cols, pair);
    let a_col = k.shl_b32_imm(bit4, 4);
    let b_col = k.shl_b32_imm(bit3, 4);

    let gid = k.shr_u32_imm(lane, 2);
    let group_lane = k.and_b32_imm(lane, 3);
    let pair_col = k.shl_b32_imm(group_lane, 1);
    let nr = k.mad_lo_u32_imm(warp, warp_cols, pair_col);
    let m = k.add_u32(m0, gid);
    let n = k.add_u32(n0, nr);
    let out_rows = [0, 8, 16, 24].map(|i| k.add_u32_imm(m, i));
    let total = names.map(|_| {
        (0..2 * n_fragments)
            .map(|_| MmaAcc::zero(&mut k).regs())
            .collect::<Vec<_>>()
    });
    let start = k.const_u32(0);

    // CTA-uniform: no thread may bypass a barrier in a live tile.
    let valid = k.setp_lt_u32_imm(expert, 256);
    k.if_then(valid, |k| {
        // Hoist both sides of the shared-memory swizzle out of the K loop.
        // A weight bank spans at most 2^28 bytes (256*512*2048); activation
        // buffers are smaller. Only the final pointer addition needs 64 bits.
        let copies = stages.each_ref().map(|(a, b)| {
            let mut data = vec![(a, x, m0, 0)];
            for (tile, (w, _)) in b.iter().zip(weights) {
                for i in (0..N).step_by((threads / 4) as usize) {
                    data.push((tile, w, w0, i));
                }
            }
            data.into_iter()
                .map(|(smem, src, base, off)| {
                    let row = k.add_u32_imm(copy_row, off);
                    let index = k.add_u32(base, row);
                    let offset = k.mad_lo_u32_imm(index, width, copy_col);
                    let dst = address(k, smem, row, copy_col);
                    (src, offset, dst)
                })
                .collect::<Vec<_>>()
        });
        let fragments = stages.each_ref().map(|(a, b)| {
            [0, 32].map(|offset| {
                let ac = k.add_u32_imm(a_col, offset);
                let bc = k.add_u32_imm(b_col, offset);
                let lhs = [0, 16].map(|off| {
                    let row = k.add_u32_imm(lo16, off);
                    address(k, a, row, ac)
                });
                let rhs = b.each_ref().map(|b| address(k, b, b_row, bc));
                (lhs, rhs)
            })
        });
        let issue = |k: &mut KernelBuilder, block, i: usize| {
            let off = k.const_u32(i as u32 * LAYOUT.row_bytes());
            let col = k.mad_lo_u32_imm(block, 128, off);
            for (j, &(src, offset, dst)) in copies[i].iter().enumerate() {
                let index = k.add_u32(offset, col);
                let p = k.global_addr_1d(src, index, 1);
                let bytes = k.const_u32(16);
                // Only four warps are needed to cover the 32 activation rows.
                if j == 0 {
                    let leader = k.setp_lt_u32_imm(tid, 128);
                    k.if_then(leader, |k| k.cp_async_16b_zfill(dst, p, bytes));
                } else {
                    k.cp_async_16b_zfill(dst, p, bytes);
                }
            }
            k.cp_async_commit_group();
        };
        // Each iteration pipelines four K64 transfers across two independent
        // scale blocks. Drain before the backedge so no shared value is live
        // across iterations. Every warp participates in the commits and waits.
        let end = k.const_u32(blocks);
        k.while_lt_u32_step(start, end, 2, |k, start| {
            issue(k, start, 0);
            for t in 0..2 {
                let block = k.add_u32_imm(start, t);

                let activation = out_rows.map(|row| {
                    let at = k.mad_lo_u32_imm(row, blocks, block);
                    load_f32(k, xs, at)
                });
                let scale = ws.map(|ptr| {
                    let weight = load_f32(k, ptr, block);
                    activation.map(|v| k.mul_f32(v, weight))
                });
                let mut acc = names.map(|_| {
                    (0..2 * n_fragments)
                        .map(|_| MmaAcc::zero(k))
                        .collect::<Vec<_>>()
                });
                for (i, fragments) in fragments.iter().enumerate() {
                    k.cp_async_wait_group(0);
                    k.bar_sync();
                    // The barrier also protects the last read of the other stage
                    // before we overwrite it. Overlap its fill with the current MMAs.
                    if i == 0 {
                        issue(k, block, 1);
                    } else if t == 0 {
                        let next = k.add_u32_imm(block, 1);
                        issue(k, next, 0);
                    }

                    for &(lhs, rhs) in fragments {
                        let af = lhs.map(|aa| k.ldmatrix_x4_b16(aa));
                        for (ba, acc) in rhs.into_iter().zip(&mut acc) {
                            if paired {
                                let bf = k.ldmatrix_x4_b16(ba);
                                for (m, af) in af.into_iter().enumerate() {
                                    acc[2 * m].mma_fp8(k, af, [bf[0], bf[1]], false, false);
                                    acc[2 * m + 1].mma_fp8(k, af, [bf[2], bf[3]], false, false);
                                }
                            } else {
                                let bf = k.ldmatrix_x2_b16(ba);
                                for (tile, af) in acc.iter_mut().zip(af) {
                                    tile.mma_fp8(k, af, bf, false, false);
                                }
                            }
                        }
                    }
                }
                // The two pairs of registers in each fragment use scales m and m+8.
                for ((acc, scale), total) in acc.into_iter().zip(scale).zip(&total) {
                    for (j, (tile, dst)) in acc.into_iter().zip(total).enumerate() {
                        for (i, partial) in tile.regs().into_iter().enumerate() {
                            k.fma_f32_into(
                                dst[i],
                                partial,
                                scale[2 * (j / n_fragments) + i / 2],
                                dst[i],
                            );
                        }
                    }
                }
            }
            k.bar_sync();
        });
    });
    for (col, &values) in total[0].iter().enumerate() {
        let values = if paired {
            std::array::from_fn(|i| {
                let g = round_bf16(&mut k, values[i]);
                let u = round_bf16(&mut k, total[1][col][i]);
                let v = silu(&mut k, g);
                k.mul_f32(v, u)
            })
        } else {
            values
        };
        let n = k.add_u32_imm(n, (col % n_fragments) as u32 * 8);
        for i in 0..2 {
            let row = out_rows[2 * (col / n_fragments) + i];
            let p = k.global_addr_2d(y, row, rows * 2, n, 2);
            let packed = k.cvt_rn_bf16x2_f32(values[2 * i + 1], values[2 * i]);
            k.st_global_b32(p, packed);
        }
    }
    s.finish(k, "stage", [&(rows / N).to_string(), "tiles", "1"], threads)
}

// SwizzledTile::swizzled_addr addresses only column zero. XOR the complete
// linear byte address, including the 16-byte column offset, exactly once.
fn address(k: &mut KernelBuilder, tile: &SmemRegion, row: Reg32, col: Reg32) -> Reg32 {
    let base = k.smem_base(tile);
    let off = k.mul_lo_u32_imm(row, LAYOUT.row_bytes());
    let r = k.add_u32(base, off);
    let linear = k.add_u32(r, col);
    let mask = k.and_b32_imm(row, LAYOUT.row_mask());
    let swizzle = k.shl_b32_imm(mask, 4);
    k.xor_b32(linear, swizzle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_projections_pipeline_four_halves_per_two_scale_blocks() {
        let ops = kernels();
        for (op, blocks, prefixes, threads, copies, mmas) in [
            (&ops[0], 16, &["gate_", "up_"][..], 256, 5, 16),
            (&ops[1], 4, &[""][..], 512, 2, 4),
        ] {
            assert_eq!(op.launch.block, [threads, 1, 1]);
            let math = &op.spec.math;
            assert_eq!(
                math.iter().filter(|m| m["op"] == "contract").count(),
                blocks * prefixes.len()
            );
            for prefix in prefixes {
                for i in 0..blocks {
                    assert!(math.contains(&pw(
                        &format!("{prefix}scale_{i}"),
                        "mul",
                        &[
                            &format!("{prefix}x_scale_{i}"),
                            &format!("{prefix}w_scale_{i}")
                        ]
                    )));
                }
            }
            assert_eq!(op.spec.params[1]["value_range"]["max"], 256.);
            let (guard, body) = op.ptx.split_once("@!%p0 bra L_ENDIF_0;").unwrap();
            assert!(guard.contains("setp.lt.u32 %p0,"));
            assert!(guard.contains(", 256;"));
            assert!(!guard.contains("cp.async"));
            assert!(!guard.contains("ld.global.f32"));
            let (body, epilogue) = body.split_once("L_ENDIF_0:").unwrap();
            let stages: Vec<_> = body.split("cp.async.wait_group 0;").collect();
            assert_eq!(stages.len(), 5);
            assert_eq!(body.matches("cp.async.commit_group").count(), 4);
            assert_eq!(
                body.matches("cp.async.cg.shared.global").count(),
                4 * copies
            );
            assert_eq!(body.matches("bar.sync").count(), 5);
            assert_eq!(body.matches("fma.rn.f32").count(), 4 * mmas);
            for (i, stage) in stages[1..].iter().enumerate() {
                let (before, _) = stage.split_once("mma.sync.").unwrap();
                assert!(before.contains("bar.sync"));
                assert_eq!(before.contains("cp.async.commit_group"), i < 3);
                assert_eq!(
                    stage
                        .matches("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32")
                        .count(),
                    mmas
                );
            }
            assert_eq!(
                epilogue.matches("st.global.b32").count(),
                if threads == 256 { 8 } else { 4 }
            );
            if threads == 256 {
                assert!(math.ends_with(&[
                    pw("activated", "silu", &["gate"]),
                    pw("product", "mul", &["activated", "up"]),
                    pw("y", "cast_bf16", &["product"])
                ]));
                assert_eq!(epilogue.matches("cvt.rn.bf16x2.f32").count(), 40);
                assert_eq!(epilogue.matches("ex2.approx.ftz.f32").count(), 16);
            }
        }
    }

    fn bf16(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    // Every input is exactly representable in E4M3 and BF16; all unscaled
    // products and partial sums are exact multiples of 1/4. This checks the
    // block and row/column indexing, not general Tensor Core rounding drift.
    fn projection_tile(
        width: usize,
        expert: usize,
        first_col: usize,
        seed: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        let values = [0.0f32, 1., -0.5, 2., -1.5, 0.5, -2., -1.];
        let blocks = width / 128;
        let x = |m: usize, k: usize| values[(m * 3 + k * 5 + k / 11) % 8];
        let w = |n: usize, k: usize| values[(expert + n * 7 + k * seed + k / 17) % 8];
        let sx = |m: usize, b: usize| ((3 * m + b) % 13 + 1) as f32 / 128.;
        let sw = |g: usize, b: usize| ((expert + 3 * g + 5 * b + seed) % 17 + 1) as f32 / 256.;
        let mut tile = vec![f32::NAN; 32 * 128];
        let n_fragments = if width == 2048 { 2 } else { 1 };
        for thread in 0..512 / n_fragments {
            let (warp, lane) = (thread / 32, thread % 32);
            for frag in 0..2 * n_fragments {
                for reg in 0..4 {
                    let m = (frag / n_fragments) * 16 + lane / 4 + (reg / 2) * 8;
                    let col =
                        (warp * n_fragments + frag % n_fragments) * 8 + (lane % 4) * 2 + reg % 2;
                    let n = first_col + col;
                    let mut total = 0.;
                    for b in 0..blocks {
                        let mut partial = 0.;
                        for step in 0..4 {
                            let start = b * 128 + step * 32;
                            let dot: f32 = (start..start + 32).map(|k| x(m, k) * w(n, k)).sum();
                            partial += dot;
                        }
                        total = partial.mul_add(sx(m, b) * sw(first_col / 128, b), total);
                    }
                    assert!(tile[m * 128 + col].is_nan());
                    tile[m * 128 + col] = total;
                }
            }
        }
        // Independent scalar reference: eight 16-element vectors per block.
        let mut reference = Vec::with_capacity(tile.len());
        for (i, &actual) in tile.iter().enumerate() {
            let (m, n) = (i / 128, first_col + i % 128);
            let mut total = 0.;
            for b in 0..blocks {
                let mut dot = 0.;
                for v in 0..8 {
                    for j in 0..16 {
                        let k = (b * 8 + v) * 16 + j;
                        dot = bf16(x(m, k)).mul_add(w(n, k), dot);
                    }
                }
                total = dot.mul_add(sw(n / 128, b) * sx(m, b), total);
            }
            assert_eq!(actual.to_bits(), total.to_bits(), "m={m}, n={n}, K={width}");
            reference.push(bf16(total));
        }
        assert!(tile.iter().any(|&v| v > 0.) && tile.iter().any(|&v| v < 0.));
        (tile, reference)
    }

    // Round a finite value to the nearest E4M3 code, with ties to even.
    fn e4m3(x: f32) -> u8 {
        let x_abs = x.abs().min(448.);
        let sign = if x.is_sign_negative() { 128 } else { 0 };
        if x_abs < 1. / 64. {
            return sign | (x_abs * 512.).round_ties_even() as u8;
        }
        let e = (x_abs.to_bits() >> 23) as i32 - 127;
        let mantissa = ((x_abs / 2f32.powi(e) - 1.) * 8.).round_ties_even() as u8;
        sign | (((e + 7) as u8) * 8 + mantissa)
    }

    #[test]
    fn moe_fp8_grouped_gate_up_swiglu_and_down_match_fp32_block_reference() {
        let (gate, g_ref) = projection_tile(2048, 7, 128, 3);
        let (up, u_ref) = projection_tile(2048, 7, 128, 5);
        let (down, d_ref) = projection_tile(512, 255, 1920, 7);
        for (value, expected) in down.into_iter().zip(d_ref) {
            assert_eq!(bf16(value).to_bits(), expected.to_bits());
        }
        // Register epilogue vs separate gate/up buffers, then a single warp's
        // reduction and reciprocal vs the scalar quantizer, one 128-wide row at a time.
        for row in 0..32 {
            let mut values = [0f32; 128];
            let mut reference = [0f32; 128];
            for j in 0..128 {
                let i = row * 128 + j;
                let g = bf16(gate[i]);
                values[j] = bf16(g * (1. + (-g).exp()).recip() * bf16(up[i]));
                reference[j] = bf16(g_ref[i] / (1. + (-g_ref[i]).exp()) * u_ref[i]);
                assert_eq!(values[j].to_bits(), reference[j].to_bits());
            }
            let mut lanes: [f32; 32] = std::array::from_fn(|lane| {
                values[lane * 4..lane * 4 + 4]
                    .iter()
                    .map(|v| v.abs())
                    .fold(0., f32::max)
            });
            for delta in [16, 8, 4, 2, 1] {
                let prior = lanes;
                for (i, v) in lanes.iter_mut().enumerate() {
                    *v = v.max(prior[i ^ delta]);
                }
            }
            let scale = reference.iter().map(|v| v.abs()).fold(1e-10, f32::max) / 448.;
            for j in 0..128 {
                let actual = lanes[j / 4].max(1e-10) / 448.;
                assert_eq!(actual.to_bits(), scale.to_bits());
                assert_eq!(e4m3(values[j] * actual.recip()), e4m3(reference[j] / scale));
            }
        }
    }
}
