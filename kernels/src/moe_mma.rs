//! One expert per 32-row tile. Gate and up share a CTA and feed separate
//! rounded BF16 outputs to the fused SwiGLU/quantizer.
use crate::common::*;
use serde_json::json;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

pub fn kernels() -> Vec<Kernel> {
    vec![
        projection(
            "moe_fp8_grouped_gate_up_fused_mma",
            512,
            HIDDEN,
            ["gate", "up"],
        ),
        projection("moe_fp8_grouped_down_mma", HIDDEN, 512, ["y"]),
    ]
}

const M: u32 = 32;
const N: u32 = 128;
const THREADS: u32 = 128;
const LAYOUT: SwizzleLayout = SwizzleLayout::Xor64B;
// A partial last tile costs fewer than M rows per nonempty expert.
pub const MAX_TILES: u32 = MAX_BATCH_TOKENS.div_ceil(16) * 4 + 256;
pub const MAX_ROWS: u32 = MAX_TILES * M;

fn projection_weights<const P: usize>(
    s: &mut OpSpec,
    k: &mut KernelBuilder,
    rows: u32,
    width: u32,
    outputs: [&str; P],
) -> [(Reg64, Reg64); P] {
    let blocks = width / 128;
    let b = blocks.to_string();
    let g = (rows / 128).to_string();
    let r = rows.to_string();
    let d = width.to_string();
    s.math
        .push(reshape("activation", "x", &["tiles", "32", &d]));
    outputs.map(|output| {
        let label = |name: &str| {
            if P == 1 {
                name.to_string()
            } else {
                format!("{output}_{name}")
            }
        };
        // cp.async lifts 2D tiles; the mathematical view restores [E,N,K].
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
        // The zero bank is virtual: surplus CTAs write defined zero rows without
        // entering the K loop or touching any activation, scale or weight data.
        s.math
            .push(reshape(&label("experts"), &label("w"), &["256", &r, &d]));
        s.math
            .extend(padded_table(&label("weight_banks"), &label("experts")));
        s.math
            .extend(padded_table(&label("scale_banks"), &label("w_scale")));
        s.math.extend([
            gather(&label("weights"), &label("weight_banks"), "tile_expert_ids"),
            reshape(&label("sx"), "x_scale", &["tiles", "32", "1", &b]),
            gather(&label("sw"), &label("scale_banks"), "tile_expert_ids"),
            reshape(
                &label("weight_scale"),
                &label("sw"),
                &["tiles", "1", &g, &b],
            ),
        ]);
        // Each K128 block contracts four consecutive K32 fragments.
        let mut sum = String::new();
        for i in 0..blocks {
            let n = |part: &str| label(&format!("{part}_{i}"));
            s.math.extend([
                slice(&n("lhs"), "activation", 2, i * 128, (i + 1) * 128),
                slice(&n("rhs"), &label("weights"), 2, i * 128, (i + 1) * 128),
                json!({"op":"contract", "out":n("dots"), "lhs":n("lhs"),
                       "rhs":n("rhs"), "transpose_rhs":true}),
                reshape(&n("partial"), &n("dots"), &["tiles", "32", &g, "128"]),
                slice(&n("x_scale"), &label("sx"), 3, i, i + 1),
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
            constant(&label("active"), "cmp_lt", "tile_expert_ids", 256.),
            reshape(&label("mask"), &label("active"), &["tiles", "1", "1", "1"]),
            masked(&label("valid"), &label("mask"), &sum),
            reshape(&label("flat"), &label("valid"), &["tiles*32", &r]),
            pw(output, "cast_bf16", &[&label("flat")]),
        ]);
        (w, ws)
    })
}

fn projection<const P: usize>(name: &str, rows: u32, width: u32, outputs: [&str; P]) -> Kernel {
    let (mut s, mut k) = OpSpec::new(name);
    // Four 128-thread blocks fit the register file at this cap.
    k.maxnreg(128);
    let cols = N / P as u32;
    let warp_cols = cols / 4;
    let n_fragments = (warp_cols / 8) as usize;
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
    let weights = projection_weights(&mut s, &mut k, rows, width, outputs);
    let y = outputs.map(|output| s.bf16(&mut k, output, &["tiles*32", &r], "out"));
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
            outputs.map(|output| {
                k.declare_shared(
                    if P == 1 {
                        format!("b{stage}")
                    } else {
                        format!("b{stage}_{output}")
                    },
                    LAYOUT.align(),
                    "b8",
                    1,
                    cols * LAYOUT.row_bytes(),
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
    let n0 = k.mul_lo_u32_imm(tile_n, cols);
    let w0 = k.mad_lo_u32_imm(expert, rows, n0);
    // Adjacent 64-column gate/up CTAs share one 128-column scale group.
    let scale_group = if P == 2 {
        k.shr_u32_imm(tile_n, 1)
    } else {
        tile_n
    };
    let ws = weights
        .map(|(_, ws)| k.global_addr_2d(ws, expert, groups * blocks * 4, scale_group, blocks * 4));
    // Each warp fetches eight complete 64-byte rows per copy instruction.
    let lo8 = k.and_b32_imm(lane, 7);
    let copy_row = k.mad_lo_u32_imm(warp, 8, lo8);
    let lane_hi = k.shr_u32_imm(lane, 3);
    let copy_col = k.shl_b32_imm(lane_hi, 4);

    // Each warp owns 32 rows by 16 columns of both gate and up, or 32
    // columns of down. A single B load feeds two adjacent 8-column MMAs.
    let lo16 = k.and_b32_imm(lane, 15);
    let bit4 = k.shr_u32_imm(lane, 4);
    let bit3 = k.and_b32_imm(lane_hi, 1);
    let pair = k.mad_lo_u32_imm(bit4, 8, lo8);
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
    let total = outputs.map(|_| {
        (0..2 * n_fragments)
            .map(|_| MmaAcc::zero(&mut k).regs())
            .collect::<Vec<_>>()
    });
    let start = k.const_u32(0);
    let end = k.const_u32(blocks);
    // CTA-uniform: no thread may bypass a barrier in a live tile.
    let valid = k.setp_lt_u32_imm(expert, 256);
    k.if_then(valid, |k| {
        // Hoist both sides of the shared-memory swizzle out of the K loop.
        // A weight bank spans at most 2^28 bytes (256*512*2048); activation
        // buffers are smaller. Only the final pointer addition needs 64 bits.
        let copies = stages.each_ref().map(|(a, b)| {
            let mut data = vec![(a, x, m0, 0)];
            for (tile, (w, _)) in b.iter().zip(weights) {
                for i in (0..cols).step_by(32) {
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
                let lhs = [0, 16].map(|i| {
                    let row = k.add_u32_imm(lo16, i);
                    address(k, a, row, ac)
                });
                let rhs = b.each_ref().map(|tile| {
                    (0..warp_cols)
                        .step_by(16)
                        .map(|i| {
                            let row = k.add_u32_imm(b_row, i);
                            address(k, tile, row, bc)
                        })
                        .collect::<Vec<_>>()
                });
                (lhs, rhs)
            })
        });
        k.while_lt_u32_step(start, end, 1, |k, block| {
            // Commit the two K=64 halves separately so the first half can
            // feed QMMA while the second is still in flight.
            for (i, copies) in copies.iter().enumerate() {
                let off = k.const_u32(i as u32 * LAYOUT.row_bytes());
                let col = k.mad_lo_u32_imm(block, 128, off);
                for &(src, offset, dst) in copies {
                    let index = k.add_u32(offset, col);
                    let p = k.global_addr_1d(src, index, 1);
                    let bytes = k.const_u32(16);
                    k.cp_async_16b_zfill(dst, p, bytes);
                }
                k.cp_async_commit_group();
            }
            let weight = ws.map(|p| load_f32(k, p, block));
            let scale = out_rows.map(|row| {
                let at = k.mad_lo_u32_imm(row, blocks, block);
                let activation = load_f32(k, xs, at);
                weight.map(|w| k.mul_f32(activation, w))
            });
            let mut acc = outputs.map(|_| {
                (0..2 * n_fragments)
                    .map(|_| MmaAcc::zero(k))
                    .collect::<Vec<_>>()
            });
            for (i, fragments) in fragments.iter().enumerate() {
                k.cp_async_wait_group(1 - i as u32);
                k.bar_sync();
                for (lhs, rhs) in fragments {
                    // Both banks consume the same pair of 16-row A fragments.
                    let af = lhs.map(|aa| k.ldmatrix_x4_b16(aa));
                    for (bank, acc) in rhs.iter().zip(&mut acc) {
                        for (n, &ba) in bank.iter().enumerate() {
                            let bf = k.ldmatrix_x4_b16(ba);
                            for (m, af) in af.into_iter().enumerate() {
                                let j = n_fragments * m + 2 * n;
                                acc[j].mma_fp8(k, af, [bf[0], bf[1]], false, false);
                                acc[j + 1].mma_fp8(k, af, [bf[2], bf[3]], false, false);
                            }
                        }
                    }
                }
            }
            // Each fragment's two register pairs use the scales for rows m and m+8.
            for (p, (bank, total)) in acc.into_iter().zip(&total).enumerate() {
                for (j, (tile, dst)) in bank.into_iter().zip(total).enumerate() {
                    for (i, partial) in tile.regs().into_iter().enumerate() {
                        let row = 2 * (j / n_fragments) + i / 2;
                        k.fma_f32_into(dst[i], partial, scale[row][p], dst[i]);
                    }
                }
            }
            k.bar_sync();
        });
    });
    for (y, total) in y.into_iter().zip(total) {
        for (col, values) in total.into_iter().enumerate() {
            let n = k.add_u32_imm(n, (col % n_fragments) as u32 * 8);
            for i in 0..2 {
                let row = out_rows[2 * (col / n_fragments) + i];
                let p = k.global_addr_2d(y, row, rows * 2, n, 2);
                let packed = k.cvt_rn_bf16x2_f32(values[2 * i + 1], values[2 * i]);
                k.st_global_b32(p, packed);
            }
        }
    }
    s.finish(
        k,
        "stage",
        [&(rows / cols).to_string(), "tiles", "1"],
        THREADS,
    )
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
mod simulation;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grouped_projections_have_one_contract_per_scale_block() {
        for (op, (grid, blocks, prefixes)) in kernels()
            .into_iter()
            .zip([("8", 16, &["gate_", "up_"][..]), ("16", 4, &[""][..])])
        {
            assert_eq!(op.launch.grid, [grid, "tiles", "1"]);
            assert_eq!(op.launch.block, [128, 1, 1]);
            assert_eq!(
                serde_json::to_value(&op.launch).unwrap()["static_smem_bytes"],
                20 * 1024
            );
            assert_eq!(op.spec.params[0]["dtype"], "e4m3");
            let math = &op.spec.math;
            assert_eq!(
                math.iter().filter(|m| m["op"] == "contract").count(),
                blocks * prefixes.len()
            );
            for (p, prefix) in prefixes.iter().enumerate() {
                assert_eq!(op.spec.params[3 + p * 2]["dtype"], "e4m3");
                assert_eq!(op.spec.params[3 + p * 2 + 1]["dtype"], "f32");
                assert_eq!(op.spec.params[3 + prefixes.len() * 2 + p]["dtype"], "bf16");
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
            let ptx = &op.ptx;
            assert!(ptx.contains(".maxnreg 128\n"));
            let (guard, body) = ptx.split_once("@!%p0 bra L_ENDIF_0;").unwrap();
            assert!(guard.contains("setp.lt.u32 %p0,"));
            assert!(guard.contains(", 256;"));
            assert!(!guard.contains("cp.async"));
            assert!(!guard.contains("ld.global.f32"));
            let (loop_body, epilogue) = body.split_once("L_ENDIF_0:").unwrap();
            assert_eq!(loop_body.matches("cp.async.cg.shared.global").count(), 10);
            assert_eq!(epilogue.matches("st.global.b32").count(), 16);
            assert_eq!(ptx.matches("ldmatrix.sync.aligned.m8n8.x4").count(), 16);
            assert_eq!(
                ptx.matches("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32")
                    .count(),
                32
            );
            assert_eq!(ptx.matches("fma.rn.f32").count(), 32);
            let (first, second) = ptx.split_once("cp.async.wait_group 0;").unwrap();
            assert!(first.contains("cp.async.wait_group 1;"));
            assert_eq!(first.matches("mma.sync.").count(), 16);
            assert_eq!(second.matches("mma.sync.").count(), 16);
        }
    }

    fn bf16(x: f32) -> f32 {
        let b = x.to_bits();
        f32::from_bits((b + 0x7fff + ((b >> 16) & 1)) & 0xffff_0000)
    }

    // Every input is exactly representable in E4M3 and BF16; all unscaled
    // products and partial sums are exact multiples of 1/4. This checks the
    // block and row/column indexing, not general Tensor Core rounding drift.
    fn projection_tile(width: usize, expert: usize, first_col: usize, seed: usize) -> Vec<f32> {
        let cols = if width == 2048 { 64 } else { 128 };
        let warp_cols = cols / 4;
        let fragments = warp_cols / 8;
        let values = [0.0f32, 1., -0.5, 2., -1.5, 0.5, -2., -1.];
        let blocks = width / 128;
        let x = |m: usize, k: usize| values[(m * 3 + k * 5 + k / 11) % 8];
        let w = |n: usize, k: usize| values[(expert + n * 7 + k * seed + k / 17) % 8];
        let sx = |m: usize, b: usize| ((3 * m + b) % 13 + 1) as f32 / 128.;
        let sw = |g: usize, b: usize| ((expert + 3 * g + 5 * b + seed) % 17 + 1) as f32 / 256.;
        let mut tile = vec![f32::NAN; 32 * cols];
        for thread in 0..128 {
            let (warp, lane) = (thread / 32, thread % 32);
            for frag in 0..2 * fragments {
                for reg in 0..4 {
                    let m = (frag / fragments) * 16 + lane / 4 + (reg / 2) * 8;
                    let col = warp * warp_cols + (frag % fragments) * 8 + (lane % 4) * 2 + reg % 2;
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
                    assert!(tile[m * cols + col].is_nan());
                    tile[m * cols + col] = bf16(total);
                }
            }
        }
        // Independent scalar reference: eight 16-element vectors per block.
        for (i, &actual) in tile.iter().enumerate() {
            let (m, n) = (i / cols, first_col + i % cols);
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
            assert_eq!(actual, bf16(total), "m={m}, n={n}, K={width}");
        }
        tile
    }

    #[test]
    fn moe_fp8_grouped_gate_up_and_down_match_exact_block128_inputs() {
        for (width, expert, start, seed) in
            [(2048, 7, 0, 3), (2048, 7, 448, 5), (512, 255, 1920, 7)]
        {
            let tile = projection_tile(width, expert, start, seed);
            assert!(tile.iter().any(|&v| v > 0.) && tile.iter().any(|&v| v < 0.));
        }
    }
}
