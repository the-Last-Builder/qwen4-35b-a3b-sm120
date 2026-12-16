//! One expert per grouped tile. Gate and up are separate launches of the same
//! projection; fused SwiGLU/quantization consumes their rounded BF16 outputs.
use crate::common::*;
use serde_json::json;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

pub fn kernels() -> Vec<Kernel> {
    vec![
        projection("moe_fp8_grouped_gate_up_mma", 512, HIDDEN, 32),
        projection("moe_fp8_grouped_down_mma", HIDDEN, 512, 32),
        projection("moe_fp8_grouped_gate_up_mma_m64", 512, HIDDEN, 64),
        projection("moe_fp8_grouped_down_mma_m64", HIDDEN, 512, 64),
    ]
}

const N: u32 = 128;
const LAYOUT: SwizzleLayout = SwizzleLayout::Xor64B;
// A partial last tile costs fewer than M rows per nonempty expert.
pub const MAX_TILES: u32 = MAX_BATCH_TOKENS.div_ceil(16) * 4 + 256;
pub const MAX_ROWS: u32 = MAX_TILES * 32;
pub const MAX_TILES_M64: u32 = MAX_BATCH_TOKENS.div_ceil(8) + 256;
pub const MAX_ROWS_M64: u32 = MAX_TILES_M64 * 64;

fn projection(name: &str, rows: u32, width: u32, tile_rows: u32) -> Kernel {
    let m = tile_rows.to_string();
    let padded = format!("tiles*{m}");
    let max_tiles = if tile_rows == 32 {
        MAX_TILES
    } else {
        MAX_TILES_M64
    };
    let (mut s, mut k) = OpSpec::new(name);
    // Four 128-thread or two 256-thread blocks fit the register file at this cap.
    k.maxnreg(128);
    let blocks = width / 128;
    let groups = rows / 128;
    let b = blocks.to_string();
    let g = groups.to_string();
    let r = rows.to_string();
    let d = width.to_string();
    let x = s.buffer(&mut k, "x", "e4m3", &[&padded, &d], "in", None);
    let ids = s.ids(&mut k, "tile_expert_ids", &["tiles"], 257);
    let xs = s.buffer(
        &mut k,
        "x_scale",
        "f32",
        &[&padded, &b],
        "in",
        Some((0., 147.)),
    );
    // cp.async lifts 2D tiles; the mathematical view below restores [E,N,K].
    let w = s.buffer(
        &mut k,
        "w",
        "e4m3",
        &[&(rows * 256).to_string(), &d],
        "in",
        None,
    );
    let ws = s.buffer(
        &mut k,
        "w_scale",
        "f32",
        &["256", &g, &b],
        "in",
        Some((0., 65536.)),
    );
    let y = s.bf16(&mut k, "y", &[&padded, &r], "out");
    s.dim(&mut k, "tiles", 1, max_tiles);
    s.math = vec![
        reshape("activation", "x", &["tiles", &m, &d]),
        reshape("experts", "w", &["256", &r, &d]),
    ];
    // The zero bank is virtual: surplus CTAs write defined zero rows without
    // entering the K loop or touching any activation, scale or weight data.
    s.math.extend(padded_table("weight_banks", "experts"));
    s.math.extend(padded_table("scale_banks", "w_scale"));
    s.math.extend([
        gather("weights", "weight_banks", "tile_expert_ids"),
        reshape("sx", "x_scale", &["tiles", &m, "1", &b]),
        gather("sw", "scale_banks", "tile_expert_ids"),
        reshape("weight_scale", "sw", &["tiles", "1", &g, &b]),
    ]);
    // Contract only within a scale block. Keeping the slice boundaries explicit
    // matches the four consecutive 32-wide reductions lifted from each block.
    let mut sum = String::new();
    for i in 0..blocks {
        let n = |part: &str| format!("{part}_{i}");
        s.math.extend([
            slice(&n("lhs"), "activation", 2, i * 128, (i + 1) * 128),
            slice(&n("rhs"), "weights", 2, i * 128, (i + 1) * 128),
            json!({"op":"contract", "out":n("dots"), "lhs":n("lhs"),
                   "rhs":n("rhs"), "transpose_rhs":true}),
            reshape(&n("partial"), &n("dots"), &["tiles", &m, &g, "128"]),
            slice(&n("x_scale"), "sx", 3, i, i + 1),
            slice(&n("w_scale"), "weight_scale", 3, i, i + 1),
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
        constant("active", "cmp_lt", "tile_expert_ids", 256.),
        reshape("mask", "active", &["tiles", "1", "1", "1"]),
        masked("valid", "mask", &sum),
        reshape("flat", "valid", &[&padded, &r]),
        pw("y", "cast_bf16", &["flat"]),
    ]);
    let stages = [0, 1].map(|stage| {
        (
            k.declare_shared(
                format!("a{stage}"),
                LAYOUT.align(),
                "b8",
                1,
                tile_rows * LAYOUT.row_bytes(),
            ),
            k.declare_shared(
                format!("b{stage}"),
                LAYOUT.align(),
                "b8",
                1,
                N * LAYOUT.row_bytes(),
            ),
        )
    });
    let tid = k.tid_x();
    let lane = k.laneid();
    let warp = k.shr_u32_imm(tid, 5);
    let tile_n = k.ctaid_x();
    let tile_m = k.ctaid_y();
    let expert = id_at(&mut k, ids, tile_m);
    let m0 = k.mul_lo_u32_imm(tile_m, tile_rows);
    let n0 = k.mul_lo_u32_imm(tile_n, N);
    let w0 = k.mad_lo_u32_imm(expert, rows, n0);
    let ws = k.global_addr_2d(ws, expert, groups * blocks * 4, tile_n, blocks * 4);
    // Each warp fetches eight complete 64-byte rows per copy instruction.
    let lo8 = k.and_b32_imm(lane, 7);
    let copy_row = k.mad_lo_u32_imm(warp, 8, lo8);
    let lane_hi = k.shr_u32_imm(lane, 3);
    let copy_col = k.shl_b32_imm(lane_hi, 4);

    // Each warp computes 1024 outputs: 32x32 in decode, 64x16 in long
    // prefill. All four 16-row fragments reuse one B fragment at M=64.
    let stripe = 1024 / tile_rows;
    let n_fragments = stripe as usize / 8;
    let lo16 = k.and_b32_imm(lane, 15);
    let bit4 = k.shr_u32_imm(lane, 4);
    let bit3 = k.and_b32_imm(lane_hi, 1);
    let pair = k.mad_lo_u32_imm(bit4, 8, lo8);
    let b_row = k.mad_lo_u32_imm(warp, stripe, pair);
    let a_col = k.shl_b32_imm(bit4, 4);
    let b_col = k.shl_b32_imm(bit3, 4);

    let gid = k.shr_u32_imm(lane, 2);
    let group_lane = k.and_b32_imm(lane, 3);
    let pair_col = k.shl_b32_imm(group_lane, 1);
    let nr = k.mad_lo_u32_imm(warp, stripe, pair_col);
    let m = k.add_u32(m0, gid);
    let n = k.add_u32(n0, nr);
    let out_rows: Vec<_> = (0..tile_rows)
        .step_by(8)
        .map(|i| k.add_u32_imm(m, i))
        .collect();
    let total: [_; 8] = std::array::from_fn(|_| MmaAcc::zero(&mut k).regs());
    let start = k.const_u32(0);
    let end = k.const_u32(blocks);
    // CTA-uniform: no thread may bypass a barrier in a live tile.
    let valid = k.setp_lt_u32_imm(expert, 256);
    k.if_then(valid, |k| {
        // Hoist both sides of the shared-memory swizzle out of the K loop.
        // A weight bank spans at most 2^28 bytes (256*512*2048); activation
        // buffers are smaller. Only the final pointer addition needs 64 bits.
        let copies = stages.each_ref().map(|(a, b)| {
            std::iter::once((a, x, m0, 0))
                .chain(
                    (0..N)
                        .step_by(tile_rows as usize)
                        .map(|off| (b, w, w0, off)),
                )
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
                let lhs: Vec<_> = (0..tile_rows)
                    .step_by(16)
                    .map(|i| {
                        let row = k.add_u32_imm(lo16, i);
                        address(k, a, row, ac)
                    })
                    .collect();
                let rhs: Vec<_> = (0..stripe)
                    .step_by(16)
                    .map(|i| {
                        let row = k.add_u32_imm(b_row, i);
                        address(k, b, row, bc)
                    })
                    .collect();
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
            let weight = load_f32(k, ws, block);
            let scale: Vec<_> = out_rows
                .iter()
                .map(|&row| {
                    let at = k.mad_lo_u32_imm(row, blocks, block);
                    let activation = load_f32(k, xs, at);
                    k.mul_f32(activation, weight)
                })
                .collect();
            let mut acc: [_; 8] = std::array::from_fn(|_| MmaAcc::zero(k));
            for (i, fragments) in fragments.iter().enumerate() {
                k.cp_async_wait_group(1 - i as u32);
                k.bar_sync();
                for (lhs, rhs) in fragments {
                    let af: Vec<_> = lhs.iter().map(|&aa| k.ldmatrix_x4_b16(aa)).collect();
                    for (n, &ba) in rhs.iter().enumerate() {
                        let bf = k.ldmatrix_x4_b16(ba);
                        for (m, &af) in af.iter().enumerate() {
                            let index = n_fragments * m + 2 * n;
                            acc[index].mma_fp8(k, af, [bf[0], bf[1]], false, false);
                            acc[index + 1].mma_fp8(k, af, [bf[2], bf[3]], false, false);
                        }
                    }
                }
            }
            // The two register pairs in a fragment use scales for m and m+8.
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
            k.bar_sync();
        });
    });
    for (col, values) in total.into_iter().enumerate() {
        let n = k.add_u32_imm(n, (col % n_fragments) as u32 * 8);
        for i in 0..2 {
            let row = out_rows[2 * (col / n_fragments) + i];
            let p = k.global_addr_2d(y, row, rows * 2, n, 2);
            let packed = k.cvt_rn_bf16x2_f32(values[2 * i + 1], values[2 * i]);
            k.st_global_b32(p, packed);
        }
    }
    s.finish(
        k,
        "stage",
        [&(rows / N).to_string(), "tiles", "1"],
        tile_rows * 4,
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
mod tests {
    use super::*;

    #[test]
    fn grouped_projections_have_one_contract_per_scale_block() {
        for (op, blocks) in kernels().into_iter().zip([16, 4, 16, 4]) {
            let m64 = op.spec.op_name.ends_with("_m64");
            let rows = if m64 { 64 } else { 32 };
            let threads = 4 * rows;
            assert_eq!(op.launch.block, [threads, 1, 1]);
            assert_eq!(op.spec.params[0]["shape"][0], format!("tiles*{rows}"));
            assert_eq!(op.spec.params[5]["shape"][0], format!("tiles*{rows}"));
            assert_eq!(op.spec.params[0]["dtype"], "e4m3");
            assert_eq!(op.spec.params[3]["dtype"], "e4m3");
            assert_eq!(op.spec.params[5]["dtype"], "bf16");
            let math = &op.spec.math;
            assert_eq!(
                math.iter().filter(|m| m["op"] == "contract").count(),
                blocks
            );
            for i in 0..blocks {
                assert!(math.contains(&pw(
                    &format!("scale_{i}"),
                    "mul",
                    &[&format!("x_scale_{i}"), &format!("w_scale_{i}")]
                )));
            }
            assert_eq!(op.spec.params[1]["value_range"]["max"], 256.);
            let ptx = &op.ptx;
            let (guard, body) = ptx.split_once("@!%p0 bra L_ENDIF_0;").unwrap();
            assert!(guard.contains("setp.lt.u32 %p0,"));
            assert!(guard.contains(", 256;"));
            assert!(!guard.contains("cp.async"));
            assert!(!guard.contains("ld.global.f32"));
            let (loop_body, epilogue) = body.split_once("L_ENDIF_0:").unwrap();
            // One complete activation panel and just one weight panel per K128.
            let copies = loop_body.matches("cp.async.cg.shared.global").count() as u32;
            assert_eq!(copies * threads * 16, (rows + 128) * 128);
            assert_eq!(epilogue.matches("st.global.b32").count(), 16);
            assert_eq!(
                ptx.matches("ldmatrix.sync.aligned.m8n8.x4").count(),
                if m64 { 20 } else { 16 }
            );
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
    fn projection_tile(
        rows: usize,
        width: usize,
        expert: usize,
        first_col: usize,
        seed: usize,
    ) -> Vec<f32> {
        let values = [0.0f32, 1., -0.5, 2., -1.5, 0.5, -2., -1.];
        let blocks = width / 128;
        let x = |m: usize, k: usize| values[(m * 3 + m / 8 + k * 5 + k / 11) % 8];
        let w = |n: usize, k: usize| values[(expert + n * 7 + n / 8 + k * seed + k / 17) % 8];
        let sx = |m: usize, b: usize| ((3 * m + b) % 13 + 1) as f32 / 128.;
        let sw = |g: usize, b: usize| ((expert + 3 * g + 5 * b + seed) % 17 + 1) as f32 / 256.;
        let mut tile = vec![f32::NAN; rows * 128];
        let columns = if rows == 64 { 16 } else { 32 };
        let fragments = columns / 8;
        for thread in 0..rows * 4 {
            let (warp, lane) = (thread / 32, thread % 32);
            for frag in 0..8 {
                for reg in 0..4 {
                    let m = (frag / fragments) * 16 + lane / 4 + (reg / 2) * 8;
                    let col = warp * columns + (frag % fragments) * 8 + (lane % 4) * 2 + reg % 2;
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
        }
        tile.into_iter().map(bf16).collect()
    }

    #[test]
    fn moe_fp8_grouped_gate_up_and_down_match_exact_block128_inputs() {
        for (width, expert, start, seed) in
            [(2048, 7, 0, 3), (2048, 7, 128, 5), (512, 255, 1920, 7)]
        {
            let small = projection_tile(32, width, expert, start, seed);
            let large = projection_tile(64, width, expert, start, seed);
            assert_eq!(small, &large[..small.len()]);
            assert!(large.iter().any(|&v| v > 0.) && large.iter().any(|&v| v < 0.));
        }
    }
}
