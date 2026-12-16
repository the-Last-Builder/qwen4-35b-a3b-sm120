//! One expert per 32-row tile. Gate and up are separate launches of the same
//! projection; fused SwiGLU/quantization consumes their rounded BF16 outputs.
use crate::common::*;
use serde_json::json;
use verikernel_dsl::{MmaAcc, SmemRegion, SwizzleLayout};

pub fn kernels() -> Vec<Kernel> {
    vec![
        projection("moe_fp8_grouped_gate_up_mma", 512, HIDDEN),
        projection("moe_fp8_grouped_down_mma", HIDDEN, 512),
    ]
}

const M: u32 = 32;
const N: u32 = 128;
const PANEL_N: u32 = N / 2;
const THREADS: u32 = 128;
const LAYOUT: SwizzleLayout = SwizzleLayout::Xor64B;
// A partial last tile costs fewer than M rows per nonempty expert.
pub const MAX_TILES: u32 = MAX_BATCH_TOKENS.div_ceil(16) * 4 + 256;
pub const MAX_ROWS: u32 = MAX_TILES * M;

fn projection(name: &str, rows: u32, width: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(name);
    // Six 128-thread blocks fit the register file at this cap.
    k.maxnreg(80);
    let blocks = width / 128;
    let groups = rows / 128;
    let b = blocks.to_string();
    let g = groups.to_string();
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
    let y = s.bf16(&mut k, "y", &["tiles*32", &r], "out");
    s.dim(&mut k, "tiles", 1, MAX_TILES);
    s.math = vec![
        reshape("activation", "x", &["tiles", "32", &d]),
        reshape("experts", "w", &["256", &r, &d]),
    ];
    // The zero bank is virtual: surplus CTAs write defined zero rows without
    // entering the K loop or touching any activation, scale or weight data.
    s.math.extend(padded_table("weight_banks", "experts"));
    s.math.extend(padded_table("scale_banks", "w_scale"));
    s.math.extend([
        gather("weights", "weight_banks", "tile_expert_ids"),
        reshape("sx", "x_scale", &["tiles", "32", "1", &b]),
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
            reshape(&n("partial"), &n("dots"), &["tiles", "32", &g, "128"]),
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
        reshape("flat", "valid", &["tiles*32", &r]),
        pw("y", "cast_bf16", &["flat"]),
    ]);
    // A0, A1, B0, B1 share one base. Each A half persists through both N panels;
    // only the B halves need refilling for columns 64..128.
    let stride = LAYOUT.row_bytes();
    let stage = k.declare_shared("stage", LAYOUT.align(), "b8", 1, (2 * M + N) * stride);
    let tid = k.tid_x();
    let lane = k.laneid();
    let warp = k.shr_u32_imm(tid, 5);
    let tile_n = k.ctaid_x();
    let tile_m = k.ctaid_y();
    let expert = id_at(&mut k, ids, tile_m);
    let m0 = k.mul_lo_u32_imm(tile_m, M);
    let n0 = k.mul_lo_u32_imm(tile_n, N);
    let w0 = k.mad_lo_u32_imm(expert, rows, n0);
    let scale_row = k.mad_lo_u32_imm(expert, groups, tile_n);
    let lo8 = k.and_b32_imm(lane, 7);
    let lane_hi = k.shr_u32_imm(lane, 3);
    let copy_row = k.mad_lo_u32_imm(warp, 8, lo8);
    let copy_col = k.shl_b32_imm(lane_hi, 4);

    // Four warps each own 16 rows by 32 columns in each 64-column panel.
    let wm = k.shr_u32_imm(warp, 1);
    let wn = k.and_b32_imm(warp, 1);
    let lo16 = k.and_b32_imm(lane, 15);
    let bit4 = k.shr_u32_imm(lane, 4);
    let bit3 = k.and_b32_imm(lane_hi, 1);
    let pair = k.mad_lo_u32_imm(bit4, 8, lo8);
    let a_row = k.mad_lo_u32_imm(wm, 16, lo16);
    let b_row = k.mad_lo_u32_imm(wn, 32, pair);
    let a_col = k.shl_b32_imm(bit4, 4);
    let b_col = k.shl_b32_imm(bit3, 4);

    let gid = k.shr_u32_imm(lane, 2);
    let mr = k.mad_lo_u32_imm(wm, 16, gid);
    let m = k.add_u32(m0, mr);
    let out_rows = [m, k.add_u32_imm(m, 8)];
    let total: [[_; 4]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| MmaAcc::zero(&mut k).regs()));
    let start = k.const_u32(0);
    let end = k.const_u32(blocks);
    // CTA-uniform: no thread may bypass a barrier in a live tile.
    let valid = k.setp_lt_u32_imm(expert, 256);
    k.if_then(valid, |k| {
        // Include the K32 offset in the XOR. Whole-panel row offsets are multiples
        // of the swizzle period, so they fold into LDSM/LDGSTS immediates after it.
        let fragments = [0, 32].map(|offset| {
            let ac = k.add_u32_imm(a_col, offset);
            let bc = k.add_u32_imm(b_col, offset);
            (address(k, &stage, a_row, ac), address(k, &stage, b_row, bc))
        });
        let copy_dst = address(k, &stage, copy_row, copy_col);
        // Even the largest weight bank (256 * 2048 * 512 bytes) fits in u32.
        let xrow = k.add_u32(m0, copy_row);
        let wrow = k.add_u32(w0, copy_row);
        let xbase = k.mad_lo_u32_imm(xrow, width, copy_col);
        let wbase = k.mad_lo_u32_imm(wrow, width, copy_col);
        let fill = |k: &mut KernelBuilder, block: Reg32, step: u32| {
            let half = step % 2;
            let panel = step / 2;
            let copy = |k: &mut KernelBuilder, src, base, src_row: u32, dst_row: u32| {
                let index = k.mad_lo_u32_imm(block, 128, base);
                let index = k.add_u32_imm(index, half * stride + src_row * width);
                let p = k.global_addr_1d(src, index, 1);
                let dst = k.add_u32_imm(copy_dst, dst_row * stride);
                let bytes = k.const_u32(16);
                k.cp_async_16b_zfill(dst, p, bytes);
            };
            if panel == 0 {
                copy(k, x, xbase, 0, half * M);
            }
            for i in [0, 32] {
                copy(k, w, wbase, panel * PANEL_N + i, 2 * M + half * PANEL_N + i);
            }
            k.cp_async_commit_group();
        };
        k.while_lt_u32_step(start, end, 1, |k, block| {
            fill(k, block, 0);
            let index = k.mad_lo_u32_imm(scale_row, blocks, block);
            let weight = load_f32(k, ws, index);
            let scale = out_rows.map(|row| {
                let at = k.mad_lo_u32_imm(row, blocks, block);
                let activation = load_f32(k, xs, at);
                k.mul_f32(activation, weight)
            });
            // Keep just 16 unscaled FP32 partials live alongside the 32 totals.
            for (panel, totals) in total.iter().enumerate() {
                let mut acc: [_; 4] = std::array::from_fn(|_| MmaAcc::zero(k));
                for half in 0..2 {
                    let step = panel as u32 * 2 + half;
                    // One group is outstanding. Publish it and retire all reads of
                    // the opposite stage before refilling it alongside these MMAs.
                    // The last read uses stage 1; the next block primes stage 0.
                    k.cp_async_wait_group(0);
                    k.bar_sync();
                    if step < 3 {
                        fill(k, block, step + 1);
                    }
                    for (a, b) in fragments {
                        let lhs = k.add_u32_imm(a, half * M * stride);
                        let af = k.ldmatrix_x4_b16(lhs);
                        for (n, offset) in [0, 16].into_iter().enumerate() {
                            let row = 2 * M + half * PANEL_N + offset;
                            let rhs = k.add_u32_imm(b, row * stride);
                            let bf = k.ldmatrix_x4_b16(rhs);
                            acc[2 * n].mma_fp8(k, af, [bf[0], bf[1]], false, false);
                            acc[2 * n + 1].mma_fp8(k, af, [bf[2], bf[3]], false, false);
                        }
                    }
                }
                for (tile, dst) in acc.into_iter().zip(totals) {
                    for (i, partial) in tile.regs().into_iter().enumerate() {
                        k.fma_f32_into(dst[i], partial, scale[i / 2], dst[i]);
                    }
                }
            }
        });
    });
    let group_lane = k.and_b32_imm(lane, 3);
    let pair_col = k.shl_b32_imm(group_lane, 1);
    let nr = k.mad_lo_u32_imm(wn, 32, pair_col);
    let n = k.add_u32(n0, nr);
    for (col, values) in total.into_iter().flatten().enumerate() {
        let offset = (col / 4) as u32 * PANEL_N + (col % 4) as u32 * 8;
        let n = k.add_u32_imm(n, offset);
        for (i, row) in out_rows.into_iter().enumerate() {
            let index = k.mad_lo_u32_imm(row, rows, n);
            let p = k.global_addr_1d(y, index, 2);
            let packed = k.cvt_rn_bf16x2_f32(values[2 * i + 1], values[2 * i]);
            k.st_global_b32(p, packed);
        }
    }
    s.finish(k, "stage", [&(rows / N).to_string(), "tiles", "1"], THREADS)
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
        for (op, blocks) in kernels().into_iter().zip([16, 4]) {
            assert_eq!(op.launch.block, [128, 1, 1]);
            assert_eq!(
                op.launch.grid,
                [if blocks == 16 { "4" } else { "16" }, "tiles", "1"]
            );
            assert_eq!(
                serde_json::to_value(&op.launch).unwrap()["static_smem_bytes"],
                12_288
            );
            assert!(op.ptx.contains(".maxnreg 80\n"));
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
            assert_eq!(epilogue.matches("st.global.b32").count(), 16);
            assert_eq!(loop_body.matches("ld.global.f32").count(), 3);
            assert_eq!(loop_body.matches("bar.sync").count(), 4);
            let mut steps = loop_body.split("cp.async.wait_group 0;\n    bar.sync 0;");
            let prime = steps.next().unwrap();
            assert_eq!(prime.matches("cp.async.cg.shared.global").count(), 3);
            assert_eq!(prime.matches("cp.async.commit_group").count(), 1);
            for (step, copies) in [3, 2, 2, 0].into_iter().enumerate() {
                let body = steps.next().unwrap();
                let (fill, compute) = body.split_once("ldmatrix.sync").unwrap();
                assert_eq!(fill.matches("cp.async.cg.shared.global").count(), copies);
                assert_eq!(
                    fill.matches("cp.async.commit_group").count(),
                    usize::from(copies != 0)
                );
                assert!(!compute.contains("cp.async"));
                assert_eq!(body.matches("ldmatrix.sync.aligned.m8n8.x4").count(), 6);
                assert_eq!(
                    compute
                        .matches("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32")
                        .count(),
                    8
                );
                assert_eq!(compute.matches("fma.rn.f32").count(), (step % 2) * 16);
            }
            assert!(steps.next().is_none());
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
        let values = [0.0f32, 1., -0.5, 2., -1.5, 0.5, -2., -1.];
        let blocks = width / 128;
        let x = |m: usize, k: usize| values[(m * 3 + m / 8 + k * 5 + k / 11) % 8];
        let w = |n: usize, k: usize| values[(expert + n * 7 + n / 13 + k * seed + k / 17) % 8];
        let sx = |m: usize, b: usize| ((3 * m + b) % 13 + 1) as f32 / 128.;
        let sw = |g: usize, b: usize| ((expert + 3 * g + 5 * b + seed) % 17 + 1) as f32 / 256.;
        let mut tile = vec![f32::NAN; 32 * 128];
        for thread in 0..128 {
            let (warp, lane) = (thread / 32, thread % 32);
            for frag in 0..8 {
                for reg in 0..4 {
                    let m = (warp / 2) * 16 + lane / 4 + (reg / 2) * 8;
                    let panel = (frag / 4) * 64;
                    let col = panel + (warp % 2) * 32 + (frag % 4) * 8 + (lane % 4) * 2 + reg % 2;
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
                    tile[m * 128 + col] = bf16(total);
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
            assert_eq!(actual, bf16(total), "m={m}, n={n}, K={width}");
        }
        tile
    }

    #[test]
    fn moe_fp8_grouped_gate_up_and_down_match_exact_block128_inputs() {
        for (width, expert, start, seed) in
            [(2048, 7, 0, 3), (2048, 7, 128, 5), (512, 255, 1920, 7)]
        {
            let tile = projection_tile(width, expert, start, seed);
            assert!(tile.iter().any(|&v| v > 0.) && tile.iter().any(|&v| v < 0.));
        }
    }
}
