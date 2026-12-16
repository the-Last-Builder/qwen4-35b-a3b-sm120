use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    [256, 512, 2048, 4096, 8192]
        .into_iter()
        .flat_map(|width| [decode(width), decode_one_row(width)])
        .collect()
}

fn decode_one_row(width: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(&format!("decode_gemv_bf16_k{width}_1r"));
    let size = width.to_string();
    let x = s.bf16(&mut k, "x", &["m", &size], "in");
    let w = s.bf16(&mut k, "w", &["n", &size], "in");
    let out = s.bf16(&mut k, "out", &["m", "n"], "out");
    let n = s.dim(&mut k, "n", 1, VOCAB);
    s.dim(&mut k, "m", 1, 8);
    let row = k.ctaid_x();
    let token = k.ctaid_y();
    let threads = width / 8;
    let tid = if threads == 32 {
        k.laneid()
    } else {
        reduction_thread(&mut k)
    };
    let xp = k.global_addr_2d(x, token, 2 * width, tid, 16);
    let wp = k.global_addr_2d(w, row, 2 * width, tid, 16);
    let a = load8(&mut k, xp, 0);
    let b = load8(&mut k, wp, 0);
    let mut partial = k.const_f32(0.);
    for i in 0..8 {
        partial = k.fma_f32(a[i], b[i], partial);
    }
    // Only warp sums cross shared memory. The one-warp case needs no barrier.
    let thread = k.tid_x();
    let leader = k.setp_eq_u32_imm(thread, 0);
    let write = |k: &mut KernelBuilder, total| {
        let stride = k.mul_lo_u32_imm(n, 2);
        let dst = k.mad_wide_u32(token, stride, out);
        store(k, dst, row, total);
    };
    if threads == 32 {
        let total = k.warp_reduce_sum_f32(partial);
        k.if_then(leader, |k| write(k, total));
    } else {
        let base = write_partials(&mut k, partial, threads);
        k.if_then(leader, |k| {
            let total = read_partials(k, base, threads, false);
            write(k, total);
        });
    }
    s.math = vec![
        reshape("input", "x", &["m", "1", &size]),
        pw("products", "mul", &["input", "w"]),
        reshape(
            "vectors",
            "products",
            &["m", "n", &threads.to_string(), "8"],
        ),
    ];
    let lanes = sum_slices(&mut s, "vectors", 3, 8);
    s.math.extend([
        json!({"op":"reduce","out":"dots","input":lanes,"kind":"sum","axis":2}),
        reshape("rows", "dots", &["m", "n"]),
        pw("out", "cast_bf16", &["rows"]),
    ]);
    s.finish(k, "decode_opt", ["n", "m", "1"], threads)
}

fn decode(width: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(&format!("decode_gemv_bf16_k{width}"));
    let size = width.to_string();
    let x = s.bf16(&mut k, "x", &["m", &size], "in");
    let w = s.bf16(&mut k, "w", &["n", &size], "in");
    let out = s.bf16(&mut k, "out", &["m", "n"], "out");
    let n = s.dim(&mut k, "n", 1, VOCAB);
    s.dim(&mut k, "m", 1, 8);
    let tile = k.ctaid_x();
    let token = k.ctaid_y();
    let tid = k.tid_x();
    let warp = k.warpid();
    let stream = width == HIDDEN;
    let rows = if stream { 4 } else { 8 };
    let row = k.mad_lo_u32_imm(tile, rows, warp);
    let lane = k.laneid();
    let xp = k.global_addr_1d(x, token, 2 * width);
    let stripes = width.div_ceil(2048);
    let steps = width.min(2048) / 256;
    let mut planes = Vec::new();
    if !stream {
        for stripe in 0..stripes {
            planes.push(stage_bf16_stripe(&mut k, xp, tid, width, stripe));
        }
        // Even a partial final tile must participate in staging.
        k.bar_sync();
    }
    let tail = k.setp_ge_u32(row, n);
    k.return_if(tail);
    let wp = k.global_addr_2d(w, row, 2 * width, lane, 16);
    let mut total = k.const_f32(0.);
    for stripe in 0..stripes {
        let mut sums: [_; 8] = std::array::from_fn(|_| k.const_f32(0.));
        if stream {
            // Four independent warps stream the same 4 KiB activation row
            // through cache. Keep the original eight FP32 accumulation chains.
            let xp = k.global_addr_1d(xp, lane, 16);
            // Keep at most half the K row in flight at once, without a
            // shared-memory staging barrier or changing any dot products.
            let start = k.const_u32(0);
            let end = k.const_u32(2);
            k.while_lt_u32_step(start, end, 1, |k, part| {
                let w = k.global_addr_1d(wp, part, 2048);
                let x = k.global_addr_1d(xp, part, 2048);
                for offset in [0, 512, 1024, 1536] {
                    let weights = load8(k, w, offset);
                    let input = load8(k, x, offset);
                    for j in 0..8 {
                        k.fma_f32_into(sums[j], input[j], weights[j], sums[j]);
                    }
                }
            });
        } else {
            let bases = &planes[stripe as usize];
            let vector_len = bases.len() as u32;
            for step in 0..steps {
                let offset = stripe * 4096 + step * 512;
                let weights = load8(&mut k, wp, offset as i32);
                for (j, b) in weights.into_iter().enumerate() {
                    let start = k.mad_lo_u32_imm(lane, 32 / vector_len, bases[j % bases.len()]);
                    let addr = k.add_u32_imm(start, 4 * ((256 * step + j as u32) / vector_len));
                    let a = k.ld_shared_f32(addr);
                    sums[j] = k.fma_f32(a, b, sums[j]);
                }
            }
        }
        for half in [4, 2, 1] {
            for j in 0..half {
                sums[j] = k.add_f32(sums[j], sums[j + half]);
            }
        }
        let part = k.warp_reduce_sum_f32(sums[0]);
        total = k.add_f32(total, part);
    }
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let stride = k.mul_lo_u32_imm(n, 2);
        let dst = k.mad_wide_u32(token, stride, out);
        store(k, dst, row, total);
    });
    // The flattened K order is stripe, warp step, lane, vector element.
    // Keep each warp reduction explicit in the proof, as in the PTX.
    s.math = vec![
        reshape("input", "x", &["m", "1", &size]),
        pw("products", "mul", &["input", "w"]),
        reshape(
            "vectors",
            "products",
            &[
                "m",
                "n",
                &stripes.to_string(),
                &steps.to_string(),
                "32",
                "8",
            ],
        ),
    ];
    let vectors = sum_slices(&mut s, "vectors", 5, 8);
    let lanes = sum_slices(&mut s, &vectors, 3, steps);
    s.math
        .push(json!({"op":"reduce","out":"dots","input":lanes,"kind":"sum","axis":4}));
    let sum = sum_slices(&mut s, "dots", 2, stripes);
    s.math.extend([
        reshape("rows", &sum, &["m", "n"]),
        pw("out", "cast_bf16", &["rows"]),
    ]);
    let grid = if stream { "cdiv(n, 4)" } else { "cdiv(n, 8)" };
    s.finish(k, "decode_opt", [grid, "m", "1"], rows * 32)
}

fn sum_slices(s: &mut OpSpec, input: &str, axis: u32, count: u32) -> String {
    let mut sum = format!("{input}_0");
    s.math.push(slice(&sum, input, axis, 0, 1));
    for i in 1..count {
        let next = format!("{input}_sum{i}");
        let part = format!("{input}_{i}");
        s.math.push(slice(&part, input, axis, i, i + 1));
        s.math.push(pw(&next, "add", &[&sum, &part]));
        sum = next;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_one_row_reads_one_vector_per_operand_and_shares_only_warp_sums() {
        for width in [256, 512, 2048, 4096, 8192] {
            let kernel = decode_one_row(width);
            assert_eq!(kernel.spec.dims["m"], json!({"min":1,"max":8}));
            assert_eq!(kernel.launch.grid, ["n", "m", "1"]);
            assert_eq!(kernel.launch.block, [width / 8, 1, 1]);
            assert_eq!(kernel.ptx.matches("ld.global.v4.b32").count(), 2);
            assert_eq!(kernel.ptx.matches("shfl.sync.bfly.b32").count(), 5);
            let shared = usize::from(width > 256);
            assert_eq!(kernel.ptx.matches("bar.sync").count(), shared);
            assert_eq!(kernel.ptx.matches("st.shared.f32").count(), shared);
            assert_eq!(
                kernel.ptx.matches("ld.shared.f32").count(),
                shared * width as usize / 256
            );
        }
    }

    #[test]
    fn decode_gemv_streams_four_rows_without_a_barrier_at_hidden_width() {
        let kernel = decode(2048);
        assert_eq!(kernel.launch.grid, ["cdiv(n, 4)", "m", "1"]);
        assert_eq!(kernel.launch.block, [128, 1, 1]);
        let (_, body) = kernel.ptx.split_once("L_LOOP_").unwrap();
        assert_eq!(body.matches("ld.global.v4.b32").count(), 8);
        assert_eq!(body.matches("fma.rn.f32").count(), 32);
        assert!(!kernel.ptx.contains(".shared"));
        assert!(!kernel.ptx.contains("bar.sync"));
        assert_eq!(VOCAB.div_ceil(4), 62080);
    }

    #[test]
    fn decode_gemv_stages_one_input_row_and_reads_w_by_aligned_vectors() {
        for width in [256, 512, 4096, 8192] {
            let kernel = decode(width);
            assert_eq!(kernel.spec.dims["m"], json!({"min":1,"max":8}));
            assert_eq!(kernel.launch.grid, ["cdiv(n, 8)", "m", "1"]);
            assert_eq!(kernel.launch.block, [256, 1, 1]);
            let (stage, dot) = kernel.ptx.split_once("bar.sync 0;").unwrap();
            assert_eq!(stage.matches("st.shared.f32").count(), width as usize / 256);
            assert_eq!(
                dot.matches("ld.global.v4.b32").count(),
                width as usize / 256
            );
            assert_eq!(dot.matches("ld.shared.f32").count(), width as usize / 32);
        }
    }
}
