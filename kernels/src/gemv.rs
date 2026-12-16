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
    let steps = if width == 8192 {
        // Schedule all four vector pairs before the first dependent operation.
        k.maxnreg(48);
        4
    } else {
        1
    };
    let threads = width / (8 * steps);
    let tid = if threads == 32 {
        k.laneid()
    } else {
        reduction_thread(&mut k)
    };
    let xp = k.global_addr_2d(x, token, 2 * width, tid, 16);
    let wp = k.global_addr_2d(w, row, 2 * width, tid, 16);
    let partial = if steps > 1 {
        stream_dot(&mut k, xp, wp, threads, steps)
    } else {
        let a = load8(&mut k, xp, 0);
        let b = load8(&mut k, wp, 0);
        let mut partial = k.const_f32(0.);
        for i in 0..8 {
            partial = k.fma_f32(a[i], b[i], partial);
        }
        partial
    };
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
    if steps > 1 {
        stream_spec(&mut s, &size, threads, steps, 1);
    } else {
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
    }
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
    let warp = k.warpid();
    // K=2048 has enough rows to favor occupancy. The 2048-output K=4096
    // projection has only 512 CTAs, so allow more vector loads in flight.
    if width == HIDDEN {
        k.maxnreg(48);
    } else if width == 4096 {
        k.maxnreg(96);
    }
    let rows = if width <= 512 { 8 } else { 4 };
    let row = k.mad_lo_u32_imm(tile, rows, warp);
    let tail = k.setp_ge_u32(row, n);
    k.return_if(tail);
    let lane = k.laneid();
    let xp = k.global_addr_2d(x, token, 2 * width, lane, 16);
    let wp = k.global_addr_2d(w, row, 2 * width, lane, 16);
    let stripes = width.div_ceil(HIDDEN);
    let steps = width.min(HIDDEN) / 256;
    let mut total = k.const_f32(0.);
    for stripe in 0..stripes {
        let x = k.add_u64_imm(xp, u64::from(stripe) * 4096);
        let w = k.add_u64_imm(wp, u64::from(stripe) * 4096);
        let partial = stream_dot(&mut k, x, w, 32, steps);
        let sum = k.warp_reduce_sum_f32(partial);
        total = k.add_f32(total, sum);
    }
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let stride = k.mul_lo_u32_imm(n, 2);
        let dst = k.mad_wide_u32(token, stride, out);
        store(k, dst, row, total);
    });
    stream_spec(&mut s, &size, 32, steps, stripes);
    let grid = if rows == 4 {
        "cdiv(n, 4)"
    } else {
        "cdiv(n, 8)"
    };
    s.finish(k, "decode_opt", [grid, "m", "1"], rows * 32)
}

// A thread owns eight adjacent BF16 values from each successive stripe.
fn stream_dot(k: &mut KernelBuilder, x: Reg64, w: Reg64, threads: u32, steps: u32) -> RegF32 {
    let mut sums = [k.const_f32(0.); 8];
    // Load two steps before consuming either. This gives ptxas independent
    // memory operations without keeping the entire unroll live at once.
    for pair in (0..steps).step_by(2) {
        let vectors: Vec<_> = (pair..(pair + 2).min(steps))
            .map(|step| {
                let offset = (step * threads * 16) as i32;
                (load8(k, w, offset), load8(k, x, offset))
            })
            .collect();
        for (weights, input) in vectors {
            for j in 0..8 {
                sums[j] = k.fma_f32(input[j], weights[j], sums[j]);
            }
        }
    }
    for half in [4, 2, 1] {
        for j in 0..half {
            sums[j] = k.add_f32(sums[j], sums[j + half]);
        }
    }
    sums[0]
}

fn stream_spec(s: &mut OpSpec, size: &str, threads: u32, steps: u32, stripes: u32) {
    // Flatten K as stripe, step, thread, vector element. Reduce across
    // 32 threads for a warp-owned row or 256 for a block-owned row.
    s.math = vec![
        reshape("input", "x", &["m", "1", size]),
        pw("products", "mul", &["input", "w"]),
        reshape(
            "vectors",
            "products",
            &[
                "m",
                "n",
                &stripes.to_string(),
                &steps.to_string(),
                &threads.to_string(),
                "8",
            ],
        ),
    ];
    let vectors = sum_slices(s, "vectors", 5, 8);
    let lanes = sum_slices(s, &vectors, 3, steps);
    s.math
        .push(json!({"op":"reduce","out":"dots","input":lanes,"kind":"sum","axis":4}));
    let sum = sum_slices(s, "dots", 2, stripes);
    s.math.extend([
        reshape("rows", &sum, &["m", "n"]),
        pw("out", "cast_bf16", &["rows"]),
    ]);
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
    fn decode_one_row_shares_only_warp_sums_and_unrolls_four_vectors_at_8192() {
        for width in [256, 512, 2048, 4096, 8192] {
            let kernel = decode_one_row(width);
            let threads = if width == 8192 { 256 } else { width / 8 };
            let vectors = if width == 8192 { 4 } else { 1 };
            assert_eq!(kernel.spec.dims["m"], json!({"min":1,"max":8}));
            assert_eq!(kernel.launch.grid, ["n", "m", "1"]);
            assert_eq!(kernel.launch.block, [threads, 1, 1]);
            assert_eq!(kernel.ptx.matches("ld.global.v4.b32").count(), vectors * 2);
            assert_eq!(kernel.ptx.matches("fma.rn.f32").count(), vectors * 8);
            assert_eq!(kernel.ptx.matches("shfl.sync.bfly.b32").count(), 5);
            let shared = usize::from(width > 256);
            assert_eq!(kernel.ptx.matches("bar.sync").count(), shared);
            assert_eq!(kernel.ptx.matches("st.shared.f32").count(), shared);
            assert_eq!(
                kernel.ptx.matches("ld.shared.f32").count(),
                shared * threads as usize / 32
            );
        }
    }

    #[test]
    fn decode_streams_aligned_vector_pairs_per_warp_without_staging() {
        for (width, rows) in [(256, 8), (512, 8), (2048, 4), (4096, 4), (8192, 4)] {
            let kernel = decode(width);
            let grid = format!("cdiv(n, {rows})");
            assert_eq!(kernel.spec.dims["m"], json!({"min":1,"max":8}));
            assert_eq!(kernel.launch.grid, [grid.as_str(), "m", "1"]);
            assert_eq!(kernel.launch.block, [rows * 32, 1, 1]);
            let vectors = width as usize / 256;
            assert_eq!(kernel.ptx.matches("ld.global.v4.b32").count(), 2 * vectors);
            assert_eq!(kernel.ptx.matches("fma.rn.f32").count(), 8 * vectors);
            assert_eq!(kernel.ptx.matches("st.global.b16").count(), 1);
            assert!(!kernel.ptx.contains("L_LOOP_"));
            assert!(!kernel.ptx.contains(".shared"));
            assert!(!kernel.ptx.contains("bar.sync"));
        }
        assert_eq!(VOCAB.div_ceil(4), 62080);
    }
}
