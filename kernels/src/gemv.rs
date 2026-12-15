use crate::common::*;
use serde_json::json;

pub fn kernels() -> Vec<Kernel> {
    [(256, 32), (512, 64), (2048, 256), (4096, 512), (8192, 1024)]
        .map(|(width, threads)| decode(width, threads))
        .into()
}

fn decode(width: u32, threads: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(&format!("decode_gemv_bf16_k{width}"));
    let size = width.to_string();
    let x = s.bf16(&mut k, "x", &["1", &size], "in");
    let w = s.bf16(&mut k, "w", &["n", &size], "in");
    let out = s.bf16(&mut k, "out", &["n", "1"], "out");
    s.dim(&mut k, "n", 1, VOCAB);
    let row = k.ctaid_x();
    let tid = if threads == 32 {
        k.laneid()
    } else {
        reduction_thread(&mut k)
    };
    let xp = k.global_addr_1d(x, tid, 16);
    let wp = k.global_addr_2d(w, row, 2 * width, tid, 16);
    // Each lane consumes an aligned 16-byte vector at a CTA-wide stride.
    let mut partial = k.const_f32(0.);
    for step in 0..width / (threads * 8) {
        let offset = (step * threads * 16) as i32;
        let a = load8(&mut k, xp, offset);
        let b = load8(&mut k, wp, offset);
        for i in 0..8 {
            partial = k.fma_f32(a[i], b[i], partial);
        }
    }
    let thread = k.tid_x();
    let leader = k.setp_eq_u32_imm(thread, 0);
    if threads == 32 {
        let total = k.warp_reduce_sum_f32(partial);
        k.if_then(leader, |k| store(k, out, row, total));
    } else {
        let base = write_partials(&mut k, partial, threads);
        k.if_then(leader, |k| {
            let total = read_partials(k, base, threads, false);
            store(k, out, row, total);
        });
    }
    // Dot product of two contiguous rows, partitioned into consecutive
    // 8-element vectors. This is an exact factorization of sum_{j=0}^K x[j]*w[n,j].
    let vectors = (width / 8).to_string();
    s.math = vec![
        pw("products", "mul", &["x", "w"]),
        reshape("vectors", "products", &["n", &vectors, "8"]),
    ];
    for i in 0..8 {
        s.math.push(json!({"op":"slice","out":format!("p{i}"),"input":"vectors","axis":2,"start":i.to_string(),"end":(i+1).to_string()}));
    }
    let mut sum = "p0".to_string();
    for i in 1..8 {
        let out = format!("sum{i}");
        s.math.push(pw(&out, "add", &[&sum, &format!("p{i}")]));
        sum = out;
    }
    s.math.extend([
        json!({"op":"reduce","out":"dot","input":sum,"kind":"sum","axis":1}),
        pw("out", "cast_bf16", &["dot"]),
    ]);
    s.finish(k, "decode_opt", ["n", "1", "1"], threads)
}
