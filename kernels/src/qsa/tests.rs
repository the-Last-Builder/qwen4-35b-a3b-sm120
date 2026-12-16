use std::f32::consts::{LN_2, LOG2_E};

type Head = [f32; 256];
type Kv = [Head; 2];

// Signed BF16 grid: even a sum of 256 products fits exactly in FP32.
// This isolates softmax and PV rounding from reassociation of the dot.
fn vector(mut seed: u32) -> Head {
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 >> 24) as f32 / 128.
    })
}

// Independent scalar reference in natural units, without a BF16 probability cast.
fn fp32_attention(q: &Head, rows: &[Kv]) -> (Head, f32) {
    let (mut m, mut l) = (-1e30_f32, 0_f32);
    let mut out = [0_f32; 256];
    for [k, v] in rows {
        let score = q.iter().zip(k).map(|(x, y)| x * y).sum::<f32>() / 16.;
        let next = m.max(score);
        let alpha = (m - next).exp();
        let p = (score - next).exp();
        l = l.mul_add(alpha, p);
        for (a, &x) in out.iter_mut().zip(v) {
            *a = a.mul_add(alpha, p * x);
        }
        m = next;
    }
    (out.map(|x| x / l), m + l.ln())
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

// Model the four lanes of one head. Scores and the denominator use FP32;
// only the probabilities fed to the value contraction are rounded to BF16.
fn mma_attention(q: &Head, cache: &[Kv], pages: &[usize], len: usize, kv: usize) -> (Head, f32) {
    let mut out = [0_f32; 256];
    let (mut m, mut l) = (-1e30_f32, 0_f32);
    for j in (0..len).step_by(16) {
        let tile: [_; 16] = std::array::from_fn(|slot| {
            let rank = (j + slot).min(len - 1);
            &cache[2 * (pages[rank / 4] * 4 + rank % 4) + kv]
        });
        let mut score = [-1e30_f32; 16];
        for t4 in 0..4 {
            for offset in [0, 1, 8, 9] {
                let n = 2 * t4 + offset;
                if j + n < len {
                    let mut dot = 0.;
                    for step in 0..16 {
                        for d in step * 16..(step + 1) * 16 {
                            dot = q[d].mul_add(tile[n][0][d], dot);
                        }
                    }
                    score[n] = dot * (LOG2_E / 16.);
                }
            }
        }
        let next = score.into_iter().fold(m, f32::max);
        let alpha = (m - next).exp2();
        let p = score.map(|s| (s - next).exp2());
        let mass: [_; 4] = std::array::from_fn(|t4| {
            let i = 2 * t4;
            (p[i] + p[i + 1]) + (p[i + 8] + p[i + 9])
        });
        l = l.mul_add(alpha, (mass[0] + mass[2]) + (mass[1] + mass[3]));
        let packed = p.map(bf16);
        for warp in 0..4 {
            for col in 0..8 {
                for t4 in 0..4 {
                    for half in 0..2 {
                        let d = 64 * warp + 8 * col + 2 * t4 + half;
                        out[d] *= alpha;
                        for (weight, row) in packed.into_iter().zip(tile) {
                            out[d] = weight.mul_add(row[1][d], out[d]);
                        }
                    }
                }
            }
        }
        m = next;
    }
    (out.map(|x| x / l), (m + l.log2()) * LN_2)
}

fn reduce_gate(parts: &[(Head, f32, bool)], gate: &Head) -> (Head, Head) {
    let max = parts
        .iter()
        .filter(|p| p.2)
        .map(|p| p.1)
        .fold(-1e20, f32::max);
    let mut sum = [0_f32; 256];
    let mut mass = 0.;
    for (part, lse, active) in parts {
        let weight = if *active {
            ((lse - max) * LOG2_E).exp2()
        } else {
            0.
        };
        mass += weight;
        for (acc, &x) in sum.iter_mut().zip(part) {
            *acc = x.mul_add(weight, *acc);
        }
    }
    assert!(mass >= 1.);
    let normalized = sum.map(|x| x / mass);
    let gated = std::array::from_fn(|d| {
        let sigmoid = (1. + (-gate[d]).exp()).recip();
        bf16(bf16(normalized[d]) * sigmoid)
    });
    (normalized, gated)
}

#[test]
fn mma_split_lse_and_reduce_gate_track_fp32_split_attention() {
    let cache: Vec<Kv> = (0..521 * 4 * 2)
        .map(|i| [vector(2 * i), vector(2 * i + 1)])
        .collect();
    // Include one-key dummies, partial groups, 16-key boundaries and all 33 pages.
    for len in [1usize, 5, 63, 64, 65, 255, 256, 257, 512, 2048, 2051, 2052] {
        let pages: Vec<_> = (0..len.div_ceil(4)).map(|i| (67 * i + 91) % 521).collect();
        let mut max_error = [0_f32; 4];
        for head in 0..16 {
            let kv = head / 8;
            let q = vector(10000 + head as u32);
            let gate = vector(20000 + head as u32);
            let mut reference = Vec::new();
            let mut actual = Vec::new();
            for split in 0..16 {
                let mut table: Vec<_> = pages.iter().copied().skip(split).step_by(16).collect();
                let active = !table.is_empty();
                let mut rows: Vec<_> = (0..len)
                    .filter(|i| (i / 4) % 16 == split)
                    .map(|i| cache[2 * (4 * pages[i / 4] + i % 4) + kv])
                    .collect();
                if !active {
                    table.push(pages[0]);
                    rows.push(cache[8 * pages[0] + kv]);
                }
                assert!(table.len() <= 33 && rows.len() <= 132);
                let (expected, ln_sum) = fp32_attention(&q, &rows);
                let (part, lse) = mma_attention(&q, &cache, &table, rows.len(), kv);
                let err = (lse - ln_sum).abs();
                assert!(
                    err <= 2e-6,
                    "len={len} head={head} split={split} LSE error={err}"
                );
                max_error[0] = max_error[0].max(err);
                for (x, y) in part.into_iter().zip(expected) {
                    let err = (x - y).abs();
                    assert!(
                        err <= 2e-3,
                        "len={len} head={head} split={split} part error={err}"
                    );
                    max_error[1] = max_error[1].max(err);
                }
                reference.push((expected, ln_sum, active));
                actual.push((part, lse, active));
            }
            let (expected, expected_gate) = reduce_gate(&reference, &gate);
            let (merged, gated) = reduce_gate(&actual, &gate);
            if len == 5 && head == 1 {
                // Straddling a BF16 midpoint before the sigmoid gate moves its
                // rounded result by one BF16 step despite < 0.001 FP32 error.
                assert_eq!(
                    [bf16(expected[62]), bf16(merged[62])],
                    [-0.87890625, -0.875]
                );
                assert_eq!([expected_gate[62], gated[62]], [-0.6015625, -0.59765625]);
            }
            for d in 0..256 {
                let err = (merged[d] - expected[d]).abs();
                let gate_err = (gated[d] - expected_gate[d]).abs();
                assert!(
                    err <= 2e-3 && gate_err.is_finite(),
                    "len={len} head={head} d={d} merge error={err} gate error={gate_err}"
                );
                max_error[2] = max_error[2].max(err);
                max_error[3] = max_error[3].max(gate_err);
            }
        }
        eprintln!("len={len} max [LSE, part, merge, gate]: {max_error:?}");
        if len == 5 {
            assert_eq!(max_error[3], 1. / 256.);
        } else {
            assert!(max_error[3] <= 2e-3);
        }
    }
}

#[test]
fn mma_prefill_covers_every_tile_tail_and_tracks_fp32_attention() {
    let cache: Vec<Kv> = (0..521 * 4 * 2)
        .map(|i| [vector(2 * i), vector(2 * i + 1)])
        .collect();
    let mut max_error = 0_f32;
    for len in (1usize..=17).chain([31, 32, 33, 512, 2048, 2051]) {
        // No extra table entries: looking up a missing group before clamping fails.
        let pages: Vec<_> = (0..len.div_ceil(4)).map(|i| (67 * i + 91) % 521).collect();
        for kv in 0..2 {
            let rows: Vec<_> = (0..len)
                .map(|i| cache[2 * (4 * pages[i / 4] + i % 4) + kv])
                .collect();
            for gid in 0..8 {
                let head = 8 * kv + gid;
                let q = if gid == 0 {
                    [0.; 256]
                } else {
                    vector(10000 + head as u32)
                };
                let (reference, _) = fp32_attention(&q, &rows);
                let (actual, _) = mma_attention(&q, &cache, &pages, len, kv);
                if gid == 0 || len == 1 {
                    // Uniform weights and the signed fixed-point V grid are exact.
                    assert_eq!(actual.map(f32::to_bits), reference.map(f32::to_bits));
                }
                for (d, (x, y)) in actual.into_iter().zip(reference).enumerate() {
                    let error = (x - y).abs();
                    // BF16 unit roundoff is 1/256 and the fixture has |V| <= 1.
                    assert!(error < 0.004, "len={len} head={head} d={d} error={error}");
                    max_error = max_error.max(error);
                }
            }
        }
    }
    eprintln!("MMA prefill vs FP32 attention: max absolute error {max_error:e}");
}

#[test]
fn prefill_gate_accepts_bf16_probability_roundup() {
    let mut q = [0.; 256];
    q[0] = 1.;
    let mut cache = [[[0.; 256], [65536.; 256]]; 4];
    cache[2][0][0] = -2.;
    // exp(-2/16) rounds up to 0.8828125 in PV, but not in the denominator.
    let (out, _) = mma_attention(&q, &cache, &[0], 2, 0);
    let y = out[0];
    assert!(y > 65536.);
    let range = &super::gate(true).spec.params[0]["value_range"];
    assert!(range["min"].as_f64().unwrap() <= -f64::from(y));
    assert!(range["max"].as_f64().unwrap() >= f64::from(y));
}

#[test]
fn mma_prefill_recovers_each_dominant_key_across_tile_boundaries() {
    let pages = [5, 1, 4, 0, 7, 2, 8, 3, 6];
    let mut cache = vec![[[0.; 256]; 2]; 2 * 36];
    let len = 33;
    let id = |rank: usize| 2 * (4 * pages[rank / 4] + rank % 4) + 1;
    let channel = |rank: usize| (33 * rank) % 256;
    for rank in 0..len {
        cache[id(rank)][0][channel(rank)] = 1.;
        cache[id(rank)][1] = vector(rank as u32);
    }
    for winner in 0..len {
        // The selected score is 256 and every other score is zero, so
        // exp(-256) rounds to zero and the exact output is the selected V.
        let mut q = [0.; 256];
        q[channel(winner)] = 4096.;
        let (y, _) = mma_attention(&q, &cache, &pages, len, 1);
        assert_eq!(y, cache[id(winner)][1], "winner={winner}");
    }
}

#[test]
fn kv_scatter_only_allows_repeated_padding_beyond_the_last_real_row() {
    let spec = super::kv_scatter().spec;
    let null_row = 660 * 262_143 + 64;
    let rows = spec.params.iter().find(|p| p["name"] == "rows").unwrap();
    assert_eq!(rows["value_range"]["max"], f64::from(null_row));
    assert_eq!(
        rows["elem_invariant"],
        serde_json::json!({"kind":"unique_except", "value":null_row})
    );
    let scatter = spec.math.iter().find(|op| op["op"] == "scatter").unwrap();
    assert_eq!(scatter["null_index"], null_row);
}
