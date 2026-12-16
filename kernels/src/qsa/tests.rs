use std::f32::consts::{LN_2, LOG2_E};

type Head = [f32; 256];
type Kv = [Head; 2];

// Signed BF16 grid: even a sum of 256 products fits exactly in FP32.
// This isolates staging errors from reassociation of the warp dot.
fn vector(mut seed: u32) -> Head {
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 >> 24) as f32 / 128.
    })
}

fn staged_rows(cache: &[Kv], pages: &[usize], len: usize, head: usize) -> Vec<Kv> {
    let mut rows = Vec::with_capacity(len);
    let mut tile = [[0u32; 128]; 8];
    for j in (0..len).step_by(4) {
        for (warp, stripe) in tile.iter_mut().enumerate() {
            let rank = (j + warp % 4).min(len - 1);
            let id = 4 * pages[j / 4] + rank % 4;
            let src = &cache[2 * id + head][warp / 4];
            for (lane, chunk) in src.as_chunks::<8>().0.iter().enumerate() {
                for (word, pair) in chunk.as_chunks::<2>().0.iter().enumerate() {
                    stripe[32 * word + lane] =
                        (pair[0].to_bits() >> 16) | (pair[1].to_bits() & 0xffff0000);
                }
            }
        }
        for pos in 0..4.min(len - j) {
            rows.push(std::array::from_fn(|plane| {
                std::array::from_fn(|d| {
                    let word = tile[4 * plane + pos][32 * ((d % 8) / 2) + d / 8];
                    f32::from_bits((word >> (16 * (d % 2))) << 16)
                })
            }));
        }
    }
    rows
}

fn attention(q: &Head, rows: &[Kv], packed: bool) -> (Head, f32) {
    let (mut m, mut l) = (-1e30_f32, 0_f32);
    let mut out = [0_f32; 256];
    for [k, v] in rows {
        let mut partials = [0_f32; 32];
        for (lane, dot) in partials.iter_mut().enumerate() {
            for i in 0..8 {
                let d = if packed { 8 * lane + i } else { 32 * i + lane };
                *dot = q[d].mul_add(k[d], *dot);
            }
        }
        for delta in [16, 8, 4, 2, 1] {
            for i in 0..delta {
                partials[i] += partials[i + delta];
            }
        }
        let score = partials[0] * (LOG2_E / 16.);
        let next = m.max(score);
        let alpha = (m - next).exp2();
        let p = (score - next).exp2();
        l = l.mul_add(alpha, p);
        for (a, &x) in out.iter_mut().zip(v) {
            *a = a.mul_add(alpha, p * x);
        }
        m = next;
    }
    (out.map(|x| x / l), (m + l.log2()) * LN_2)
}

#[test]
fn staged_attention_matches_scalar_outputs_and_split_lse() {
    let cache: Vec<Kv> = (0..521 * 4 * 2)
        .map(|i| [vector(2 * i), vector(2 * i + 1)])
        .collect();
    for len in [1usize, 5, 512, 2051] {
        let pages: Vec<_> = (0..len.div_ceil(4)).map(|i| (67 * i + 91) % 521).collect();
        for kv in 0..2 {
            let scalar: Vec<_> = (0..len)
                .map(|j| cache[(pages[j / 4] * 4 + j % 4) * 2 + kv])
                .collect();
            let check = |expected: &[Kv], table: &[usize]| {
                let staged = staged_rows(&cache, table, expected.len(), kv);
                for warp in 0..8 {
                    let head = kv * 8 + warp;
                    let q = vector(10000 + head as u32);
                    let (out, lse) = attention(&q, expected, false);
                    let (actual, log_sum) = attention(&q, &staged, true);
                    assert_eq!(
                        actual.map(f32::to_bits),
                        out.map(f32::to_bits),
                        "len={len} head={head}"
                    );
                    assert_eq!(log_sum.to_bits(), lse.to_bits(), "len={len} head={head}");
                }
            };
            check(&scalar, &pages);
            for split in 0..16 {
                let table: Vec<_> = pages.iter().copied().skip(split).step_by(16).collect();
                if table.is_empty() {
                    // Empty splits still run one valid row, masked by the reducer.
                    check(&scalar[..1], &pages[..1]);
                } else {
                    let rows: Vec<_> = scalar
                        .chunks(4)
                        .skip(split)
                        .step_by(16)
                        .flatten()
                        .copied()
                        .collect();
                    assert!(table.len() <= 33 && rows.len() <= 132);
                    check(&rows, &table);
                }
            }
        }
    }
}

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

// Model the four lanes of one head. Scores and the denominator use FP32;
// only the probabilities fed to the value contraction are rounded to BF16.
fn mma_prefill(q: &Head, cache: &[Kv], pages: &[usize], len: usize, kv: usize) -> Head {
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
    out.map(|x| x / l)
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
                let (reference, _) = attention(&q, &rows, false);
                let actual = mma_prefill(&q, &cache, &pages, len, kv);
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
    let y = mma_prefill(&q, &cache, &[0], 2, 0)[0];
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
        let y = mma_prefill(&q, &cache, &pages, len, 1);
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
