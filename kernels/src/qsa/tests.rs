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
