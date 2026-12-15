//! Host simulation of the paged attention, split packing and gated LSE merge.
use super::{
    ModelPackage, Qwen4Config, RuntimeOptions, StepBatch, StepInputs, decode_len, package, state,
    word,
};
use std::collections::BTreeMap;
use std::f32::consts::{LN_2, LOG2_E};
use std::sync::Arc;

type Head = [f32; 256];

fn bf16(x: f32) -> f32 {
    let bits = x.to_bits();
    f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
}

// Every generated value is exactly representable in BF16.
fn vector(mut seed: u32) -> Head {
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 >> 24) as f32 / 128.
    })
}

// Products of the fixed-point inputs above have at most 22 significant
// bits even after summing 256 terms, so a flat dot is a bit-exact oracle.
fn flat_dot(query: &Head, k: &Head) -> f32 {
    query.iter().zip(k).map(|(q, x)| q * x).sum()
}

fn warp_dot(query: &Head, k: &Head) -> f32 {
    let mut lanes = [0_f32; 32];
    for d in 0..256 {
        lanes[d % 32] = query[d].mul_add(k[d], lanes[d % 32]);
    }
    for delta in [16, 8, 4, 2, 1] {
        for lane in 0..delta {
            lanes[lane] += lanes[lane + delta];
        }
    }
    lanes[0]
}

fn attention(
    query: &Head,
    kv_head: usize,
    keys: &[u32],
    dot: fn(&Head, &Head) -> f32,
) -> (Head, f32) {
    let (mut m, mut l) = (-1e30_f32, 0_f32);
    let mut o = [0_f32; 256];
    for &row in keys {
        let seed = row * 4 + 2 * kv_head as u32;
        let k = vector(seed);
        let v = vector(seed + 1);
        let score = dot(query, &k) * (LOG2_E / 16.);
        let next = m.max(score);
        let alpha = (m - next).exp2();
        let p = (score - next).exp2();
        l = l.mul_add(alpha, p);
        for (a, x) in o.iter_mut().zip(v) {
            *a = a.mul_add(alpha, p * x);
        }
        m = next;
    }
    (o.map(|x| x / l), (m + l.log2()) * LN_2)
}

fn merge(parts: &[(Head, f32, bool)]) -> Head {
    let maximum = parts
        .iter()
        .filter(|p| p.2)
        .map(|p| p.1)
        .fold(-1e20, f32::max);
    let mut sum = [0_f32; 256];
    let mut mass = 0.;
    for (v, lse, active) in parts {
        let w = if *active {
            ((lse - maximum) * LOG2_E).exp2()
        } else {
            0.
        };
        for (a, &x) in sum.iter_mut().zip(v) {
            *a = x.mul_add(w, *a);
        }
        mass += w;
    }
    assert!(mass >= 1.);
    sum.map(|x| x / mass)
}

#[test]
fn qsa_split_attention_matches_paged_bf16_gate() {
    let pkg = package(Qwen4Config::weightless(RuntimeOptions {
        max_model_len: 4096,
        ..Default::default()
    }));
    // The last sequence drops one complete group, then appends a three-key tail.
    let batch = StepBatch {
        tokens: vec![42; 4],
        positions: vec![0, 4, 511, 2054],
        token_seq_indices: vec![0, 1, 2, 3],
        seq_lens: vec![1, 5, 512, 2055],
        query_lens: vec![1; 4],
        page_tables: BTreeMap::from([(state::KV.into(), (0..512).rev().collect())]),
        slot_ids: BTreeMap::from([(state::SEQUENCE.into(), vec![1, 2, 3, 4])]),
        seq_custom_inputs: (0..4)
            .map(|_| Arc::new(BTreeMap::from([("ple_prev_ids".into(), vec![0; 8])])))
            .collect(),
        ..Default::default()
    };
    let mut inputs = StepInputs::default();
    assert_eq!(pkg.plan_step(&batch, &mut inputs).program_name, "decode");
    for (t, len) in [1, 5, 512, 2051].into_iter().enumerate() {
        assert_eq!(decode_len(&inputs, t) as usize, len);
        let key = |rank: usize, lane: usize| {
            let group = if rank == word(&inputs, "counts", t) as usize {
                word(&inputs, "tails", t)
            } else {
                let id = if t == 3 { 512 - rank } else { rank };
                word(
                    &inputs,
                    "group_rows",
                    t * inputs.vars["group_stride"] as usize + id,
                )
            };
            group * 4 + lane as u32
        };
        let mut reference: Vec<_> = (0..len).map(|j| key(j / 4, j % 4)).collect();
        let mut rows = vec![];
        let mut seen = vec![];
        for split in t * 16..(t + 1) * 16 {
            let n = word(&inputs, "split_kv_lens", split) as usize;
            let active = word(&inputs, "split_active", split) != 0;
            assert!((1..=132).contains(&n));
            let keys: Vec<_> = (0..n)
                .map(|j| {
                    let rank = word(&inputs, "split_indices", split * 33 + j / 4);
                    key(rank as usize, j % 4)
                })
                .collect();
            if active {
                seen.extend_from_slice(&keys);
            } else {
                assert_eq!(keys, [reference[0]]);
            }
            rows.push((keys, active));
        }
        let mut max_error = 0_f32;
        let mut different = 0;
        for kv in 0..2 {
            for warp in 0..8 {
                let head = kv * 8 + warp;
                let query = vector(head as u32 + 981);
                let gate = vector(head as u32 + 1773);
                let (baseline, _) = attention(&query, head / 8, &reference, flat_dot);
                let (grouped, _) = attention(&query, kv, &reference, warp_dot);
                assert_eq!(grouped.map(f32::to_bits), baseline.map(f32::to_bits));
                let parts: Vec<_> = rows
                    .iter()
                    .map(|(keys, active)| {
                        let (o, lse) = attention(&query, kv, keys, warp_dot);
                        (o, lse, *active)
                    })
                    .collect();
                let merged = merge(&parts);
                for d in 0..256 {
                    let error = (merged[d] - baseline[d]).abs();
                    assert!(error <= 1e-6, "len={len} head={head} d={d} error={error}");
                    max_error = max_error.max(error);
                    let g = (1. + (-gate[d]).exp()).recip();
                    let expected = bf16(bf16(baseline[d]) * g);
                    let actual = bf16(bf16(merged[d]) * g);
                    if expected.to_bits() != actual.to_bits() {
                        different += 1;
                        // A changed FP32 association can cross an intermediate BF16 midpoint.
                        assert!(
                            expected.to_bits().abs_diff(actual.to_bits()) <= (2 << 16),
                            "{expected} vs {actual}"
                        );
                    }
                }
            }
        }
        if len == 1 {
            assert_eq!(different, 0);
        }
        eprintln!("kv_len={len}: max FP32 error {max_error:e}, BF16 mismatches {different}/4096");
        reference.sort_unstable();
        seen.sort_unstable();
        assert_eq!(seen, reference);
    }
}
