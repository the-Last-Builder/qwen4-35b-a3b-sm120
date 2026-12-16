#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde_json::Value;
use std::{collections::BTreeMap, fs};
use verikernel::hw_numerics::f32_to_bf16_rn;
use verikernel::ptx::parse_ptx;
use verikernel::sim::{SimConfig, simulate_grid};

const C: usize = 64;
const D: usize = 128;
const HEADS: usize = 32;
const STRIDE: usize = 7880;
const MATRIX_BYTES: usize = HEADS * D * D * 4;
type Buffers = BTreeMap<String, Vec<u8>>;

// Resolve the deployed launch and output extents rather than duplicating grids
// or substituting a CPU implementation for any intermediate kernel.
fn run(op: &str, dims: &[(&str, usize)], data: &mut Buffers) {
    let symbol = format!("vk_gdn_{op}");
    let read = |ext: &str| fs::read_to_string(format!("out_sm_120a/{symbol}.{ext}")).unwrap();
    let binding: Value = serde_json::from_str(&read("launch.json")).unwrap();
    let spec: Value = serde_json::from_str(&read("spec.json")).unwrap();
    let dim = |name: &str| dims.iter().find(|&&(n, _)| n == name).unwrap().1;
    let extent = |expr: &Value| {
        expr.as_str()
            .unwrap()
            .split('*')
            .map(|s| s.parse().unwrap_or_else(|_| dim(s)))
            .product::<usize>()
    };
    let mut config = SimConfig {
        grid: std::array::from_fn(|i| extent(&binding["grid"][i]) as u32),
        block: serde_json::from_value(binding["block"].clone()).unwrap(),
        smem_bytes: binding["static_smem_bytes"].as_u64().unwrap() as usize,
        ..Default::default()
    };
    for param in spec["params"].as_array().unwrap() {
        let name = param["name"].as_str().unwrap();
        if param["kind"] == "scalar" {
            config.scalars.insert(name.into(), dim(name) as u64);
            continue;
        }
        let bytes = if param["access"] == "out" {
            let n: usize = param["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(extent)
                .product();
            let width = if param["dtype"] == "bf16" { 2 } else { 4 };
            vec![0xff; n * width]
        } else {
            data.remove(name)
                .unwrap_or_else(|| panic!("{symbol}: missing {name}"))
        };
        config.buffers.insert(name.into(), bytes);
    }
    let result = simulate_grid(&parse_ptx(&read("ptx")).unwrap(), &symbol, &config)
        .unwrap_or_else(|err| panic!("{symbol}: {err:?}"));
    data.extend(result.buffers);
}

fn words(values: impl IntoIterator<Item = usize>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| (v as u32).to_le_bytes())
        .collect()
}

fn bf16(bytes: &[u8], i: usize) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]])) << 16)
}

fn floats(values: Vec<f32>) -> Vec<u8> {
    values.into_iter().flat_map(f32::to_le_bytes).collect()
}

fn inverse(data: &mut Buffers, chunks: usize) {
    let dims = [("chunks", chunks)];
    for n in [1, 2, 4, 8, 16] {
        let mut indices = vec![];
        for base in (0..C).step_by(2 * n) {
            for i in 0..n {
                for j in 0..n {
                    indices.push((base + n + i) * C + base + j);
                }
            }
        }
        data.insert("indices".into(), words(indices));
        if n == 16 {
            run("wy_tril_inv32_product", &dims, data);
        }
        run(&format!("wy_tril_inv{}", 2 * n), &dims, data);
        let diag = data.remove("inverse").unwrap();
        data.insert("diag".into(), diag);
    }
    run("wy_inverse_product", &dims, data);
    run("wy_inverse", &dims, data);
}

// Decay, project the key, apply one rank-one update and only then read
// with the scaled query. No triangular solve or BF16 intermediates here.
fn sequential(state: &mut [[f64; D]], qk: &[f32], v: &[u8], g: f32, beta: f32) -> [f64; D] {
    let decay = f64::from(g).exp();
    let mut projection = [0.; D];
    for (i, row) in state.iter_mut().enumerate() {
        let key = f64::from(qk[16 * D + i]);
        for (x, p) in row.iter_mut().zip(&mut projection) {
            *x *= decay;
            *p += key * *x;
        }
    }
    let delta: [f64; D] =
        std::array::from_fn(|j| f64::from(beta) * (f64::from(bf16(v, j)) - projection[j]));
    let mut out = [0.; D];
    for (i, row) in state.iter_mut().enumerate() {
        let key = f64::from(qk[16 * D + i]);
        let query = f64::from(qk[i]) / (D as f64).sqrt();
        for j in 0..D {
            row[j] += key * delta[j];
            out[j] += query * row[j];
        }
    }
    out
}

// Match the two-level reduction from the actual BF16 attention boundary.
fn gather_scale(row: &[f32; D]) -> f32 {
    let mut partials = [0.; 4];
    for (warp, lanes) in row.as_chunks::<32>().0.iter().enumerate() {
        let mut sum = lanes.map(|x| x * x);
        for width in [16, 8, 4, 2, 1] {
            for i in 0..width {
                sum[i] += sum[i + width];
            }
        }
        partials[warp] = sum[0];
    }
    let [a, b, c, d] = partials;
    ((a + b) + (c + d)).mul_add(1. / 128., 1e-6).sqrt().recip()
}

fn check(lengths: &[usize]) {
    let seqs = lengths.len();
    let tokens: usize = lengths.iter().sum();
    let mut starts = vec![];
    let mut counts = vec![];
    let mut chunk_rows = vec![];
    let mut source_rows = vec![];
    let mut sources = vec![];
    let mut destinations = vec![];
    let mut state = vec![0u8; seqs * STRIDE * 8192 + MATRIX_BYTES];
    let mut seed = 0x41de1234u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed >> 8) as f32 / 8388608. - 1.
    };
    for (s, &len) in lengths.iter().enumerate() {
        let count = len.div_ceil(C);
        starts.push(chunk_rows.len() / C);
        counts.push(count);
        source_rows.extend(chunk_rows.len()..chunk_rows.len() + len);
        chunk_rows.extend(source_rows.len() - len..source_rows.len());
        chunk_rows.resize(chunk_rows.len().next_multiple_of(C), tokens);
        // Reversed physical slots, and a fresh middle sequence with stale data.
        let base = (seqs - s) * STRIDE;
        destinations.extend(base..base + 256);
        sources.extend((base..base + 256).map(|id| if s == 1 { 0 } else { id }));
        for x in state[base * 8192..][..MATRIX_BYTES].as_chunks_mut::<4>().0 {
            x.copy_from_slice(&(sample() * 0.1).to_le_bytes());
        }
    }
    let chunks = chunk_rows.len() / C;
    let mut qk = vec![0f32; (tokens + 1) * 32 * D];
    let mut qkv = vec![0; (tokens + 1) * 64 * D * 2];
    let mut g = vec![0.; (tokens + 1) * HEADS];
    let mut beta = g.clone();
    for t in 0..tokens {
        for h in 0..HEADS {
            let row = (t * HEADS + h) * D;
            let vector = &mut qk[row..row + D];
            for x in &mut *vector {
                *x = sample();
            }
            let norm = (vector.iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
            for x in vector {
                *x /= norm;
            }
            let off = ((t * 64 + 32 + h) * D) * 2;
            for x in qkv[off..off + 2 * D].as_chunks_mut::<2>().0 {
                x.copy_from_slice(&f32_to_bf16_rn(sample() * 0.6).to_le_bytes());
            }
            g[t * HEADS + h] = -0.4f32.exp() * (sample() * 3. - 3.).exp().ln_1p();
            beta[t * HEADS + h] = 1. / (1. + (-sample() * 4.).exp());
        }
    }
    let mut data = Buffers::from([
        ("state".into(), state),
        ("sources".into(), words(sources)),
        ("destinations".into(), words(destinations)),
        ("g".into(), floats(g.clone())),
        ("beta".into(), floats(beta.clone())),
        ("chunk_rows".into(), words(chunk_rows)),
        ("source_rows".into(), words(source_rows.iter().copied())),
        ("starts".into(), words(starts)),
        ("counts".into(), words(counts)),
        ("sentinel".into(), words([tokens])),
        ("ranks".into(), words(0..C)),
        (
            "tril".into(),
            floats((0..C * C).map(|i| f32::from(i / C >= i % C)).collect()),
        ),
        ("qk".into(), floats(qk.clone())),
        ("qkv".into(), qkv),
        ("projected".into(), vec![0; tokens * 12352 * 2]),
        ("weight".into(), f32_to_bf16_rn(1.).to_le_bytes().repeat(D)),
    ]);
    let transfers = [("chunks", seqs * 256), ("seq_slots_m1", seqs)];
    let dims = [
        ("chunks", chunks),
        ("seqs", seqs),
        ("max_rows", 8192),
        ("tokens", tokens),
    ];
    run("matrix_load", &transfers, &mut data);
    let physical = data.remove("state").unwrap();
    run("wy_prefix", &dims, &mut data);
    run("wy_pack_chunk_fast", &dims, &mut data);
    run("wy_gram_mma", &dims, &mut data);
    inverse(&mut data, chunks);
    run("wy_transform_mma", &dims, &mut data);
    for (from, to) in [
        ("q_chunk", "q"),
        ("a_qk", "a"),
        ("k_scaled_t", "kt"),
        ("prefix", "p"),
        ("chunk_decay", "decay"),
        ("matrix", "state"),
    ] {
        let bytes = data.remove(from).unwrap();
        data.insert(to.into(), bytes);
    }
    run("wy_chunked_mma", &dims, &mut data);
    let out = data.remove("out").unwrap();
    data.insert("o_chunk".into(), out);
    run("wy_gather_out", &dims, &mut data);
    let matrix = data.insert("state".into(), physical).unwrap();
    data.insert("matrix".into(), matrix);
    let mut initial = vec![];
    for s in 0..seqs {
        let off = (seqs - s) * STRIDE * 8192;
        initial.push(data["state"][off..off + MATRIX_BYTES].to_vec());
    }
    run("matrix_commit", &transfers, &mut data);
    let (mut output_error, mut state_error) = (0f64, 0f64);
    let mut start = 0;
    for (s, &len) in lengths.iter().enumerate() {
        let off = (seqs - s) * STRIDE * 8192;
        let committed = &data["state"][off..off + MATRIX_BYTES];
        assert_eq!(
            committed,
            &data["matrix"][s * MATRIX_BYTES..(s + 1) * MATRIX_BYTES]
        );
        let read = |buf: &[u8], i: usize| {
            f64::from(f32::from_le_bytes(
                buf[i * 4..i * 4 + 4].try_into().unwrap(),
            ))
        };
        for h in 0..HEADS {
            let mut reference: Vec<[f64; D]> = (0..D)
                .map(|i| {
                    std::array::from_fn(|j| {
                        if s == 1 {
                            0.
                        } else {
                            read(&initial[s], (h * D + i) * D + j)
                        }
                    })
                })
                .collect();
            for t in start..start + len {
                let idx = t * HEADS + h;
                let expected = sequential(
                    &mut reference,
                    &qk[(t * 32 + h / 2) * D..],
                    &data["qkv"][(t * 64 + 32 + h) * D * 2..],
                    g[idx],
                    beta[idx],
                );
                let row = source_rows[t];
                let offset = ((row / C * HEADS + h) * C + row % C) * D;
                let actual = std::array::from_fn(|j| bf16(&data["o_chunk"], offset + j));
                let scale = gather_scale(&actual);
                for j in 0..D {
                    assert!(actual[j].is_finite());
                    output_error = output_error.max((f64::from(actual[j]) - expected[j]).abs());
                    let gathered = bf16(&data["y"], idx * D + j);
                    let expected_bits = f32_to_bf16_rn(actual[j] * scale * 0.5);
                    let actual_bits = f32_to_bf16_rn(gathered);
                    assert!(
                        expected_bits.abs_diff(actual_bits) <= 1,
                        "gather t={t} h={h} j={j}: expected {expected_bits}, got {actual_bits}"
                    );
                }
            }
            for (i, &expected) in reference.iter().flatten().enumerate() {
                let actual = read(committed, h * D * D + i);
                assert!(actual.is_finite());
                state_error = state_error.max((actual - expected).abs());
            }
        }
        start += len;
    }
    println!("PTX vs FP64 lengths={lengths:?} output={output_error:.9e} state={state_error:.9e}");
    assert!(output_error <= 2e-4 && state_error <= 2.5e-3);
}

#[test]
fn four_chunks_match_sequential_fp64() {
    check(&[256]);
}

#[test]
fn ragged_sequences_match_sequential_fp64() {
    check(&[141, 21, 87]);
}
