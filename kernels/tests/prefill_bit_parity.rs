#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde_json::Value;
use std::{collections::BTreeMap, fs};
use verikernel_sim::hw_numerics::{bf16_to_f32, f32_to_bf16_rn};
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid};

type Buffers = BTreeMap<String, Vec<u8>>;

fn run(dir: &str, op: &str, cfg: &mut SimConfig) -> Buffers {
    let symbol = format!("vk_{op}");
    let read = |ext: &str| fs::read_to_string(format!("{dir}/{symbol}.{ext}")).unwrap();
    let launch: Value = serde_json::from_str(&read("launch.json")).unwrap();
    let dim = |key: &str| cfg.scalars[key] as u32;
    cfg.grid = std::array::from_fn(|i| match launch["grid"][i].as_str().unwrap() {
        "tokens" => dim("tokens"),
        "cdiv(tokens, 64)" => dim("tokens").div_ceil(64),
        "cdiv(max_groups, 8)" => dim("max_groups").div_ceil(8),
        "cdiv(max_groups, 16)" => dim("max_groups").div_ceil(16),
        x => x.parse().unwrap(),
    });
    cfg.block = serde_json::from_value(launch["block"].clone()).unwrap();
    cfg.smem_bytes = launch["static_smem_bytes"].as_u64().unwrap() as usize;
    simulate_grid(&parse_ptx(&read("ptx")).unwrap(), &symbol, cfg)
        .unwrap_or_else(|e| panic!("{dir}/{symbol}: {e:?}"))
        .buffers
}

fn compare(op: &str, cfg: &mut SimConfig, outputs: &[(&str, usize, usize)]) -> [Buffers; 2] {
    let results = [("target/baseline", 0xff), ("out_sm_120a", 0xa5)].map(|(dir, poison)| {
        for &(name, count, width) in outputs {
            cfg.buffers.insert(name.into(), vec![poison; count * width]);
        }
        let mut result = run(dir, op, cfg);
        result.retain(|name, _| outputs.iter().any(|&(out, _, _)| name == out));
        result
    });
    for &(name, count, width) in outputs {
        let [a, b] = results.each_ref().map(|r| &r[name]);
        assert_eq!(a.len(), count * width);
        assert_eq!(b.len(), a.len());
        let mismatches = a
            .chunks_exact(width)
            .zip(b.chunks_exact(width))
            .filter(|(x, y)| x != y)
            .count();
        eprintln!("{op}.{name}: {mismatches}/{count} bit mismatches");
        assert_eq!(mismatches, 0, "{op}.{name}");
    }
    results
}

fn words(ids: impl IntoIterator<Item = usize>) -> Vec<u8> {
    ids.into_iter()
        .flat_map(|i| (i as u32).to_le_bytes())
        .collect()
}

struct Samples(u32);

impl Samples {
    fn value(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 as i32 as f32) * 2f32.powi(-27 - ((self.0 >> 12) & 15) as i32)
    }
    fn bf16(&mut self, n: usize) -> Vec<u8> {
        (0..n)
            .flat_map(|_| f32_to_bf16_rn(self.value()).to_le_bytes())
            .collect()
    }
}

// Mirror the standalone mixer's split exponent. The biased, downward-rounded
// FMA in PTX extracts the integer part of 252 * shifted exactly this way.
fn sigmoid(x: f32) -> f32 {
    let shifted = x.mul_add(f32::from_bits(0xbbbb989d), 0.5).clamp(0., 1.);
    let n = (252. * f64::from(shifted)).floor() as i32 - 126;
    let hi = x.mul_add(f32::from_bits(0xbfb8aa3b), -(n as f32));
    let rem = x.mul_add(f32::from_bits(0xb2a57060), hi);
    rem.exp2().mul_add(2_f32.powi(n), 1.).recip()
}

#[test]
fn fused_hc_up_mix_prefill_matches_bf16_rounded_projection_on_full_grids() {
    // Small dyadic inputs make the K=256 FP32 sums exact in any order,
    // while still straddling BF16 midpoints at the projection boundary.
    let sample = |mut seed: u32, count, divisor| -> Vec<f32> {
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                ((seed >> 27) as f32 - 16.) / divisor
            })
            .collect()
    };
    let pack = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|&x| f32_to_bf16_rn(x).to_le_bytes())
            .collect()
    };
    let weights = sample(2317, 8192 * 256, 128.);
    for tokens in [1_usize, 64, 65] {
        let low_rank = sample(1087, tokens * 256, 128.);
        let norm = sample(7263, tokens * 8192, 16.);
        let mut cfg = SimConfig::default();
        cfg.scalars.insert("tokens".into(), tokens as u64);
        cfg.buffers = BTreeMap::from([
            ("low_rank".into(), pack(&low_rank)),
            ("w_up".into(), pack(&weights)),
            ("norm".into(), pack(&norm)),
            ("x".into(), vec![0xff; tokens * 2048 * 2]),
        ]);
        let result = run("out_sm_120a", "fused_hc_up_mix_prefill", &mut cfg);
        let mut mismatches = 0;
        let mut sensitive = 0;
        for (i, bits) in result["x"].as_chunks::<2>().0.iter().enumerate() {
            let (row, col) = (i / 2048, i % 2048);
            let mut sum = 0.;
            let mut unrounded = 0.;
            for stream in 0..4 {
                let j = stream * 2048 + col;
                let mut dot = 0.;
                for k in 0..256 {
                    dot = low_rank[row * 256 + k].mul_add(weights[j * 256 + k], dot);
                }
                let v = norm[row * 8192 + j];
                let up = bf16_to_f32(f32_to_bf16_rn(dot));
                sum = sigmoid(up).mul_add(v, sum);
                unrounded = sigmoid(dot).mul_add(v, unrounded);
            }
            let expected = f32_to_bf16_rn(sum * 0.25);
            mismatches += usize::from(u16::from_le_bytes(*bits) != expected);
            sensitive += usize::from(f32_to_bf16_rn(unrounded * 0.25) != expected);
        }
        assert_eq!(result["x"].len(), tokens * 2048 * 2);
        eprintln!(
            "T={tokens}: {mismatches}/{} bit mismatches; {sensitive} without rounding",
            tokens * 2048
        );
        assert!(sensitive > 0);
        assert_eq!(mismatches, 0);
    }
}

#[test]
#[ignore = "requires 55f9a18 PTX and launches in target/baseline"]
fn gdn_prefill_matches_prior_ptx() {
    const T: usize = 128;
    let mut rng = Samples(0x1367_4fa2);
    let mut cfg = SimConfig::default();
    cfg.scalars.insert("tokens".into(), T as u64);
    cfg.scalars.insert("hist_cap".into(), 7);
    cfg.buffers = BTreeMap::from([
        ("projected".into(), rng.bf16(T * 12352)),
        ("previous".into(), rng.bf16(7 * 8192)),
        ("weight".into(), rng.bf16(8192 * 4)),
        ("taps".into(), words((0..T * 4).map(|i| (i * 37) % (T + 9)))),
    ]);
    compare(
        "gdn_conv_prefill_direct",
        &mut cfg,
        &[("conv", T * 8192, 4)],
    );
    cfg.scalars.remove("hist_cap");
    cfg.buffers = BTreeMap::from([
        (
            "conv".into(),
            (0..T * 8192)
                .flat_map(|_| rng.value().to_le_bytes())
                .collect(),
        ),
        (
            "active".into(),
            (0..T)
                .flat_map(|t| f32::from(t % 13 != 0).to_le_bytes())
                .collect(),
        ),
    ]);
    compare(
        "fused_gdn_silu_qk_norm_prefill",
        &mut cfg,
        &[("qkv", T * 8192, 2), ("qk", T * 4096, 4)],
    );
    let rows = (0..T).map(|t| (t * 113 + 63) % (3 * 64));
    cfg.buffers = BTreeMap::from([
        ("o_chunk".into(), rng.bf16(3 * 64 * 4096)),
        ("projected".into(), rng.bf16(T * 12352)),
        ("source_rows".into(), words(rows)),
        ("weight".into(), rng.bf16(128)),
    ]);
    compare("gdn_wy_gather_out", &mut cfg, &[("y", T * 4096, 2)]);
}

#[test]
#[ignore = "requires 55f9a18 PTX and launches in target/baseline"]
fn qsa_index_score_fast_matches_prior_ptx_and_top_512() {
    let mut rng = Samples(0x35ba_c431);
    let positions = [0, 15, 127, 2047, 2051, 3000, 4095, 4095];
    let t = positions.len();
    for width in [513, 1024] {
        let mut cfg = SimConfig::default();
        cfg.scalars.insert("tokens".into(), t as u64);
        cfg.scalars.insert("max_groups".into(), width as u64);
        cfg.scalars.insert("kv_pages_m1".into(), 1);
        cfg.scalars.insert("seq_slots".into(), 2);
        cfg.buffers = BTreeMap::from([
            ("iq".into(), rng.bf16(t * 512)),
            ("positions".into(), words(positions)),
            ("token_seq_indices".into(), words([0, 1, 0, 1, 0, 1, 0, 2])),
            (
                "i_rows".into(),
                words((0..width * 2).map(|i| i * 31 % 2679)),
            ),
            ("plane".into(), rng.bf16(2648 * 128)),
            (
                "ranks".into(),
                words((0..width).map(|i| if width == 513 { (i + 7) % width } else { i })),
            ),
        ]);
        let scores = compare(
            "qsa_index_score_fast",
            &mut cfg,
            &[("scores", t * width, 4)],
        );
        if width == 1024 {
            cfg.scalars.remove("kv_pages_m1");
            cfg.scalars.remove("seq_slots");
            let [old, new] = scores.map(|mut data| {
                data.insert("positions".into(), words(positions));
                data.insert("ranks".into(), words(0..512));
                data.insert("groups".into(), vec![0xff; t * 512 * 4]);
                cfg.buffers = data;
                run("out_sm_120a", "qsa_topk_select_1024", &mut cfg)
                    .remove("groups")
                    .unwrap()
            });
            assert_eq!(old, new);
            assert!(
                new.as_chunks::<4>()
                    .0
                    .iter()
                    .all(|b| u32::from_le_bytes(*b) < 1024)
            );
            eprintln!("qsa_topk_select_1024: 0/{} index mismatches", t * 512);
        }
    }
}
