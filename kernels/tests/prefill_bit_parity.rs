#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

use serde_json::Value;
use std::{collections::BTreeMap, fs};
use verikernel_sim::hw_numerics::f32_to_bf16_rn;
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
