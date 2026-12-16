#![forbid(unsafe_code)]
#![deny(clippy::disallowed_types, clippy::disallowed_methods)]

mod common;
use common::{Buffers, run, words};
use verikernel_sim::hw_numerics::{
    bf16_to_f32, e4m3_to_f32, f32_to_bf16_rn, f32_to_e4m3_rn_satfinite,
};

const TOKENS: usize = 66;
const TILES: usize = 274;
const LIVE: usize = 48;
const WIDTH: usize = 2048;
const HIDDEN: usize = 512;

fn integers(data: &[u8]) -> impl Iterator<Item = usize> + '_ {
    data.as_chunks::<4>()
        .0
        .iter()
        .map(|&v| u32::from_le_bytes(v) as usize)
}

fn rename(data: &mut Buffers, from: &str, to: &str) {
    let bytes = data.remove(from).unwrap();
    data.insert(to.into(), bytes);
}

// Exactly 1..=32 occurrences per live expert, with 224 empty experts and
// 14 sentinel tokens in the final chunk. Interleave so no token repeats an ID.
fn routes() -> Vec<usize> {
    let mut ids = vec![0; TOKENS * 8];
    let mut i = 0;
    for expert in 0..32 {
        for _ in 0..=expert {
            ids[i % TOKENS * 8 + i / TOKENS] = expert;
            i += 1;
        }
    }
    assert_eq!(i, ids.len());
    ids
}

fn group(ids: &[usize]) -> Buffers {
    let mut data = Buffers::from([
        ("experts".into(), words(ids.iter().copied())),
        ("expert_ids".into(), words(0..256)),
        ("slot_ids".into(), words(0..128)),
        ("row_ids".into(), words(0..16)),
        ("tile_ids".into(), words(0..TILES)),
        ("column_ids".into(), words(0..WIDTH)),
        (
            "ceil_tiles".into(),
            (0usize..=65536)
                .flat_map(|n| (n.div_ceil(16) as f32).to_le_bytes())
                .collect(),
        ),
    ]);
    let dims = [
        ("tokens", TOKENS),
        ("chunks", TOKENS.div_ceil(16)),
        ("groups", 1),
        ("tiles", TILES),
        ("padded_rows", TILES * 16),
    ];
    run("moe_pad_experts_16", &dims, &mut data);
    rename(&mut data, "experts_pad", "experts");
    run("moe_group_histogram", &dims, &mut data);
    run("moe_group_prefix", &dims, &mut data);
    rename(&mut data, "local", "prefix");
    for op in [
        "counts",
        "sizes",
        "offsets_m16",
        "sort_m16",
        "tiles",
        "init_m16",
    ] {
        run(&format!("moe_group_{op}"), &dims, &mut data);
    }
    assert!(
        data["sorted"]
            .iter()
            .chain(&data["scales"])
            .all(|&v| v == 0)
    );
    let tiles: Vec<_> = integers(&data["tile_expert_ids"]).collect();
    let dest: Vec<_> = integers(&data["destinations"]).collect();
    assert!(dest[ids.len()..].iter().all(|&v| v == 0));
    assert!(tiles[LIVE..].iter().all(|&v| v == 256));
    // Model stale but finite storage from an earlier layer. Sparse clear
    // must not touch real slots (including 0), or trailing unused tiles.
    data.get_mut("sorted").unwrap().fill(0x38);
    data.get_mut("scales").unwrap().fill(0x38);
    run("moe_group_clear_m16", &dims, &mut data);
    let mut row = 0;
    for expert in 0..32 {
        for (slot, &id) in ids.iter().enumerate() {
            if id == expert {
                assert_eq!(dest[slot], row);
                assert_eq!(tiles[row / 16], expert);
                row += 1;
            }
        }
        let end = row.next_multiple_of(16);
        for (buf, stride) in [("sorted", WIDTH), ("scales", 64)] {
            assert!(
                data[buf][(row - expert - 1) * stride..row * stride]
                    .iter()
                    .all(|&v| v == 0x38)
            );
            assert!(
                data[buf][row * stride..end * stride]
                    .iter()
                    .all(|&v| v == 0)
            );
        }
        row = end;
    }
    assert_eq!(row, LIVE * 16);
    assert!(data["sorted"][row * WIDTH..].iter().all(|&v| v == 0x38));
    data
}

// Every block has exact amax 448 * sx. A gate of 32 makes SiLU(32) round
// to 32 in FP32. Non-leading up outputs stay below the first in each block.
fn input(token: usize, k: usize) -> f32 {
    let scale = if (token + k / 128).is_multiple_of(2) {
        1.
    } else {
        0.5
    };
    if k == 1 {
        1.
    } else if k.is_multiple_of(128) {
        448. * scale
    } else {
        scale * ((3 * token + 5 * k + k / 7) % 5) as f32 - 2. * scale
    }
}

#[derive(Clone, Copy)]
enum Projection {
    Gate,
    Up,
    Down,
}

// One signed, exactly representable coefficient per K128 block. Scales
// vary independently by expert, output group and reduction block.
fn coefficient(op: Projection, e: usize, n: usize, b: usize) -> (usize, f32, f32) {
    let scale = if (e + n / 128 + b).is_multiple_of(2) {
        1.
    } else {
        0.5
    };
    let k = 1 + (e * 7 + n * 11 + b * 31) % 127;
    let w = if (n + b + e).is_multiple_of(3) {
        -1.
    } else {
        1.
    };
    match op {
        Projection::Gate => (1, if b == 0 { 32. } else { 0. }, 1.),
        Projection::Up if n.is_multiple_of(128) => (0, f32::from(b == 0), scale / 32.),
        Projection::Up => (k, w, scale / 32.),
        Projection::Down => (k, w, scale * (b + 1) as f32 / 16.),
    }
}

fn project(data: &mut Buffers, op: Projection, output: &str) {
    let (kernel, rows, width) = match op {
        Projection::Gate | Projection::Up => ("moe_fp8_grouped_gate_up_mma_m16", HIDDEN, WIDTH),
        Projection::Down => ("moe_fp8_grouped_down_mma_m16", WIDTH, HIDDEN),
    };
    // Only materialize the 32 referenced weight banks. A sentinel read
    // would be out of bounds, independently of the output comparison.
    let mut w = vec![0; 32 * rows * width];
    let mut scales = Vec::new();
    for e in 0..32 {
        for n in 0..rows {
            for b in 0..width / 128 {
                let (k, weight, scale) = coefficient(op, e, n, b);
                w[(e * rows + n) * width + b * 128 + k] = f32_to_e4m3_rn_satfinite(weight);
                if n % 128 == 0 {
                    scales.extend(scale.to_le_bytes());
                }
            }
        }
    }
    data.insert("w".into(), w);
    data.insert("w_scale".into(), scales);
    run(kernel, &[("tiles", TILES)], data);
    assert!(data["y"][LIVE * 16 * rows * 2..].iter().all(|&v| v == 0));
    rename(data, "y", output);
}

fn scalar(token: usize, e: usize, gate: &[u8], up_row: &[u8]) -> Vec<u8> {
    let mut act = [0.; HIDDEN];
    for (n, v) in act.iter_mut().enumerate() {
        let mut up = 0.;
        for b in 0..16 {
            let (k, w, scale) = coefficient(Projection::Up, e, n, b);
            up = (input(token, b * 128 + k) * w).mul_add(scale, up);
        }
        let rounded = f32_to_bf16_rn(up);
        assert_eq!(gate[2 * n..2 * n + 2], f32_to_bf16_rn(32.).to_le_bytes());
        assert_eq!(up_row[2 * n..2 * n + 2], rounded.to_le_bytes());
        *v = 32. * bf16_to_f32(rounded);
    }
    for block in act.as_chunks_mut::<128>().0 {
        let sx = block.iter().map(|v| v.abs()).fold(1e-10, f32::max) / 448.;
        for v in block {
            *v = e4m3_to_f32(f32_to_e4m3_rn_satfinite(*v / sx)) * sx;
        }
    }
    (0..WIDTH)
        .flat_map(|n| {
            let mut sum = 0.;
            for b in 0..4 {
                let (k, w, scale) = coefficient(Projection::Down, e, n, b);
                sum = (act[b * 128 + k] * w).mul_add(scale, sum);
            }
            f32_to_bf16_rn(sum).to_le_bytes()
        })
        .collect()
}

#[test]
fn grouped_decode_m16_matches_scalar_block128_for_every_expert_tail() {
    let ids = routes();
    let mut data = group(&ids);
    let dims = [("tokens", TOKENS), ("padded_rows", TILES * 16)];
    data.insert(
        "x".into(),
        (0..TOKENS * WIDTH)
            .flat_map(|i| f32_to_bf16_rn(input(i / WIDTH, i % WIDTH)).to_le_bytes())
            .collect(),
    );
    run("moe_fp8_quant_act_e4m3", &dims, &mut data);
    rename(&mut data, "x_q", "x");
    rename(&mut data, "x_scale", "scale");
    run("moe_pack_e4m3", &dims, &mut data);
    rename(&mut data, "sorted", "x");
    rename(&mut data, "scales", "x_scale");
    project(&mut data, Projection::Gate, "gate");
    project(&mut data, Projection::Up, "up");
    run("moe_group_swiglu", &[("tiles", TILES / 2)], &mut data);
    rename(&mut data, "x_q", "x");
    project(&mut data, Projection::Down, "sorted");
    run("moe_unpack_bf16", &dims, &mut data);
    for (slot, (&e, dst)) in ids.iter().zip(integers(&data["destinations"])).enumerate() {
        let offset = dst * HIDDEN * 2;
        let expected = scalar(slot / 8, e, &data["gate"][offset..], &data["up"][offset..]);
        let row = &data["routed"][slot * WIDTH * 2..(slot + 1) * WIDTH * 2];
        if let Some(byte) = row.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "slot {slot}, expert {e}, channel {}: byte {} != {}",
                byte / 2,
                row[byte],
                expected[byte]
            );
        }
    }
}
