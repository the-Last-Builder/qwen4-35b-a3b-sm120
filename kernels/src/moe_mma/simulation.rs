use super::*;
use std::collections::BTreeMap;
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid_traced};

const EXPERTS: [u32; 4] = [1, 0, 1, 256];
const ROWS: usize = EXPERTS.len() * 32;
const OUTPUT_BYTES: usize = ROWS * 512 * 2;
type Buffers = BTreeMap<String, Vec<u8>>;

// Exercise signed normal and subnormal E4M3 codes, excluding both NaN codes.
fn codes(len: usize, mut seed: u32) -> Vec<u8> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let byte = (seed >> 24) as u8;
            if byte & 127 == 127 { byte - 1 } else { byte }
        })
        .collect()
}

fn scales(len: usize, seed: usize) -> Vec<u8> {
    (0..len)
        .flat_map(|i| {
            let v = (1 + (i * 17 + seed) % 251) as f32 / 3001.;
            v.to_le_bytes()
        })
        .collect()
}

fn run(op: &Kernel, buffers: Buffers) -> Buffers {
    let grid_x = op.launch.grid[0].parse::<u32>().unwrap();
    let cfg = SimConfig {
        grid: [grid_x, EXPERTS.len() as u32, 1],
        block: op.launch.block,
        smem_bytes: 20 * 1024,
        scalars: [("tiles".into(), EXPERTS.len() as u64)].into(),
        buffers,
        ..Default::default()
    };
    let ptx = parse_ptx(&op.ptx).unwrap();
    let (result, trace) = simulate_grid_traced(&ptx, &op.launch.entry, &cfg).unwrap();
    assert!(trace.uninitialized_shared_reads.is_empty());
    // One A panel per live CTA; all four warps read it from shared memory.
    let expected = 3 * grid_x * 32 * HIDDEN;
    let mut activation_bytes = 0;
    for access in trace.global_accesses {
        if EXPERTS[access.cta[1] as usize] == 256 && !access.is_write {
            assert_eq!(access.buf_name, "tile_expert_ids");
        }
        if access.buf_name == "x" {
            activation_bytes += access.access_bytes;
        }
    }
    assert_eq!(activation_bytes, expected);
    let shared_bytes: u32 = trace
        .shared_accesses
        .iter()
        .filter(|a| !a.is_write && matches!(a.symbol.as_str(), "a0" | "a1"))
        .map(|a| a.access_bytes)
        .sum();
    assert_eq!(shared_bytes, 4 * expected);
    result.buffers
}

#[test]
fn grouped_gate_up_fused_mma_matches_both_single_projection_grids_bitwise() {
    let input = Buffers::from([
        ("x".into(), codes(ROWS * 2048, 0xa12)),
        ("x_scale".into(), scales(ROWS * 16, 3)),
        (
            "tile_expert_ids".into(),
            EXPERTS.into_iter().flat_map(u32::to_le_bytes).collect(),
        ),
    ]);
    // The single-bank generator at K=2048 emits the original 4-CTA projection.
    let reference = projection("test_single_projection", 512, HIDDEN, ["y"]);
    assert_eq!(reference.launch.grid, ["4", "tiles", "1"]);
    let mut fused = input.clone();
    let mut expected = Buffers::new();
    for (name, seed) in [("gate", 73), ("up", 173)] {
        let mut separate = input.clone();
        let w = codes(2 * 512 * 2048, seed);
        let ws = scales(2 * 4 * 16, seed as usize);
        separate.insert("w".into(), w.clone());
        separate.insert("w_scale".into(), ws.clone());
        separate.insert("y".into(), vec![0xff; OUTPUT_BYTES]);
        expected.insert(name.into(), run(&reference, separate).remove("y").unwrap());
        fused.insert(format!("{name}_w"), w);
        fused.insert(format!("{name}_w_scale"), ws);
        fused.insert(name.into(), vec![0xa5; OUTPUT_BYTES]);
    }
    let actual = run(&kernels()[0], fused);
    for (name, output) in expected {
        let values = &actual[&name];
        assert_eq!(values.len(), OUTPUT_BYTES);
        assert_eq!(output.len(), OUTPUT_BYTES);
        assert!(values[3 * 32 * 512 * 2..].iter().all(|&b| b == 0));
        let mismatches = values
            .as_chunks::<2>()
            .0
            .iter()
            .zip(output.as_chunks::<2>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            mismatches,
            0,
            "{name}: {mismatches} / {} BF16 values",
            OUTPUT_BYTES / 2
        );
    }
}
