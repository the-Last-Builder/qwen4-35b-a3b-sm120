use super::*;
use verikernel_sim::hw_numerics::f32_to_bf16_rn;
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid_traced};

fn matrix(len: usize, mut seed: u32) -> Vec<f32> {
    (0..len)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            let value = (seed >> 8) as f32 / 8388608. - 1.;
            f32::from_bits(u32::from(f32_to_bf16_rn(value)) << 16)
        })
        .collect()
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|&x| f32_to_bf16_rn(x).to_le_bytes())
        .collect()
}

fn check(kernel: &Kernel, width: u32, columns: u32, m: u32) {
    // Replay two complete CTAs (one for the scalar router) with the true N
    // stride. This includes the vocabulary head without a 1 GB weight fixture.
    let blocks = columns.min(2);
    let rows = match kernel.launch.grid[0].as_str() {
        "n" => blocks,
        "cdiv(n, 4)" => blocks * 4,
        "cdiv(n, 8)" => blocks * 8,
        grid => panic!("unexpected grid: {grid}"),
    };
    let x = matrix((width * m) as usize, 0x43db5821);
    let w = matrix((width * rows) as usize, 0x895257fd);
    let config = SimConfig {
        grid: [blocks, 1, 1],
        block: kernel.launch.block,
        scalars: [("m".into(), u64::from(m)), ("n".into(), u64::from(columns))].into(),
        buffers: [
            ("x".into(), bytes(&x)),
            ("w".into(), bytes(&w)),
            ("out".into(), vec![0xff; (m * columns * 2) as usize]),
        ]
        .into(),
        ..Default::default()
    };
    let entry = &kernel.launch.entry;
    let ptx = parse_ptx(&kernel.ptx).unwrap();
    let (result, trace) = simulate_grid_traced(&ptx, entry, &config).unwrap();
    let mut offsets = Vec::new();
    let mut inputs = 0;
    let mut stores = 0;
    for access in trace.global_accesses {
        match access.buf_name.as_str() {
            "w" => {
                assert!(!access.is_write);
                assert_eq!(access.access_bytes, 16);
                offsets.push(access.byte_offset);
            }
            "x" => {
                assert!(!access.is_write);
                assert_eq!(access.access_bytes, 16);
                inputs += 1;
            }
            "out" => {
                assert!(access.is_write);
                assert_eq!(access.access_bytes, 2);
                stores += 1;
            }
            name => panic!("unexpected buffer: {name}"),
        }
    }
    offsets.sort_unstable();
    assert!(
        offsets
            .into_iter()
            .eq((0..u64::from(2 * rows * width)).step_by(16)),
        "{entry} m={m}: weights not read exactly once"
    );
    assert_eq!(inputs, rows * m * width / 8);
    assert_eq!(stores, rows * m);
    let out = &result.buffers["out"];
    for (r, input) in x.chunks_exact(width as usize).enumerate() {
        for (j, weights) in w.chunks_exact(width as usize).enumerate() {
            let dot = input
                .iter()
                .zip(weights)
                .fold(0f32, |sum, (&a, &b)| a.mul_add(b, sum));
            let i = 2 * (r * columns as usize + j);
            let actual = u16::from_le_bytes([out[i], out[i + 1]]);
            assert_eq!(
                actual,
                f32_to_bf16_rn(dot),
                "{entry} m={m} r={r} n={j} reference={dot}"
            );
        }
    }
}

#[test]
fn decode_gemv_matches_scalar_fp32_and_reads_each_weight_vector_once() {
    for (width, columns) in PROJECTIONS {
        let single = if columns == 1 {
            decode_one_row(width)
        } else {
            decode_single(width)
        };
        if columns != 1 {
            let multiple = single.spec.dims["n"]["multiple_of"].as_u64().unwrap();
            assert_eq!(u64::from(columns) % multiple, 0);
            assert_eq!(single.spec.dims["m"], json!({"eq":1}));
        }
        check(&single, width, columns, 1);
        let batch = decode_batch(width, columns);
        assert_eq!(batch.spec.dims["n"], json!({"eq":columns}));
        assert_eq!(batch.spec.dims["m"], json!({"min":1,"max":8}));
        assert_eq!(batch.launch.grid[1..], ["1", "1"]);
        assert!(!batch.ptx.contains("bar.sync"));
        assert!(!batch.ptx.contains(".shared"));
        for m in 1..=8 {
            check(&batch, width, columns, m);
        }
    }
}
