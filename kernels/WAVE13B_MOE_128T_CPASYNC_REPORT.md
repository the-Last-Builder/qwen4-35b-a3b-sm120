# Grouped FP8 projections: 128 threads, two 64-column panels

Both grouped projections now use **80 registers/thread, 12 KiB static shared memory and zero spills** on `sm_120a`. The resource ceiling rises from **4 to 6 CTAs/SM** without changing the 32×128 output tile, grid, arguments or OpSpec. This is a CPU-verified candidate, **not a measured speedup**. The supplied gate/up + down baselines are 35.48 + 20.27 = 55.75 ms at 8K and 20.74 + 11.80 = 32.54 ms at 4K. No GPU was used.

## What changed in the cubins

`cuobjdump -sass` on `2a871e2` showed **both** original kernels already used `cp.async.cg` for A and B. They committed two K64 groups before the first MMA, waited with depths 1 and 0, and synchronized again before the loop backedge. The ordinary global loads were for the expert ID and scales. The opportunity was to shorten the lifetimes of partial sums and shared addresses, not to replace synchronous operand loads.

Counts are static sites, not per-grid executions. QMMA = `QMMA.16832.F32.E4M3.E4M3`, async = `LDGSTS.E.BYPASS.128`, LDSM = `LDSM.16.M88.4`, BAR = `BAR.SYNC.DEFER_BLOCKING`. All these sites occur within one K128 iteration. The `LDG.E` column includes the single ID load outside the loop. Shared bytes are the launch/ptxas allocation; `cuobjdump -res-usage` reports 21,504 → 13,312 including 1,024 reserved bytes. Dynamic shared memory, stack, local memory and spill loads/stores are zero.

| Symbol | Build | Threads | Regs | Shared B | QMMA | Async | LDSM | BAR | LDG.E | CTAs/SM | Warps/SM | Occupancy ceiling |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `vk_moe_fp8_grouped_gate_up_mma` | `2a871e2` | 128 | 128 | 20,480 | 32 | 10 | 16 | 3 | 6 | 4 | 16 | 33.3% |
| [gate/up](out_sm_120a/vk_moe_fp8_grouped_gate_up_mma.ptx) | new | 128 | 80 | 12,288 | 32 | 10 | 24 | 4 | 4 | 6 | 24 | 50% |
| `vk_moe_fp8_grouped_down_mma` | `2a871e2` | 128 | 128 | 20,480 | 32 | 10 | 16 | 3 | 6 | 4 | 16 | 33.3% |
| [down](out_sm_120a/vk_moe_fp8_grouped_down_mma.ptx) | new | 128 | 80 | 12,288 | 32 | 10 | 24 | 4 | 4 | 6 | 24 | 50% |

At 65,536 registers, 100 KiB shared and 48 warps/SM, six CTAs require 61,440 registers and 78 KiB including the reservation. Seven would need 71,680 registers. Each live warp executes 512 QMMA instructions at K=2048 or 128 at K=512, unchanged. **Tradeoff:** one more BAR and eight more LDSM sites per K128, as well as four rather than two commits and waits. Measure actual residency, memory stalls and elapsed time with identical expert histograms at 4K and 8K before deploying. Include both independent gate/up launches, fused SwiGLU/quantization, down, and checkpoint logits.

## Register budget and synchronization

- A full-width K32 prototype at the 80-register cap spilled 96 bytes each way in both kernels: 32 running FP32 totals plus 32 unscaled partials leave only 16 registers for operands, addresses and scales. The [generator](src/moe_mma.rs) instead computes two N64 panels **within the same CTA**. The four warps form a 2×2 array of 16×32 fragments per panel. Only 16 unscaled partials are needed alongside the 32 totals.
- Two K64 stages each hold 32×64 A bytes and 64×64 B bytes. Both A halves survive the panel switch. Only B is replaced, so the four groups transfer 6 + 6 + 4 + 4 KiB per CTA per K128, unchanged in total. The K32 offset participates in `Xor64B`; whole-panel offsets preserve that swizzle and become immediate offsets from one shared allocation. Global element indices fit in 32 bits before the final pointer addition.
- Prime stage 0. On each of four panel/half steps, `wait_group 0` finishes the **one** outstanding group; a single CTA barrier publishes it and retires all reads of the opposite stage. Issue the next group into the opposite stage before consuming the current half with eight QMMA sites. `wait_group 1` here would permit the sole pending group to remain incomplete. The last step reads stage 1 and needs no extra barrier before priming stage 0. In both cubins `LDGSTS` at `0x760..0x780` precedes QMMA at `0x7f0` and the next `DEPBAR.LE` at `0x870`. Three fills can overlap computation per scale block; the prologue is not hidden across the backedge.
- Each lane loads one 128×128 weight scale and two 1×128 activation scales per K128, once for its two rows across both panels. Every output still accumulates four ordered K32 dot products, applies a single scaled FP32 FMA per block, then rounds once to BF16. Expert 256 bypasses the loop and writes zeros. The grids remain `(4,tiles,1)` and `(16,tiles,1)`; only `static_smem_bytes` changed in the launch bindings. The [graph tests](../tests/cpu_gate.rs) retain 80 separate gate/up calls, 40 fused `vk_moe_group_swiglu` calls and 40 down calls per grouped program.

## Verification

Pinned CLI SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. The 17-entry [grouped inventory with padding](out_sm_120a/pad16_moe_manifest.json) compiled without spills; unchanged entries matched byte-for-byte. Only the two projection records changed in that inventory, the [unpadded inventory](out_sm_120a/grouped_moe_manifest.json) and the [deployment manifest](out_sm_120a/manifest.json) (SHA-256 `2f16c5ad1278b6edd4c0030b9a3f02eead5a6a73d4f24c8bd4ec35c418feb2c2`). Both independent verifier runs on the published artifacts passed **contract, memory, sync, functional and numerics** with Z3 and CVC5. Times are CPU verification durations, not device latencies. No `.cu` sources.

| Entry | Dual checks | Verify ms | Cubin SHA-256 |
|---|---:|---:|---|
| [gate/up](out_sm_120a/vk_moe_fp8_grouped_gate_up_mma.cubin.vkcert.json) | 343 | 24,487 | `c86d943a844d8c88afc5afc6df9cee69f2be5d8d7a2afa2c1c4e2b77f0f8f406` |
| [down](out_sm_120a/vk_moe_fp8_grouped_down_mma.cubin.vkcert.json) | 343 | 23,110 | `d0a8ec9d4ac0cbcc35bdfa3fa8f378058bf4e83758d95611c978f5e7e725e454` |

`verikernel::sim::simulate_grid` executed the published PTX over the entire X grid and three tiles (experts 7, 256, 255). Every BF16 output bit matched an independent scalar FP32 block-128 FMA reference: **49,152/49,152 gate, 49,152/49,152 up, 196,608/196,608 down**. The sentinel tile started with nonzero input data and all output bytes were initialized to `0xff`. Seeded signed E4M3 values keep the unscaled dot products exact. This checks indexing, staging, scale selection, masked zeros and final rounding on the fixture, not universal floating-point equivalence or checkpoint accuracy. The proofs assume the unchanged OpSpec input ranges.

Both crates passed fmt and clippy with warnings denied for package targets. All 60 kernel tests and the package redline audit passed. With `MAKOS_REQUIRE_VK_CERTS=1`, weightless verification checked 102 modules across four programs with zero errors at each capacity.

| Tokens / sequences / slots | Library | CPU gate | Calls | Arena B |
|---|---:|---:|---:|---:|
| 8192 / 64 / 128 | 12 | 26 | 21,992 | 3,073,815,552 |
| 8192 / 96 / 160 | 12 | 26 | 21,992 | 3,262,297,088 |
| 4096 / 31 / 32 | 12 | 26 | 14,312 | 2,092,934,144 |

## Reproduction

From the shared checkout root, with the pinned CLI installed in the model worktree:

```sh
pkg=models/wt-wave13b-moe-cpasync
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  echo "b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline
  cargo build --locked --offline
  target/debug/qwen4-vk-kernels build --out target/publish --manifest-out pad16_moe_manifest.json
  for f in target/publish/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
  for op in vk_moe_fp8_grouped_{gate_up,down}_mma; do
    x=out_sm_120a/$op
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
      --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
    ptxas -arch=sm_120a -O3 -v --warn-on-spills "$x.ptx" -o "target/$op.cubin"
    cmp "$x.cubin" "target/$op.cubin"
    cuobjdump -res-usage -sass "$x.cubin"
  done
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --locked --offline --lib
    cargo test --locked --offline --test cpu_gate
    target/debug/makos verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```

<details>
<summary>Replay the PTX parity fixture without adding a verifier dependency to the generator</summary>

Use an isolated CPU diagnostic under the ignored kernel target directory. This runs the public simulator, not a host emulation of the warp layout.

```sh
./script/verify exec bash -ec '
  cd /workspace/models/wt-wave13b-moe-cpasync/kernels
  mkdir -p target/parity/src
  sed -n "/^\`\`\`rust$/,/^\`\`\`$/p" WAVE13B_MOE_128T_CPASYNC_REPORT.md | sed "1d;\$d" > target/parity/src/main.rs
  cd target/parity
  cat > Cargo.toml <<EOF
[workspace]
[package]
name = "moe-ptx-parity"
version = "0.1.0"
edition = "2024"
[dependencies]
verikernel = { path = "/workspace/verikernel/verifier" }
serde_json = "1"
EOF
  CARGO_TARGET_DIR=$PWD/target cargo run --release --offline
'
```

```rust
#![forbid(unsafe_code)]
use std::fs;
use verikernel::{
    ptx::parse_ptx,
    sim::{SimConfig, simulate_grid},
};

const FP8: [u8; 8] = [0, 0x38, 0xb0, 0x40, 0xbc, 0x30, 0xc0, 0xb8];
const FP32: [f32; 8] = [0.0, 1.0, -0.5, 2.0, -1.5, 0.5, -2.0, -1.0];
fn bf16(x: f32) -> u16 {
    let b = x.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn packed(xs: &[f32]) -> Vec<u8> {
    xs.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn run(proj: &str, n: usize, width: usize, seed: u32) {
    let dir = "../../out_sm_120a";
    let entry = format!(
        "vk_moe_fp8_grouped_{}_mma",
        if proj == "down" { "down" } else { "gate_up" }
    );
    let ptx = fs::read_to_string(format!("{dir}/{entry}.ptx")).unwrap();
    let module = parse_ptx(&ptx).unwrap();
    let launch: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(format!("{dir}/{entry}.launch.json")).unwrap())
            .unwrap();
    let ids = [7usize, 256, 255];
    let rows = 32 * ids.len();
    let blocks = width / 128;
    let groups = n / 128;
    assert_eq!(launch["block"], serde_json::json!([128, 1, 1]));
    assert_eq!(
        launch["grid"],
        serde_json::json!([groups.to_string(), "tiles", "1"])
    );
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        (state >> 29) as usize
    };
    let x: Vec<_> = (0..rows * width).map(|_| next()).collect();
    let sx: Vec<_> = (0..rows * blocks)
        .map(|i| ((i * 11 + i / blocks * 3) % 31 + 1) as f32 / 128.)
        .collect();
    let sw: Vec<_> = (0..256 * groups * blocks)
        .map(|i| ((i * 7 + i / blocks * 13 + seed as usize) % 23 + 1) as f32 / 64.)
        .collect();
    let mut w = vec![0u8; 256 * n * width];
    let mut expected = vec![0u16; rows * n];
    for (tile, &expert) in ids.iter().enumerate() {
        if expert == 256 {
            continue;
        }
        for col in 0..n {
            let bank = (n * expert + col) * width;
            let mut values = vec![0.; width];
            for (k, v) in values.iter_mut().enumerate() {
                let i = next();
                w[bank + k] = FP8[i];
                *v = FP32[i];
            }
            for row in tile * 32..tile * 32 + 32 {
                let mut sum = 0f32;
                for b in 0..blocks {
                    let mut dot = 0f32;
                    for k in b * 128..(b + 1) * 128 {
                        dot = FP32[x[row * width + k]].mul_add(values[k], dot);
                    }
                    let scale =
                        sx[row * blocks + b] * sw[(expert * groups + col / 128) * blocks + b];
                    sum = dot.mul_add(scale, sum);
                }
                expected[row * n + col] = bf16(sum);
            }
        }
    }
    let cfg = SimConfig {
        grid: [groups as u32, ids.len() as u32, 1],
        block: [128, 1, 1],
        cluster_ctas: 1,
        smem_bytes: launch["static_smem_bytes"].as_u64().unwrap() as usize,
        buffers: [
            ("x".into(), x.into_iter().map(|i| FP8[i]).collect()),
            (
                "tile_expert_ids".into(),
                ids.iter().flat_map(|&v| (v as u32).to_le_bytes()).collect(),
            ),
            ("x_scale".into(), packed(&sx)),
            ("w".into(), w),
            ("w_scale".into(), packed(&sw)),
            ("y".into(), vec![0xff; rows * n * 2]),
        ]
        .into(),
        scalars: [("tiles".into(), ids.len() as u64)].into(),
        max_steps_per_cta: 10_000_000,
        ..Default::default()
    };
    let result = simulate_grid(&module, &entry, &cfg).unwrap();
    let out = &result.buffers["y"];
    assert_eq!(out.len(), expected.len() * 2);
    for (i, bytes) in out.chunks_exact(2).enumerate() {
        let got = u16::from_le_bytes([bytes[0], bytes[1]]);
        assert_eq!(
            got,
            expected[i],
            "{proj}: m={}, n={} got {} wanted {}",
            i / n,
            i % n,
            f32::from_bits((got as u32) << 16),
            f32::from_bits((expected[i] as u32) << 16)
        );
    }
    println!(
        "PASS {proj} grid {:?} seed={seed}, {} / {} BF16 results identical, {} instructions",
        cfg.grid,
        expected.len(),
        expected.len(),
        result.total_instructions
    );
}
fn main() {
    run("gate", 512, 2048, 3);
    run("up", 512, 2048, 5);
    run("down", 2048, 512, 7);
}
```

</details>
