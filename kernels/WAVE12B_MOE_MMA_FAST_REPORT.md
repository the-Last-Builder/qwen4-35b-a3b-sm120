# Grouped FP8 expert projections: one copy group per scale block

Both [projections](src/moe_mma.rs) now run **eight 32×16 warps per 32×128 CTA**, with one `cp.async.cg` group per K128 block. The published `sm_120a` cubins use **78 registers per thread, zero spills and two CTA barriers per block**. Relative to `66e4a1e`, the theoretical resident-warp ceiling rises from 16 to 24 and the work between CTA rendezvous rises from 42.7 to 64 warp QMMA instructions on average. These are static and resource results, **not measured GPU speedups**.

The [graph](../src/steps.rs) and [ABI](../KERNEL_ABI.md#grouped-experts) retain separate gate and up weights, scales and BF16 outputs. Each grouped program still has **80 gate/up launches, 40 fused SwiGLU/E4M3 launches and 40 down launches**. The only 40 `moe_fp8_quant_act_e4m3` launches quantize the original input; there are **zero** extra post-SwiGLU quantizers. Direct dispatch, routing, workspace shapes and projection grids are unchanged. Only the two projection block sizes change in the launch ABI.

## Native diagnosis

I inspected both original cubins and their [generator](src/moe_mma.rs) before changing the schedule. They already used direct global-to-shared async copies and applied scales **once per K128**, not per K32. Four consecutive QMMA reductions build each unscaled FP32 fragment. The FP32 epilogue multiplies four pairs of row and weight scales, then applies one FFMA per accumulated output. This order and the final BF16 rounding are preserved.

`cuobjdump -sass` gives the same static counts for gate/up and down in each revision. The scale loop executes 16 times per active gate/up CTA and four times per active down CTA. `LDG` below counts the loop only: each cubin has one additional expert-ID load. There are three `@!PT LDS RZ, [RZ]` sites in each loop, all permanently disabled. `LDSM` counts the actual matrix reads. `STG` is outside the loop.

| Per warp, one K128 iteration unless noted | Original | Updated |
|---|---:|---:|
| Loop addresses, inclusive | `0xa80..0x1560` | `0x640..0xc30` |
| Instruction slots including NOPs | 175 | 96 |
| `QMMA.16832.F32.E4M3.E4M3` | 32 | 16 |
| `BAR.SYNC` | 3 | 2 |
| `LDGDEPBAR` / `DEPBAR.LE` | 2 / 2 | 1 / 1 |
| `LDGSTS.E.BYPASS.128` | 10 | 6 (2 predicated) |
| `LDG.E` / `STS` / active scalar `LDS` | 5 / 0 / 0 | 5 / 0 / 0 |
| `LDSM.16.M88.4` | 16 | 12 |
| `FFMA` / `FMUL` | 32 / 4 | 16 / 4 |
| `IADD.64` / `IADD3` | 10 / 12 | 4 / 4 |
| Epilogue `STG.E` | 16 | 8 |

The original K64 halves had separate commits, waits and consumer barriers, then a third barrier protected reuse. Each thread carried 32 running and 32 partial FP32 outputs. Now it carries 16 of each. The first four warps fill the two A panels; all eight fill both B panels. One commit and wait cover K128. One barrier publishes the copies, and another protects reuse after the last shared read. The latter can overlap register-only work: native code shows the last `LDSM` at `0xa60`, the barrier at `0xac0` and the last QMMA at `0xae0`. There is no next-block K64 lookahead. Constant offsets reuse swizzled addresses at row distances divisible by four, and all eight packed stores share one output base. A 2×4 grid of 16×32 warps failed the pinned verifier's `IncompleteOutputCoverage` check; it is not deployed.

| Per CTA or SM | Original | Updated |
|---|---:|---:|
| Threads / warps per CTA | 128 / 4 | 256 / 8 |
| Registers per thread / allocated per CTA | 128 / 16,384 | 78 / 20,480 |
| Declared / native shared bytes per CTA | 20,480 / 21,504 | 20,480 / 21,504 |
| Dynamic shared / stack / spill bytes | 0 / 0 / 0 | 0 / 0 / 0 |
| Resident CTAs / warps per SM, upper bounds | 4 / 16 | 3 / 24 |
| Warp occupancy ceiling | 33.3% | 50.0% |
| Warp QMMA / CTA rendezvous, K128 | 128 / 3 | 128 / 2 |
| CTA rendezvous per gate/up / down CTA | 48 / 12 | 32 / 8 |

The estimate uses 65,536 registers, 256-register warp allocation granularity, 100 KiB shared and 48 warps per SM. At 78 registers the hardware allocates 80 per lane. Four CTAs fit by shared memory but only three by registers. Simply lowering the original cap to 96 would **not** fit six 128-thread CTAs: both shared memory and registers prevent that.

The **1.5×** ratio improvement is at the CTA level, not per warp. Per-warp QMMA/BAR falls from 10.7 to 8; warp arrivals per CTA per block rise from 12 to 16. More resident warps may hide stalls, but each CTA now issues 96 rather than 64 `LDSM` instructions and twice the warp scale loads. B is still read once from shared per tile; A is read once per consuming warp. The new loop has 768 versus 700 warp instruction slots per CTA, including NOPs and predication. A single wait also removes the original first-half overlap. These tradeoffs require measurement.

## Traffic and latency targets

Each occupied tile belongs to one expert. Adjacent tiles can belong to different experts or to sentinel 256. Pairing them blindly would apply the wrong weights. Changing the routing, ceiling table and padding to 64 rows would increase tail work, especially for small grouped batches. This version instead retains the 32-row packing contract. The sentinel bypass still skips every staged read, scale load, barrier and QMMA and writes zero BF16 output.

Per active CTA and K128, both schedules copy **4,096 A + 16,384 B bytes**. The baseline executes `4 × 10` warp copies; the new one executes `4 × 6 + 4 × 4` enabled warp copies, each moving 512 bytes. Across output CTAs one active tile therefore requests 1 MiB of weights and 256 KiB of activations per projection. With `L = sum_e ceil(routes[e]/32)` active tiles per layer, the three projections request `3 × L MiB` of weights. The table uses evenly distributed routes, 40 layers, decimal GB and excludes scales, IDs and output writes. These logical reads are **unchanged**, not measured DRAM traffic.

| Tokens | Active tiles/layer | Gate + up weights GB | Down weights GB | All A reads GB | Supplied gate + up / down ms |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 256 | 21.47 | 10.74 | 8.05 | 13.87 / 5.72 |
| 4,096 | 1,024 | 85.90 | 42.95 | 32.21 | 20.59 / 11.83 |
| 8,192 | 2,048 | 171.80 | 85.90 | 64.42 | 35.56 / 20.29 |

At 8K, 256 routes per expert means eight weight requests per expert, **2 GiB per layer for one projection**. The supplied 55.85 ms combined time would require 4.61 TB/s for weights alone if every request went to DRAM, well above 1.792 TB/s. Cache reuse matters. Halving logical requests would not establish a corresponding DRAM or latency reduction. The supplied useful throughputs of 309 and 271 TFLOP/s cannot by themselves identify the bottleneck.

On allocated hardware, compare matched expert histograms and checkpoint logits against `66e4a1e` at 1K, 4K and 8K. Measure both projections, fused activation and whole grouped-program latency, achieved occupancy, barrier stalls, shared throughput, L2 hit rate and DRAM bytes. The requested combined reductions of **15–20 ms at 8K and 7–10 ms at 4K** remain unmeasured. No GPU or cloud instance was used.

## Verification

The pinned `verikernel` SHA-256 was `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. All 17 [padded grouped entries](out_sm_120a/pad16_moe_manifest.json) compiled with zero spills and passed independent dual Z3 and CVC5 verification: **85/85 domains** across contract, memory, sync, functional and numerics. No `.cu` files. The [deployment manifest](out_sm_120a/manifest.json) SHA-256 is `e68d3c9ad332276af6843b349b646ccde27664d021d1673e701d69764c939fd1`. The [unpadded inventory](out_sm_120a/grouped_moe_manifest.json) contains the same two projection records.

| Entry | Compile / independent verification, CPU ms | Cubin SHA-256 |
|---|---:|---|
| `vk_moe_fp8_grouped_gate_up_mma` | 12,581 / 12,237 | `6e562c2884e403994c93786bf2bb03c32fe6eacaf02e89800ba9245b97d12095` |
| `vk_moe_fp8_grouped_down_mma` | 11,982 / 11,749 | `85c98ea30c5fde45916dbd240640a4acc0a318e7d496d5d2e5ddd4197857ef6f` |

The [generator tests](src/moe_mma.rs) check the emitted pipeline, full lane coverage and exact FP32 totals against an independent block-128 scalar FMA reference on signed, exactly representable inputs. A supplemental worktree-local CPU trace interpreted both baseline and published PTX, including predicates, 16-byte copies, `ldmatrix`, MMA lane mappings, FP32 scaling and packed BF16 stores. It compared **20,480 outputs per revision** to the scalar reference, with **zero FP32 or BF16 mismatches**. Gate/up used experts 7 and 11, down used expert 255 and the last output group, and both sentinel cases had zero staged bytes and zero QMMA. Inputs were signed E4M3 half-integers through ±2 with binary fractional scales; this checks indexing and exact arithmetic, not arbitrary Tensor Core rounding or checkpoint-wide parity. Proofs assume the published input contracts, including finite codes and the stated scale bounds.

The published PTX and launch files also passed direct `verify --solver dual` with 107 obligations per projection and no failures. The generator suite passed all 59 tests, including emitted PTX, inventory hashes and ABI checks. Both crates passed formatting and Clippy with warnings denied. The model-package audit passed. Weightless CLI verification of `reference_sm120a` with strict certificates and `--check-artifacts` passed: 101 modules, 21,992 calls, four programs and zero errors. It did not check logits baselines.

[Strict graph gates](../tests/cpu_gate.rs) with `MAKOS_REQUIRE_VK_CERTS=1` checked peak workspace, certificate hashes, program counts, separate weight bindings, and fused activation outputs:

| Maximum tokens / sequences / sequence slots | Library passed | CPU gates passed | Arena bytes |
|---|---:|---:|---:|
| 8192 / 64 / 128 | 12 | 25 | 3,078,517,760 |
| 8192 / 96 / 160 | 12 | 25 | 3,307,893,760 |
| 4096 / 31 / 32 | 12 | 25 | 2,079,810,560 |

## Reproduction

Run from the shared checkout root with the worktree-local pinned verifier. The grouped rebuild below writes only to the ignored target directory and compares each output byte-for-byte to the published inventory. For the before/after SASS comparison use the same `cuobjdump` commands on the two cubins from `66e4a1e`.

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave12b-moe-mma-fast/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
sha256sum "$VERIKERNEL" out_sm_120a/manifest.json
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo build --locked --offline
bin=target/debug/qwen4-vk-kernels
"$bin" build --out target/publish --manifest-out pad16_moe_manifest.json
"$bin" build --out target/verify --manifest-out pad16_moe_manifest.json --verify-only
for f in target/publish/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
cargo test --locked --offline
for f in out_sm_120a/vk_moe_fp8_grouped_{gate_up,down}_mma.cubin; do
  cuobjdump -res-usage "$f"
  cuobjdump -sass "$f"
done'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave12b-moe-mma-fast
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
for cfg in "8192 64 128" "8192 96 160" "4096 31 32"; do
  read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$cfg"
  export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
  cargo test --lib --locked --offline
  cargo test --test cpu_gate --locked --offline -- --nocapture
done
unset MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
cargo run --locked --offline --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts --json'
just audit package models/wt-wave12b-moe-mma-fast
```
