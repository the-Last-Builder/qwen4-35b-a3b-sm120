# Single-row BF16 projections, grouped decode and the prefill mixer · sm_120a

**CPU certification passed; GPU speedups have not been measured.** The [deployment manifest](out_sm_120a/manifest.json) contains 100 entries. All 100 compiled with zero spills and separately passed contract, memory, sync, functional and numerics with Z3 and CVC5. No GPU or cloud instance was used. Compare against `45d5b5c` on the same allocated device before attributing a latency change to these kernels.

## Changes to the four programs

- **Dense projections:** All 365 sites still use GEMV only for `M=1` and cuBLASLt `X Wᵀ` for `M>=2`. The head uses sequence count, so single-sequence prefill still exercises the new K=2048 GEMV. Weight packing, strides and BF16 output boundaries are unchanged.
- **Expert dispatch:** `decode` handles 1–23 packed single-token queries; `decode_grouped` handles 24–31. At 16, this selects 1,221 rather than 1,661 graph calls and omits `moe_ids` and `ceil_tiles`. The supplied 5.326 vs 4.509 ms MoE difference is the reason for the change, not a new measurement. Prefill still switches at 16.
- **Hyper-connections:** Both decode programs retain the byte-identical 17-register `vk_hc_mix`. Both prefill programs select `vk_hc_mix_prefill` at all 81 sites, including the final mixer. Each 256-thread CTA computes a full token instead of launching 16 CTAs of 128 threads. Each thread reads eight BF16 vectors (two per stream), evaluates the same four ordered sigmoid-weighted terms for each of eight channels, scales by 0.25 and stores one BF16 vector. The OpSpec parameters and math match decode. Vectorization reduces memory instructions, not payload bytes.

## GEMV launch and SASS changes

The baseline here is the deployed graph, not every candidate in the source inventory. The [generator](src/gemv.rs) emits one warp per weight row for all multi-row entries. Each active lane loads aligned 16-byte pairs of activation and weight vectors. Independent steps are emitted in pairs, with eight FP32 chains and a warp butterfly. Inactive tail warps exit before loading. The generated multi-row kernels have no inner branch, shared storage or CTA barrier.

| K | Calls at b1 | Rows/CTA | Threads | Static shared bytes | Main change |
|---:|---:|---:|---:|---:|---|
| 256 | 81 | 8 | 256 | 1,024 → 0 | The deployed entry already had eight warps. Replace scalar activation staging and a barrier with a vector load. |
| 512 | 40 | 8 | 256 | 2,048 → 0 | Remove staging; load two vector pairs per lane. |
| 2,048 | 83 | 4 | 128 | 0 | Fully unroll the two half-row iterations. Keep the existing eight FP32 chains and warp reduction. |
| 2,048 scalar router | 40 | 1 | 256 | 32 | Unchanged `_1r` entry. |
| 4,096 | 40 | 1 → 4 | 512 → 128 | 64 → 0 | Dispatch `vk_decode_gemv_bf16_k4096` instead of `_1r`. Each warp reduces two 2,048-element stripes. |
| 8,192 | 81 | 1 | 1,024 → 256 | 128 → 32 | Four vector pairs per thread. Only eight warp sums cross a single CTA barrier. |

At K=2,048, `cuobjdump -sass` showed only three consecutive `LDG.E.128` sites before the first dependent operation in the old loop. The replacement issues six first, removes the backedge and has 16 load sites in all instead of eight executed twice. A straightforward full unroll used 70 registers; pairing two steps before their FMAs allowed a 48-register limit without spills. The vocabulary head still launches 62,080 CTAs; the 12,352- and 9,856-output projections launch 3,088 and 2,464. At K=4,096 there are only 512 CTAs for 2,048 outputs, so a 96-register limit lets the compiler issue 16 consecutive vector loads up front. At K=8,192 the deployed entry issues all eight vector loads up front. These are static scheduling observations, not measured occupancy or throughput.

## Measurement targets and limits

The supplied b1 trace attributed 3.624 ms to the GEMVs. The 83 wide K=2,048 calls read **3,190,292,480 logical weight bytes**, including 1,017,118,720 for the head. At 2.254 ms this is 1,415 GB/s, not 1,330 GB/s. With every weight byte fetched once from DRAM, 90% of the stated 1,792 GB/s implies **1.978 ms**; 1.80 ms would take about 99% of peak. All 365 projections total 4,630,151,168 logical bytes. At 2.50 ms that is 1,852 GB/s, above the stated peak without cache hits. Logical weight bytes exclude activations, stores and launch overhead and are not DRAM counters.

On an allocated RTX PRO 6000, first compare logits, routes and recurrent state on fresh and continued requests. K=4,096 and K=8,192 regroup FP32 sums, and switching between direct and grouped experts can also change rounding. Algebraic certificates are not a bitwise parity guarantee. Then compare warm `decode_b1_ctx512` (including the head separately), `decode_b16_ctx4096`, the 23/24 boundary, and `prefill_q1024`/`prefill_q4096` against the same baseline and capture policy. Check CUPTI per-kernel time, actual DRAM reads and cache hits. The requested 5.1–5.3 ms b1 and savings of 0.82 ms at b16 and 1.7 ms at 4K remain targets.

## Evidence and reproduction

Static instruction sites below are from `cuobjdump -sass`, not dynamic instructions. Shared bytes are the kernel's declared static storage. CPU verify times are from standalone verification of the published inputs. The last row is a regenerated **candidate only**, since it shares the multi-row generator. The six deployed changes plus this candidate passed 35/35 domain results, 191 obligations, zero failures. No `.cu` sources.

| Symbol | Regs | Spill B | LDG.E.128 | STG.E.128 | SHFL.BFLY | Verify ms |
|---|---:|---:|---:|---:|---:|---:|
| `vk_decode_gemv_bf16_k256` | 24 | 0 | 2 | 0 | 5 | 37 |
| `vk_decode_gemv_bf16_k512` | 34 | 0 | 4 | 0 | 5 | 50 |
| `vk_decode_gemv_bf16_k2048` | 48 | 0 | 16 | 0 | 5 | 513 |
| `vk_decode_gemv_bf16_k4096` | 90 | 0 | 32 | 0 | 10 | 1,930 |
| `vk_decode_gemv_bf16_k8192_1r` | 48 | 0 | 8 | 0 | 5 | 183 |
| `vk_hc_mix_prefill` | 39 | 0 | 8 | 1 | 0 | 57 |
| `vk_decode_gemv_bf16_k8192` | 59 | 0 | 64 | 0 | 20 | 4,511 |

Pinned VeriKernel SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Deployment manifest SHA-256: `7f03e2b0c5efbaf04303eb0231469b643149cfc5c74a9f210e9fb57ffbc80b4e`.

Both crates passed formatting and all-target Clippy. The 50 kernel tests, 11 library tests, 22 strict CPU gate tests and external package audit passed. The reference profile artifact check verified 100 modules and 14,592 graph calls with zero errors. The planned workspace remains 1,527,079,936 bytes. Reproduce from the shared checkout root:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave8-decode-gemv-fast/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out target/deploy --manifest-out manifest.json
$bin build --out target/deploy --manifest-out manifest.json --verify-only
$bin build --out target/deploy --filter decode_gemv_bf16_k8192 --verify-only
for f in target/deploy/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
for f in out_sm_120a/vk_decode_gemv_bf16_k{256,512,2048,4096,8192_1r,8192}.cubin out_sm_120a/vk_hc_mix_prefill.cubin; do cuobjdump -sass "$f"; done
cargo test'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave8-decode-gemv-fast
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --lib
cargo test --test cpu_gate
cargo run --offline --locked --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts --json'
just audit package models/wt-wave8-decode-gemv-fast
```
