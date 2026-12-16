# Grouped FP8 experts: paired projections and K64 lookahead

**Historical experiment (`cb5112e`).** The [deployed grouped experts](../KERNEL_ABI.md#grouped-experts) retain the [single-load pack](#pack-and-merge) but use the separate projections, fused SwiGLU/quantization and down projection from `9e29a3d`. In the subsequent CUPTI evaluation at 1,024 / 4,096 tokens, pack fell from 1.635 / 5.702 ms to 0.291 / 0.867 ms. The paired projection plus quantization cost an extra 0.843 / 1.563 ms and the K64 lookahead down projection an extra 0.821 / 4.703 ms. These are component timings, not an end-to-end measurement of the restored graph.

**40 gate/up/SwiGLU calls instead of 80 projections plus 40 SwiGLU/quantizer calls.** A separate 40-call post-activation quantization remains, so the net saving is **40 launches per grouped program**. Both grouped programs use the same [paired kernel](src/moe_mma.rs), with independent gate/up weights and scales, unchanged weight bindings and no new checkpoint format. Direct dispatch is unchanged. The default planner reports **1,485,656,064 arena bytes**, down **41,423,872** from 1,527,079,936. There are 1,621 calls in `decode_grouped`, 6,015 in `prefill_grouped` and 14,512 across all four programs, including inactive guards.

**CPU verification, not a GPU benchmark.** No allocated GPU was used. The supplied baseline latencies and the desired 4K/1K/decode improvements are not measurements of these binaries. In particular, no claim of a 0.40 ms pack or a projection speedup follows from instruction counts.

## Certification and native code

The pinned CLI SHA-256 was `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. All **98** [deployment entries](out_sm_120a/manifest.json) compiled with no spills. All **15** [grouped entries including padding](out_sm_120a/pad16_moe_manifest.json) additionally passed independent `verify --solver dual` (Z3 and CVC5) for **contract, memory, sync, functional and numerics**, 75/75 domains. The [unpadded inventory](out_sm_120a/grouped_moe_manifest.json) has 14 entries. Deployment manifest SHA-256: `c4401b5e2919b5acc29eff259bbe93e68fc72096498fa8f8e4b21ba313c5c18d`. No `.cu` sources.

`cuobjdump -sass` counts **static sites**, not warp executions. Async = `LDGSTS.E.BYPASS.128`; QMMA = `QMMA.16832.F32.E4M3.E4M3`. The two projection loops each cover **two** scale blocks per iteration. Shared memory is static; dynamic shared memory is zero. Verify time is CPU wall time in ms from an independent run. The final row is unchanged, included for comparison.

| Entry (omit `vk_moe_`) | Threads | Regs | Shared B | Spill B | Verify ms | Async | LDSM | QMMA | LDG.E.128 / STG.E.128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `fp8_grouped_gate_up_swiglu_mma` | 256 | 128 | 36,864 | 0 | 22,002 | 20 | 32 | 64 | 0 / 0 |
| `fp8_grouped_down_mma` | 512 | 64 | 20,480 | 0 | 26,579 | 8 | 24 | 16 | 0 / 0 |
| `pack_e4m3` | 256 | 40 | 0 | 0 | 752 | 0 | 0 | 0 | 0 / 0 |
| `fp8_quant_act_e4m3` | 128 | 21 | 0 | 0 | 63 | 0 | 0 | 0 | 0 / 0 |
| `group_merge` | 256 | 48 | 0 | 0 | 70 | 0 | 0 | 0 | 9 / 1 |

### Which fusion and tile survived

- The original projections **already** used two `cp.async.cg` K64 groups (10 LDGSTS and 32 QMMA sites per K128); only ID and scale loads were ordinary global loads. They submitted both halves, consumed the first after `wait_group 1`, drained the second and stopped before the next scale block. The new loop has two alternating K64 shared tiles, not four buffers. Prime half 0; wait and synchronize, then issue the next half into the other buffer **before** consuming the current one. This overlaps three of the four fills with computation, including the transition to the next scale block. Drain and synchronize before the loop backedge. The paired cubin shows async loads at `0x1110..0x1190`, QMMA from `0x11b0` and `DEPBAR.LE` at `0x13e0`; down shows loads at `0xb00..0xb10`, QMMA from `0xb40` and a wait at `0xbf0`. Scheduling permits overlap; it does not establish how much latency is hidden.
- On a live 32×128 CTA only the first 128 lanes copy A. All warps copy B. Each K32 A fragment is loaded once per consuming warp and reused by both projections, with distinct FP32 partials and totals. Per active 32-row expert tile across all four output CTAs, logical sorted-input bytes fall **524,288 → 262,144**. The two 1 MiB weight banks still have to be read. Expert 256 is a CTA-uniform bypass; no staged reads, barriers or MMA execute on that path. Outputs remain defined zeros.
- Gate and up each round to BF16 before FP32 SiLU and multiplication, then the product rounds to BF16. A complete 128-column quantization block belongs to the CTA, **not** to one warp. The all-in-one quantizer prototypes needed cross-warp amax; the functional lifter returned `OpaqueFunctionalExpr` for divergent shared writes and, with one writer per lane, an uninvertible ND shared-load offset. Neither prototype ships. Keeping two projection outputs would retain both workspace views. The chosen fallback writes just `moe_act` and reuses the packed input quantizer, now certified for up to `8*1280` quantizer rows. Four 512-wide rows form one 2048-wide row without crossing a scale boundary. The 128-thread fully unrolled paired alternative passed but required 248 registers and a 162,592-byte cubin versus 128 registers and a 29,472-byte cubin here. The choice is based on resource use and eliminated transfers, not a timed comparison.
- Gate/up uses eight 32×16 warps and down uses sixteen 32×8 warps. Under the SM120 limits of 65,536 registers and 48 resident warps, two CTAs fit at these caps: 16 and 32 resident warps respectively, compared with 16 for the old down kernel. A 32×256 down candidate (256 threads, 36,864 shared bytes, two scale groups) spilled at a 128-register cap; a 144-register build needed one CTA per SM. The narrower tile meets the 72-register target. Its additional warp-level A reads from shared memory are a tradeoff to measure. These are occupancy ceilings, not measured occupancy.

### Pack and merge

[Pack](src/moe_group.rs) previously loaded 16 bytes per lane but emitted **eight strided 16-bit stores**, not a vector store. For one instruction, 32 lanes wrote 64 useful bytes across 16 aligned 32-byte sectors. This is a plausible cause of the reported 1K regression, not a measured counter attribution. A raw vector copy failed the functional proof because packed E4M3 loads require exact widening. The new grid is one CTA per token instead of one per route: load four contiguous pairs per lane and one scale stripe, then scatter to eight destinations. Each warp pair store now covers **two** sectors. The cubin has four `LDG.E.U16` and 32 `STG.E.U16` sites, with a single input-scale load. At 1K, 40 layers still write 692,060,160 bytes of codes and scales; 0.40 ms would require 1.73 TB/s just for those logical writes. Small batches have fewer pack CTAs; include them in replay tests.

The direct grouped prefill merge is named `vk_moe_group_merge` in this tree. It already performs nine vector loads (eight gathered ranks and one shared row) and one vector store, with room for five CTAs / 40 warps per SM. At 4K its BF16 vector traffic alone is 6,710,886,400 bytes across 40 layers, or 1.47 TB/s at the supplied 4.58 ms. Retained the existing rank order, rounding and vectorization rather than speculating about extra bandwidth.

## Workspace and numerical evidence

`P=min(8*T,248+ceil(T/4))`, `R=32P`. Removed both `[R,512]` BF16 gate/up views; added one same-sized BF16 activation. These are logical bytes, not arena deltas or measured DRAM traffic. Two fewer BF16 transfers per element count the eliminated write and read. The quantized `[R,512]` E4M3 and `[R,4]` FP32 scale views remain.

| T | P | Old gate + up B | New act B | BF16 bytes avoided, 40 layers |
|---:|---:|---:|---:|---:|
| 16 | 128 | 8,388,608 | 4,194,304 | 335,544,320 |
| 1,024 | 504 | 33,030,144 | 16,515,072 | 1,321,205,760 |
| 4,096 | 1,272 | 83,361,792 | 41,680,896 | 3,334,471,680 |

- [Tracked CPU tests](src/moe_mma.rs) compare every output of the two warp layouts to an independent scalar FP32 block-128 FMA reference on exactly representable signed operands, with row-, group- and block-dependent scales. They check bitwise FP32 totals, BF16 activation/down outputs, amax, FP32 scales and E4M3 codes. [Graph tests](../tests/cpu_gate.rs) check all layers' separate weight/scale pointers, workspace shapes, quantizer dimensions, counts and certified launch ABI.
- An additional local CPU check interpreted the emitted PTX on a seeded signed fixture, including staged copies, `ldmatrix`, MMA lane mapping and packed stores. At expert 3 and the last output group, 4,096 BF16 values each for paired and down matched the scalar reference, as did 4,096 E4M3 codes and 32 scales. Repeating with sentinel 256 yielded zero staged bytes and zero projections. Pack copied 16,384 bytes and 128 scales exactly to a permutation of eight rows. This check used exact dot products and host `exp2`, not hardware Tensor Core or SFU rounding.
- Proofs are conditional on each [ABI](../KERNEL_ABI.md) and OpSpec, including finite inputs, unique real scatter destinations, projection activation scales in `[0,147]` and weight scales in `[0,65536]`. They do not establish those bounds across arbitrary checkpoints, universal floating-point bit identity, or whole-model GPU parity. Before rollout, compare checkpoint routing and logits and use CUPTI on an allocated RTX PRO 6000 at 16, 1,024 and 4,096 tokens with identical expert histograms, including the second quantizer, pack, merge and full-program timings.

## Reproduction

Run from the shared checkout root. The local CLI must match the digest above. Both crates passed fmt and clippy; 50 generator tests, 11 package library tests, 22 CPU gates, strict artifact verification and the package audit passed.

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave8-moe-fused-gateup/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release --locked --offline
bin=target/release/qwen4-vk-kernels
for name in manifest.json grouped_moe_manifest.json pad16_moe_manifest.json; do
  "$bin" build --manifest-out "$name"
done
"$bin" build --manifest-out pad16_moe_manifest.json --verify-only
cargo test --locked --offline
for f in out_sm_120a/vk_moe_{fp8_grouped_*,pack_e4m3,fp8_quant_act_e4m3,group_merge}.cubin; do
  echo "$f"; cuobjdump -sass "$f" | grep -E "QMMA|LDGSTS|LDSM|LDG.E|STG.E|DEPBAR"
done'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave8-moe-fused-gateup
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --lib
cargo test --test cpu_gate
cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts --json'
just audit package models/wt-wave8-moe-fused-gateup
```
