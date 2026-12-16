# BF16 Tensor Core split-KV decode on `sm_120a`

[`vk_qsa_attention_split`](src/qsa.rs) now shares the paged GQA MMA emitter with prefill. The [launch](out_sm_120a/vk_qsa_attention_split.launch.json) is `[2,16*tokens,1] × [128,1,1]`. The [OpSpec](out_sm_120a/vk_qsa_attention_split.spec.json), argument order, buffer layouts, workspace, pack, prefill and reduction artifacts are unchanged. Both `decode` and `decode_grouped` use the updated [graph binding](../src/ops.rs).

**Performance is unmeasured.** The supplied split-kernel baselines and targets below are for ten QSA layers. No GPU or cloud instance was used. In particular the batch-one non-regression target remains open.

| Workload | Supplied baseline | Target | CTAs / launch | Threads / launch | Full tiles / CTA, old → new |
|---|---:|---:|---:|---:|---:|
| `decode_b1_ctx512` | 0.12 ms | ≤0.12 ms | 32 | 4,096 | 8 → 2 |
| `decode_b16_ctx4096` | 0.71 ms | ~0.30 ms | 512 | 65,536 | 32 → 8 |
| `decode_b64_ctx4096` | 2.40 ms | 0.90–1.00 ms | 2,048 | 262,144 | 32 → 8 |

The tile counts assume exactly 512 or 4,096 positions, hence 512 or 2,048 selected keys (up to 512 complete groups of four), evenly distributed across 16 splits. Partial groups can require an extra tile. Measure elapsed time, achieved occupancy and output/logit parity against `49962f7` on the same allocated RTX PRO 6000 Blackwell, with matched inputs, warmup and graph replay. A smaller instruction count is not a speedup measurement.

## Layout and natural-log LSE

The pinned verifier's `paged_mma.rs` requires `[2,batch,1]`, a 128-thread block, and, when present, FP32 `out_lse` shaped like the first three Q axes. It does **not** accept the former `[2,tokens,16]` grid for MMA. No verifier change was needed:

- `pack` already replicates Q and gathers 33 page IDs per split; the planner supplies the length and active mask. `ctaid.y = 16*token + split` is the existing batch index for Q, pages, lengths, partial outputs and LSE. The head row is `16*ctaid.y + 8*ctaid.x + lane/4`. The maximum grid Y is 4,096 at the certified 256-token bound.
- Each warp stages four K and four V rows. Clamp the rank to `keys-1` **before** looking up its page, then clamp the page to `165*kv_pages_m1 + 7`, with `kv_pages_m1` still symbolic in `0..=262143`. Mask scores for clamped, inactive ranks before the tile maximum. One-key dummy splits have finite results and are excluded from the merge.
- Each warp evaluates the same eight heads, computes 32 QK and eight PV matrix products, and owns 64 of 256 output channels. The tile holds 16 K and 16 V rows at a 528-byte pitch. A commit, wait and CTA barrier publish the copies; a second barrier protects reuse. Only the probabilities used by PV round to BF16. The maximum `m` in base-two units, denominator `l`, numerator accumulators and normalized partials are FP32.
- Only `warp == 0 && lane % 4 == 0` writes `lse[row] = (m + log2(l)) * ln(2)`. The unchanged [`reduce_gate`](out_sm_120a/vk_qsa_attention_reduce_gate.spec.json) consumes natural logs, computing active weights as `exp2((lse - max_lse) * log2(e))`. It normalizes the weighted partials, rounds to BF16, applies the sigmoid gate and rounds again. Its grid remains `[16,tokens,1]` with 256 threads.

## Compiled resources and work

CUDA 13.0.2, `ptxas` 13.0.88 and `cuobjdump` 13.0.85. Reassembly with `ptxas -v --warn-on-spills -O3 -arch=sm_120a` reproduced the certified cubin byte for byte. `ptxas` reports one barrier ID; the loop executes two barrier instructions. `cuobjdump` includes 1,024 reserved bytes in the shared allocation. Neither launch requests dynamic shared memory.

| Per CTA unless noted | SIMT `49962f7` | MMA |
|---|---:|---:|
| Threads / warps | 256 / 8 | 128 / 4 |
| Registers / thread | 39 | 128 |
| Static shared bytes / including reserve | 4,096 / 5,120 | 16,896 / 17,920 |
| Spill bytes / local bytes / stack bytes | 0 / 0 / 0 | 0 / 0 / 0 |
| Theoretical resident CTAs / SM | 6 | 4 |
| Theoretical resident warps / 48 | 48 (100%) | 16 (33.3%) |

At 65,536 registers and 100 KiB shared per SM, registers limit MMA residency to four CTAs. A 188-SM device could host up to 752 such CTAs at once. Batch 64 supplies 2.72 times that many CTAs, batch 16 averages 2.72 CTAs per SM and batch one can occupy at most 32 SMs. The last case has less latency hiding, and query loads and the epilogue account for a larger fraction of the work.

| SASS sites per warp per loop trip | 4-key SIMT | 16-key MMA |
|---|---:|---:|
| Inclusive loop address range | `0370..1a20` | `0610..14f0` |
| All loop sites | 364 | 239 |
| `HMMA.16816.F32.BF16` | 0 | 40 |
| `LDGSTS.E.BYPASS.128` | 0 | 8 |
| `LDSM.16.M88.2` / `LDSM.16.MT88.2` | 0 / 0 | 32 / 8 |
| `BAR.SYNC.DEFER_BLOCKING` | 2 | 2 |
| `SHFL.BFLY` / `FFMA` | 20 / 68 | 4 / 1 |

For 16 live keys, the CTA executes two rather than eight barrier rounds. Counting static loop sites × warps × trips gives `239*4 = 956` versus `364*8*4 = 11,648`. This counts predicated sites and ignores instruction latency, setup, tails and the epilogue. The new epilogue has 16 FP32 vector-component store sites and a single `MUFU.LG2` and FP32 store site for LSE.

## Numerical checks

The [Rust test](src/qsa/tests.rs) compares the tiled host model against scalar FP32 online split attention using natural exponentials and logarithms. Both feed the same masked LSE merge and BF16 sigmoid-gate model. Inputs are signed BF16-grid values in `[-1,1)` at spacing `1/128`; the 256-term dots fit exactly in FP32. It covers both KV heads, all 16 query heads and 256 channels, noncontiguous pages, inactive splits, partial tiles, and selected lengths `1, 5, 63, 64, 65, 255, 256, 257, 512, 2048, 2051, 2052`. The last is a synthetic full 33-page split (132 keys); the planner selects at most 2,051 keys total.

| Selected keys | Max absolute LSE error | Partial | Merged FP32 | Gated BF16 |
|---|---:|---:|---:|---:|
| 1 | 1.49012e-8 | 0 | 0 | 0 |
| 5 | 2.38419e-7 | 0.00130159 | 0.00100438 | **0.00390625** |
| 512 | 4.76837e-7 | 0.000728846 | 0.000148658 | 0.00048828125 |
| 2,048 | 9.53674e-7 | 0.000342060 | 0.0000813087 | 0.000244140625 |
| All fixtures | 9.53674e-7 | 0.00165902 | 0.00100438 | **0.00390625** |

**The final gate is not bit-exact.** Partial and merged errors are ≤0.002 throughout. Final gated error is ≤0.001953125 except for five keys, where the test explicitly checks the BF16 midpoint crossing. At head 1, channel 62, FP32 values `-0.8773482` and `-0.87639594` round to `-0.87890625` and `-0.875`. With gate input `0.7734375`, the final outputs are `-0.6015625` and `-0.59765625`, one BF16 step at that magnitude. The same absolute difference can span two steps at smaller magnitudes. These are fixture results, not bounds on arbitrary data or a simulation of hardware MMA/transcendental rounding.

## Verification and reproduction

- Pinned VeriKernel SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`.
- Split [cubin](out_sm_120a/vk_qsa_attention_split.cubin) SHA-256: `3b67f5cf7ee2b8d1831905493fb479e0c8a145072cafb4aeadc4f3496d9575b4`; [certificate](out_sm_120a/vk_qsa_attention_split.cubin.vkcert.json): `16bfdf1827faf5c527b07dbefb39d19deb85ec3e7baa3d8980061e10dc72becc`.
- [Deployment manifest](out_sm_120a/manifest.json) SHA-256: `88a2c7f2676f32695c33e2c84963d9a412ac68234be4b6ca878c2a0646e527eb`. Only the split record changed, also in the [QSA inventory](out_sm_120a/qsa_vec_smem_manifest.json).
- Full compile and separate `--verify-only` runs passed **100/100** entries under Z3 and CVC5 in contract, memory, sync, functional and numerics. The split passed 346 obligations. Recomputed 500 hashes (PTX, spec, launch, cubin, certificate), compared both candidate names and the full rebuild with deployment, and found zero spills, no `.cu` and at most 128 registers. The strict graph audit found no unused ops and all 100 modules referenced.
- Both crates passed formatting and Clippy with `-D warnings`. All 51 kernel, 12 library and 24 `cpu_gate` tests passed, as did `just audit package`. The two package suites and weightless CLI required certificates. `verify --profile profiles/reference_sm120a.toml --check-artifacts` returned `PASS`: four programs, 22,212 calls, 100 checked modules, 2,927,358,976 workspace bytes and zero errors. It did not check a logits baseline.
- Negative controls on temporary copies all failed functional verification: the original grid and a one-bit change to `ln(2)` failed `PagedMmaScheduleMismatch`; a 32-page stride and changing the LSE writer from quad lane 0 to 1 failed `PagedMmaLayoutMismatch`.

From the shared checkout root with the pinned CLI installed in this worktree:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave10b-qsa-split-hmma/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
sha256sum "$VERIKERNEL"
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test -- --nocapture
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out target/split-check/deployed --manifest-out manifest.json
$bin build --out target/split-check/reverify --manifest-out manifest.json --verify-only
for file in target/split-check/deployed/*; do cmp "$file" "out_sm_120a/${file##*/}"; done
cuobjdump -res-usage -sass out_sm_120a/vk_qsa_attention_split.cubin'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave10b-qsa-split-hmma
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --lib
cargo test --test cpu_gate
cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts'
just audit package models/wt-wave10b-qsa-split-hmma
```
