# Paged GQA prefill on `sm_120a`

[Prefill attention](src/qsa.rs) now processes 16 KV rows at a time with BF16 Tensor Core products and FP32 accumulators. The [launch](out_sm_120a/vk_qsa_attention.launch.json) is `[2,tokens,1] × [128,1,1]`. The [attention OpSpec](out_sm_120a/vk_qsa_attention.spec.json), argument order, output layout and workspace are unchanged. Split decode retains its independent 16-way, eight-warp schedule and FP32 LSE.

**Performance status:** 79.24 ms is the supplied baseline for ten prefill launches, not a measurement made here. The 18–25 ms goal requires a matched RTX PRO 6000 run. The counts below are disassembly and workload calculations, not speedup or measured memory traffic.

## Certification

The [deployment inventory](out_sm_120a/manifest.json) and all four subset inventories containing prefill attention bind the same [cubin and certificate](out_sm_120a/vk_qsa_attention.cubin.vkcert.json). VeriKernel SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb` compiled the prefill and gate artifacts. Independent `verify --solver dual` runs on the published inputs passed **contract, memory, sync, functional and numerics** with Z3 and CVC5 for all three entries. The finite mask relies on the explicit Q and K ranges of ±65,536. Times below are CPU proof times, not GPU latency.

| Entry | Obligations | Verify ms | Registers | Static shared bytes | Spill bytes |
|---|---:|---:|---:|---:|---:|
| `vk_qsa_attention` | 348 | 13,680 | 128 | 16,896 | 0 |
| `vk_qsa_attention_gate_bf16` | 8 | 25 | 14 | 0 | 0 |
| `vk_qsa_attention_split` (unchanged) | 134 | 2,313 | 39 | 4,096 | 0 |

Three independent edits to copies of the prefill PTX were rejected in the functional domain. Reusing the first Q word for the second or masking rank `+9` as `+8` each failed `PagedMmaLayoutMismatch`. Swapping the first probability pair failed `PagedMmaScheduleMismatch`. The other four domains passed for each negative control.

## Work at 4,096 tokens

The [planner](../src/plan.rs) selects up to **512 groups of four keys**, not 512 keys. For one fresh sequence and one-based length `n`, `keys = 4*min(n/4,512) + n%4` (integer division). Over `n=1..4096` this sums to 6,295,552 keys, or 1,537 per query on average. Each layer has 8,192 CTAs. Across ten layers and 16 query heads that is 1,007,288,320 head-key pairs.

| Ten layers, including clamped tail loads | Four-row baseline | 16-row MMA |
|---|---:|---:|
| CTA tiles, `20 * sum(ceil(keys/rows))` | 31,508,480 | 7,915,520 |
| CTA barrier rounds | 63,016,960 | 15,831,040 |
| Requested K+V bytes, 1,024 per staged row | 129,058,734,080 | 129,687,879,680 |
| Warp instruction sites × full tile trips | 91,752,693,760 | 8,327,127,040 |

This last row counts the whole loop body per trip, including predicated sites and tail work skipped by branches in the baseline. It does not weight instructions by latency or execution resources. At a hypothetical four warp instructions per SM cycle, 188 SMs and 2.6 GHz, the scalar loop alone corresponds to about 47 ms of ideal issue time. Barrier removal alone cannot account for the requested improvement. The MMA loop instead issues about 5.19 TFLOP of hardware matrix work (40 × 4,096 FLOP per warp per tile), including duplicated rows and repeated QK in four warps. Cache reuse across queries matters: requested bytes are **not** DRAM bytes and cannot establish a bandwidth floor.

## Schedule and addressing

- All four warps evaluate the same eight query heads. Each lane preloads 32 packed Q words once. With `g=lane/4`, `t=lane%4`, the two words at step `s` begin at channels `16*s + 2*t + {0,8}` of query head `8*ctaid.x + g`. Duplicating the two words into both halves of the 16-row MMA A fragment lets the first eight rows carry the useful heads.
- For group `p=0..3`, warp `w` copies K and V for rank `min(j+4*p+w, keys-1)`. Clamp **before** indexing the 513-entry page list, then clamp each fetched page to `(165*kv_pages_m1+8)-1`. The symbolic domain is `0..=262143` for `kv_pages_m1`, including the single-frame case. A lane copies eight BF16 elements with one 16-byte `cp.async` per plane per group. Commit, wait for group zero and synchronize before the first matrix read; synchronize again before reusing the tile. This is one stage, not a double-buffered pipeline.
- The old scalar stripes addressed `512*row + 128*word + 4*lane`, one bank per lane. The new 32 shared rows have 512 data bytes and 16 padding bytes each. At a fixed matrix column, the 528-byte pitch rotates successive 16-byte row segments by four banks modulo 32. The eight addresses of each 8×8 matrix therefore cover all banks without overlap. These are layout properties, not profiler counters.
- Each of 16 QK steps loads two 8-key K fragments. The live score lanes own ranks `j + 2*t + {0,1,8,9}`. Mask invalid scores to `-1e30` **before** the maximum. At least one key is valid per iteration, so invalid entries contribute zero after the base-two exponential. Reductions use XOR distances 2 and 1 within each quad. The running maximum and denominator use FP32, with `ex2.approx.ftz.f32` for rescaling and probabilities.
- Round the four probabilities to two BF16 pairs for PV only. Eight transposed matrix loads give warp `w` its 64 V channels. Each FP32 output fragment is rescaled by `alpha` before its MMA; store only the two useful registers per lane at channels `64*w + 8*i + 2*t + {0,1}` after dividing by the FP32 denominator. There is no epilogue exchange or inter-CTA reduction.

## SASS and occupancy

CUDA 13.0 `ptxas` 13.0.88, `cuobjdump` 13.0.85, `-O3 -arch=sm_120a`. Baseline: package commit `dbf647a`. Static counts are **whole function / hot loop**, including the out-of-line FP32 division path in the first count. Loop boundaries are the target and source of the first backward branch, inclusive.

| Site | Baseline `0350..1a00` | MMA `05e0..1640` | Split `0370..1a20` |
|---|---:|---:|---:|
| All sites including padding | 656 / 364 | 720 / 263 | 672 / 364 |
| `LDG.E` (32-bit) | 2 / 1 | 37 / 4 | 2 / 1 |
| `LDG.E.128` | 3 / 2 | 0 / 0 | 3 / 2 |
| `LDGSTS.E.BYPASS.128` | 0 / 0 | 8 / 8 | 0 / 0 |
| `STS` | 8 / 8 | 0 / 0 | 8 / 8 |
| `LDS` | 32 / 32 | 3 / 3 | 32 / 32 |
| `LDSM.16.M88.2` | 0 / 0 | 32 / 32 | 0 / 0 |
| `LDSM.16.MT88.2` | 0 / 0 | 8 / 8 | 0 / 0 |
| `BAR.SYNC.DEFER_BLOCKING` | 2 / 2 | 2 / 2 | 2 / 2 |
| `SHFL.BFLY` | 20 / 20 | 4 / 4 | 20 / 20 |
| `MUFU.EX2` | 8 / 8 | 5 / 5 | 8 / 8 |
| `PRMT` | 36 / 32 | 0 / 0 | 36 / 32 |
| `F2FP.BF16.F32.PACK_AB` | 0 / 0 | 2 / 2 | 0 / 0 |
| `FFMA` (plain) | 117 / 68 | 90 / 1 | 117 / 68 |
| `FMUL` | 52 / 52 | 36 / 36 | 54 / 52 |
| `HFMA2` | 3 / 0 | 0 / 0 | 3 / 0 |
| `HMMA.16816.F32.BF16` | 0 / 0 | 40 / 40 | 0 / 0 |
| `STG.E.128` | 2 / 0 | 0 / 0 | 2 / 0 |
| `STG.E` | 0 / 0 | 16 / 0 | 1 / 0 |

The old hot loop had two complementary predicated 128-bit load sites and eight predicated shared stores. The new K/V transfers are **128-bit global-to-shared copies**, not standalone `LDG.E.128`. The three scalar `LDS` sites in the new SASS are `@!PT LDS RZ, [RZ]` (never executed). One `LDGDEPBAR` and one `DEPBAR.LE` precede the publication barrier. The baseline `HFMA2` sites are outside the loop, not a packed dot product.

| Resource | Baseline | MMA | Split |
|---|---:|---:|---:|
| Threads per CTA | 256 | 128 | 256 |
| Registers per thread | 40 | 128 | 39 |
| Static shared bytes (`ptxas`) | 4,096 | 16,896 | 4,096 |
| Shared bytes (`cuobjdump`) | 5,120 | 17,920 | 5,120 |
| Spill stores / loads, stack and local bytes | 0 | 0 | 0 |
| Theoretical resident CTAs / SM | 6 | 4 | 6 |
| Theoretical resident warps / 48 | 48 (100%) | 16 (33.3%) | 48 (100%) |

With 65,536 registers and 100 KiB shared per SM, the new limit is registers, not shared memory. `cuobjdump` includes 1,024 extra shared bytes per block. No dynamic shared memory is requested. Testing `.maxnreg` at 96, 104 and 112 produced spills. At 120 and 128 there were none, with the same four-block residency. The explicit 128 limit produced 263 loop sites versus 270 at 120. Compared to the unconstrained 126-register assembly it issued all four page loads before their first dependent clamp and rotated three K fragment register pairs through the main QK chain rather than reusing one. This is a static scheduling choice; achieved occupancy and elapsed time still need measurement.

## Numerical checks

The [host test](src/qsa/tests.rs) compares a tiled FP32 model, including the BF16 probability cast, against scalar FP32 online attention with signed BF16-grid data. It covers all 16 heads and 256 output channels at lengths 1–17, 31, 32, 33, 512, 2048 and 2051, with noncontiguous groups and no unused page-list suffix. Maximum absolute error was **0.001465559** for `|V|<=1`; uniform weights and single-key rows matched bit for bit. A second fixture places the dominant score at each of 33 successive ranks over three tiles and recovers every selected V exactly. This does not model hardware MMA rounding or guarantee GPU logit parity.

The [BF16 gate](out_sm_120a/vk_qsa_attention_gate_bf16.spec.json) now permits FP32 inputs in `[-131072,131072]`, as does the split reducer. For two scores `0` and `-1/8`, `exp(-1/8)` rounds upward to `0.8828125` for PV while the denominator keeps the unrounded probability. Consequently the normalized result can exceed 65536 when both values equal 65536. A dedicated regression exercises this case. The gate PTX, launch and cubin are unchanged.

## Reproduction

From the package root under `models/`, with the release CLI above installed in `kernels/target/release/`:

```sh
../../script/verify exec bash -ec '
cd "$1/kernels"
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo build --release --offline --locked
for op in qsa_attention qsa_attention_gate_bf16 qsa_attention_split; do
    target/release/qwen4-vk-kernels build --out target/qsa-check \
        --manifest-out qsa_manifest.json --filter "$op"
    sym=vk_$op
    cmp "target/qsa-check/$sym.cubin" "out_sm_120a/$sym.cubin"
    cmp "target/qsa-check/$sym.cubin.vkcert.json" "out_sm_120a/$sym.cubin.vkcert.json"
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
        --ptx "out_sm_120a/$sym.ptx" --spec "out_sm_120a/$sym.spec.json" \
        --launch "out_sm_120a/$sym.launch.json" --timeout-ms 30000 --json
    cuobjdump -res-usage "out_sm_120a/$sym.cubin"
    cuobjdump -sass "out_sm_120a/$sym.cubin" > "target/qsa-check/$sym.sass"
done' _ "/workspace/models/${PWD##*/}"
```

The development container passed formatting and Clippy with `-D warnings` for both crates, 44 kernel tests, 11 package library tests, 20 `cpu_gate` tests and the model-package audit. Both package suites ran with `MAKOS_REQUIRE_VK_CERTS=1`.
