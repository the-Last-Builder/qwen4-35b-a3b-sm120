# Fused prefill hyper-connections on sm_120a

Compared with `6f7afe7`, each prefill program removes **81 launches** and the entire BF16 `[tokens,8192]` intermediate between up projection and mixing. The weightless planner reports **128 MiB less arena space at 8K** and **64 MiB less at 4K**. The new kernels passed all five Z3 domains and have zero spills. No GPU was used. The requested 25–28 ms and 9–11 ms reductions are **not measured**.

## What changed

- [Up projection and mix](src/hc/up_mix.rs): `vk_fused_hc_up_mix_prefill(low_rank,w_up,norm,x,tokens)` replaces both the dense K=256 call and the separate mix at all 40 attention, 40 MLP and one final mixer sites. The grid is `[32,ceil(tokens/64),1]` with eight warps per CTA. Each warp computes a 16×32 part of a 64×64 output tile. The CTA stages 64×256 BF16 activations once in 32 KiB of XOR-swizzled shared memory. Two 8 KiB weight stages alternate across the 16 K=64 panels (four per stream). `cp.async` zero-fills inactive activation rows; norm loads and output stores are guarded. The K axis of the original `[8192,256]` weight stays contiguous. No repacking or new checkpoint binding.
- A 32×32×32 test with the original pinned compiler lifted the MMA but rejected a single contract followed by reshape and a stream reduction (`StoredExprMismatch`). Four explicit `contract` nodes, each slicing 2,048 rows in the full-size [OpSpec](out_sm_120a/vk_fused_hc_up_mix_prefill.spec.json), plus an ordered pointwise sum succeeded. Each gate uses the existing split-exponent sigmoid on the **FP32** dot. Only `0.25 * sum_s(sigmoid(dot_s) * norm_s)` is rounded to BF16. This deliberately removes one BF16 rounding boundary; see numerical checks below.
- [Residual and RMS](src/hc.rs): one 256-thread CTA owns a token. Each thread fetches eight adjacent branch values once, the four FP32 beta coefficients once, and four packed residual vectors before the first in-place write. Each stream updates `h` with an FP32 FMA, stores the rounded BF16 vector and normalizes those same bits. The original square accumulation and warp merge order are preserved. Four disjoint eight-float partial arrays need one publication barrier per stream, with no reuse barrier. Flat `[tokens,8192]` physical views of `h` and `norm` give the verifier a dense output inverse; the RMS axes are `[tokens,4,2048]`. **Weight is `[4,2048]`**, so the CTA must read four distinct weight vectors, not reuse stream zero.
- [WY gather](src/gdn.rs): one 128-thread CTA now processes eight heads rather than one. Half-warps each reduce eight contiguous channels per lane with XOR distances 8,4,2,1. The BF16 attention, gate and weight loads and the output store are 128-bit. This regroups FP32 squares and removes shared memory and barriers. `moe_group_merge` was already one CTA per token with eight vector expert reads, one vector each for rank weights and shared output, and a vector store. Its eight scalar destination IDs address distinct rows; no change there.
- [Graph](../src/steps.rs): `mix_up` is now decode-only, sized `[seqs,8192]`. Its decode projection uses the sequence count as its row bound so the static GEMM slice fits. Decode dispatch requires one query per sequence (`tokens == seqs`), including padding. No change to decode kernels, weight arguments, actual row counts, or the 1,221 / 1,661 decode call counts. Prefill never references `mix_up`.

## Traffic model, not hardware counters

The supplied CUPTI baseline (milliseconds) was:

| Tokens | Whole prefill | K=256 GEMM ×81 | Mix ×81 | Add + norm ×80 | HC subtotal |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 405.74 | 10.638 | 16.776 | 20.970 | 48.384 |
| 4,096 | 196.04 | 5.975 | 3.576 | 8.653 | 18.204 |

Let `H=16384T` bytes for four BF16 streams, `X=4096T` for one, `L=512T` for low rank and `W=4194304` for projection weights. The first row counts each tensor once per read/write per launch. The second counts branch vectors requested across CTAs, before cache reuse. Decimal GB below.

| Traffic | Before → after | 8K GB | 4K GB |
|---|---|---:|---:|
| Projection + mix | `81(L+W+3H+X)` → `81(L+W+H+X)` | 36.012 → 14.269 | 18.176 → 7.304 |
| Branch `y` only | `80(4X)` → `80X` | 10.737 → 2.684 | 5.369 → 1.342 |
| Add + norm distinct tensors | `80(3H+X+16384+16T)` unchanged | 34.908 | 17.455 |

The eliminated up write/read is **21,743,271,936 / 10,871,635,968 bytes**. The avoided duplicate branch requests are **8,053,063,680 / 4,026,531,840 bytes**. Add/norm CTAs per call drop from 32,768 to 8,192 at 8K; WY gather drops from 262,144 to 32,768. WY still reads the same attention and gate tensors and writes the same-sized result.

Actual GDDR7 traffic is unknown. An 8K up tensor is 134,217,728 bytes, exactly 128 MiB, before any competing data. The timing jump alone cannot establish L2 misses. Fusion still requests `81(32L+ceil(T/64)W+H+X)` bytes across CTAs: **67.948 / 33.974 GB** before inter-CTA cache hits. The projection alone requires 2.783 / 1.392 TFLOP, counting each multiply-add as two operations. At 1,792 GB/s, the 8K distinct-tensor streaming model for the two HC kernels gives 27.44 ms even at peak. This is not a latency floor when cache hits are possible. Do not convert removed logical bytes into a claimed speedup.

## SASS, resource limits and certificates

`cuobjdump` 13.0.85 on the published cubins and the prior entries; `ptxas` 13.0.88 on their PTX. Counts are static sites per kernel, **not** dynamic totals. SMEM lists declared bytes; `cuobjdump` includes 1,024 additional bytes on kernels using shared memory. All rows have zero spill stores, spill loads, stack and local bytes. There is no checked-in `.cu` source. The previous multirow GEMM was a runtime cuBLASLt selection, not a package cubin with known SASS.

| Entry (`vk_` omitted) | Registers | SMEM | HMMA.16816 | LDG | STG | BAR.SYNC |
|---|---:|---:|---:|---|---|---:|
| `hc_mix_prefill` (old) | 40 | 0 | 0 | 8×128b | 1×128b | 0 |
| `fused_hc_up_mix_prefill` | 100 | 49,152 | 256 | 32×32b + 40×128b LDGSTS | 8×32b | 30 |
| `fused_hc_add_norm_prefill` (old) | 33 | 32 | 0 | 3×128b + 1×32b | 2×128b | 2 |
| `fused_hc_add_norm_prefill` | 48 | 128 | 0 | 10×128b | 8×128b | 4 |
| `gdn_wy_gather_out` (old) | 22 | 16 | 0 | 3×16b + 1×32b | 1×16b | 2 |
| `gdn_wy_gather_out` | 39 | 0 | 0 | 3×128b + 1×32b | 1×128b | 0 |
| `moe_group_merge` (unchanged) | 40 | 0 | 0 | 10×128b + 8×32b + 1×16b | 1×128b | 0 |

The fused projection has 192 `LDSM.16.M88.4` and 64 `MUFU.EX2` sites. Register/shared-memory pressure, barrier cost, and under-filled 64-row tiles on small prefill batches need on-device checks.

The original probe CLI SHA-256 was `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Following the operator's solver change, **all three published entries use Z3** and the default verify image, `verikernel-z3` SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. Existing dual certificates remain valid. The [deployment manifest](out_sm_120a/manifest.json) SHA-256 is `4a4dbca740e5eef949662e5b746145f0c954a814eaa90da54d27ea14ffd01682`. All 510 file digests checked; 99 of 102 records and their bound artifacts were unchanged. The [WY subset](out_sm_120a/qsa_score_wy_manifest.json) also binds the new gather.

| Entry | Independent Z3 obligations | Verification wall time | Contract / memory / sync / functional / numerics |
|---|---:|---:|---|
| `fused_hc_up_mix_prefill` | 757 | 73.618 s | PASS / PASS / PASS / PASS / PASS |
| `fused_hc_add_norm_prefill` | 131 | 14.260 s | PASS / PASS / PASS / PASS / PASS |
| `gdn_wy_gather_out` | 12 | 0.188 s | PASS / PASS / PASS / PASS / PASS |

## Numerical checks

A worktree-local Rust diagnostic called `verikernel::ptx::parse_ptx` and `sim::simulate_grid` on the published PTX with its full launch grid for each fixture. It compared **every output bit** with a scalar FP32 calculation, using round-to-nearest-even BF16, `mul_add`, the same RMS reduction order and an independent host evaluation of the split-exponent sigmoid in [common.rs](src/common.rs). No simulator dependency was added to either crate.

| Case | BF16 values checked | Mismatches |
|---|---:|---:|
| Up/mix, dense `T=1` | 2,048 | 0 |
| Up/mix, four nonzeros per activation row, `T=64` | 131,072 | 0 |
| Up/mix, dense `T=65`, full tile and one-row tail | 133,120 | 0 |
| Add + norm, `T=5`, updated `h` and `norm` | 40,960 each | 0 vs FP32 and previous PTX |
| WY gather, `T=4`, source rows `[64,3,63,1]`, all 32 heads | 16,384 | 0 vs FP32 and previous PTX |

Dense inputs used wrapping `u32` updates `seed=1664525*seed+1013904223` and `(int(seed>>27)-16)/denominator`. Seeds/divisors: mix `(1087/128,2317/128,7263/16)` for low, weight, norm; residual `(124/8,423/32,1263/16)` for h, y, weight with beta cycling `[0,0.33,0.9,1.654,2,0.013,1,1.22]`; WY `(124/16,203/16,123/16)` for attention, weight and projected input. The full-tile fixture used `low[r,k]=(k%64==r)`, `w[j,k]=((k+3j+5*floor(j/2048)+floor(k/64))%17-8)/4` and `norm_s=2^s`. These inputs make FP32 dot sums exact, isolating indexing, stream order and the epilogue.

Two useful controls: replacing the split sigmoid with host `1/(1+exp(-x))` matched every output at T=1 and 64, but differed at **2/133,120** cancellation-sensitive outputs at T=65 (maximum absolute difference `5.9604645e-8`). Restoring the prior BF16 projection rounding while keeping the split sigmoid changed **4,946/133,120** outputs at T=65 (maximum `0.001953125`). This second control isolates the rounding change, not the actual cuBLASLt reduction tree. These fixtures do not establish checkpoint parity.

## Package validation

Both crates passed `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`; the kernel crate passed 61 tests. `just audit package models/wt-wave14a-hc-prefill-fusion` passed. With `MAKOS_REQUIRE_VK_CERTS=1`, `MAKOS_MAX_MODEL_LEN=16384` and `QWEN4_PLE_ON_HOST=0`, each row passed 12 library tests, 26 `cpu_gate` tests and `makos verify --profile profiles/reference_sm120a.toml --check-artifacts` (102 modules, zero errors). Prior arena sizes were regenerated from `6f7afe7` under the same configuration.

| Tokens / sequences / slots | Prefill / grouped calls | All programs | Before arena B | After arena B |
|---|---:|---:|---:|---:|
| 8192 / 64 / 128 | 9,274 / 9,674 | 21,830 | 3,073,815,552 | 2,939,597,824 |
| 8192 / 96 / 160 | 9,274 / 9,674 | 21,830 | 3,262,297,088 | 3,128,079,360 |
| 4096 / 31 / 32 | 5,434 / 5,834 | 14,150 | 2,092,934,144 | 2,025,825,280 |

To reproduce the three builds without modifying deployment, from the model package root:

```sh
../../script/verify exec bash -ec '
  cd "$1/kernels"
  export VERIKERNEL=$PWD/target/release/verikernel-z3 CARGO_TARGET_DIR=$PWD/target
  cargo build --release --locked --offline
  for op in fused_hc_up_mix_prefill fused_hc_add_norm_prefill gdn_wy_gather_out; do
    target/release/qwen4-vk-kernels build --out target/check/$op --manifest-out check_manifest.json --filter $op
    for ext in ptx spec.json launch.json cubin cubin.vkcert.json candidate.json cand.json; do
      cmp target/check/$op/vk_$op.$ext out_sm_120a/vk_$op.$ext
    done
    p=out_sm_120a/vk_$op
    "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
      --ptx "$p.ptx" --spec "$p.spec.json" --launch "$p.launch.json" --timeout-ms 30000 --json
  done' _ "/workspace/models/${PWD##*/}"
```

Next hardware gate: compare checkpoint logits, routing and state on fresh, mixed and continuing prompts before benchmarking both prefill programs, especially small tails, and both decode programs on an allocated RTX PRO 6000. Capture L2 hit rates, actual device-memory bytes and whole-step CUPTI timings against the same baseline. No hardware or cloud allocation was made here.
