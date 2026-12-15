# Small-N BF16 GEMV and vectorized hyper-connections · sm_120a

> Historical measurements and launch recipe. For current frame strides, dispatch and cubins, see the [decode report](DECODE_REPORT.md) and [deployment ABI](../KERNEL_ABI.md).

All seven entries in [gemv_smalln_manifest.json](out_sm_120a/gemv_smalln_manifest.json) passed **contract, memory, sync, functional and numerics** with both Z3 and CVC5 and compiled with zero spill bytes. A second build reproduced every file byte-for-byte. Verification times below are CPU `--verify-only` durations, **not GPU execution times**. Instruction counts are static `cuobjdump --dump-sass` counts per cubin.

| Symbol | Grid | Block | Regs/thread | Shared B | Spill B | Verify ms | LDG.E.128 | STG.E.128 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `vk_decode_gemv_bf16_k256_1r` | `[n,m,1]` | `[32,1,1]` | 18 | 0 | 0 | 29 | 2 | 0 |
| `vk_decode_gemv_bf16_k512_1r` | `[n,m,1]` | `[64,1,1]` | 20 | 8 | 0 | 31 | 2 | 0 |
| `vk_decode_gemv_bf16_k2048_1r` | `[n,m,1]` | `[256,1,1]` | 20 | 32 | 0 | 36 | 2 | 0 |
| `vk_decode_gemv_bf16_k4096_1r` | `[n,m,1]` | `[512,1,1]` | 26 | 64 | 0 | 45 | 2 | 0 |
| `vk_decode_gemv_bf16_k8192_1r` | `[n,m,1]` | `[1024,1,1]` | 38 | 128 | 0 | 62 | 2 | 0 |
| `vk_hc_add` | `[4*tokens,1,1]` | `[256,1,1]` | 31 | 0 | 0 | 19 | 2 | 1 |
| `vk_hc_mix` | `[tokens,1,1]` | `[256,1,1]` | 40 | 0 | 0 | 50 | 8 | 1 |

## Dispatch and coverage

Each `Linear` weight fixes `[n,k]` at graph construction. A Makos launch stores **one** inclusive `when` range; chaining two calls replaces the first. `Ops` therefore selects the GEMV by static shape and reserves `when` for `m`. The native ABI is `(x, w, out, n, m)`, where `m` is the packed row count (sequence count at the LM head).

| K | `when(m, 1, 8)`, N ≤ 1024 | `when(m, 1, 8)`, N > 1024 | `when(m, 9, 4096)` |
|---|---|---|---|
| 256, 512, 2048 | One weight row per CTA | Eight weight rows per CTA | cuBLASLt `X Wᵀ` |
| 4096, 8192 | One weight row per CTA | One weight row per CTA | cuBLASLt `X Wᵀ` |

The [deployment manifest](out_sm_120a/manifest.json) contains only graph-reachable entries. K=256 occurs only with N=8192 and K=512 only with N=2048, so their `_1r` cubins are certified candidates, not unused graph ops. The package tests cover N=1024/1025 for all K, both sides of the M split, and every one of the 645 dense calls in each program against the actual weight buffer. At K=2048 the checkpoint has 250 small-N and 73 large-N calls per program, including the vocabulary head in the latter.

## What changes on device

- Each `_1r` lane reads one aligned 16-byte vector from each of `x` and `w`, accumulates eight products in FP32 and reduces by warp butterfly. Only warp sums enter shared memory; one warp needs none. Thread zero stores one BF16 output. For M=1, N=256 now launches 256 rather than 32 CTAs, N=4 launches four rather than one, and N=1 still has just one CTA but parallelizes K across the block. At K=4096, N=2048, the change is 256 to 2048 CTAs, 56 to 26 registers per thread, and 16,384 to 64 shared bytes per CTA. With no shared activation staging, the one-row path relies on cache reuse between CTAs. The FP32 summation order differs from the eight-row variant; certification is not a bitwise logits comparison.
- `hc_add` retains `(h, y, inject, tokens)` and the same contiguous BF16 storage. Its proof views adjacent 256-channel tiles as 2048-channel rows. Each thread loads eight values each from `h` and `y`, reuses a scalar injection coefficient (`LDG.E.U16`) for eight FP32 updates and stores a single BF16 vector. `hc_mix` preserves the four-stream accumulation order and sigmoid implementation. At 4096 tokens the grids shrink from 131,072 to 16,384 CTAs and from 32,768 to 4,096 CTAs respectively. Vectorization reduces instruction count, not payload bytes.

For comparison, the existing eight-row cubins were reverified without changes. All use grid `[cdiv(n,8),m,1]`, block `[256,1,1]`, scalar BF16 output stores and zero spills.

| Symbol | Regs/thread | Shared B | Verify ms | LDG.E.128 | Deployment |
|---|---:|---:|---:|---:|---|
| `vk_decode_gemv_bf16_k256` | 25 | 1024 | 41 | 1 | Yes |
| `vk_decode_gemv_bf16_k512` | 39 | 2048 | 51 | 2 | Yes |
| `vk_decode_gemv_bf16_k2048` | 40 | 8192 | 534 | 9 | Yes |
| `vk_decode_gemv_bf16_k4096` | 56 | 16384 | 1702 | 18 | No |
| `vk_decode_gemv_bf16_k8192` | 56 | 32768 | 4439 | 36 | No |

## Reproduction

From the shared checkout root, using the worktree-local verifier:

```sh
./script/verify exec bash -ec '
cd /workspace/models/qwen4-35b-a3b-sm120/kernels
export VERIKERNEL=$PWD/target/release/verikernel
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out out_sm_120a --manifest-out gemv_smalln_manifest.json
$bin build --out out_sm_120a --manifest-out gemv_smalln_manifest.json --verify-only
for f in out_sm_120a/vk_decode_gemv*.cubin out_sm_120a/vk_hc_{add,mix}.cubin; do
  echo "$f"
  cuobjdump --dump-sass "$f" | grep -E "LDG\\.E|STG\\.E"
done
cargo test --offline --locked'
./script/dev exec bash -ec '
cd /workspace/models/qwen4-35b-a3b-sm120
export MAKOS_REQUIRE_VK_CERTS=1
cargo test --lib
cargo test --test cpu_gate'
just audit package models/qwen4-35b-a3b-sm120
```

These checks are CPU-only. GPU parity and a new CUPTI profile are still needed to measure the tiny-N calls, compare K=4096 implementations, and assess `decode_b1_ctx512` and `prefill_q4096` latency.
