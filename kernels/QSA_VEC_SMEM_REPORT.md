# Vectorized QSA attention on `sm_120a`

This report describes the earlier four-row schedule. The [prefill optimization report](QSA_PREFILL_OPT_REPORT.md) supersedes the `vk_qsa_attention` entry; split decode retains the layout described below. Verification used Z3 **and** CVC5 for contract, memory, sync, functional and numerics. Verification times are `verify --solver dual` durations, not compile or GPU execution times. Load counts are static SASS instruction counts from `cuobjdump --dump-sass`.

| Symbol | Grid | Regs/thread | Spill bytes | Static SMEM bytes | Obligations | Verify ms | `LDG.E.128` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `vk_qsa_attention` | `[2,tokens,1]` | 40 | 0 | 4096 | 129 | 2548 | 3 |
| `vk_qsa_attention_split` | `[2,tokens,16]` | 40 | 0 | 4096 | 134 | 2572 | 3 |
| `vk_qsa_attention_reduce_gate` | `[16,tokens,1]` | 40 | 0 | 0 | 27 | 6448 | 3 |

All three passed independent verification of the published PTX, spec and launch binding with `verikernel` SHA-256 `56226ae456f78d0c08a8034035a2dbfd543e6414beddaffeb78475dd04d811f5`. The specs match the scalar versions byte for byte, and only the cubin hash changed in each candidate.

All blocks are `[256,1,1]`. Static SMEM is the PTX allocation reported by `ptxas -v` and the launch binding. `cuobjdump --dump-resource-usage` reports 5120 bytes for the 4096-byte tile including the cubin's extra 1024 bytes, with zero stack and local memory. No dynamic shared memory is requested.

## Layout and ABI

Each group of eight query heads shares a KV head. Warps 0–3 fetch K and 4–7 fetch V for a four-token group. Each lane loads eight adjacent BF16 channels, separating its four packed words into contiguous shared stripes. Barriers publish each tile and protect reuse. Tail producers clamp to the last valid row; consumers skip invalid positions. The three vector loads are Q, K and V. A full tile requests 4096 global K/V bytes instead of 32768 for independent warps. This is an 8× reduction in requested bytes for full tiles, not a measurement of cache misses, HBM traffic or speedup.

Split-KV uses `16 * token + blockIdx.z` to select the packed query, 33-entry page list and length. At one token this launches 32 blocks (256 warps). Each warp writes a normalized FP32 `out` vector; lane zero writes the natural-log partition sum to `lse` (`out_lse` in the spec).

The reducer keeps the original launch and parameter order. One warp covers all 256 channels; the other warps return. Each lane reads two FP32 vectors from `parts` and one packed BF16 gate vector from the upper half of `qg`. It preserves the active mask, normalized weighted sum, BF16 rounding before sigmoid gating and final BF16 store.

## CPU parity

`qsa::tests::staged_attention_matches_scalar_outputs_and_split_lse` compares all 16 query heads and all 256 channels at KV lengths 1, 5, 512 and 2051. It models noncontiguous page selection, packed BF16 staging, scalar striped and vector contiguous warp dots, tails, round-robin splitting and one-row inactive splits. Normalized FP32 outputs and per-split natural-log partition sums match the scalar schedule bit for bit on the signed BF16 grid. These inputs make the FP32 dots exact regardless of grouping. The test does not assert universal bit identity for arbitrary BF16 exponents, a reassociated split merge, or CPU versus GPU special functions. No GPU run or live graph swap was performed.

## Reproduction

In `kernels/` inside `./script/verify exec`, with `VERIKERNEL` pointing at the release CLI:

```sh
cargo run -- build --manifest-out qsa_vec_smem_manifest.json
for kernel in vk_qsa_attention vk_qsa_attention_split vk_qsa_attention_reduce_gate; do
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
        --ptx "out_sm_120a/$kernel.ptx" --spec "out_sm_120a/$kernel.spec.json" \
        --launch "out_sm_120a/$kernel.launch.json" --timeout-ms 30000 --json
    cuobjdump --dump-resource-usage "out_sm_120a/$kernel.cubin"
    cuobjdump --dump-sass "out_sm_120a/$kernel.cubin" | grep -c 'LDG\.E\.128'
done
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```
