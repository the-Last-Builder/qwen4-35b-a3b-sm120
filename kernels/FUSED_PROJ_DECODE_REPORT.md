# Packed BF16 projections and direct decode on `sm_120a`

This report describes `87560e8` before grouped decode. See the [package README](../README.md) for integrated call counts and workspace.

**280 fewer dense calls per program, with no standalone split calls.** The baseline is `7d83e39`. The deployment manifest SHA-256 at that revision was `15795e15aa68a3dd576f5cb390ca628c9fdb24ea386e4d3312e4d0562a138946`. The numbers below are graph counts, planner sizes, static instructions and CPU proof times. **No GPU was allocated.** They do not establish GPU latency, memory bandwidth or a speedup.

## Graph and weight layout

[Weight declarations](../src/weights.rs) concatenate checkpoint tensors along output axis zero. The [graph](../src/steps.rs) passes the packed result directly to each consumer. Ranges are half-open BF16 element offsets within a token row, in binding order.

| Sites and shared input | Weight `[N,K]` | Columns | Calls before → after |
|---|---|---|---:|
| 30 GDN, `mixed` | `[12352,2048]` | QKV `0:8192`, Z `8192:12288`, A `12288:12320`, B `12320:12352` | 120 → 30 |
| 10 QSA, `mixed` | `[9856,2048]` | Q with gate `0:8192`, K `8192:8704`, V `8704:9216`, index QK `9216:9856` | 40 → 10 |
| 40 MoE, `mixed` | `[1280,2048]` | shared gate `0:512`, shared up `512:1024`, router `1024:1280` | 120 → 40 |
| 80 HC, `normalized` | `[260,8192]` | down `0:256`, inject `256:260` | 160 → 80 |
| Other BF16 projections | unchanged | 81 up, 1 final down, 40 attention out, 40 shared down, 40 scalar router, 2 PLE, 1 vocabulary | 205 → 205 |
| **Total** | | | **645 → 365** |

At the 4,096-token limit, all graph calls including inactive WY guards change from **1,501 → 1,221** in `decode`, **5,935 → 5,655** in `prefill`, and **6,415 → 6,135** in `prefill_grouped`. These are not CUPTI sublaunch counts. Each dense op still selects a single GEMV at M=1 or cuBLASLt `X Wᵀ` at M≥2. M is `tokens` except for the vocabulary head, where it is `seqs`. Thus b1 uses 365 GEMVs, b16 uses 365 GEMMs, and a single-sequence 1K/4K prefill uses 364 GEMMs plus the head GEMV.

- GDN decode addresses the packed QKV prefix in place. Prefill's indexed convolution requires a dense QKV/history table: the existing log-gate launch copies only QKV using 16-byte vectors before the history adapter runs. This adds a logical 3.75 GiB of read plus write traffic across 30 layers at 4,096 tokens, not necessarily DRAM traffic. Both output paths read Z directly from the packed rows. QSA reads all slices with the 19,712-byte pitch, including the indexed key at column 9,728. Layer-local buffers let the planner reuse storage.
- `moe_route` and `swiglu` share the 1,280-column tensor. The separate `[1,2048]` gate preserves the aligned pitch without padding or duplicating weights. It already uses a single 256-thread CTA at b1. The two HC projections previously consumed the exact same normalized buffer. The replacement SiLU also copies out four unscaled injection values. The previous attention injection is consumed before the MLP overwrites it. The final read-only mixer has no injection. HC uses a 520-byte result pitch; no padding was added.
- The real checkpoint gate resolved **62,460 distinct tensors, 58,351,282,434 bytes**, unchanged. The three CPU hash tensors are outside this weight plan. At 4,096 tokens, 31 sequences, 16,384 positions and 128 slots the planner reports **1,769,944,064 bytes (1.648 GiB)**, 109,104,128 bytes below 1.75 GiB. The previous arena was 1,747,891,200 bytes. This is not a measured GPU peak or a bound for larger context limits.

## Decode kernels

**GEMV.** K=2048 streaming calls increase from 73 to 83 while K=2048 one-row calls drop from 250 to 40. K=8192 one-row calls fall from 161 to 81. For N=12,352 / 9,856 / 1,280 / 248,320, `cdiv(n,4)` gives 3,088 / 2,464 / 320 / 62,080 CTAs at M=1. Four independent warps stream 128-bit vectors with no shared memory or barrier. Hard register caps of 48 and 64 spilled on the original unroll. Two iterations over half a row preserve the eight accumulation chains, reduce registers **70 → 40**, and keep eight static `LDG.E.128` and 32 `FFMA` sites in a twice-executed loop. The 83 calls cover 3,190,292,480 logical weight bytes, including 1,017,118,720 for the head. Logical bandwidth needs measured elapsed time; neither the register count nor the aggregate projection time gives head bandwidth.

**Direct recurrence.** Grid `[32,T,4]`, block `[32,1,1]` launches 128 CTAs at b1 and 2,048 at b16 instead of 32 and 512. Lane `l` owns `j=32*ctaid.z+l`. Each warp covers an aligned 128-byte segment per row, loading 16 rows at a time. The per-column FP32 FMA order, position-zero reset, null protection and one head-ID load before both loops are preserved. Two state reads and one write still occur per active element (180 MiB logical matrix traffic at b1). The 64 KiB head view remains `985*seq_slots_m1+32` heads with host `per_seq_slots_m1` and a 64,552,960-byte frame stride. No shared memory or barriers. A 128-thread four-row-stripe trial required cross-warp partial sums, changed reduction order and was inconclusive in the functional proof for shared loads. It is not shipped.

**HC mix.** At `84d9f26` eight 256-thread CTAs per token computed one channel per thread. The previous eight 32-thread CTAs did eight channels per thread: 32 static `MUFU.EX2` sites and 39 registers. This reduced available warps per token from 64 to eight and increased per-thread work. The new 16 CTAs of 128 threads restore 64 warps with four `MUFU.EX2` sites and 17 registers, as in the historical scalar kernel. The four-stream accumulation order, split exponent, rounded reciprocal and final BF16 cast are unchanged. This is a plausible explanation for the short-batch regression, not a measured cause. Scalar loads trade vector width for parallelism; check large prefill separately.

## Certification and static SASS

All **98** deployed kernels passed both compilation and separate verification of **contract, memory, sync, functional and numerics** with Z3 and CVC5. The rebuilt deployment files matched byte-for-byte. All have zero spill bytes; no `.cu` sources. VeriKernel CLI SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Only changed symbols are listed. `LDG` and `STG` are static `cuobjdump --dump-sass` sites, with 128-bit sites in parentheses. Verify ms are CPU `--verify-only` durations.

| Symbol | Regs | Spill B | LDG (128) | STG (128) | Verify ms |
|---|---:|---:|---:|---:|---:|
| `vk_decode_gemv_bf16_k2048` | 40 | 0 | 8 (8) | 1 (0) | 627 |
| `vk_gdn_conv_decode_direct` | 27 | 0 | 12 (0) | 4 (0) | 159 |
| `vk_gdn_gates` | 20 | 0 | 4 (0) | 2 (0) | 60 |
| `vk_gdn_log_gates` | 20 | 0 | 5 (1) | 3 (1) | 77 |
| `vk_gdn_output_bf16` | 20 | 0 | 3 (0) | 1 (0) | 52 |
| `vk_gdn_recurrent_decode_direct` | 40 | 0 | 49 (12) | 17 (0) | 885 |
| `vk_hc_mix` | 17 | 0 | 8 (0) | 1 (0) | 53 |
| `vk_hc_silu_inject` | 18 | 0 | 2 (0) | 2 (0) | 60 |
| `vk_moe_route` | 33 | 0 | 10 (0) | 2 (0) | 4369 |
| `vk_qsa_attention_gate_bf16` | 14 | 0 | 2 (0) | 1 (0) | 74 |
| `vk_qsa_attention_reduce_gate` | 40 | 0 | 7 (3) | 1 (1) | 6409 |
| `vk_qsa_index_decode` | 16 | 0 | 4 (0) | 2 (0) | 91 |
| `vk_qsa_index_prefill` | 26 | 0 | 10 (0) | 2 (0) | 75 |
| `vk_qsa_iq_rope` | 25 | 0 | 10 (0) | 4 (0) | 87 |
| `vk_qsa_k_rope` | 34 | 0 | 18 (0) | 8 (0) | 152 |
| `vk_qsa_kv_scatter` | 18 | 0 | 4 (2) | 2 (2) | 85 |
| `vk_qsa_q_rope` | 34 | 0 | 18 (0) | 8 (0) | 136 |
| `vk_swiglu` | 16 | 0 | 2 (0) | 1 (0) | 43 |

## Checks and limits

The kernel tests check generated sources and certificates, launch geometry, packed slice boundaries, scalar/vector access sites and activation rounding. The package tests check binding order at all 160 sites, shapes, input buffers, dispatch guards, state offsets, workspace and real checkpoint metadata. The [ABI](../KERNEL_ABI.md) lists native parameter order, shapes and grids.

A worktree-local CPU `simulate_grid` spot check compared the previous and new PTX on seeded finite inputs. The three-row packed consumers matched the original kernels fed their respective dense slices, including router IDs/weights, QSA gates and state, GDN gates, QKV, convolution history and output. HC mix matched all 12,288 output bytes; the new HC SiLU matched 1,536 low-rank bytes and copied all 24 injection bytes. For slots `[2,1,0]` at positions `[5,0,0]`, direct recurrence matched all 49,152 output bytes and the full 131,203,072-byte matrix view, including null and gap bytes. The streaming GEMV matched the previous streaming GEMV for 1,025 rows, including a partial CTA. These checks isolate kernels, **not** end-to-end logits.

Concatenation preserves input and weight bits, not necessarily floating-point evaluation order. Formerly narrow K=2048 outputs now use the streaming warp reduction at b1, and cuBLASLt can choose different algorithms for new N. Before deployment on an allocated RTX PRO 6000, compare fresh/continued state, routes and logits, then profile warm b1/b16 and 1K/4K runs against the same baseline. Check the HC N=260 GEMM, the QKV prefix traffic and the head's effective bandwidth explicitly.

Reproduce from the shared checkout root using the worktree-local CLI:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave7-fused-proj/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out target/deploy --manifest-out manifest.json
$bin build --out target/deploy --manifest-out manifest.json --verify-only
for f in target/deploy/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
cargo test
cuobjdump --dump-sass out_sm_120a/vk_gdn_recurrent_decode_direct.cubin'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave7-fused-proj
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --lib
MAKOS_MODEL_DIR=/models/Qwen4-35B-A3B-FP8 cargo test --test cpu_gate -- --nocapture'
just audit package models/wt-wave7-fused-proj
```
