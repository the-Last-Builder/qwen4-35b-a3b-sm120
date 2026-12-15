# Gated DeltaNet WY prefill: 16-column chunk steps on `sm_120a`

**Result:** [the serving graph](../src/steps.rs) now issues one fused chunk step instead of two recurrent kernels, then unpacks valid rows. With one 4,096-token sequence this removes **1,920 launches**, eliminates the global `V_new` workspace, and raises the projection grid from **64 to 256 CTAs**. The step uses **39 registers/thread**, 12 KiB of declared shared memory and **zero spills**. The four changed WY entries passed all five domains with both Z3 and CVC5. The longest independent verification took **17.289 s**.

**No post-change GPU timing or logits measurement is available.** The 15–20 ms target applies to the old 81.743294 ms subtotal, not to all WY operations. The measurements below are for the baseline only.

## Baseline: one sequence, 4,096 tokens, 30 GDN layers

The read-only `.cache/qwen4-pro6000-results/cupti_wave5_prefill_q4096.json` reports 8,475 kernels, 369.682453 ms elapsed, 343.944796 ms busy and 25.737657 ms of gaps (6.962%). Its top 20 contain only **five** `gdn_wy_*` entries (marked `*`). The referenced raw `wave5_bench_prefill_q4096.cupti.json` has 75 operation aggregates, including all 16 WY entries. The five overlapping times agree. Percentages use **busy** time, not elapsed time.

| `gdn_wy_` suffix | Calls | Total ms | Mean µs | Busy |
|---|---:|---:|---:|---:|
| `prefix` | 30 | 0.533794 | 17.793 | 0.155% |
| `pack_chunk_fast` * | 30 | 10.063388 | 335.446 | 2.926% |
| `gram` | 30 | 4.276357 | 142.545 | 1.243% |
| `scale_tril` | 30 | 2.256062 | 75.202 | 0.656% |
| `tril_inv2` | 30 | 0.101567 | 3.386 | 0.030% |
| `tril_inv4` | 30 | 0.121251 | 4.042 | 0.035% |
| `tril_inv8` | 30 | 0.234942 | 7.831 | 0.068% |
| `tril_inv16` | 30 | 0.690236 | 23.008 | 0.201% |
| `tril_inv32_product` | 30 | 0.853470 | 28.449 | 0.248% |
| `tril_inv32` | 30 | 0.760098 | 25.337 | 0.221% |
| `tril_inv64_product` | 30 | 3.082754 | 102.758 | 0.896% |
| `tril_inv64` | 30 | 2.713241 | 90.441 | 0.789% |
| `transform` * | 30 | 5.629666 | 187.656 | 1.637% |
| `vnew_out` * | 1,920 | 57.127432 | 29.754 | 16.609% |
| `state_update` * | 1,920 | 14.552474 | 7.579 | 4.231% |
| `unpack_out` * | 1,920 | 4.576354 | 2.384 | 1.331% |

Batch-parallel operations took **31.316826 ms**, including 8.557559 ms across the eight inverse launches per layer. The recurrent pair took **71.679906 ms**. Adding unpack gives **107.573086 ms** across 6,150 WY launches (31.276% busy). Pack plus the recurrent pair accounted for **81.743294 ms** (23.766% busy). The old external `gdn_matrix_load` and `gdn_matrix_commit` adapters took 0.064799 ms (33 calls including three sentinel clears) and 0.058945 ms (30 calls), respectively; compare their replacements separately.

## What changed and why

**Pack.** Baseline `cuobjdump -sass` shows five `LDG.E.128` and twelve `STG.E.128` sites. The problem was not missing vector instructions. A half warp processed one row, with lanes 32 bytes apart on each 16-byte FP32 access; each instruction touched only half of each 32-byte sector. More importantly the old kernel wrote **six FP32** `[chunks,32,64,128]` arrays plus chunk decay, not three BF16 arrays. At 64 chunks the logical stores total **402,661,376 bytes/layer**, or **12.080 GB** for 30 layers, before any reads.

The new [pack](src/gdn_wy.rs) uses one warp per row. Each lane loads four adjacent FP32 Q and K elements and two BF16 pairs for V; the four FP32 vector stores now have a 16-byte lane stride. Keep `Q`, `K`, `W_raw` and `U_raw`, but store `exp(prefix[t])` and `exp(min(prefix[63]-prefix[t],0))` just once per row, by lane zero. The depth step applies those factors **before** each FP32 product. Only thread zero in the final tile writes chunk decay, from row 63. The 4,097-row sentinel and 96-chunk indexed capacities are unchanged. Logical stores fall to **269,492,224 bytes/layer** or **8.085 GB** for 30 layers. At 1.792 TB/s, even those stores alone would take 4.51 ms if fully written to DRAM. A 2 ms pack estimate based on 3 GB is not a credible bandwidth model for this ABI. These are payload counts, not measured DRAM transactions.

**Recurrent grid.** The old 512-thread projection used 72 registers and 40 KiB shared per CTA. Its 64 CTAs could occupy at most 64 of 188 SMs, and its 128-CTA state update could occupy at most 128. The new grid `[seqs,32,8]` has enough CTAs to reach all SMs at `seqs=1`; that does not imply full achieved occupancy. For CTA `z`, four consecutive threads cover the 16 columns `16*z..16*z+15` of a row. A thread owns four output elements and eight state elements (rows `r` and `r+64`). State and residual use separate component planes in shared memory. Two CTA barriers publish the 8 KiB old state and then the 4 KiB residual. The projections and state update retain increasing-index FP32 FMA chains, separate deltas, and no extra rounding boundary:

```text
V_new = U - W @ S
O     = (q_decay * Q) @ S + A_qk @ V_new
S'    = chunk_decay * S + (k_decay * K)^T @ V_new
```

One residual read feeds attention and both state rows. No CTA depends on another column slice. One logical `V_new` write and one read per depth alone would have moved 4.027 GB across the workload. The narrower CTAs duplicate some coefficient reads, and the inner loops use scalar global loads for coefficients. Cache hit rates and latency hiding need hardware measurement. The proof uses two 64-term contractions per projection instead of 128 rank-one expansions; the PTX carries the same accumulator between halves. The old projection proof alone was [830 s](QSA_SCORE_WY_REPORT.md).

**State layout and ordering.** The load and commit adapters permute the inner tile axes once per layer, within the existing physical 8 KiB transfer-code ABI. Physical state remains row-major, including for direct decode. Compact state is `[batch_seqs+1,32,8,128,16]` (last two axes flattened in the [certified ABI](../KERNEL_ABI.md)). `seq_slots=batch_seqs+1` is symbolic, range 2–32, independent of `seqs` at a later, shorter depth. The adapters use `heads=32*(batch_seqs+1)` and physical `seq_slots_m1=per_seq_slots_m1`. Reserved source codes yield zeros; destination zero suppresses commit. The original load adapter still clears the three sentinel buffers. The step guards nonzero, in-range, unique slots; reset skips the old state and both projections but not U, attention or the new state update. `depth_active` gates the step and unpack together. Mixed sequences keep their compact slots when shorter sequences drop out. Scatter precedes workspace reuse and the next depth.

**Precision and dispatch.** `makos/step/src/ir.rs` exposes `LaunchAction::Gemm` with `m,n,k` but no batch dimension or strides. A flat GEMM cannot express independent head products without changing the operands or launch count. `verikernel/dsl/PUBLIC_API.rs` exposes `MmaAcc::mma_bf16` (`m16n8k16`, BF16 operands and FP32 accumulation), not this all-FP32 recurrence. Rounding W, Q, K, state or residuals to BF16 to use HMMA would change the contract. No reduced-precision path or core change was introduced.

## Certification and verification

The two physical matrix adapters were rebuilt and all four entries reverified with VeriKernel SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. The adapters index 7,880 chunks per 64,552,960-byte sequence frame; the compact chunk step has no physical frame stride. The [subset manifest](out_sm_120a/qsa_score_wy_manifest.json) also contains the byte-identical QSA score; the [deployment manifest](out_sm_120a/manifest.json) contains 97 graph-reachable entries. Deployment manifest SHA-256: `ad4750ca228daac2245efb0452bf8af23d182a0365761f993bb8cf86db6a2872`.

All four changed entries passed independent `verify --solver dual` on the published inputs: **20/20** domain results (contract, memory, sync, functional, numerics), **195 obligations**, no failures. Times are CPU proof times. LDG/STG counts are static 128-bit SASS sites, not executed transactions.

| `vk_gdn_wy_` suffix / OpSpec | Grid | Threads | Shared KiB | Regs | Spill bytes | Verify ms | Obligations | LDG / STG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [matrix_load](out_sm_120a/vk_gdn_wy_matrix_load.spec.json) | `heads,8,1` | 512 | 0 | 15 | 0 | 308 | 12 | 1 / 1 |
| [pack_chunk_fast](out_sm_120a/vk_gdn_wy_pack_chunk_fast.spec.json) | `chunks,32,8` | 256 | 0 | 36 | 0 | 107 | 43 | 2 / 4 |
| [chunk_step](out_sm_120a/vk_gdn_wy_chunk_step.spec.json) | `seqs,32,8` | 256 | 12 | 39 | 0 | 17,289 | 126 | 3 / 3 |
| [matrix_commit](out_sm_120a/vk_gdn_wy_matrix_commit.spec.json) | `heads,8,1` | 512 | 0 | 14 | 0 | 59 | 14 | 1 / 1 |

Shared figures are the launch declarations. `cuobjdump -res-usage` reports 13,312 bytes for the chunk step including the additional 1 KiB, with zero stack and local bytes. CPU arithmetic tests measured maximum absolute errors of `5.960464478e-8` for reconstructed pack outputs vs scalar packing, **0** for tiled output and committed state vs separate projections/update (null, reset and carry), and `1.676380634e-8` output / `1.788139343e-7` state for chunked WY vs sequential recurrence. These tests are not GPU runs. Both crates passed format and all-target Clippy checks; 45 kernel tests, 11 package library tests and all 20 strict CPU gate tests passed, as did the package redline audit.

## Reproduction

From the shared workspace root, with the pinned CLI installed in the package's `kernels/target/release`:

```sh
pkg=models/qwen4-35b-a3b-sm120
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out target/wy --manifest-out qsa_score_wy_manifest.json
  cmp target/wy/qsa_score_wy_manifest.json out_sm_120a/qsa_score_wy_manifest.json
  "$bin" build --out target/wy --manifest-out qsa_score_wy_manifest.json --verify-only
  for op in matrix_load pack_chunk_fast chunk_step matrix_commit; do
    x=out_sm_120a/vk_gdn_wy_$op
    "$VERIKERNEL" verify --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" \
      --solver dual --require contract,memory,sync,functional,numerics --timeout-ms 30000 --json
    cuobjdump -sass "$x.cubin" | grep -Eo "(LDG|STG)\.E\.128" | sort | uniq -c
  done
  cargo test --offline --locked -- --nocapture
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo test --offline --locked --lib --test cpu_gate
' sh "$pkg"
just audit package "$pkg"
```

On an allocated RTX PRO 6000, compare logits, committed state and continuation decode against the baseline for reset, mixed tails and full chunks. Reprofile the same 4,096-token workload: compare `pack_chunk_fast + chunk_step` against **81.743294 ms**, and check the full step including both adapters and unpack. For example, with 6 ms of pack time the target would require the 1,920 steps to average **4.69–7.29 µs** each; this is a measurement criterion, not a forecast.
