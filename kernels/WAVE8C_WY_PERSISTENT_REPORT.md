# Gated DeltaNet WY prefill: persistent-state experiment and certified schedule

**Result:** the approved verifier could not certify the persistent loop or the fused one-chunk HMMA prototype. The serving graph keeps **two launches per active depth** and FP32 recurrent state. The published changes reduce intermediate storage, use two asynchronous copy groups, and fuse the output gather with RMS normalization and gating. The 4K workspace is **1,384,473,600 bytes**, 136 MiB below the previous package's documented 1,527,079,936 bytes. Prefill issues 30 fewer calls, not 3,810 fewer. Decode is unchanged.

**No new GPU timing was measured.** The 16–20 ms at 4K and 4 ms at 1K are targets, not results. Neither logical bytes nor certification times predict latency. No external GPU service was used.

## Baseline

All `gdn_wy_` entries in the read-only `.cache/qwen4-pro6000-results/wave7_bench_prefill_q{1024,4096}.cupti.json` `op_hotspots` arrays, sorted by 4K `total_ns`. The six entries above 1.5 ms at 4K all changed. The eight inverse entries total **4.147025 ms** at 4K; none exceeds 0.87 ms. They retain the existing FP32 block solves and final BF16 inverse.

| Suffix | Calls 1K / 4K | 1K ms | 4K ms |
|---|---:|---:|---:|
| `project_mma` | 480 / 1920 | 1.836032 | 10.496836 |
| `update_mma` | 480 / 1920 | 2.335576 | 9.832061 |
| `pack_chunk_fast` | 30 / 30 | 0.530141 | 6.985805 |
| `transform_mma` | 30 / 30 | 0.534206 | 2.928117 |
| `gram_mma` | 30 / 30 | 0.501986 | 2.335446 |
| `gather_out` | 30 / 30 | 0.585214 | 2.302778 |
| `prefix` | 30 / 30 | 0.553791 | 0.946141 |
| `tril_inv32_product` | 30 / 30 | 0.314306 | 0.862108 |
| `inverse` | 30 / 30 | 0.222815 | 0.796095 |
| `tril_inv32` | 30 / 30 | 0.263710 | 0.755359 |
| `tril_inv16` | 30 / 30 | 0.274591 | 0.699035 |
| `inverse_product` | 30 / 30 | 0.165762 | 0.622493 |
| `tril_inv8` | 30 / 30 | 0.105666 | 0.228991 |
| `matrix_commit` | 30 / 30 | 0.123613 | 0.160192 |
| `tril_inv4` | 30 / 30 | 0.060287 | 0.115521 |
| `matrix_load` | 30 / 30 | 0.092676 | 0.090878 |
| `tril_inv2` | 30 / 30 | 0.047748 | 0.067423 |
| **WY** | **1410 / 4290** | **8.548120** | **40.225279** |

The old `gdn_output_bf16` cost an additional 0.614847 / 2.468215 ms. The new `gdn_wy_gather_out` includes that work. Compare against **9.162967 / 42.693494 ms** for the same scope, and report full-step span as well. The WY-prefixed call totals themselves do not decrease.

## Why the launch pair remains

The [graph](../src/steps.rs) presents a shrinking, depth-major prefix of compact sequences to each launch. For one 4K sequence, `30 layers × 64 depths × 2 launches = 3,840`. In-place state updates must complete before the next depth reads the mirror. The FP32 matrix has 2,097,152 bytes per active sequence. At 4K the logical read and write total is 8,053,063,680 bytes, not a measurement of HBM traffic; L2 can serve repeated accesses.

* The CLI rejected an OpSpec `scan` node (`InvalidSpecJson`). A reduced PTX loop carrying `S = fma(D,S,X)` for **two** iterations, with the two updates explicitly expanded in `exact_algebraic` math, passed contract, memory, sync and numerics but returned `OpaqueFunctionalExpr` for the loop-carried register. Ordinary reduction loops do not suffice for this recurrence.
* The one-depth `vk_gdn_wy_recurrent_mma` experiment assigned one `[128,16]` FP32 strip to each of 256 CTAs per sequence. Four warps retained FP32 values in registers, staged BF16 state and residuals locally, and reused asynchronously copied panels for 56 `mma.sync` sites. Of five domains, four passed; functional was inconclusive after 804 obligations. The diagnostic was `mma B[0] must be a 4-byte global load or ldmatrix fragment`. The verifier did not recognize `ldmatrix` from the locally converted, shared-stored operands as a certified MMA source. Neither prototype is published. No solver checks were disabled and no unproved fused kernel is dispatched.

## Published changes

* [Pack](src/gdn_wy.rs) already wrote **five BF16 panels**, not five FP32 panels. The earlier layout duplicated Q and K across each pair of value heads. The new `[chunks,16,8]` grid gives each half CTA one value head; each half writes four disjoint Q/K rows. Each thread forms eight consecutive tokens of raw W, raw U and suffix-scaled K in registers and uses three `STG.E.128` stores. No shared transpose or CTA barrier remains. Logical pack stores, including decay, fall from **5,033,410,560 to 4,026,777,600 bytes** over 30 layers at 4K. This is a 20% cut, not 50%. Extra scalar reads, strided vector stores, and the increase from 40 to 64 registers/thread make device measurement important.
* [Gram and projection](src/gdn_wy/mma.rs) read compact Q/K at `value_head / 2`; gates and states remain head-specific. They commit two K=64 groups and wait at each half, down from four K=32 barriers. Transform and update also use two `cp.async` groups. The compact input does not eliminate per-CTA rereads.
* With `B` denoting BF16 round-to-nearest and `p` the log prefix, transform emits `W = B(T @ W_raw)` and `U = B(T @ U_raw)`. Projection produces `V_new = B(U - W @ B(S))` and `prior = B(exp(p) * (Q @ B(S)))`. Update computes `O = B(prior + A_qk @ V_new)` and `S' = exp(p_last) * S + K_tailᵀ @ V_new`. **U and prior add rounding boundaries**. O moves the existing pre-RMS BF16 boundary to the producer. Contractions accumulate in FP32. The matrix decay and update use FP32, the projection mirror alone is rounded, and only FP32 state is committed.
* [Gather](src/gdn.rs) now consumes contiguous `[chunk,head,token,feature]` BF16 rows and the inverse row map. It directly applies RMS normalization, learned weight and sigmoid gate to produce BF16 projection input. There is no intermediate FP32 scatter into the QK workspace or separate prefill output launch. The [ABI](../KERNEL_ABI.md) records the changed strides. The grouped 4K program has **6,025** calls versus 6,055.

For a full, unpadded workload let `N = tokens × 32 × 128 × 30`. Counting only the changed tensor boundaries: pack saves `2N` store bytes; U, prior and O each save `4N` bytes over one write and one read; removing the separate FP32 gather destination saves another `8N`. This **22N** accounting is 11.07 GB at 4K / 2.77 GB at 1K. It excludes source loads, sector amplification and cache behavior. It does **not** include a state traffic reduction.

## Certification and parity

CLI SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Deployment [manifest](out_sm_120a/manifest.json) SHA-256 `09aab6f8efcfe8aa0fb69311d9e59a9e6313d72110f421c4ff00a77a0f113f2c`. All 78 files of the freshly built [subset](out_sm_120a/qsa_score_wy_manifest.json) matched the published files. Independent `verify --solver dual` passed contract, memory, sync, functional and numerics on all six changed entries (**30/30**, **1,409 obligations**). No `.cu` sources. Static HMMA counts and shared bytes below come from `cuobjdump`; every entry had zero stack and local bytes.

| `vk_gdn_wy_` suffix | HMMA.16816 | Regs | Shared bytes | Spill bytes | Obligations |
|---|---:|---:|---:|---:|---:|
| `pack_chunk_fast` | 0 | 64 | 0 | 0 | 160 |
| `gram_mma` | 32 | 48 | 25600 | 0 | 256 |
| `transform_mma` | 16 | 42 | 13312 | 0 | 116 |
| `project_mma` | 32 | 44 | 25600 | 0 | 202 |
| `update_mma` | 24 | 56 | 17408 | 0 | 654 |
| `gather_out` | 0 | 22 | 1040 | 0 | 21 |

`gdn_wy_mma_four_chunks_match_fp32_reference` now enforces absolute maxima of **2e-4 output / 2.5e-3 state**. Fresh and carried cases at lengths 1, 7, 19, 63, 64, 141 and 256 measured **1.717247069e-4 / 2.112284303e-3**. The unrounded control measured 2.142041922e-8 / 1.788139343e-7.

A separate worktree-local `verikernel::sim::simulate_grid` diagnostic executed the **published PTX**, including load/commit, prefix, pack, Gram, all inverse stages, transform, project, update and fused gather. It restricted the grids to two value heads sharing one Q/K head, with distinct initial matrices in physical slot one, different gates and values, four full chunks and reversed gather rows within each chunk. The deterministic seed was `0x41de1234`. Against sequential FP64 decay, key projection, rank-one update and readout, the running absolute maxima were **1.717237005e-4 output / 1.664918948e-3 state**; the final physical matrix differed by at most **6.161200552e-4**. With unit RMS weights and zero gate logits the gathered BF16 values matched the CPU calculation from the simulated O exactly. This diagnostic added no production dependency. These are finite fixtures, not a universal error bound, checkpoint-logits comparison or full-grid hardware test.

The pinned gates passed: both format checks and both all-target Clippy checks, 50 kernel tests, 11 certified package library tests, 22 certified CPU gate tests, the external package audit, and `verify --check-artifacts` (99 modules, 14,532 calls, zero errors).

## Recheck

From the shared checkout root, with the pinned CLI installed in the worktree:

```sh
pkg=models/wt-wave8-wy-persistent
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo build --offline --locked --release
  target/release/qwen4-vk-kernels build --out target/publish --manifest-out qsa_score_wy_manifest.json
  for f in target/publish/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
  for op in pack_chunk_fast gram_mma transform_mma project_mma update_mma gather_out; do
    x=out_sm_120a/vk_gdn_wy_$op
    "$VERIKERNEL" verify --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" \
      --solver dual --require contract,memory,sync,functional,numerics --timeout-ms 30000 --json
    cuobjdump -res-usage "$x.cubin"
    cuobjdump -sass "$x.cubin" | awk "/HMMA[.]16816[.]F32[.]BF16/{n++} END{print n+0}"
  done
  cargo test --offline --locked -- --nocapture
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo test --offline --locked --lib
  cargo test --offline --locked --test cpu_gate
  cargo run --offline --locked --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts
' sh "$pkg"
just audit package "$pkg"
```

Before deployment, check continuation state and checkpoint logits on an allocated RTX PRO 6000, then profile 1K, 4K and mixed tails. Compare the recurrent pair, WY plus the output gate, and full-step span separately. A persistent HMMA launch still needs verifiable loop-carried state and locally produced MMA fragments.
