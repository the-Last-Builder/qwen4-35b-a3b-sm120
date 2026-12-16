# Tensor Core WY prefill on `sm_120a`

This report describes `793860a` before integration with packed BF16 projections and grouped decode. See the [package README](../README.md) for integrated call counts and workspace.

**The scalar `gdn_wy_chunk_step` is no longer in the serving graph.** Two launches per active depth now compute the four recurrent products with BF16 operands and FP32 accumulation. The state remains FP32, including its decay, update and physical commit. The compiled projection and update contain **32 and 24 `HMMA.16816.F32.BF16` sites**, respectively. All ten changed WY kernels passed the five dual-solver domains with zero spills.

**Latency is not measured for this build.** The verification container had no NVIDIA driver. The 4,096-token target of 12–20 ms and 1,024-token target of 4–6 ms apply to the sum of `project_mma` and `update_mma` across 30 GDN layers. They are not results or targets for the entire model. Compare total WY time too: a faster recurrent pair can shift cost to packing and the final gather.

## Baseline and coverage

Single-sequence CUPTI summaries: `.cache/qwen4-pro6000-results/cupti_wave6_prefill_q{1024,4096}.json`. The top lists are incomplete; the table uses all 17 `gdn_wy_` aggregates from the referenced `wave6_bench_prefill_q{1024,4096}.cupti.json` files. GPU span / busy time was **116.133439 / 93.134383 ms** at 1K and **355.649481 / 333.032872 ms** at 4K. The recurrent kernel alone accounted for 34.39% of busy time at 4K. The eight entries above 2 ms totaled **143.722884 ms**. All eight were changed, fused or replaced.

| Baseline suffix | 1K ms | 4K ms | 4K calls | Serving implementation |
|---|---:|---:|---:|---|
| `chunk_step` | 27.163831 | 114.537952 | 1,920 | `project_mma` + `update_mma` |
| `pack_chunk_fast` | 0.742495 | 6.922266 | 30 | BF16 panels and transposed operands |
| `transform` | 1.098400 | 5.251517 | 30 | `transform_mma` |
| `unpack_out` | 1.157053 | 4.656018 | 1,920 | `gather_out` once per layer |
| `gram` | 1.003262 | 4.293504 | 30 | `gram_mma` |
| `tril_inv64_product` | 0.906400 | 3.087739 | 30 | `inverse_product` |
| `tril_inv64` | 0.760160 | 2.716736 | 30 | `inverse` |
| `scale_tril` | 0.605187 | 2.257152 | 30 | fused into `gram_mma` |
| `tril_inv32_product` | 0.308897 | 0.859776 | 30 | unchanged |
| `tril_inv32` | 0.262688 | 0.763681 | 30 | unchanged |
| `tril_inv16` | 0.270882 | 0.701727 | 30 | unchanged |
| `prefix` | 0.482144 | 0.530689 | 30 | unchanged |
| `tril_inv8` | 0.107201 | 0.234885 | 30 | unchanged |
| `tril_inv4` | 0.060995 | 0.118652 | 30 | unchanged |
| `tril_inv2` | 0.043777 | 0.116934 | 30 | unchanged |
| `matrix_load` | 0.063583 | 0.064097 | 30 | transpose and seed BF16 projection mirror |
| `matrix_commit` | 0.061920 | 0.061599 | 30 | transpose FP32 back to physical order |
| **WY total** | **35.098875** | **147.174924** | **4,290** | |

## Computation and layout

The [MMA generators](src/gdn_wy/mma.rs) use four warps per CTA and 32×32 panels. Each thread issues a 16-byte `cp.async` per panel into XOR-swizzled shared memory. The K axis is contiguous in both operands. `ldmatrix` feeds `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`. Each warp owns two adjacent 16×8 fragments per product. There is no cross-CTA dependency within a launch.

* [Pack](src/gdn_wy.rs) scales normalized Q by `1/sqrt(128)` and rounds Q and K to BF16. It computes raw W/U and suffix-decayed K before rounding and transposes them in shared memory. Padding contributes zeros. At 4K, five BF16 panels plus chunk decay require **167,780,352 logical store bytes/layer**, down from 269,492,224. This is not a measured DRAM traffic count.
* Gram shares K between `K @ Kᵀ` and `Q @ Kᵀ`. Its epilogue applies prefix differences, beta and strict/causal masks, storing FP32 lower-triangular coefficients and BF16 attention. The final inverse merge uses the dense 32×32 lower-left block, stages the left inverse in shared memory, computes FP32 products, and writes a dense BF16 inverse. Earlier FP32 levels retain their interleaved quadrants. Transform shares that inverse across both products, storing BF16 W and FP32 U.
* Project shares one state panel between the W and Q products. Update reuses V-new for attention and two adjacent state tiles. Each launch has 256 CTAs per active sequence. With `B(x)` denoting round-to-nearest BF16, `p` the within-chunk log prefix, `K_tail` the rounded suffix-decayed K and `A` the rounded causal attention, the logical operations are:

```text
V_new = B(U - W @ B(S))
prior = exp(p) * (Q @ B(S))
O     = prior + A @ V_new
S'    = exp(p[63]) * S + K_tailᵀ @ V_new
```

The update uses FP32 FMA for the last line. `B(S')` is a scratch mirror for the **next projection only**; decay never reads the mirror. Compact S, V-new and prior are transposed. Output uses four contiguous 32-column strips per head. One warp gathers a valid token/head with vector loads and stores. The two launches exchange 512 KiB of V-new and 1 MiB of prior per active sequence, each written once and read back. L2 reuse and dispatch overhead require profiling.

The [planner](../src/plan.rs) stably sorts only WY views by descending chunk count. Each depth consumes a contiguous chunk range and updates a shrinking prefix of the same compact slots. Fresh sources are zero, null destinations are suppressed, and completed sequences keep their last state. The inverse row map restores the original packed order after all depths. [The graph](../src/steps.rs) skips compact slot zero and guards both launches together; decode remains direct. Physical state stays row-major at **64,552,960 bytes = 7,880 × 8,192 bytes per slot**, with matrix chunk codes `7880*slot + c` for `c=0..255`. The certified strided shape still stops at the end of the last matrix plane. See the [launch ABI](../KERNEL_ABI.md).

## Certification and static resources

Pinned VeriKernel CLI SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Independent `verify --solver dual` on the published PTX, launch and OpSpec files passed **50/50** domain results (contract, memory, sync, functional, numerics), **1,961 obligations**, no failures. Times are CPU wall times per entry, not device execution times. The [subset](out_sm_120a/qsa_score_wy_manifest.json) also contains the byte-identical QSA score. The deployment manifest at that revision contained 97 entries, SHA-256 `692ca25c0644ad7e37a595e5039140ff48a19cd6a7e6ba9274499fe1edae4a49`.

HMMA counts are static SASS sites from `cuobjdump -sass`, not dynamic warp counts. Shared bytes are launch declaration / `cuobjdump -res-usage`; all stack and local sizes were zero.

| `vk_gdn_wy_` suffix | Threads | HMMA | Regs/thread | Shared bytes | Spill bytes | Compile ms | Verify ms | Obligations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `matrix_load` | 512 | 0 | 16 | 0 / 0 | 0 | 60 | 45 | 20 |
| `pack_chunk_fast` | 256 | 0 | 40 | 24576 / 25600 | 0 | 441 | 415 | 265 |
| `gram_mma` | 128 | 32 | 56 | 24576 / 25600 | 0 | 17896 | 17814 | 256 |
| `inverse_product` | 256 | 0 | 40 | 4096 / 5120 | 0 | 409 | 386 | 257 |
| `inverse` | 256 | 0 | 40 | 0 / 0 | 0 | 19676 | 20552 | 77 |
| `transform_mma` | 128 | 16 | 42 | 12288 / 13312 | 0 | 6186 | 6132 | 146 |
| `project_mma` | 128 | 32 | 42 | 24576 / 25600 | 0 | 7774 | 7719 | 232 |
| `update_mma` | 128 | 24 | 56 | 16384 / 17408 | 0 | 6125 | 6083 | 684 |
| `gather_out` | 32 | 0 | 15 | 0 / 0 | 0 | 38 | 25 | 7 |
| `matrix_commit` | 512 | 0 | 14 | 0 / 0 | 0 | 66 | 55 | 17 |

## Numerical and package checks

`gdn_wy_mma_four_chunks_match_fp32_reference` models the BF16 boundaries and FP32 accumulators and compares every output and each chunk's state against an independent sequential FP32 decay, key projection, rank-one update and query readout. The deterministic fixture covers fresh and nonzero initial state at lengths 1, 7, 19, 63, 64, 141 and 256 (four full chunks). Maximum absolute errors were **1.484332606e-4 output** and **2.044852823e-3 state**, below **5e-3**. The unrounded control measured 2.142041922e-8 and 1.788139343e-7. Additional tests cover lane ownership, transposed strips, padded packing, mixed lengths and all 64 active depth offsets.

A separate local CPU spot check used VeriKernel `simulate_grid` on the published PTX for one head, four full chunks and a nonzero initial physical matrix at slot one. It ran the load, prefix, pack, Gram, inverse levels, transform, recurrent pair, gather and commit with head grids restricted to the first head. Against a sequential FP64 reference the maxima were **1.669818878e-4 output**, **2.065745239e-3 state** and **1.098108300e-3 final committed state**. This was a diagnostic, not a full-grid GPU test or a new package dependency. Neither fixture establishes a worst-case bound for arbitrary inputs.

Both packages passed format and all-target Clippy checks. **47 kernel tests, 11 package library tests and 20 certified CPU gate tests passed**, as did the external package audit. `verify --check-artifacts` checked all 97 modules and 13,851 graph calls with zero errors. Planned workspace for the 4K/31-sequence configuration was 1,564,406,784 bytes.

## Reproduction and outstanding hardware gate

From the shared checkout root with the pinned CLI already installed:

```sh
pkg=models/wt-wave7-wy-hmma
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  sha256sum "$VERIKERNEL" out_sm_120a/manifest.json
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out target/candidates --manifest-out qsa_score_wy_manifest.json
  cmp target/candidates/qsa_score_wy_manifest.json out_sm_120a/qsa_score_wy_manifest.json
  "$bin" build --out target/candidates --manifest-out qsa_score_wy_manifest.json --verify-only
  for op in matrix_load pack_chunk_fast gram_mma inverse_product inverse transform_mma project_mma update_mma gather_out matrix_commit; do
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
  cargo test --offline --locked --lib --test cpu_gate
  cargo run --offline --locked --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts
' sh "$pkg"
just audit package "$pkg"
```

On an allocated RTX PRO 6000, first check reset, asymmetric tails, continuation decode, committed matrices and logits. Then rerun both single-sequence CUPTI workloads. At 4K the required mean **per launch pair** is 6.25–10.42 µs over 1,920 pairs (baseline 59.66 µs per scalar step); at 1K it is 8.33–12.50 µs over 480 pairs (baseline 56.59 µs). Report the pair, all WY kernels, and full-step span separately.
