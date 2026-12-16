# Grouped FP8 MoE: 64-row weight reuse in long prefill

**A full 64-row tile now requests each expert weight once instead of twice.** This halves the FP8 weight payload requested by the projection CTAs under balanced 4K and 8K routing. This is a CPU certification and SASS result, **not** a measured DRAM or latency reduction. The supplied gate/up + down baselines are 35.48 + 20.27 = **55.75 ms** at 8K and 20.74 + 11.80 = **32.54 ms** at 4K. No GPU or cloud instance was used.

## Which programs changed

Relative to `d83796f`, [dispatch](../src/plan.rs) selects `prefill_grouped_m64` only for non-decode batches above 1,024 packed tokens. This leaves direct prefill below 16 tokens, grouped M=32 prefill at 16–1,024 and both captured decode programs on their original launches. All pre-existing PTX and cubins are byte-identical. Only the upper bounds and certificates of the shared pack, SwiGLU and prefill merge needed widening. The new program uses the same 42 inputs as grouped prefill and the same 9,755 graph calls at 8K (5,915 at 4K), counting inactive WY guards. It adds no quantization, split-K, or host synchronization step.

The [graph](../src/steps.rs) still calls gate and up separately, with independent weights, scales and BF16 stores: **80 gate/up, 40 fused `vk_moe_group_swiglu`, 40 down** across the 40 layers. The fused stage rounds the product to BF16 before E4M3 quantization. Its native dimension remains in units of 32 rows, so it receives twice the projection tile count for M=64. The `vk_moe_group_merge` gather still uses only real route destinations.

## From a 64×128 CTA to weight bytes

The [projection generator](src/moe_mma.rs) stages K=128 in two 64-byte halves. For a 256-thread CTA, `row = 8*warp + lane%8`, `col = 16*(lane/8)` addresses each 16-byte segment of a 64×64 panel exactly once. Each half takes one activation copy and **two** weight copies (rows 0 and 64), versus one activation and **four** weight copies for 128 threads. Per K128 block, the new CTA stages `2 × 2 × 256 × 16 = 16,384` B of weights for 64 rows, the same weight bytes as one old CTA for 32 rows. There is one 128×128 weight panel, not one per warp. The activation panel grows from 4,096 to 8,192 B.

A prototype with two four-warp groups of 32×32 failed the pinned verifier's `IncompleteOutputCoverage` check. The certified layout instead gives each of eight warps **64 rows × 16 columns**. Each warp loads its own stripe of the shared weight panel and reuses each B fragment across four 16-row A fragments. The N stripe is linear in warp ID. There is no neighboring-expert comparison or alternate MMA body. The CTA-uniform sentinel 256 skips staging, scale loads, synchronization and MMA and writes zeros. The two-stage waits, four K32 contractions per scale block, FP32 rescaling FMAs and BF16 output boundary are unchanged.

### Requested bytes versus physical traffic

Let `A_M(l) = sum_e ceil(routes[l,e] / M)` count live tiles in layer `l`. Only these tiles read weights. Launch capacity is not the amount of data read. For each live tile:

```text
Gate or up:  4 N tiles × 16 K blocks × 16,384 B = 1,048,576 B
Down:       16 N tiles ×  4 K blocks × 16,384 B = 1,048,576 B
FP8 bytes across all layers = 3,145,728 × sum_l A_M(l)
```

This excludes scales, activations, outputs, padding clears, and shared-expert weights. Per expert `ceil(n/64) = ceil(ceil(n/32)/2)`: an odd last M=32 tile has no partner. The exact reduction is `3,145,728 × sum_{l,e} floor(ceil(routes[l,e]/32)/2)` bytes. The following examples repeat one histogram for 40 layers. The nonuniform fixture is `expert[i]=(31*(i/8)+17*(i%8)+i/127)%256` using integer division, as in the [stable sort test](src/moe_group.rs).

| T / routing | Live tiles M32 → M64 | Requested FP8 weight bytes M32 → M64 | Reduction |
|---|---:|---:|---:|
| 4,096 balanced | 1,024 → 512 | 128,849,018,880 → 64,424,509,440 | 50.00% |
| 4,096 fixture | 1,089 → 577 | 137,027,911,680 → 72,603,402,240 | 47.02% |
| 8,192 balanced | 2,048 → 1,024 | 257,698,037,760 → 128,849,018,880 | 50.00% |
| 8,192 fixture | 2,126 → 1,102 | 267,512,709,120 → 138,663,690,240 | 48.17% |

**81.9 → 41.0 GB** is a conditional DRAM model, not the result of multiplying these shapes by 40 layers. If 81.9 GB is the 8K baseline at the memory controller and its miss fraction stays fixed, halving requests implies 40.95 GB saved, equivalent to 22.85 ms at 1.792 TB/s (11.43 ms for half that traffic at 4K). The balanced 8K baseline's 257.7 GB of *requests* would take 143.8 ms if all served by DRAM, already exceeding the supplied 55.75 ms. L2 reuse matters. Larger tiles also raise padding, activation-scale loads and shared-memory reads. Measure actual device reads, L2 hit rates, occupancy, and timings for the full grouped chain on identical routed batches before claiming a speedup.

## Routing, padding and memory

The [routing kernels](src/moe_group.rs) retain the two-level stable prefix scan. A program-specific ceiling table supplies `sizes[e]=ceil(counts[e]/M)`. Offsets and ends count M-row tiles; the starting packed row is `M*offsets[e]`. For each expert, the first M threads emit `base + count + j` if `count+j < M*size`, or zero otherwise. The positive indices are exactly the disjoint padding intervals and row zero is always real. The first layer initializes the packed storage; the next 39 clear only those indices. Empty experts own no tiles. A surplus tile can retain stale data because the sentinel bypasses both projections.

At most `M-1` rows per expert are padding. For `S=8*T` routes, the graph uses `P_M=min(S,ceil((S+256*(M-1))/M))`, `R_M=M*P_M`. For `T>=32`, this is `248+ceil(T/4)` or `252+ceil(T/8)` tiles, respectively. The M64 formula saves four surplus CTAs per N tile relative to `256+ceil(T/8)`. The fixed packed and down buffers reserve the conservative 1,280 × 64 = **81,920** rows, while gate/up, quantized activations and their scales use the dynamic M64 row bound. The M32 count bounds tile IDs for both programs.

| T | P32 / R32 | P64 / R64 | Program choice |
|---|---:|---:|---|
| 1,024 | 504 / 16,128 | 380 / 24,320 | M32: balanced routing would save no weights |
| 4,096 | 1,272 / 40,704 | 764 / 48,896 | M64 |
| 8,192 | 2,296 / 73,472 | 1,276 / 81,664 | M64 |

| Maximum tokens / sequences / slots | Workspace arena bytes | Strict library / CPU tests passed |
|---|---:|---:|
| 8192 / 64 / 128 | 3,087,086,592 | 12 / 26 |
| 8192 / 96 / 160 | 3,275,568,128 | 12 / 26 |
| 4096 / 31 / 32 | 2,164,925,440 | 12 / 26 |

All three planner results are below 3.5 GiB. These are overlaid arena sizes, not the sum of the individual workspace views or a GPU high-water mark.

## Native code and verification

Static sites from `cuobjdump -sass` on the published `sm_120a` cubins. The site count excludes NOPs and includes the trailing self-branch. `LDG / STG` excludes async copies. `Dual ms` is the separate CPU `verify` duration, not GPU time. **All entries have 0 spill bytes and no LDL/STL sites.**

| `vk_moe_` suffix | Threads | Regs | SMEM B | Sites | LDG / STG | LDGSTS / LDSM / QMMA | Dual ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| fp8_grouped_gate_up_mma | 128 | 128 | 20,480 | 398 | 6 / 16 | 10 / 16 / 32 | 31,152 |
| fp8_grouped_gate_up_mma_m64 | 256 | 128 | 24,576 | 393 | 10 / 16 | 6 / 20 / 32 | 26,832 |
| fp8_grouped_down_mma | 128 | 128 | 20,480 | 398 | 6 / 16 | 10 / 16 / 32 | 31,236 |
| fp8_grouped_down_mma_m64 | 256 | 128 | 24,576 | 393 | 10 / 16 | 6 / 20 / 32 | 34,281 |
| group_offsets_m64 | 256 | 20 | 32 | 82 | 6 / 3 | 0 / 0 / 0 | 56 |
| group_sort_m64 | 128 | 40 | 0 | 236 | 22 / 1 | 0 / 0 / 0 | 76 |
| group_init_m64 | 256 | 16 | 0 | 41 | 0 / 5 | 0 / 0 / 0 | 86 |
| group_clear_m64 | 256 | 16 | 0 | 48 | 1 / 5 | 0 / 0 / 0 | 156 |
| pack_e4m3 | 256 | 40 | 0 | 269 | 13 / 40 | 0 / 0 / 0 | 688 |
| group_swiglu | 128 | 24 | 0 | 356 | 4 / 3 | 0 / 0 / 0 | 1,141 |
| group_merge | 256 | 40 | 0 | 362 | 19 / 1 | 0 / 0 / 0 | 59 |

Both M64 projection loops have six `LDGSTS.E.BYPASS.128`, twenty `LDSM.16.M88.4`, 32 `QMMA.16832.F32.E4M3.E4M3`, 32 `FFMA` and three CTA barriers. At 65,536 registers per SM, two 256-thread CTAs or four 128-thread CTAs fit by register count (16 warps either way). This ceiling is not measured occupancy.

- Pinned CLI SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. All 23 [grouped entries](out_sm_120a/pad16_moe_manifest.json) compiled with zero spills and passed independent Z3 ∧ CVC5 verification of contract, memory, sync, functional and numerics (**115/115**). No `.cu` files. [Deployment manifest](out_sm_120a/manifest.json) SHA-256: `801baf2d41bfa8ac23f302df4593134a1235f5d0d58878a356009e88d21f7972`.
- Both crates passed format and clippy checks with warnings denied. **61 generator tests** passed, including byte-for-byte comparison of generated inputs with certified artifacts. [CPU gates](../tests/cpu_gate.rs) check dispatch at 1,024/1,025, both ceiling tables, dimensions, 40 layers of weight bindings, calls and certificates. Package audit passed. Weightless CLI artifact check: **PASS**, 108 modules, five programs, 31,747 calls at the 8K limit, zero errors.
- [Projection tests](src/moe_mma.rs) compare every lane output against an independent scalar FP32 block-128 reference on signed, exactly representable E4M3 operands and dyadic scales at both K sizes. Routing tests check both tile sizes, stable order, inverse outputs, BF16 rank reduction and shared contribution. The maximum-padding case routes 257 slots to each of 255 experts and one slot to the last: all 1,276 M64 tiles are live and 16,128 rows need clearing.
- A supplemental worktree-local CPU trace interpreted the emitted M64 PTX instruction subset, including the copy addresses, XOR shared layout, `ldmatrix.x4`, warp MMA fragment mapping, FP32 rescaling and packed BF16 stores. Gate, up and down each ran at `(expert,tile,N group)=(7,3,0)`, `(255,1275,last)` and `(256,1275,last)`. **0 of 73,728 BF16 outputs differed** from the scalar reference. Each live CTA read exactly 262,144 (gate or up) or 65,536 (down) distinct weight bytes; sentinels staged none. This fixture used exact half-integer E4M3 values and FP32-exact products and sums. It is not arbitrary-input silicon or checkpoint parity. Per-kernel certificates assume the documented input ranges, unique destinations and caller-provided tables; they do not prove the entire graph composition.

## Reproduction

From the shared checkout root, with the isolated worktree mounted in both pinned containers:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave13a-moe-m64-reuse/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
sha256sum "$VERIKERNEL" out_sm_120a/manifest.json
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --locked --offline
bin=target/debug/qwen4-vk-kernels
"$bin" build --out target/publish --manifest-out pad16_moe_manifest.json
"$bin" build --out target/checks --manifest-out pad16_moe_manifest.json --verify-only
for f in target/publish/*; do cmp "$f" "out_sm_120a/${f##*/}"; done
cargo test --locked --offline
for f in target/publish/*.cubin; do cuobjdump -sass "$f"; done'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave13a-moe-m64-reuse
export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
cargo fmt --check
cargo clippy --all-targets -- -D warnings
for cfg in "8192 64 128" "8192 96 160" "4096 31 32"; do
  read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$cfg"
  export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
  cargo test --lib --locked --offline
  cargo test --test cpu_gate --locked --offline -- --nocapture
done
unset MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
cargo run --bin makos --locked --offline -- verify --profile profiles/reference_sm120a.toml --check-artifacts --json'
just audit package models/wt-wave13a-moe-m64-reuse
```
