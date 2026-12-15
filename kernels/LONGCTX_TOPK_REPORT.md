# Hierarchical QSA Top-512 on `sm_120a`

[Candidate manifest](out_sm_120a/longctx_topk_manifest.json) SHA-256: `8a4f3debb9fe9a1d51063402fb3cb0f6f806b9309a1d09d727b7e92b80cda94c`.

All seven kernels passed `verikernel compile` and independent dual-SMT verification of the published PTX, specs and launch bindings. **35/35 domains passed** (contract, memory, sync, functional and numerics; Z3 and CVC5), **15,167 obligations**, **zero spill bytes**. This is a candidate inventory only: no changes to the deployment manifest, StepGraph, profiles or verifier. The **<0.5 ms** selection target is unmeasured. Time the complete dependent sequence on an allocated RTX PRO 6000 before promotion; the CPU verification times below are not GPU latency.

## Certificates and resources

| Symbol / OpSpec | Threads | Static KiB | Regs | Spill B | Verify ms | Obligations |
|---|---:|---:|---:|---:|---:|---:|
| [vk_qsa_topk_tile_4096](out_sm_120a/vk_qsa_topk_tile_4096.spec.json) | 1024 | 32 | 40 | 0 | 36389 | 5978 |
| [vk_qsa_topk_merge_1024](out_sm_120a/vk_qsa_topk_merge_1024.spec.json) | 512 | 8 | 28 | 0 | 4493 | 1454 |
| [vk_qsa_topk_merge_2048](out_sm_120a/vk_qsa_topk_merge_2048.spec.json) | 1024 | 16 | 40 | 0 | 6387 | 1740 |
| [vk_qsa_topk_merge_4096](out_sm_120a/vk_qsa_topk_merge_4096.spec.json) | 1024 | 32 | 40 | 0 | 24721 | 5974 |
| [vk_qsa_topk_gather_1024](out_sm_120a/vk_qsa_topk_gather_1024.spec.json) | 512 | 0 | 14 | 0 | 24 | 7 |
| [vk_qsa_topk_gather_2048](out_sm_120a/vk_qsa_topk_gather_2048.spec.json) | 512 | 0 | 14 | 0 | 24 | 7 |
| [vk_qsa_topk_gather_4096](out_sm_120a/vk_qsa_topk_gather_4096.spec.json) | 512 | 0 | 14 | 0 | 27 | 7 |

Static shared memory is from `ptxas -v` and the launch bindings, with no dynamic shared memory. All cubins have zero stack and local bytes. The existing [vk_qsa_topk_select_4096](out_sm_120a/vk_qsa_topk_select_4096.spec.json) also passed independent verification (38,442 ms, 5,977 obligations); it is not counted in the new inventory.

## Dispatch and layout

`T` is the number of query tokens, **not** the context length (`1 <= T <= 32768`). Use the hierarchical path for sparse rows with `n = floor((position + 1)/4) > 512` complete groups and `n <= G`. Keep the existing dense prefix/zero-fill path for `n <= 512`; these kernels do not read positions. The score producer must supply `G = 4096*B` contiguous FP32 scores per token, with finite valid scores in `[0, 2e11]` and `-1` for every invalid group. Use an immutable `u32[B,1]` buffer `tile_bases[b,0] = 4096*b` (at most 128 bytes, reusable). Its **contents**, not just its range, are a caller obligation.

Launch in dependency order on one stream. All buffers below are contiguous device arrays. Use disjoint input and output buffers per launch. Scalars `T`, `B`, `R` are by-value `u32`.

1. `vk_qsa_topk_tile_4096(scores, tile_bases, tile_vals, tile_ids, T, B)` uses grid `[B,T,1]`. View scores as `[T,B,4096]`. CTA `(b,t)` returns 512 sorted FP32 values and global `u32` IDs in `[T,B,512]`, adding the tile base **after** ranking. The byte offset for the score tile uses a wide multiply-add even when the batch spans more than 4 GiB.
2. A round `(M,R)` views the previous outputs as `[R,M]` without copying. `vk_qsa_topk_merge_M(tile_vals, merged_vals, ranked, R)` writes sorted FP32 values and local `u32` positions in `[R,512]`. Then `vk_qsa_topk_gather_M(tile_ids, ranked, groups, R)` writes `groups[r,j] = tile_ids[r,ranked[r,j]]` in `[R,512]`. Both grids are `[R,1,1]`, with `R <= 131072`. For a second round, use **both** `merged_vals` and `groups` as its inputs in unchanged row order. The last `groups[T,512]` is the result. Allocate the value output even for the final merge.

| Context | G | B | First round `(M,R)` | Second round `(M,R)` | Launches |
|---|---:|---:|---|---|---:|
| 16K | 4096 | 1 | Existing `vk_qsa_topk_select_4096` only | — | 1 |
| 32K | 8192 | 2 | `(1024,T)` | — | 3 |
| 64K | 16384 | 4 | `(2048,T)` | — | 3 |
| 128K | 32768 | 8 | `(4096,T)` | — | 3 |
| 256K | 65536 | 16 | `(4096,2T)` | `(1024,T)` | 5 |
| 512K | 131072 | 32 | `(4096,4T)` | `(2048,T)` | 5 |

Each 4096-wide first-round row merges **eight consecutive** tile lists of one token. Never interleave tokens or stripe tiles by rank. The tile outputs use `4096*B` bytes per token in total. Each round writes `6144*R` bytes (values, positions, IDs); retain the previous IDs through the gather.

## Why local positions are exact

The [generator](src/topk.rs) reuses the certified bitonic network. VeriKernel's `functional/lift/bitonic.rs` requires initial indices to be local columns; it certifies score descending, then lower column first. The verifier rejected a direct shared TopK index as a global address in the fused gather (`UnknownBufferParam`). A separate launch exposes bounded integer positions to the batched Gather proof. This is **two certified kernels per merge round**, not a fused symbol.

Order groups by descending score and then ascending original group ID. Any element discarded by a tile has at least 512 better elements in that same tile, so cannot enter the global top 512. This argument applies to every intermediate truncation. In a concatenated input, two equal scores at positions `u < v` have increasing IDs: within one run this follows from the prior sort, and across runs all IDs in the earlier contiguous source range precede those in the later range. Thus local position order on ties is exactly original ID order. Gathering those IDs after a merge preserves this invariant, and the merged runs again cover disjoint ascending source ranges. Induction gives the exact ordered global top 512, including ties at the cutoff. This composition argument is separate from the seven per-launch certificates.

## Validation and reproduction

The pure Rust `qsa_topk_tile_merge_and_gather_match_global_order_on_cutoff_ties` test compares a bitonic position network and ID gathers against an independent full sort by score and original ID. It checks the tie invariant before each round and exact score bits after gathering. All five hierarchical buckets had **0/512 ID mismatches per case** for alternating signed zeros, 383 high scores plus 512 tied runners-up, and a winning final tile above `-1` padding. The inventory test checks the published hashes, PTX, specs, launch bindings and exclusion from the deployment manifest.

An additional worktree-local CPU check used VeriKernel `simulate_grid` on the published PTX in launch order, passing every intermediate buffer to the next stage. The mixed cutoff case at `G = 8192, 32768, 131072` and a second, signed-zero token at `G = 8192` each matched the full sort with **0/512 ID and 0/512 score-bit mismatches**. These checks are not device timing. A clean rebuild reproduced all 50 published files byte-for-byte. Formatting, Clippy with warnings denied, and all 29 kernel-crate tests passed.

From the shared checkout root, with the worktree-local verifier installed:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-opt-longctx-topk/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo build --release --locked --offline
target/release/qwen4-vk-kernels build --manifest-out longctx_topk_manifest.json
cargo test --locked --offline
cd out_sm_120a
for s in vk_qsa_topk_{tile_4096,merge_{1024,2048,4096},gather_{1024,2048,4096}}; do
  "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
    --ptx "$s.ptx" --spec "$s.spec.json" --launch "$s.launch.json" --timeout-ms 30000 --json
done'
```
