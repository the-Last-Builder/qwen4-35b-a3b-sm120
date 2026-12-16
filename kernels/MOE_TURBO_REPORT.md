# Grouped FP8 MoE on `sm_120a`

This report describes `1b51c2c` before packed BF16 projections. See the [package README](../README.md) for integrated call counts and workspace.

**Verified on CPU; GPU latency is not measured here.** All 16 entries in the [padded inventory](out_sm_120a/pad16_moe_manifest.json) passed both `compile` and independent `verify --solver dual` in contract, memory, synchronization, functional and numerics (Z3 and CVC5). There are **zero spill bytes** and no `.cu` sources. The deployment manifest at that revision contained 98 graph-reachable modules. The [ABI](../KERNEL_ABI.md#grouped-experts) and this report supersede the earlier grouped and padding recipes.

## Dispatch and work avoided

[Planning](../src/plan.rs) selects an entire expert chain **before capture**, not a separate partial `when` range on every op. StepGraph requires each `when`-tiled op to cover its call-site domain and workspace reads to match their writers. The captured `decode` program stays direct for 1–15 tokens; `decode_grouped` runs for 16–31. Both use direct GDN, split attention and the fused merge/residual update. Only the grouped path receives the immutable iota and tile-count tables (139,268 B). Non-single-query batches keep the same split at 16 between `prefill` and `prefill_grouped`.

The direct chain has five calls per layer; grouped decode has 16 including packing and unpacking, an extra 440 calls over 40 layers. Sixteen is the first complete 128-route chunk and the minimum of the certified padding contract. It is a conservative crossover, **not a measured optimum**. For eight or twelve tokens there is less reuse to offset those launches and the 32-row tile padding. Grouped prefill drops two calls per layer: the second quantization is fused into SwiGLU, and unpack is fused into merge.

[Routing](src/moe_group.rs) still uses stable counting sort. Histogram, offsets and within-chunk rank now use parallel CTA reductions instead of serial 128- or 256-iteration scans. For each expert `e`, `size[e] = ceil(count[e]/32)` was already zero for an empty expert. The old tile kernel clamped a count of 256 prior ends to 255, so excess CTAs really did run expert 255. The new kernel keeps **256** as the unused tile ID. Each projection skips the entire K loop on this CTA-uniform condition, including all FP8 copies, scale loads, barriers and MMA. It still writes defined BF16 zeros; this is not a zero-cost CTA or a partial output contract.

For `T` tokens, `C=ceil(T/16)`, `A=sum(size)` and physical launch capacity `P`:

- At most one tile per route, and at most 31 padding rows per nonempty expert: `32A <= 8T + 31*256`. The graph uses `P=min(8T,248+ceil(T/4))`, implemented with two monotone clamps. Clear and fused SwiGLU/quantization use this compact capacity; they are not data-dependent grids. Only `8T` real slots enter pack, unpack and merge.
- Within an expert, prior-chunk count plus earlier in-chunk matches uniquely numbers the real routes. Adding `32*offset[e]` maps those ranks into disjoint tile intervals. Counting `ends <= p` skips empty intervals and returns 256 exactly for `p >= A`. Real destinations therefore never refer to a skipped tile. This composition argument depends on the supplied iotas, `ceil_tiles` and launch order, not just per-kernel certificates.

### Weight and FLOP model

Assume independent tokens, each choosing eight **distinct** experts uniformly. For a particular expert `X ~ Binomial(T,1/32)`. Expected unique experts `U=256*(1-(31/32)^T)`; expected active tiles `E[A]=256*sum(j>=0, Pr[X>32j])`. Actual checkpoint routing and cache reuse can differ substantially. The last column compares active projection work to the old padded grid, **not** to scalar decode.

| T | Old `4C+256` | P | E[A] | E[skipped within P] | Old → new launched projection CTAs/layer | Avoided old grouped K loops, normalized by output area |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 260 | 128 | 101.96 | 26.04 | 12,480 → 3,072 | 60.78% |
| 31 | 264 | 248 | 160.32 | 87.68 | 12,672 → 5,952 | 39.27% |
| 1,024 | 512 | 504 | 372.01 | 131.99 | 24,576 → 12,096 | 27.34% |
| 4,096 | 1,280 | 1,272 | 1,146.17 | 125.83 | 61,440 → 30,528 | 10.46% |

Each expert has `3*512*2048 = 3,145,728` FP8 weight bytes plus 768 B of FP32 block scales per layer. Each route needs `2*3*512*2048` useful dot-product FLOPs. Grouped MMA executes 32 rows per live tile. The following 40-layer figures exclude scales, activation traffic and epilogues. Weight volumes are **logical requests**, not measured DRAM traffic. For decode `A=U` because no expert can occur more than once per token and `T<32`.

| T | Direct FP8 bytes | Expected grouped FP8 GB | Duplicate requests avoided | Direct GFLOP | Padded grouped GFLOP | Cold weight floor at 1.792 TB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 16,106,127,360 | 12.830 | 20.34% | 32.212 | 821.108 | 7.159 ms |
| 31 | 31,205,621,760 | 20.173 | 35.35% | 62.411 | 1,291.099 | 11.257 ms |

For prefill, comparing the old padded execution with the expected live-tile execution under the same model:

| T | FP8 weights GB | Staged activations GB | Combined requests avoided | Padded projection TFLOP |
|---:|---:|---:|---:|---:|
| 1,024 | 64.425 → 46.810 | 32.212 → 11.702 | 39.45% | 4.123 → 2.996 |
| 4,096 | 161.061 → 144.222 | 80.531 → 36.056 | 25.38% | 10.308 → 9.230 |

The independent-route approximation `256*(1-(255/256)^(8T))` instead predicts 100.88 and 159.02 unique experts (21.19% and 35.88% fewer requests). Repeated weights may already hit L2 on direct decode. With a cold uniform distribution, the supplied 4.18 ms baseline cannot represent all 102 unique expert banks read from DRAM; even perfect bandwidth would allow only 59.53 banks/layer, or 25.63 at 1.8 ms. At long prefill, one cold read of all 256 banks across 40 layers is 32.212 GB or 17.976 ms. The 4K useful work is 8.246 TFLOP, or about 209 TFLOP/s at the supplied 39.4 ms. These bounds make the route distribution, actual padded batch, DRAM counters and timing scope essential to evaluating the latency targets.

## Native changes

- [Projection](src/moe_mma.rs): the baseline already had two K64 `cp.async.cg` stages. Widening from 32×64 to **32×128**, each of four warps now owns 32×32. One CTA covers one weight-scale group; four K32 reductions still form a fresh FP32 partial before block scaling. Gate and up remain independent projections. Hoisting swizzled copy and fragment addresses leaves **175** SASS instruction slots in the loop (`0xa80..0x1560`, inclusive), versus **171** (`0x330..0xdd0`) for half as many output columns. Aggregate staged activation bytes per live tile across all three projections fall from 1,572,864 to 786,432. The cost is 128 instead of 72 registers and 20,480 instead of 12,288 shared bytes per CTA; check occupancy on device.
- Both final cubins load the tile ID at `0x70`, compare to `0x100` at `0x2f0` and branch at `0x330` to `0x1570`, past the K-loop backedge. Inside the loop, `DEPBAR.LE 1` at `0xe40` precedes the first eight QMMA sites, then `DEPBAR.LE 0` at `0xfe0` drains the second copy group. This permits partial overlap; it does not prove full latency hiding. Relative to two old CTAs for the same output area, the new CTA uses 10 instead of 12 `LDGSTS.E.BYPASS.128`, 16 instead of 24 `LDSM.16.M88.4`, and three instead of six `BAR.SYNC` sites per scale block.
- [Quantization](src/moe_stages.rs): four warps per CTA instead of one, two packed BF16 pair loads per input instead of four halfword loads. SwiGLU rounds the product to BF16 **before** the warp amax and E4M3 conversion. No global activation round-trip, saving 3,334,471,680 B at 4K for the new grid. Pack reads 16 bytes per lane and retains typed E4M3 pair stores. The OpSpec requires exact widening of packed FP8 loads.
- [Merge](src/moe_group.rs): the old unpack already used `LDG.E.128` and `STG.E.128`. Its 4K copy alone moves `2*40*4096*8*2048*2 = 10,737,418,240` bytes, about 1.69 TB/s at the supplied 6.35 ms. Grouped prefill now gathers the eight vectors directly into the rank-ordered weighted sum, rounds it to BF16, then applies the shared expert and rounds again. This eliminates the copy entirely (2,684,354,560 B at 1K), not the cost of reading down results for merge. Grouped decode uses a raw 128-bit copy without the old widening/repacking and keeps the existing fused residual update.

### Certificate and disassembly inventory

`vk_moe_` prefix omitted. CPU `verify` times in ms, not GPU timings. `SASS` counts all printed instruction slots including padding in `cuobjdump -sass`. `G128` is `LDG.E.128 / STG.E.128` only. `Async / LDSM / QMMA` counts the three native tensor pipeline opcodes named above (`QMMA.16832.F32.E4M3.E4M3`). Static sites, not dynamic executions; every entry has zero spills.

| Entry | Threads | Regs | Shared B | Verify ms | SASS | G128 | Async / LDSM / QMMA |
|---|---:|---:|---:|---:|---:|---:|---:|
| `pad_experts_16` | 128 | 10 | 0 | 159 | 40 | 0/0 | 0/0/0 |
| `group_histogram` | 128 | 18 | 16 | 34 | 64 | 0/0 | 0/0/0 |
| `group_prefix` | 256 | 20 | 0 | 31 | 40 | 0/0 | 0/0/0 |
| `group_counts` | 256 | 12 | 0 | 28 | 32 | 0/0 | 0/0/0 |
| `group_sizes` | 256 | 12 | 0 | 33 | 24 | 0/0 | 0/0/0 |
| `group_offsets` | 256 | 22 | 32 | 46 | 72 | 0/0 | 0/0/0 |
| `group_sort` | 128 | 22 | 16 | 37 | 80 | 0/0 | 0/0/0 |
| `group_tiles` | 256 | 18 | 32 | 33 | 64 | 0/0 | 0/0/0 |
| `group_clear` | 256 | 16 | 0 | 85 | 56 | 0/0 | 0/0/0 |
| `fp8_quant_act_e4m3` | 128 | 21 | 0 | 46 | 248 | 0/0 | 0/0/0 |
| `pack_e4m3` | 128 | 26 | 0 | 3,118 | 88 | 1/0 | 0/0/0 |
| `fp8_grouped_gate_up_mma` | 128 | 128 | 20,480 | 30,887 | 432 | 0/0 | 10/16/32 |
| `group_swiglu` | 128 | 24 | 0 | 1,148 | 368 | 0/0 | 0/0/0 |
| `fp8_grouped_down_mma` | 128 | 128 | 20,480 | 30,957 | 432 | 0/0 | 10/16/32 |
| `unpack_bf16` | 256 | 18 | 0 | 30 | 32 | 1/1 | 0/0/0 |
| `group_merge` | 256 | 48 | 0 | 67 | 384 | 9/1 | 0/0/0 |

## Workspace and validation

The default reference profile with artifact checking reports four programs, 15,712 calls, 98 modules and **1,705,288,704 arena bytes**, down **42,602,496** from 1,747,891,200. The old `moe_act` is gone. Physical indexed views remain 40,960 rows for sorted E4M3 (83,886,080 B), scales (2,621,440 B), and BF16 down (167,772,160 B). At 4K the active capacity is 40,704 rows, gate plus up are 83,361,792 B, quantized activations 20,840,448 B and their scales 651,264 B. These are view sizes; the planner overlays lifetimes. At T=16, C=1, the routing workspaces total 7,680 B and clear covers 4,096 rows, not 8,320.

- `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings` passed in both crates. `cargo test` in `kernels`: 46 passed, including exact representable FP32 references for all 4,096 lane outputs per tile, rank-order gathering, scale boundaries, route tails and skew. `MAKOS_REQUIRE_VK_CERTS=1 cargo test --lib` (11) and `--test cpu_gate` (20), `just audit package models/wt-wave7-moe-turbo` and `makos verify --profile profiles/reference_sm120a.toml --check-artifacts --json` passed.
- Additional worktree-local CPU `simulate_grid` checks ran the emitted PTX: stable metadata at T=16 and 31 (113 and 188 active experts in the deterministic fixture); 8,192 BF16 values per projection for two adjacent scale groups vs exact FP32, plus 8,192 zeros per sentinel projection. Traced sentinel CTAs accessed only the ID and output, with no shared accesses or loop backedges. Fused SwiGLU matched 16,384 FP8 bytes and 128 scales; gathered merge matched 2,048 BF16 outputs. These small fixtures are not a checkpoint or GPU parity guarantee. The per-kernel proofs assume finite inputs and the OpSpec ranges, notably activation scales in `[0,147]` for both MMA stages and weight scales in `[0,65536]`. The fused quantizer does not establish the downstream scale bound for arbitrary BF16 operands.
- Next hardware gate: compare full routed chains at 8, 15, 16, 24, 31, 1,024 and 4,096 tokens with real expert histograms, DRAM/L2 traffic, capture replay, logits and routing drift. The 16–20 ms (4K) and 10–12 ms (1K) prefill goals, 1.8 ms decode goal and 0.15 ms metadata budget remain unverified.

Verifier SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Deployment manifest SHA-256 `9c76be787ce7a48cf6571a094eee6f862957f77ff4845620fb5876078e65ada6`. Rebuild from the shared checkout root using the worktree-local CLI:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave7-moe-turbo/kernels
export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
cargo build --release --locked --offline
bin=target/release/qwen4-vk-kernels
for name in grouped_moe_manifest.json pad16_moe_manifest.json manifest.json; do
  "$bin" build --manifest-out "$name"
done
"$bin" build --manifest-out pad16_moe_manifest.json --verify-only
cargo test --locked --offline'
```
