# Grouped FP8 expert projections for `sm_120a` prefill

[Candidate manifest](out_sm_120a/grouped_moe_manifest.json) SHA-256: `f5edbdf6e5b8daa74e13f5fa22c08b7b4d750cc1f2c1a6b2a5ec2b1151e87279`.

This 14-symbol recipe is for aligned lengths. For **all** prefill lengths from 16 to 32,768 use the [15-symbol padding recipe](PREFILL_PAD16_REPORT.md). Both inventories share the sentinel-safe histogram and sort.

All **14** symbols passed `verikernel compile` and a separate `verify --solver dual` on the published PTX, launch bindings and specs. All **70** domain results passed (contract, memory, synchronization, functional and numerics; Z3 and CVC5), with **489** obligations and **zero spill bytes**. These are per-kernel proofs under the respective input contracts. Composition requirements and numerical checks are below.

The deployment manifest includes this inventory in the `prefill_grouped` program. There is no device timing here. The targets of <12 ms at 1,024 tokens and <45 ms at 4,096 tokens for routed projections across all layers have **not** been measured. Compare the entire sequence, including packing and epilogues, on an allocated RTX PRO 6000 before drawing performance conclusions.

## Native results

`T` is the packed token count, `C=T/16` chunks, `P=T/4+256` tile capacity. Block Y and Z are one. `verify_ms` is CPU verification time, not kernel latency. QMMA counts are static `cuobjdump --dump-sass` instruction sites. All symbols have zero HMMA and QGMMA sites. Each link points to the exact input ranges, tensor layouts and mathematical DAG; the launch, PTX, cubin, certificate and candidate files share its stem.

| Symbol / OpSpec | Work per CTA | Grid | Threads | Regs | Spill B | verify_ms | QMMA |
|---|---|---|---:|---:|---:|---:|---:|
| [vk_moe_fp8_quant_act_e4m3](out_sm_120a/vk_moe_fp8_quant_act_e4m3.spec.json) | 1×128 | `(T or 8P,16,1)` | 32 | 21 | 0 | 50 | 0 |
| [vk_moe_group_histogram](out_sm_120a/vk_moe_group_histogram.spec.json) | 128 slots × 256 experts | `(C,1,1)` | 256 | 14 | 0 | 26 | 0 |
| [vk_moe_group_prefix](out_sm_120a/vk_moe_group_prefix.spec.json) | 256 exclusive counts | `(C,1,1)` | 256 | 20 | 0 | 27 | 0 |
| [vk_moe_group_counts](out_sm_120a/vk_moe_group_counts.spec.json) | 256 totals | `(1,1,1)` | 256 | 12 | 0 | 23 | 0 |
| [vk_moe_group_sizes](out_sm_120a/vk_moe_group_sizes.spec.json) | 256 tile counts | `(1,1,1)` | 256 | 12 | 0 | 28 | 0 |
| [vk_moe_group_offsets](out_sm_120a/vk_moe_group_offsets.spec.json) | 256 intervals | `(1,1,1)` | 256 | 22 | 0 | 34 | 0 |
| [vk_moe_group_sort](out_sm_120a/vk_moe_group_sort.spec.json) | 128 destinations | `(C,1,1)` | 128 | 24 | 0 | 37 | 0 |
| [vk_moe_group_tiles](out_sm_120a/vk_moe_group_tiles.spec.json) | 1 tile ID | `(P,1,1)` | 256 | 18 | 0 | 35 | 0 |
| [vk_moe_group_clear](out_sm_120a/vk_moe_group_clear.spec.json) | 2,048 bytes + 16 scales | `(P,32,1)` | 256 | 16 | 0 | 82 | 0 |
| [vk_moe_pack_e4m3](out_sm_120a/vk_moe_pack_e4m3.spec.json) | 1 routed input row | `(T,8,1)` | 256 | 21 | 0 | 3200 | 0 |
| [vk_moe_fp8_grouped_gate_up_mma](out_sm_120a/vk_moe_fp8_grouped_gate_up_mma.spec.json) | 32×64, K=2048 | `(8,P,1)` | 128 | 72 | 0 | 11525 | 16 |
| [vk_moe_group_swiglu](out_sm_120a/vk_moe_group_swiglu.spec.json) | 256 elements | `(64P,1,1)` | 256 | 16 | 0 | 27 | 0 |
| [vk_moe_fp8_grouped_down_mma](out_sm_120a/vk_moe_fp8_grouped_down_mma.spec.json) | 32×64, K=512 | `(32,P,1)` | 128 | 72 | 0 | 12493 | 16 |
| [vk_moe_unpack_bf16](out_sm_120a/vk_moe_unpack_bf16.spec.json) | 1 routed output row | `(T,8,1)` | 256 | 18 | 0 | 24 | 0 |

[Both projections](src/moe_mma.rs) have 12,288 bytes of static shared memory and two 64-byte K stages. `vk_moe_group_tiles` uses 32 bytes; the other kernels use none. No dynamic shared memory or TMA descriptors are needed. In each block-128 iteration the four warps form a 2×2 grid of 16×32 fragments. Six `LDGSTS.E.BYPASS.128` sites stage one X and two W row groups per half, with `Xor64B` addressing. `wait_group 1` allows the second half to remain in flight during the first half's MMAs. `wait_group 0` and the CTA barriers protect reads and reuse. Twelve `LDSM.16.M88.4` sites feed sixteen `QMMA.16832.F32.E4M3.E4M3` instructions per warp per loop iteration. That is 256 dynamic QMMA instructions per warp for each gate or up launch and 64 for down.

## Binding and dispatch recipe

Use this unpadded recipe only for prefill with `16 <= T <= 32768` and `T % 16 == 0`. Use the padding recipe for other in-range lengths and keep the scalar path for decode. Set `C`, `P` and `R=32P` from **T alone**; `P=512` at 1,024 tokens and `P=1280` at 4,096. No data-dependent launch grid, CPU readback or cross-CTA atomics. The last 256 tiles of capacity allow for per-expert rounding, not a per-expert token cap.

Supply immutable device `u32` iotas `expert_ids[256]`, `chunk_ids[C]`, `slot_ids[128]`, `tile_ids[P]`, `row_ids[32]`, `column_ids[2048]` with value `i` at position `i`. `slot_ids` are **within-chunk positions**, not cache IDs. Supply `ceil_tiles: f32[262145]` with `ceil_tiles[n] = ((n+31)/32) as f32` using integer division for `0..=262144`. Prepare once per batch, not per layer. The full table covers even repeated selections of a single expert. VeriKernel currently cannot lift the integer `shr` in `(count+31)>>5` as a stored value; the verified `Gather` avoids that requirement. The iotas and lookup contents are caller obligations, not inferred from their range annotations.

Below are positional calls in dependency order, with the `vk_` prefix omitted. The final `T`, `C`, `P` or `8P` argument is a by-value `u32`; all other arguments are device pointers. Keep the ordinary router, rank weights, shared expert and rank-ordered `moe_merge`. Bind packed FP8 buffers as `FP8E4M3`, not `U32`. Keep inputs and outputs disjoint within each call, except the two explicitly updated buffers in `moe_pack_e4m3`.

```text
moe_fp8_quant_act_e4m3(x, x_q, x_scale, T)
moe_group_histogram(experts, expert_ids, hist, C)
moe_group_prefix(hist, chunk_ids, prefix, C)
moe_group_counts(hist, counts, C)
moe_group_sizes(counts, ceil_tiles, sizes)
moe_group_offsets(sizes, expert_ids, offsets, ends)
moe_group_sort(experts, prefix, offsets, slot_ids, destinations, C)
moe_group_tiles(ends, tile_ids, tile_expert_ids, P)
moe_group_clear(tile_ids, row_ids, column_ids, sorted, scales, P)
moe_pack_e4m3(x_q, x_scale, destinations, sorted, scales, T)
moe_fp8_grouped_gate_up_mma(sorted, tile_expert_ids, scales, gate_w, gate_scale, gate, P)
moe_fp8_grouped_gate_up_mma(sorted, tile_expert_ids, scales, up_w, up_scale, up, P)
moe_group_swiglu(gate, up, act, P)
moe_fp8_quant_act_e4m3(act, act_q, act_scale, 8P)
moe_fp8_grouped_down_mma(act_q, tile_expert_ids, act_scale, down_w, down_scale, down, P)
moe_unpack_bf16(down, destinations, routed, T)
```

- `x: bf16[T,2048]`, `x_q: e4m3[T,2048]`, `x_scale: f32[T,16]`. `experts` and `destinations` are `u32[T,8]` viewed as `[C,128]`. `hist` and `prefix` are `f32[C,256]`. `counts` is `u32[256]`; `sizes`, `offsets` and `ends` are `f32[256]` in units of tiles. `tile_expert_ids: u32[P]`.
- Reserve the **full certified indexed views** for pack and unpack: `sorted: e4m3[270336,2048]`, `scales: f32[270336,16]`, `down: bf16[270336,2048]`. The package clears the active `R` rows of sorted codes and scales before each scatter and writes all `R` down rows before unpack. Only those rows are addressed. Workspace reuse does not initialize the unused suffix; per-kernel certificates are conditional on their OpSpec input contracts, not a proof of whole-arena initialization. Its three broadcast axes define a dense zero tensor; ptxas eliminates the index loads (zero `LDG` sites). All GEMMs use only the first `R` rows. `routed: bf16[T,8,2048]` is in original rank order.
- `gate`, `up`, `act`: `bf16[R,512]`. Use separate BF16-rounded gate and up before `B(silu(gate)*up)`. `act_q: e4m3[R,512]`, `act_scale: f32[R,4]`. Four 512-element rows pack exactly into one quantizer row, so use `R/4=8P` (at most 67,584). The two quantizations both use `max(amax(abs(x)),1e-10)/448` and the rounded reciprocal. Two typed `cvt.rn.satfinite.e4m3x2.f32` / `st.global.b16` pairs preserve four packed bytes per lane and finite-store proofs; the `mov.b32`-packed variant lost its numeric envelope. Typed widening and repacking in the scatter preserve finite E4M3 values.
- Gate and up each use original row-major `e4m3[256,512,2048]`, `f32[256,4,16]`; down uses `e4m3[256,2048,512]`, `f32[256,16,4]`. The 2D weight ABI flattens only expert and output row. Each `Gather` selects one expert per tile. Every 128 columns, four unscaled `m16n8k32` operations form a fresh FP32 partial per fragment. FMA that partial times `activation_scale[m,b] * weight_scale[e,n/128,b]` into a **different** FP32 running total, then cast the final projection once. No MXFP8 or rescaling of prior blocks.

### Why the scatter has unique destinations

For expert `e`, let `H[c,e]` count its occurrences in chunk `c`. The exclusive prefix is `sum_{j<c} H[j,e]`. Add the count of matching earlier positions in the current chunk. The result is exactly the number of earlier occurrences in the flattened `(token,rank)` order, hence the consecutive ranks `0..count[e]-1` once each. Adding `32*offsets[e]` puts these ranks inside `[32*offsets[e],32*ends[e])` because `ends[e]-offsets[e]=ceil(count[e]/32)`. The intervals are disjoint, and their total length is at most `8T + 31*256 <= R`. No relevant integer exceeds the exact FP32 integer range. Counting the ends `<= tile` skips empty experts and gives the unique expert for every occupied tile. Surplus tiles use expert 255 with zero inputs. The inverse gather uses only the original `8T` destinations, never padding.

This argument depends on the specified tables, bounds and launch ordering. The scatter certificate requires `Unique` on `destinations`; VeriKernel verifies each launch, not a separate cross-launch bijection theorem. The [Rust tests](src/moe_group.rs) compare the formula with a stable sort and check injectivity, tile ownership and inverse rank order, including a maximum-size all-one-expert case. `moe_group_prefix` uses a dense triangular contraction costing `256*C*C` terms; include this stage and surplus tiles in performance measurements, especially at the longest supported length.

## Validation

- Tracked Rust tests compare full 32×64 CTA lane maps with the scalar 8×16 FMA block reference on exactly representable E4M3 inputs at both K sizes, with row/block-dependent activation scales and distinct weight groups. They also check the pipeline, typed pack ABI, PTX/spec structure and published artifact hashes.
- Additional worktree-local CPU PTX simulation used VeriKernel's `simulate_grid` on the published code. A 32-token routing case round-tripped all 256 slots through 288 occupied/padded rows, checked zero padding and compared stable order. Packed vs widened quantization matched on 2,048 values and 16 scales, including an all-zero block. On exact signed E4M3 inputs and nonzero expert ID, three output CTAs (192 BF16 columns in the first row) compared with six scalar CTAs per projection: **0/384 bytes different** for gate/up plus SwiGLU vs `vk_moe_fp8_gate_up` and **0/384** for down vs `vk_moe_fp8_down`. These checks are not a bitwise guarantee for arbitrary floating-point inputs. Check checkpoint ranges, intermediate BF16 drift, routing and logits on device before changing the default graph.
- To rebuild from the shared checkout root, use the pinned verify container and the worktree-local verifier:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-opt-prefill-pad16/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo build --release --locked --offline
bin=target/release/qwen4-vk-kernels
$bin build --manifest-out grouped_moe_manifest.json
$bin build --manifest-out grouped_moe_manifest.json --verify-only
cargo test --locked --offline'
```
