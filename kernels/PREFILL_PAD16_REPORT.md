# Grouped FP8 MoE for arbitrary prefill lengths on `sm_120a`

[Candidate manifest](out_sm_120a/pad16_moe_manifest.json) SHA-256: `68e2e3bfa5432d91a979fc9a5d8070c85e5919e5edf852f343fcf8a7f8adf03b`.

**15 symbols, 75/75 domains passed, 496 obligations, zero spill bytes.** Each symbol passed `verikernel compile` and an independent `verify --solver dual` on the published PTX, spec and launch (Z3 and CVC5; contract, memory, synchronization, functional and numerics). Only the padding kernel is new. The histogram accepts sentinel 256 without changing its cubin. The sort now guards both indexed loads and masks the local rank. The other 12 symbols, including both QMMA kernels, are unchanged. This inventory does **not** change the deployment manifest, StepGraph, `plan_step` or profiles. There are no GPU latency or checkpoint-accuracy measurements here.

## `plan_step` integration

For prefill with packed token count `16 <= T <= 32768`, use the grouped path **without a divisibility test**. Keep the existing dispatch for smaller batches and decode. Pass the following by-value `u32` dimensions; the relationship between `T` and `C` is a caller obligation:

```text
C = T.div_ceil(16)
T_pad = 16 * C
P = 4 * C + 256
R = 32 * P
```

| T | C | Extra token rows | P |
|---:|---:|---:|---:|
| 16 | 1 | 0 | 260 |
| 17 | 2 | 15 | 264 |
| 31 | 2 | 1 | 264 |
| 458 | 29 | 6 | 372 |
| 1025 | 65 | 15 | 516 |
| 4095 | 256 | 1 | 1280 |
| 4554 | 285 | 6 | 1396 |
| 8396 | 525 | 4 | 2356 |
| 32768 | 2048 | 0 | 8448 |

1. Keep the router, rank weights, shared expert and rank-ordered merge unchanged. Allocate **two distinct** `u32[C,128]` buffers, `experts_pad` and `destinations`, each `512*C` bytes. Run `vk_moe_pad_experts_16(experts, experts_pad, T, C)` after routing. It loads only real `[T,8]` entries, in order, then fills the suffix with 256. There is no padding of the input activations, rank weights or routed outputs.
2. Bind **`experts_pad`** as the first argument of both histogram and sort. Run the grouping stages with `C` and `P` as listed below. Supply immutable zero-based `u32` iotas for `expert_ids`, `chunk_ids`, `slot_ids`, `tile_ids`, `row_ids` and `column_ids` and `ceil_tiles[n] = n.div_ceil(32) as f32` for `0..=262144`. These contents are caller obligations; `slot_ids` are within-chunk positions.
3. Quantize `x` using `T`. Clear the first `R` rows of `sorted` and `scales` before packing. Pack and unpack **only** the first `8*T` destinations, viewed as `[T,8]`, on grid `[T,8,1]`. Never scatter the zero suffix: row 0 may be a real destination. Preserve the full 270,336-row indexed allocations for `sorted`, `scales` and `down` even when `R` is smaller, including finite, in-range backing values. Use disjoint buffers except for the explicitly updated pack targets.
4. Launch the gate/up projection twice on `sorted` and `scales` with the gate and up weights respectively. Feed the separate BF16 outputs to SwiGLU. Quantize `act` with `8*P` (four 512-wide rows per 2048-wide quantizer row); bind the result as `[R,512]` and the scales as `[R,4]` for down. Unpack `down` to `routed` before the usual merge. See the [grouped projection report](GROUPED_MOE_MMA_REPORT.md) for scale math and weight layouts.

### Why padding does not change any real result

For chunk `c` and within-chunk slot `s`, the pad kernel reads `experts[16*c + s/8, s%8]` only if the token is below `T`. The OpSpec uses a virtual sentinel suffix of length `T`; `16*C <= T+15 <= 2*T`, so the slice always fits. ID 256 matches none of the 256 histogram columns. The sort treats column 256 of `prefix` and element 256 of `offsets` as **virtual** zeros, never loads them, and replaces the within-chunk count by zero on those lanes.

Each real destination is `32*offsets[e] + prefix[c,e] + earlier_in_chunk(e,s)`. The final two terms enumerate each expert's occurrences in original order starting at zero. The experts occupy disjoint intervals of `ceil(count[e]/32)` tiles. This gives a bijection between the `8*T` real slots and the **occupied** rows (not necessarily a dense range due to gaps between experts). The inverse gather restores token/rank order. `Unique` on the real prefix is a cross-launch obligation, not a theorem about the entire padded destination buffer.

If `U` is the number of occupied tiles, `32*U <= 8*T + 31*256 <= 128*C + 32*256 = 32*P`. Sentinels add **no occupied tiles**. The fixed grid still processes surplus capacity, including up to three more tiles than `T.div_ceil(4) + 256`; `P` is a safe bound, not the actual tile count. At maximum size `R = 270336` and `8*P = 67584`, both within the existing contracts.

## Certified signatures and resources

`R`/`W`/`RW` before a parameter denote device read/write access. In a shape `R = 32*P`; `N` is `T` or `8*P`. All arrays are contiguous and arguments positional. `tokens`, `chunks` and `tiles` are `u32` values. The first `experts` input admits `0..=255`; the two grouped `experts` inputs admit `0..=256`. See the [generated specs](out_sm_120a/) for remaining numeric ranges.

```text
vk_moe_pad_experts_16(R experts:u32[T,8], W experts_pad:u32[C,128], tokens:u32, chunks:u32)
vk_moe_group_histogram(R experts:u32[C,128], R expert_ids:u32[256], W hist:f32[C,256], chunks:u32)
vk_moe_group_prefix(R hist:f32[C,256], R chunk_ids:u32[C], W prefix:f32[C,256], chunks:u32)
vk_moe_group_counts(R hist:f32[C,256], W counts:u32[256], chunks:u32)
vk_moe_group_sizes(R counts:u32[256], R ceil_tiles:f32[262145], W sizes:f32[256])
vk_moe_group_offsets(R sizes:f32[256], R expert_ids:u32[256], W offsets:f32[256], W ends:f32[256])
vk_moe_group_sort(R experts:u32[C,128], R prefix:f32[C,256], R offsets:f32[256], R slot_ids:u32[128], W destinations:u32[C,128], chunks:u32)
vk_moe_group_tiles(R ends:f32[256], R tile_ids:u32[P], W tile_expert_ids:u32[P], tiles:u32)
vk_moe_group_clear(R tile_ids:u32[P,1,1], R row_ids:u32[1,32,1], R column_ids:u32[1,1,2048], W sorted:e4m3[P,32,2048], W scales:f32[R,16], tiles:u32)
vk_moe_fp8_quant_act_e4m3(R x:bf16[N,16,128], W x_q:e4m3[N,16,128], W x_scale:f32[N,16,1], tokens:u32)
vk_moe_pack_e4m3(R x:e4m3[T,1,2048], R scale:f32[T,1,16], R destinations:u32[T,8], RW sorted:e4m3[270336,2048], RW scales:f32[270336,16], tokens:u32)
vk_moe_fp8_grouped_gate_up_mma(R x:e4m3[R,2048], R tile_expert_ids:u32[P], R x_scale:f32[R,16], R w:e4m3[131072,2048], R w_scale:f32[256,4,16], W y:bf16[R,512], tiles:u32)
vk_moe_group_swiglu(R gate:bf16[64*P,256], R up:bf16[64*P,256], W act:bf16[64*P,256], tiles:u32)
vk_moe_fp8_grouped_down_mma(R x:e4m3[R,512], R tile_expert_ids:u32[P], R x_scale:f32[R,4], R w:e4m3[524288,512], R w_scale:f32[256,16,4], W y:bf16[R,2048], tiles:u32)
vk_moe_unpack_bf16(R sorted:bf16[270336,2048], R destinations:u32[T,8], W routed:bf16[T,8,2048], tokens:u32)
```

Block Y/Z are 1. `verify_ms` is CPU verification time, not device time. `cuobjdump --dump-sass` found 16 static `QMMA.16832.F32.E4M3.E4M3` sites in each projection and no HMMA or QGMMA sites in the inventory.

| Symbol | Grid | Threads | Regs | Spill B | verify_ms |
|---|---|---:|---:|---:|---:|
| `vk_moe_pad_experts_16` | `(C,1,1)` | 128 | 10 | 0 | 171 |
| `vk_moe_group_histogram` | `(C,1,1)` | 256 | 14 | 0 | 26 |
| `vk_moe_group_prefix` | `(C,1,1)` | 256 | 20 | 0 | 27 |
| `vk_moe_group_counts` | `(1,1,1)` | 256 | 12 | 0 | 24 |
| `vk_moe_group_sizes` | `(1,1,1)` | 256 | 12 | 0 | 33 |
| `vk_moe_group_offsets` | `(1,1,1)` | 256 | 22 | 0 | 36 |
| `vk_moe_group_sort` | `(C,1,1)` | 128 | 24 | 0 | 37 |
| `vk_moe_group_tiles` | `(P,1,1)` | 256 | 18 | 0 | 33 |
| `vk_moe_group_clear` | `(P,32,1)` | 256 | 16 | 0 | 85 |
| `vk_moe_fp8_quant_act_e4m3` | `(N,16,1)` | 32 | 21 | 0 | 52 |
| `vk_moe_pack_e4m3` | `(T,8,1)` | 256 | 21 | 0 | 3131 |
| `vk_moe_fp8_grouped_gate_up_mma` | `(8,P,1)` | 128 | 72 | 0 | 11708 |
| `vk_moe_group_swiglu` | `(64P,1,1)` | 256 | 16 | 0 | 31 |
| `vk_moe_fp8_grouped_down_mma` | `(32,P,1)` | 128 | 72 | 0 | 12546 |
| `vk_moe_unpack_bf16` | `(T,8,1)` | 256 | 18 | 0 | 25 |

## Regression and reproduction

The [pure Rust test](src/moe_group.rs) compares padded counts with direct counts, destinations with a stable unpadded sort, and unpacked BF16 outputs with an independent token/expert encoding. The sparse E4M3 fixture uses exact unit-scale inputs, a gate of 32 and a diagonal up weight of 1/32. Across `T = 17, 31, 458, 1025, 4095` all **45,008 routed slots** round-tripped with zero mismatches. The test also covers every nonzero remainder, 513, 1001, 4554, 8396, 32767 and a skewed all-255 case. The existing [MMA tests](src/moe_mma.rs) compare both projection widths against scalar block references. These are CPU checks, not a general bitwise guarantee for floating-point model execution.

Negative controls on temporary PTX copies were rejected as expected: changing the pad value to 255 or dropping the sort's local-rank mask failed `StoredExprMismatch`; removing either the pad input guard or the sort table guard failed `GlobalInBounds`.

From the shared checkout root:

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-opt-prefill-pad16/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo fmt --check
cargo clippy --locked --offline --all-targets -- -D warnings
cargo build --release --locked --offline
bin=target/release/qwen4-vk-kernels
for op in moe_group_histogram moe_group_sort; do
    $bin build --manifest-out grouped_moe_manifest.json --filter "$op"
done
$bin build --manifest-out pad16_moe_manifest.json
$bin build --manifest-out pad16_moe_manifest.json --verify-only
cargo test --locked --offline'
```
