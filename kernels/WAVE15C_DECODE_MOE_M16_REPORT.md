# Grouped decode FP8 experts on sm_120a

**Decode switches to M16 at 16 tokens.** The two new projections use 80 registers per thread and 10 KiB of static shared memory, with no spills. The estimated residency ceiling rises from 16 to 24 warps per SM. At batch 64 the captured grid covers 4,352 rows instead of 8,448. This is a CPU, compiler and disassembly result, **not a measured latency improvement**. The supplied baseline attributed 8.169 ms of a 24.18 ms step to grouped projections. No GPU, cloud instance, checkpoint logits or new CUPTI trace was used.

## What changed

- [MMA generator](src/moe_mma.rs): four warps each compute 16×32 of the 16×128 CTA output. Each thread owns 16 FP32 output accumulators and a fresh 16-value dot partial per K128 scale block. Four K32 products accumulate before `fma(partial, x_scale * w_scale, total)`. Gate and up still launch separately; each projection rounds to BF16. No weights, scales or checkpoint bindings changed.
- A 16×128 E4M3 activation panel is copied once per K128. Each thread copies 16 bytes using `row=tid%16`, `stripe=tid/16`. Two 128×64 weight halves reuse one 8 KiB shared panel. The extra barrier protects the first half's readers before the second copy. This sacrifices the M32 kernel's overlap between halves to reduce shared-memory and register pressure. The virtual expert 256 bypasses copies, scale reads, synchronization and MMA, but still writes defined zeros.
- [Metadata](src/moe_group.rs) uses new M16 offsets, stable sort, first-layer init and later-layer sparse clear. The immutable [count table](../src/plan.rs) uses `ceil(n/16)` for grouped decode and `ceil(n/32)` for grouped prefill. The earlier `pad16_moe_manifest.json` refers to **16-token routing chunks**, not 16-row projections.
- [Graph](../src/steps.rs): only `decode_grouped` binds the six new symbols. A separate tile-ID buffer accommodates the larger number of M16 tiles. The unchanged fused SwiGLU/quantizer consumes a pair of consecutive M16 tiles per 32-row unit. It never reduces across rows or mixes experts. A separate M16 copy of this kernel was unnecessary; a trial recompile of the duplicate was inconclusive on explicit E4M3/F32 rounding in the pinned checker. It is **not** deployed. Existing pack, quantizer, unpack and merge kernels retain their original binaries and proofs.

## Native resources

`cuobjdump -sass` static sites per warp per K128 loop body, not measured instruction counts. `ptxas -arch=sm_120a -O3 -v --warn-on-spills` reproduced all six deployed cubins byte-for-byte. Each has zero local stack and zero spill loads/stores. No `.cu` files.

| Projection | Tile | QMMA.16832 | LDGSTS | LDSM | BAR.SYNC | DEPBAR.LE | Regs/thread | Static SMEM | CTAs/SM | Warps/SM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Gate or up, before | 32×128 | 32 | 10 | 16 | 3 | 2 | 128 | 20,480 B | 4 | 16 |
| Gate or up, after | 16×128 | 16 | 9 | 12 | 4 | 2 | 80 | 10,240 B | 6 | 24 |
| Down, before | 32×128 | 32 | 10 | 16 | 3 | 2 | 128 | 20,480 B | 4 | 16 |
| Down, after | 16×128 | 16 | 9 | 12 | 4 | 2 | 80 | 10,240 B | 6 | 24 |

At 128 threads/CTA, the 65,536-register file fits `floor(65536/(128*80))=6` new blocks versus four old. `cuobjdump -res-usage` counts 11,264 and 21,504 bytes respectively including the device reservation. At 100 KiB shared memory and 48 warps/SM, theoretical occupancy is 50% versus 33.3%. A 72-register trial spilled and was discarded. Per live tile, each warp executes 256 instead of 512 QMMA instructions for gate or up (16 blocks), and 64 instead of 128 for down (four blocks).

## Capacity, sentinel isolation and crossover

Let `b=seqs=tokens` for single-query decode, `S=8b` and `n_e` be real route counts. `A_M=sum_e ceil(n_e/M)` counts live tiles. Each live expert contributes at most `M-1` padding rows, hence `A_16 <= min(S, floor((S+15*256)/16))`. Use the smallest **even** bound `P16=2*ceil(min(8b,240+floor(b/2))/2)`. Equivalently, the graph binds `4*min(b,32)+ceil(max(b-33,0)/4)` pairs. This is a pure function of the capture bucket, never a readback or data-dependent grid. At b96 it reserves at most 288 tiles and 4,608 rows. M32 prefill still uses `P32=min(8b,248+ceil(b/4))`.

Histogram excludes chunk sentinel 256. Sort adds `16*offset[e]`, chunk prefixes and the earlier matching slots, so distinct real routes map bijectively into `[16*offset[e],16*offset[e]+n_e)`. Only the first `8b` entries reach pack/unpack; the sentinel suffix maps to zero and is never scattered. Sparse clear touches exactly the remaining rows through the end of each live expert's last tile. Zero is a null clear index, always occupied by a real route. Empty experts consume no tiles; entries beyond `A_16` get ID 256. Layer zero initializes the whole launch view. Subsequent layers can leave inactive tiles stale because the projection bypasses them. Fixed indexed backing allocations remain intact.

| b | Routes | M32 capacity / rows | M16 capacity / rows | M16 projection CTAs | Expected live M16 tiles | Direct / grouped FP8 weights over 40 layers (GB) |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 128 | 128 / 4,096 | 128 / 2,048 | 3,072 | 101.962 | 16.106 / 12.830 |
| 24 | 192 | 192 / 6,144 | 192 / 3,072 | 4,608 | 136.513 | 24.159 / 17.177 |
| 64 | 512 | 264 / 8,448 | 272 / 4,352 | 6,528 | 222.442 | 64.425 / 27.990 |
| 96 | 768 | 272 / 8,704 | 288 / 4,608 | 6,912 | 243.850 | 96.637 / 30.683 |

The M32 column at b16 is hypothetical: the previous cutoff was 24. Each gate/up/down weight set is `3*512*2048=3,145,728` bytes plus 768 bytes of block scales. Logical FP8 requests are `3 MiB * S` per layer direct, or `3 MiB * A_M` grouped; inactive tiles read no weights. The estimates assume independent tokens choosing eight distinct experts uniformly: `X ~ Binomial(b,1/32)` and `E[A_M]=256*sum(j>=0,Pr[X>jM])`. These are not DRAM counts. At b16 no real expert needs two M16 tiles: exactly 8–128 live tiles depending on routing, at most 256 as requested. The expected 20.34% reduction in requested weights and 3,072 versus `128*(32+128)=20,480` projection CTAs motivate **16** over 24. Grouping adds 11 launches per layer and padded arithmetic. No routing-independent strict latency ordering follows; measure both cutoffs on an allocated GPU before claiming a speedup.

At b64 logical weight traffic is almost identical between the grouped layouts under that model; skew can require extra M16 reads above 16 routes per expert. The benefit sought is half the projection arithmetic per live tile, not half the weight traffic. Static rows fall 48.48%; fused SwiGLU goes from 8,448 to 4,352 CTAs and sparse clear from 8,192 to 4,096. Pack stays at 64 CTAs, and sort at `8*ceil(64/16)=32`: neither did padded-row work. Tile count itself does **not** halve.

## Evidence

The provided `verikernel-z3` SHA-256 was `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. Native `compile` uses its built-in Z3 backend; both the report and native certificate must say `z3`. Independent `verify --solver z3 --require contract,memory,sync,functional,numerics` on the deployed files passed **30/30 domains, 475 obligations**. No existing certificate was replaced. A second build matched the [six-entry manifest](out_sm_120a/decode_moe_m16_manifest.json) and all 42 companion files byte-for-byte. The [106-entry deployment manifest](out_sm_120a/manifest.json) SHA-256 is `b9074058a4ab1b0f49a27b43037ec886046d179a7c79a39302e6b46699d7ddf1`.

| New symbol (omit `vk_`) | Threads | Registers | Static SMEM (B) | Spill bytes | Z3 obligations |
|---|---:|---:|---:|---:|---:|
| `moe_group_offsets_m16` | 256 | 20 | 32 | 0 | 35 |
| `moe_group_sort_m16` | 128 | 40 | 0 | 0 | 42 |
| `moe_group_init_m16` | 256 | 16 | 0 | 0 | 46 |
| `moe_group_clear_m16` | 256 | 16 | 0 | 0 | 52 |
| `moe_fp8_grouped_gate_up_mma_m16` | 128 | 80 | 10,240 | 0 | 150 |
| `moe_fp8_grouped_down_mma_m16` | 128 | 80 | 10,240 | 0 | 150 |

[Full-grid PTX simulation](tests/moe_m16.rs) used the published launches, not a CPU substitute for any stage. It exercised chunk padding through both scans, offsets, sort, tile IDs, dense init, sparse clear on stale storage, input quantization, pack, gate, up, rounded SwiGLU/quantization, down and unpack. The skewed 66-token fixture assigns 1 through 32 routes to 32 experts, leaves 224 experts empty and pads 14 chunk tokens. Exactly 48 of 274 tiles are live. All 528 real destinations were stable; row zero stayed valid, the chunk suffix was isolated and inactive tiles produced zeros. All **1,622,016 BF16 values** (`528*(512+512+2048)`) matched the scalar FP32 block-128 reference bit-for-bit. The fixture uses exactly representable signed coefficients, one nonzero per active block, power-of-two activation scales and a gate of 32. This checks addressing, accumulation, scaling and rounding on those inputs, not universal equality to scalar reductions or checkpoint inference. The proofs assume finite inputs and the declared ranges (including projection activation scales ≤147 and weight scales ≤65,536), valid iotas, the correct count table and unique real destinations.

The capacity test covers all 81 batch sizes from 16 to 96 and an all-255 stress case. Both packages passed formatting and all-target Clippy with warnings denied, 61 kernel unit tests passed, and the model-package redline audit passed. At each setting below, mandatory certificates passed 12 library tests, 26 CPU gate tests and weightless CLI artifact checks (106 modules, 6,692 calls, zero errors).

| Tokens / sequences / slots | Arena bytes |
|---|---:|
| 8192 / 64 / 128 | 2,809,299,968 |
| 8192 / 96 / 160 | 3,056,505,856 |
| 4096 / 31 / 32 | 1,719,602,944 |

Compared to `55f9a18`, all 100 existing manifest records are identical. In the default `--emit-graph` comparison, all original variables, groups, states, 1,385 buffers, 92 ops and 100 modules were unchanged. The entire `prefill`, `prefill_grouped` and direct `decode` programs matched, including their 1,705, 2,105 and 1,221 calls. Only grouped decode changed; it still has 1,661 calls. The supplied T=128 KL=0.04368 was **not** remeasured.

## Reproduction from the enclosing checkout

```sh
pkg=models/wt-wave15c-decode-moe-m16
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel-z3
  sha256sum "$VERIKERNEL"
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline --bin qwen4-vk-kernels
  cargo build --locked --offline --release
  bin=target/release/qwen4-vk-kernels
  $bin build --out target/recheck --manifest-out decode_moe_m16_manifest.json
  for file in target/recheck/*; do cmp "$file" "out_sm_120a/${file##*/}"; done
  $bin build --out target/recheck --manifest-out decode_moe_m16_manifest.json --verify-only
  CARGO_PROFILE_TEST_OPT_LEVEL=3 CARGO_PROFILE_TEST_DEBUG=0 cargo test --locked --offline --test moe_m16
  for f in out_sm_120a/vk_moe_fp8_grouped_*mma*.cubin; do
    cuobjdump -res-usage "$f"
    cuobjdump -sass "$f" | grep -oE "QMMA.16832|LDGSTS|BAR.SYNC|LDSM|DEPBAR.LE" | sort | uniq -c
  done
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --locked --offline --lib
    cargo test --locked --offline --test cpu_gate
    target/debug/makos verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```
