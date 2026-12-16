# Grouped MoE: hierarchical routing scan and sparse padding

**CPU certification and native-code analysis, not a GPU timing result.** Starting at `7c8ea82`, this change removes the quadratic histogram reread, the single-block chunk loop, and 39 of 40 dense activation clears. The [graph](../src/steps.rs) still makes 9,865 calls in grouped prefill and 1,661 in grouped decode at the default capacity. Direct dispatch and the projection kernels are unchanged. No GPU or cloud instance was used. The requested **14–17 ms at 8,192 tokens** and **5–6 ms at 4,096** remain targets for CUPTI replay.

## Where the work went

The supplied 8K CUPTI numbers for prefix, counts, histogram and sort sum to **11.543 ms**. With clear and merge this is **24.508 ms**; including SwiGLU as well gives **29.138 ms**. These are baseline numbers, not post-change measurements. Dividing a metadata footprint by the aggregate latency misses the repeated loads, reduction blocks and synchronization in the old code.

| Stage | Supplied 8K ms | Old → new CTAs per layer at 8K | Mechanism |
|---|---:|---:|---|
| Prefix | 3.698 | 512 → 256 | 16-chunk exclusive scans and group sums |
| Counts | 3.392 | 1 → 8 | 32 group sums at most per expert; also produces exclusive group bases |
| Histogram | 2.944 | 131,072 → 8,192 | Four adjacent bins per warp, four warps per CTA |
| Sort | 1.509 | 65,536 → 4,096 | Four adjacent destinations per warp; combine local and group prefixes |
| Clear | 3.231 | 73,472 → 8,192 candidates after first layer | Only nonzero pad indices write codes and scales |
| Merge | 9.734 | 8,192 → 8,192 | One vector load of all eight routing weights, paired BF16 rounding |
| SwiGLU | 4.630 | 73,472 → 73,472 | Contiguous warp stripes for gate, up and quantized output |

### Scan and stable sort

In the old `cuobjdump -sass`, prefix has two loads inside the loop ending at `0x1b0`; counts has one load in the loop ending at `0x100`. Prefix actually scans **all C rows** per output and masks later chunks, not just `j<c`. At `C=512` that is 262,144 histogram loads per expert plus chunk IDs. Counts separately rereads the histogram using one CTA. The old histogram and sort do **not** run a serial 128-slot loop: each output launches a whole 128-thread block with four warp reductions, shared partials and two barriers.

[Routing code](src/moe_group.rs) now uses `C=ceil(T/16)` and `G=ceil(C/16)`. In the first scan, each of `G × 8` warps scans a stripe of 32 experts. Each lane reads up to 16 consecutive chunk counts for one expert, writes the exclusive local prefix, and publishes one subtotal. In the second scan eight warps read just the `G × 256` subtotal table and write both group bases and final counts. The 32-row maximum is unrolled, not a second triangular contraction. Both scans issue their independent loads before stores. Adjacent lanes read adjacent expert bins. Missing rows are guarded zeros; the mathematical suffixes are virtual. No host round trip, extra launch, or atomics.

| T | C / G | Old histogram reads in prefix + counts | New histogram + subtotal reads | Reduction |
|---:|---:|---:|---:|---:|
| 4,096 | 256 / 16 | 16,842,752 | 69,632 | 242× |
| 8,192 | 512 / 32 | 67,239,936 | 139,264 | 483× |

Counts above are scalar values per layer, `256(C²+C)` versus `256(C+G)`, not DRAM transactions. The second scan only has eight warps, but at 8K it reads just 32 KiB, with no loop backedge. Sort consumes both levels directly, avoiding a separate pass to add group bases.

Histogram and sort use register reuse instead of a shared-memory staging barrier. Each lane loads four contiguous route IDs once; the warp reuses all 128 IDs for four results. Each result uses an exact local sum and five XOR shuffles. Lane zero issues a single 16-byte store. This cuts the number of CTAs **16×**, the number of complete chunk vector reads **4×**, and removes both barriers. Each real destination equals

```text
32*offsets[e] + bases[c/16,e] + local[c,e] + earlier matching slots in chunk c
```

Thus the ranks for expert `e` are exactly `0..counts[e]-1` in original token/rank order. The sentinel 256 cannot access any 256-wide table and produces destination zero; only the first `8*T` real slots feed pack, unpack or merge.

### Exact padding and storage lifetime

The [ABI](../KERNEL_ABI.md#grouped-experts) distinguishes dense initialization from sparse update. `P=min(8*T,248+ceil(T/4))`, `R=32P`. The first layer initializes the `R` accessible rows once, so later `in_out` scatters operate on defined storage. All layers use the same packed workspace and bind `padded_rows=R`, not the 73,728-row physical capacity. The projection and pack binaries are unchanged and were reverified.

The offsets kernel's first warp emits 32 candidates per expert. For `n=counts[e]`, `s=ceil(n/32)`, `b=32*offsets[e]`, emit `b+n+j` only for `n+j<32s`, otherwise zero. There are **0–31** pad rows per expert, at most **7,936** in total, not a guaranteed 4,096. Empty experts and exact multiples of 32 have no pad rows. Nonzero indices are unique: they enumerate exactly `[b+n,b+32s)` in disjoint expert intervals. Row zero is necessarily real when `T>=16`. The sparse kernel's two scatters declare `unique_except(0)` and `null_index=0`; SASS exits at `0xb0` for a null or out-of-range row, before any store. Pack writes every row of `[b,b+n)` once, including all 2,048 codes and 16 scales. These disjoint ranges cover every active tile. Surplus tiles can retain old data: the CTA-uniform sentinel bypass in [both projections](src/moe_mma.rs) skips activation, scale, and weight reads and writes zero BF16 outputs.

| T | R | Dense clear bytes, 40 layers | New upper bound | Example pad rows / layer | Example clear bytes including initialization |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 40,704 | 3,438,673,920 | 739,639,296 | 2,080 | 257,292,288 |
| 8,192 | 73,472 | 6,206,914,560 | 808,845,312 | 2,496 | 360,763,392 |

Logical writes only: `2112*(R + sum(pad_rows for the remaining 39 layers))`. Examples repeat the deterministic `moe_group_sort_is_stable_for_empty_skewed_and_partial_tiles` routing fixture, not a checkpoint distribution. The CPU planner reserves **151,093,248 additional bytes** at the two 8K limits versus the previous documented arenas: keeping a packed workspace live across layers reduces overlay opportunities. All three capacity gates still fit their budgets.

### Epilogues and native resources

Merge already vectorized the eight gathers, shared row and output. The new weight vector replaces eight scalar BF16 loads. Both BF16 boundaries and rank-ordered FP32 FMAs remain. At 65,536 registers and 48 warps per SM the register-limited ceiling increases from five to six 256-thread CTAs (40 → 48 warps), not a measured occupancy. SwiGLU keeps one warp per 128-element scale block and four values per lane. It reads and stores columns `2*lane + {0,1,64,65}`. Each 32-bit warp load now covers four aligned 32-byte sectors instead of eight, and each 16-bit warp store covers two instead of four. It uses two native `F2FP.BF16` pair rounds instead of four before the max reduction. `LDG.E.128` is not used here: each input supplies eight bytes per lane; a 16-byte load would require repartitioning the reduction or overfetch. At 24 registers per thread the original already fit the warp limit.

At 8K the merge's **10.74 GB** of gathered BF16 data is only part of its **13.42 GB** of vector payload including the shared read and output write. SwiGLU moves **7.57 GB** of gate, up, codes and scales. At 1.792 TB/s these correspond to 7.49 and 4.22 ms if served entirely by DRAM. Cache reuse and actual occupancy need hardware measurement; fewer instructions or sectors are not equivalent to a latency reduction.

Static sites from `cuobjdump -sass` on the published `sm_120a` cubins. All entries below have **zero spill bytes**. Dual time is CPU `verify` wall time, not GPU time.

| `vk_moe_group_` suffix | Threads | Registers | LDG.E.128 / STG.E.128 | SHFL / BAR.SYNC | Dual ms |
|---|---:|---:|---:|---:|---:|
| histogram | 128 | 26 | 2 / 1 | 20 / 0 | 32 |
| prefix | 32 | 40 | 0 / 0 | 0 / 0 | 499 |
| counts | 32 | 64 | 0 / 0 | 0 / 0 | 8,853 |
| offsets | 256 | 22 | 0 / 0 | 5 / 2 | 72 |
| sort | 128 | 40 | 2 / 1 | 20 / 0 | 74 |
| init | 256 | 16 | 0 / 0 | 0 / 0 | 84 |
| clear | 256 | 16 | 0 / 0 | 0 / 0 | 152 |
| merge | 256 | 40 | 10 / 1 | 0 / 0 | 58 |
| swiglu | 128 | 24 | 0 / 0 | 5 / 0 | 1,154 |

## Evidence and reproduction

- Pinned VeriKernel SHA-256 `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. All 17 [grouped entries](out_sm_120a/pad16_moe_manifest.json) compiled without spills, then passed explicit Z3 and CVC5 verification for contract, memory, synchronization, functional and numerics (**85/85**). No `.cu` sources. [Deployment manifest](out_sm_120a/manifest.json) SHA-256 `ebbb065e557123285ef36a52701987ad7eb5a65d47d221898c0910ab9b44e4e8`.
- Both packages passed fmt and clippy with warnings denied. **53 generator tests** passed, including inventory hash/ABI checks. The [CPU graph gates](../tests/cpu_gate.rs) and library tests passed with strict certs at each limit below. Package audit passed. Weightless artifact check: **PASS**, 101 modules, 22,212 calls across four programs, zero errors.
- The tracked permutation tests check exact destinations, interval coverage, sentinel exclusion and inverse outputs, including the 255/256/257-token scan boundary, 8,192 tokens and all routes selecting expert 255. An additional worktree-local CPU trace evaluated the emitted histogram, prefix, counts, sizes, offsets, sort, tiles and sparse-clear PTX subset in lockstep on exact nonnegative integers. It checked stable slots against a scalar stable sort and checked every candidate code pair and scale against an untouched marker. It passed at 16, 17, 31, 255, 256, 257, 4,095, 4,096, 8,191 and 8,192 tokens, plus all-one-expert 8K (zero pad writes, 7,936 surplus rows). This supplemental check is not a GPU simulator or a checkpoint parity test.
- Per-kernel proofs assume the supplied ranges, iotas, ceiling table, dimensions and scatter invariants. The coverage argument and tests check composition; certificates do not establish cross-kernel invariants for arbitrary callers. Replay identical expert histograms and checkpoint logits on allocated hardware, including small grouped decode, before accepting a speedup.

| Maximum tokens / sequences / sequence slots | Library / CPU tests | Arena bytes |
|---|---:|---:|
| 8192 / 64 / 128 | 12 / 24 | 3,078,452,224 |
| 8192 / 96 / 160 | 12 / 24 | 3,307,828,224 |
| 4096 / 31 / 32 | 12 / 24 | 2,079,777,792 |

Run from the shared checkout root. The isolated build below reproduces the grouped entries without writing any unrelated kernels. The deployment and grouped inventories use those same records, sorted by symbol; `grouped_moe_manifest.json` excludes `moe_pad_experts_16`.

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-wave11b-moe-metadata/kernels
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
for f in out_sm_120a/vk_moe_group_*.cubin; do cuobjdump -sass "$f"; done'
./script/dev exec bash -ec '
cd /workspace/models/wt-wave11b-moe-metadata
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
cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts --json'
just audit package models/wt-wave11b-moe-metadata
```
