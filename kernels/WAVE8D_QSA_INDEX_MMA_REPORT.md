# QSA score and paged attention on `sm_120a`

Two kernels changed relative to `45d5b5cd3e21`. The [index scorer](src/topk.rs) now computes four independent group scores per warp with FP32 FMAs. [Prefill attention](src/qsa.rs) still uses BF16 Tensor Cores; it does less address arithmetic and rescales only the live output rows. Split attention is byte-identical. The score HMMA and double-buffered attention experiments **did not qualify for deployment**.

**Latency is unmeasured.** The CPU-only containers had no NVIDIA driver. The supplied `prefill_q4096` baselines are 7.96 ms for scoring and 28.56 ms for attention across ten layers. The goals of 1.5–2 ms and 23.5 ms, respectively, and the combined 10–12 ms saving remain to be checked on an RTX PRO 6000 Blackwell. Static instruction counts are not timing estimates.

## Index score

The grid remains `[cdiv(max_groups, 8), tokens, 1]`; the [block](out_sm_120a/vk_qsa_index_score_fast.launch.json) is now 64 threads instead of 256. The [package launch](../src/ops.rs) matches. Parameter order, workspace, output stride and symbolic limits are unchanged: `tokens=1..32768`, `max_groups=512..262144`, `seq_slots=2..256`, `kv_pages_m1=0..262143`, inclusive.

For token `t` and group `g`, the valid result is `sum_h max(0, dot(iq[t,0,h,:], key[t,g,:])) / sqrt(128)` over four heads. There is no extra head weight. The sequence selects the `i_rows` row, and `g` selects its column. An out-of-range sequence or physical row supplies a zero key. If `ranks[g] >= floor((positions[t]+1)/4)`, skip the row-table and key reads and write exactly `-1`. The mask depends on the supplied ranks, not on their order.

- Eight lanes own one group. Lane `l` within a subgroup reads channels `8*l + 0..7` and `64 + 8*l + 0..7` with two 128-bit loads. The key vectors feed all four heads. Each lane widens BF16 to FP32 and performs 16 FP32 FMAs per head. Three XOR exchanges at distances 4, 2 and 1 reduce each dot without crossing subgroup boundaries. The [OpSpec](out_sm_120a/vk_qsa_index_score_fast.spec.json) transposes stripe and lane axes before grouping the products. The grouping changes rounding, not precision.
- All lanes reach the full-mask exchanges. Tail subgroups clamp input indices to `max_groups-1` and exit after the exchanges. Only lanes 0, 8, 16 and 24 can store. Masked groups still perform query loads and arithmetic. A scratch variant also guarding query loads used 92 registers, versus 46 in the published build.
- A one-warp `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` probe used eight K steps and repeated the four query rows to fill A. The pinned verifier returned functional `INCONCLUSIVE`, `OpaqueFunctionalExpr` (`mma A[1] coordinate/buffer/width mismatch`). Replacing the repeats with four neighboring tokens would require a common key matrix, but adjacent `token_seq_indices` may differ. Packed BF16 FMA is not an FP32 accumulator. Neither workaround was used.

For a fresh sequence with `max_groups=1024`, ten launches score 41,943,040 token/group pairs in 5,242,880 CTAs. With identity ranks, 20,961,280 pairs are valid. Requested key bytes are unchanged at 5,366,087,680 for in-range rows. The new schedule trades shared staging and a CTA barrier for two warps reading the same query. Each warp addresses the same 1 KiB query across its four subgroups; the two warps together address 2 KiB per CTA counting inter-warp repeats, previously 1 KiB. This is not a DRAM traffic measurement.

| Score work | Baseline | Published |
|---|---:|---:|
| Warps per CTA | 8 | 2 |
| Warps over ten launches | 41,943,040 | 10,485,760 |
| SASS `SHFL.BFLY` per four groups | 80 | 12 |
| Warp shuffles over ten launches | 838,860,800 | 125,829,120 |
| SASS `FFMA` sites per four groups | 128 | 64 |
| Static SASS sites per warp, including padding | 200 | 312 |
| `LDG.E.128` / `LDS.128` sites per warp | 1 / 8 | 10 / 0 |
| CTA barrier rounds per launch | 524,288 | 0 |
| Registers per thread / static shared bytes per CTA | 44 / 2,048 | 46 / 0 |

The old dot used 16 lanes and skipped its FMAs on masked groups. The new dot uses all lanes. Site counts include conditional instructions and cannot be treated as executed instruction counts.

## Paged attention and split decode

The [prefill launch](out_sm_120a/vk_qsa_attention.launch.json) remains `[2, tokens, 1] × [128, 1, 1]`, with 16 KV rows at a time, a 528-byte shared row pitch and 16,896 static shared bytes. The [attention contract](out_sm_120a/vk_qsa_attention.spec.json) is unchanged. The generator forms the token's page-list base and each lane's K and V bases before the loop. It still clamps the logical rank before the page lookup, then the physical page before the copy. The lower eight MMA rows carry the eight query heads. The two other FP32 accumulator registers per lane represent independent duplicate rows that the epilogue never reads. Only the two live registers in each of eight PV fragments need the online softmax rescale. Maxima, denominators and output accumulation remain FP32; the existing BF16 probability conversion is still confined to PV.

CUDA 13.0 `cuobjdump` 13.0.85 counts below include both endpoints of the first backward branch, `0x05e0..0x1640` before and `0x0610..0x1500` after.

| SASS per warp per loop body | Baseline | Published |
|---|---:|---:|
| All sites, including padding | 263 | 240 |
| `FMUL` | 36 | 20 |
| `IADD.64` | 8 | 0 |
| `IMAD.WIDE.U32` | 8 | 13 |
| `HMMA.16816.F32.BF16` (QK + PV) | 32 + 8 | 32 + 8 |
| `LDGSTS.E.BYPASS.128` / `BAR.SYNC` | 8 / 2 | 8 / 2 |
| `LDSM` normal / transposed | 32 / 8 | 32 / 8 |

For one fresh 4,096-token sequence, the [planner](../src/plan.rs) supplies `4*min(floor(n/4),512) + n%4` keys at length `n`. The ten layers execute 7,915,520 CTA tiles. The loop is 23 sites shorter, or 728,227,840 fewer warp instruction sites over those tiles, including 506,593,280 fewer rescale multiplies. KV bytes, barriers and tensor operations did not decrease. With 65,536 registers per SM, the 128-register ceiling still allows four 128-thread CTAs by register count. A 96-register build spilled; reordering matrix loads did not justify changing the schedule.

A two-stage scratch build prefetched tile zero, issued clamped copies for the next tile into the alternate slot, used `cp.async.wait_group 1` before the publication barrier and drained with `wait_group 0`. The dual run rejected this schedule: `PagedMmaScheduleMismatch` in functional, `SharedMemoryInFlightAccess` in sync, and failures to prove initialized reads and finite outputs in memory and numerics. At 128 registers the prototype also used 33,792 shared bytes and spilled four bytes each way. The published schedule commits eight copies per lane and waits for group zero before reading, with a second barrier before reuse. It does **not** overlap adjacent tiles.

[Split decode](out_sm_120a/vk_qsa_attention_split.launch.json) has a different contract: 16 splits, four KV rows per iteration, up to 132 keys per split, one warp per query head, and an FP32 log-partition output. Its scalar path has no unused MMA rows. Hoisting the page-list base, K/V bases, or both in scratch PTX changed the 364-site loop to 362, 358 or 357 sites and raised registers from 39 to 40, 43 or 40. Without GPU evidence, the small reduction did not justify changing decode. The rebuilt split cubin matches SHA-256 `2e8448daad96b2018d0ee48fe7aabcf914cbb409c29b6be9d6def5dfd5e7cf14`. Decode still calls the changed **scorer**, so its end-to-end latency and near-tie behavior need hardware checks too.

## Validation

The existing `kernels/target/release/verikernel` SHA-256 was `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Independent dual-solver checks of the published inputs passed **contract, memory, sync, functional and numerics** with Z3 and CVC5. The [deployment manifest](out_sm_120a/manifest.json) and every subset listing either changed symbol bind the rebuilt artifacts. The generator reproduced PTX, spec, launch, cubin, certificate and both candidate files byte for byte for all three entries. The non-fast scorer's PTX, spec and launch also reproduced unchanged.

| Entry and dual certificate | Obligations | CPU verify ms | Registers | Static shared bytes | Spill stores / loads (bytes) |
|---|---:|---:|---:|---:|---:|
| [Index score](out_sm_120a/vk_qsa_index_score_fast.cubin.vkcert.json) | 25 | 110,951 | 46 | 0 | 0 / 0 |
| [Prefill attention](out_sm_120a/vk_qsa_attention.cubin.vkcert.json) | 342 | 13,860 | 128 | 16,896 | 0 / 0 |
| [Split attention](out_sm_120a/vk_qsa_attention_split.cubin.vkcert.json) | 134 | 2,773 | 39 | 4,096 | 0 / 0 |

`ptxas` 13.0.88 reported zero stack bytes for all three. `cuobjdump -res-usage` reported zero local bytes and 0 / 17,920 / 5,120 shared bytes respectively, including an extra 1,024 bytes for the two shared-memory kernels. No `.cu` files are present.

- [Score CPU model](src/topk.rs): maximum absolute error **2.384185791e-7** against dense FP32 dots on signed BF16-representable inputs. Widths 512–519 and 1024 cover all CTA tails, permuted ranks, mixed sequences, invalid sequences and rows, empty masks and one-frame bounds. Sentinel and zero results are exact.
- [Attention CPU model](src/qsa/tests.rs): maximum absolute error **1.465559e-3** against FP32 attention, including the existing BF16 PV rounding. Split output and LSE comparisons passed. These tests model arithmetic, not GPU execution.
- Both crates passed `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`. All 50 kernel tests, 11 package library tests and 22 `cpu_gate` tests passed, with `MAKOS_REQUIRE_VK_CERTS=1` for the package suites. `just audit package models/wt-wave8-qsa-index-mma` passed.

### Reproduce from the package root

```sh
../../script/verify exec bash -ec '
  cd "$1/kernels"
  export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
  sha256sum "$VERIKERNEL"
  cargo build --release --offline --locked
  for op in qsa_attention_split qsa_attention qsa_index_score_fast; do
    target/release/qwen4-vk-kernels build --out target/qsa-check \
      --manifest-out qsa_manifest.json --filter "$op"
    s=vk_$op
    for ext in ptx spec.json launch.json cubin cubin.vkcert.json cand.json candidate.json; do
      cmp "target/qsa-check/$s.$ext" "out_sm_120a/$s.$ext"
    done
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
      --ptx "out_sm_120a/$s.ptx" --spec "out_sm_120a/$s.spec.json" \
      --launch "out_sm_120a/$s.launch.json" --timeout-ms 30000 --json
    cuobjdump -res-usage "out_sm_120a/$s.cubin"
    cuobjdump -sass "out_sm_120a/$s.cubin" > "target/qsa-check/$s.sass"
  done' _ "/workspace/models/${PWD##*/}"
../../script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test --lib
  cargo test --test cpu_gate
  cd kernels
  export CARGO_TARGET_DIR=$PWD/target
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test -- --nocapture' _ "/workspace/models/${PWD##*/}"
(cd ../.. && just audit package models/wt-wave8-qsa-index-mma)
```

Before deployment, compare the baseline and published builds with identical inputs, clocks and warm-up. Check selected groups near the Top-512 cutoff, logits and state, then measure both kernels in `prefill_q4096` and the score and split paths at short and long decode lengths.
