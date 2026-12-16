# GDN prefill activation, normalization and log gates on sm_120a

**Both prefill programs now use 30 fewer launches. At 8,192 tokens, grouped prefill reads 2,013,265,920 fewer logical bytes.** The two new or updated cubins passed all five dual-solver domains with zero spills. The decode fusion and indexed convolution are byte-identical to `7c8ea82`.

**GPU time is unmeasured.** The supplied 8K CUPTI numbers for 30 layers are 8.587 ms for `gdn_conv_silu`, 4.512 ms for `gdn_qk_norm` and 5.001 ms for `gdn_log_gates` (18.100 ms total). The 3.5–4.5 ms target does not fit a streaming pass over these buffers. No GPU or cloud service was used.

## Where the bytes go

Let `T=8192`. These are logical input and output payloads, **not measured DRAM traffic**. The times in the last column assume every listed byte crosses GDDR7 at 1,792 GB/s. Caching, extra sectors, instruction costs and scheduling can change measured latency. Tiny reused `active`, `a_log` and `dt_bias` inputs are excluded.

| Operation | Bytes per token | Bytes over 30 layers | Streaming time at peak |
|---|---:|---:|---:|
| Old SiLU: FP32 conv read + BF16 QKV write | 49,152 | 12,079,595,520 | 6.741 ms |
| Old norm: BF16 Q/K read + FP32 Q/K write | 24,576 | 6,039,797,760 | 3.370 ms |
| New fused activation + norm | 65,536 | 16,106,127,360 | 8.988 ms |
| Log gates: raw QKV copy, both directions | 32,768 | 8,053,063,680 | 4.494 ms |
| Log gates: BF16 A/B read + FP32 g/beta write | 384 | 94,371,840 | 0.053 ms |
| **Old total** | **106,880** | **26,266,828,800** | **14.658 ms** |
| **New total** | **98,688** | **24,253,562,880** | **13.534 ms** |

Fusion removes only the **BF16 Q/K reread**, `T × 4096 × 2` bytes per layer, not the FP32 conv read. At 4K the saving is 1,006,632,960 bytes. The 8K target would require 5.39–6.93 TB/s of effective bandwidth over the remaining payload.

The old log-gate launch was already `[T,8,1] × 128`, not one warp per token. It copied the 8,192-column BF16 prefix out of each 12,352-column projected row with 128-bit memory operations. **That copy alone accounts for 1.610 TB/s of logical bandwidth at 5.001 ms** (90% of peak). Just one of the 32 warps per row did the gate math, already using `MUFU.EX2` and `MUFU.LG2`. Counting only the `g` output misses `beta`, the inputs and the 128 MiB read plus 128 MiB write per launch. A 0.15–0.30 ms gate budget requires avoiding the copy, not replacing softplus.

**Next opportunity:** a separate GDN-specific indexed convolution could read current tokens directly from the packed GEMM result and old lags from the history buffer. History commit must also select the correct source, including for short sequences, and WY must retain its zero sentinel. That would remove the 8.05 GB copy without changing the PLE convolution. Neither the producer nor `vk_gdn_conv_prefill` changed here.

## Dispatch and SASS

[The graph](../src/steps.rs) still loads and commits **raw** history before reusing the row buffer. The prefill-specific [fusion](out_sm_120a/vk_fused_gdn_silu_qk_norm_prefill.spec.json) uses the same ordered arguments as decode and certifies `1..=8192` tokens. The original decode spec already covered up to 32,768. Keeping a distinct entry preserves its scalar reduction and launch geometry.

- Each warp processes one 128-channel head, four contiguous FP32 channels per lane. `ctaid.z=0` covers the 16 Q and 16 K heads; `ctaid.z=1` covers all 32 V heads. Both halves store `BF16(active × SiLU(conv))` using the original split-exponent sigmoid and round-to-nearest reciprocal. V then exits. The two packed BF16 pair stores per lane are 32-bit; the FP32 conv load and normalized Q/K store are 128-bit.
- Q/K reuse those same rounded pairs in registers. A balanced four-element sum of squares and five butterfly shuffles replace shared partials and two CTA barriers. The result is unscaled FP32 `x × rsqrt(sum(x²) + 1e-6)`. WY pack still applies its own query scale and reads BF16 V from columns `[4096,8192)`. No write touches the row at `tokens`.
- [Log gates](out_sm_120a/vk_gdn_log_gates.spec.json) now use one 256-thread CTA per row. Four independent `LDG.E.128` at byte offsets 0, 4096, 8192 and 12288 precede four `STG.E.128`. The first warp then computes all 32 gates, with the **unchanged OpSpec**, corrected softplus and sigmoid. The copy prefix through predicated exit goes from `32 warps × 18` to `8 × 22` SASS sites per row. Both schedules allow 48 resident warps per SM under the register and thread limits. One live warp per CTA during the gate tail may limit achieved occupancy; check it on hardware.

Static sites from `cuobjdump -sass`; the old two activation launches used 64 CTAs per token, the new one uses 16. All listed entries have zero stack and local bytes. No dynamic shared memory.

| `vk_` suffix | Grid | Threads | Regs | LDG.E.128 / STG.E.128 | CTA barriers | Dual obligations rerun |
|---|---|---:|---:|---:|---:|---:|
| `gdn_conv_silu` (old) | `T,32,1` | 256 | 16 | 0 / 0 | 0 | — |
| `gdn_qk_norm` (old) | `32,T,1` | 128 | 18 | 0 / 0 | 2 | — |
| `fused_gdn_silu_qk_norm` (decode) | `32,T,1` | 128 | 20 | 0 / 0 | 2 | — |
| `fused_gdn_silu_qk_norm_prefill` | `8,T,2` | 128 | 21 | 1 / 1 | 0 | 22 |
| `gdn_log_gates` (old) | `T,8,1` | 128 | 20 | 1 / 1 | 0 | — |
| `gdn_log_gates` (new) | `T,1,1` | 256 | 26 | 4 / 4 | 0 | 31 |

## Checks

The [kernel tests](src/gdn.rs) check both vector paths and the BF16 boundary. On 4,096 deterministic heads, including masked zeros, the maximum absolute normalized Q/K difference between the scalar and vector FP32 reduction models was **2.9802322e-8** (gate 2e-7). The grouping changes, so this is **not bitwise Q/K parity**. A separate worktree-local CPU diagnostic interpreted the old and new PTX for all heads of rows 0, 1, 6, 31, 4095 and 8191, with rows 1 and 4095 masked. It used seed `0x29f18e`, FP32 host math for approximate transcendentals and checked unique store addresses. Raw QKV, g, beta and activated BF16 QKV matched bit for bit. Of 24,576 Q/K elements, 3,496 differed, by at most 2.9802322e-8. These finite fixtures do not model silicon SFU error or establish checkpoint-logits parity.

The pinned VeriKernel CLI SHA-256 was `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Both changed kernels passed `compile` and independent `verify --solver dual` (Z3 and CVC5; contract, memory, sync, functional and numerics; 53 obligations total). All 14 files reproduced byte for byte; independent `ptxas -O3 -v --warn-on-spills` reassembly also matched both cubins. All 495 deployment hashes and 99 candidate aliases checked out. No `.cu` files.

| Artifact | SHA-256 |
|---|---|
| [Deployment manifest](out_sm_120a/manifest.json) | `c9e5ebcf2552d3d096554817fa7c23e36ac1b686b89863c430b41d7accfc668a` |
| Prefill fusion cubin | `a06d6cbbdb5904596fe11bfd981f37d13fb724aa5c3c78edae7c996b1011d9c9` |
| Log gates cubin | `53561934d8b0dc07460f1f503c9d3f891996dbd26f693ad777434918e4a82836` |
| Unchanged decode fusion cubin | `801b443f1e4dd469a35e7016647be3f504ecb82d7b300b9d92a3df843787c9a8` |
| Unchanged indexed convolution cubin | `9b05da35639d84ec5b0ef06de02c58a8002b65accf396be43d546d95b48487ed` |

Two negative controls on temporary copies failed functional verification with `StoredExprMismatch`: swapping the Q/K and V exit predicate and reading the second raw QKV tile in place of the third. The [graph tests](../tests/cpu_gate.rs) check both programs' commit-before-overwrite order, the active mask, token count, gate bindings, and WY's consumption of both fused outputs. The original split kernels remain in historical inventories, not the deployed graph.

Both crates passed formatting and all-target Clippy with warnings denied. All 54 kernel tests and the external package audit passed. With `MAKOS_REQUIRE_VK_CERTS=1`, all 12 library tests, 24 CPU gate tests and weightless CLI verification passed at **each** capacity below. The CLI checked 99 modules in four programs and reported zero errors; it did not check logits baselines. Counts include inactive WY guards. Decode and grouped decode still have 1,221 and 1,661 calls.

| Tokens / sequences / slots | Prefill | Grouped prefill | All calls | Workspace bytes |
|---|---:|---:|---:|---:|
| 8192 / 64 / 128 | 9,435 | 9,835 | 22,152 | 2,927,358,976 |
| 8192 / 96 / 160 | 9,435 | 9,835 | 22,152 | 3,156,734,976 |
| 4096 / 31 / 32 | 5,595 | 5,995 | 14,472 | 1,928,700,928 |

## Recheck

From the shared checkout root, with the pinned CLI already installed in this worktree:

```sh
pkg=models/wt-wave11a-gdn-elementwise
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  echo "b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline -- --nocapture
  cargo build --release --locked --offline
  for op in gdn_log_gates fused_gdn_silu_qk_norm_prefill; do
    target/release/qwen4-vk-kernels build --filter "$op" --out target/rebuild --manifest-out selection_manifest.json
    for file in target/rebuild/vk_$op.*; do cmp "$file" "out_sm_120a/${file##*/}"; done
    x=out_sm_120a/vk_$op
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
      --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
    ptxas -arch=sm_120a -O3 -v --warn-on-spills "$x.ptx" -o "target/$op.cubin"
    cmp "$x.cubin" "target/$op.cubin"
    cuobjdump -res-usage -sass "$x.cubin"
  done
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --locked --offline --lib
    cargo test --locked --offline --test cpu_gate
    cargo run --locked --offline --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```

Before promotion, compare 4K/8K CUPTI timings, achieved bandwidth, cache hit rates, occupancy and full-step span against `7c8ea82` on an allocated RTX PRO 6000. Check checkpoint logits, fresh and continued history, mixed tails, and both decode programs. Unchanged decode code is not a measured timing guarantee.
