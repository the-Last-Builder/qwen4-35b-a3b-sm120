# Direct GDN prefill convolution on sm_120a

**Both prefill programs remove 8,053,063,680 bytes of raw QKV copy traffic at 8,192 tokens, or 4,026,531,840 bytes at 4,096.** No extra launches. The 8K raw temporary alone was 134,217,728 bytes (128 MiB). Its removal does **not** reduce peak workspace by that much: relative to `66e4a1e`, the planned arena shrinks by 4.70 MB and 45.60 MB at the two 8K capacities and grows by 13.12 MB at 4K.

These are logical payloads and CPU planner results, **not GPU timings**. No GPU, checkpoint or cloud service was used. The supplied 5.00 ms at 8K and ~2.2 ms at 4K describe the old gate kernel. Measuring a speedup requires profiling the entire changed chain.

## Data flow

- [Log gates](out_sm_120a/vk_gdn_log_gates.ptx) now launch one warp per token. Each lane reads one BF16 A/B pair and its `a_log` and `dt_bias`, then stores one FP32 `g` and `beta` pair. The corrected softplus and sigmoid are unchanged. The raw pointer and all 128-bit copy instructions are gone. At 8K across 30 layers the A/B inputs account for 31,457,280 bytes; **including both outputs** the payload is 94,371,840 bytes, plus 31,457,280 logical bytes if counting every repeated access to the two small weight vectors. The removed copy was `30 × tokens × 8192 × 2 bytes × (read + write)`.
- [Direct vector convolution](out_sm_120a/vk_gdn_conv_prefill_direct.spec.json) and [commit](out_sm_120a/vk_gdn_conv_commit.spec.json) share a **logical** concatenation of the packed projection's first 8,192 columns and `previous[1 + 3*seqs,8192]`. The [kernel generator](src/gdn.rs) guards the combined bound, then loads an eight-channel vector from **one** source. A current row has 24,704-byte stride; an old row has 16,384-byte stride. SASS has mutually exclusive predicated `LDG.E.128` instructions. The four taps retain their order, FP32 FMA accumulation and adjacent weight pairs. Commit splits each tail code into row and half; lengths 1 and 2 carry two and one previous rows respectively. Missing lags load zero, and null destinations do not write.
- [The graph](../src/steps.rs) reuses the mixer normalization scratch after HC mix. It binds history at offset `tokens × 16384` bytes and skips four of the six reserved source IDs. The remaining two zero half-rows initialize the WY sentinel. [The planner](../src/plan.rs) numbers sequence `s`'s oldest lag as `tokens + 1 + 3*s`. History occupies only 3,162,112 bytes for 64 sequences or 4,734,976 bytes for 96. After commit the unchanged fused activation writes only the prefix of this scratch; WY reads BF16 V from it and FP32 Q/K separately. The packed projection stays live for Z.
- GDN prefill no longer uses `conv_rows_i`. Those IDs now hold only decode's activated `[tokens,8192]` data. PLE keeps its original 10,240-row allocation, `gdn_conv_prefill_vec` in prefill and scalar `gdn_conv_prefill` in decode. At all three capacities a comparison of serialized graphs with the parent commit found identical `decode` and `decode_grouped` program objects and referenced op definitions. In each prefill program exactly 180 calls changed: six bindings or operations per GDN layer. PLE calls were identical.

## Verification and parity

Pinned CLI SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. `compile` and a separate `verify --solver dual` passed **contract, memory, sync, functional and numerics** with Z3 and CVC5. Rebuilds reproduced the deployed files byte for byte. Independent `ptxas -O3 -v --warn-on-spills` reassembly matched all three cubins with zero stack, spill stores and spill loads. No `.cu` files. Two negative controls replacing the first projection stride with 16,384 in temporary PTX copies failed functional verification (`StoredExprMismatch`) in both direct readers.

| `vk_` suffix | Grid | Threads | Registers | Spills | Dual obligations | Cubin SHA-256 |
|---|---|---:|---:|---:|---:|---|
| `gdn_log_gates` | `T,1,1` | 32 | 20 | 0 | 12 | `a58d3b29a0b94e05f76f3935f9c76a3ee3c3457f918b51128bb98d93e8cc831f` |
| `gdn_conv_prefill_direct` | `T,4,1` | 256 | 53 | 0 | 48 | `93c717ceaa1dd65fff9ad202da95ba9faf9cec93b596b4f078e7c18f13ee5f7d` |
| `gdn_conv_commit` | `6*(1+seqs),1,1` | 512 | 21 | 0 | 29 | `afe8da5807148f7117857a103f49280c92196718a9e12372cc39e81a0ab41d27` |

[Deployment manifest](out_sm_120a/manifest.json) SHA-256: `3fe4540c8ecb3c0ea603e274aa4de0ca408ee7b06f6b538aebd421b60a573439`. All 510 deployment hashes and 102 candidate aliases checked out. The 99 other modules were byte-identical to `66e4a1e`. The inventories referencing the changed entries were refreshed too.

A separate worktree-local CPU PTX interpreter simulated **every CTA and thread** in the old and new gate → history load → convolution → commit chains. It used the deployed PTX and the actual `plan_step` source, tap, tail and destination tables exported from each revision. It checked load bounds and alignment, unique store addresses, transferred bytes, the untouched zero sentinel and committed history against a separate last-three-rows oracle. The fixture seeded BF16 inputs, coefficients and nonzero stale state with `random.Random(seed).randrange(-4096,4097)/1024`. It modeled FP32 rounding and used host exponentials and logarithms for the approximate transcendental instructions. All 32 physical slots were checked for each case, including slot zero. The gaps between the history planes were not allocated.

| Seed | Program | `(slot, prior length, query length)` | Differing bytes |
|---|---|---|---:|
| `0x357af1` | prefill | `(1,0,4)` | 0 |
| `0x357af2` | prefill | `(2,23,5) (1,1,1)` | 0 |
| `0x357af3` | prefill | `(4,4,1) (1,1,2) (6,0,3) (0,0,0) (3,2,4) (0,0,1)` | 0 |
| `0x357af4` | prefill | `(3,0,1) (6,0,2) (4,0,3) (1,2,1) (5,45,2) (2,7,3)` | 0 |
| `0x357af5` | prefill_grouped | `(1,17,1) (2,10,2) (3,0,3) (4,9,20)` | 0 |

Across 59 tokens, all 15,104 gate bytes, 1,933,312 FP32 convolution bytes and 7,864,320 physical history bytes matched exactly (835,584 bytes updated). These tests do not establish GPU SFU behavior or logits parity. The committed [CPU tests](../tests/cpu_gate.rs) check the mixed-length metadata, direct projection bindings, compact suffix offsets, WY inputs and full-capacity index bounds.

## CPU gates and workspace

Both crates passed formatting and all-target Clippy with warnings denied. All **60 kernel tests** and `just audit package models/wt-wave12a-direct-conv` passed. At each capacity, **12 library tests and 26 CPU gate tests** passed with mandatory certificates. Weightless reference verification checked 102 modules and four programs with zero errors. Decode counts remain 1,221 and 1,661 calls.

| Tokens / sequences / slots | Prefill / grouped calls | Parent arena bytes | New arena bytes | Change in bytes |
|---|---:|---:|---:|---:|
| 8192 / 64 / 128 | 9,355 / 9,755 | 3,078,517,760 | 3,073,815,552 | −4,702,208 |
| 8192 / 96 / 160 | 9,355 / 9,755 | 3,307,893,760 | 3,262,297,088 | −45,596,672 |
| 4096 / 31 / 32 | 5,515 / 5,915 | 2,079,810,560 | 2,092,934,144 | +13,123,584 |

The original 160 MiB row allocations were layer-local and the planner could overlay them with other scratch. The reused mixer buffer now covers the full certified WY indexed view even for smaller token limits, plus space for history. Neither the removed copy size nor the sum of all per-layer allocations predicts the arena peak. No extra Q/K pass or launch was added to change placement.

## Recheck

From the shared checkout root with the pinned CLI installed in this worktree:

```sh
pkg=models/wt-wave12a-direct-conv
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  echo "b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline
  cargo build --release --locked --offline
  for op in gdn_log_gates gdn_conv_prefill_direct gdn_conv_commit gdn_conv_prefill_vec gdn_conv_decode_direct gdn_gates; do
    target/release/qwen4-vk-kernels build --filter "$op" --out target/checks --manifest-out selection_manifest.json
    for file in target/checks/vk_$op.*; do cmp "$file" "out_sm_120a/${file##*/}"; done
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
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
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

Before deployment, compare checkpoint logits and 4K/8K CUPTI timings against `66e4a1e` on an allocated sm_120a GPU. Include convolution and commit, not just gates: the new convolution uses 53 registers instead of 40 and adds address selection, so occupancy and cache behavior need measurement.
