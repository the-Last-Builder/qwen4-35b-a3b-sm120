# Bit-preserving prefill kernels on sm_120a

**Four kernels changed. Randomized CPU simulation of their PTX found zero differing output words against `55f9a18f9543a69ff034eeb4588187f2519318c5`.** The new cubins have native Z3 certificates, no spills and no shared memory. Gather now launches one quarter as many CTAs with no barriers. Activation/normalization and scoring each launch half as many CTAs.

**Latency and checkpoint logits are unmeasured.** No GPU or cloud instance was used. The supplied 374.09 ms at 8K, 181.63 ms at 4K and `T=128` KL 0.04368 / argmax 687 are references, not results from this build. The 15–22 ms target cannot be established from disassembly, simulation or weightless verification. In particular the speed of the earlier regrouped gather is not a measurement of this implementation.

## What changed

- **[WY gather](src/gdn.rs):** `55f9a18` does **not** left-fold its four warp totals. Its [reduction helper](src/common.rs) and PTX first compute `s0+s1` and `s2+s3`, then add those two results. One warp now owns one head. Lane `l` reads `l + 32*i`, `i=0..3`; every stripe spans two full 32-byte sectors. Four independent square-and-XOR reductions use distances 16, 8, 4, 2, 1. For finite inputs, the butterfly gives the same sum at every lane: the other member of each pair only reverses the operands of a nonnegative FP32 addition. The three final adds retain the balanced tree. The mean/epsilon FMA, approximate reciprocal square root, FP32 normalization, learned weight, split-exponent sigmoid, product and BF16 rounding keep their order. The OpSpec is byte-identical. There are still scalar BF16 loads and stores, but no shared partials or CTA waits. The code through the first SASS exit spans 94 sites per old warp versus 227 per new warp, **376 → 227 per head** counting the four old warps. This is a static comparison, not executed instructions.
- **[Fused SiLU and Q/K normalization](src/gdn.rs):** each half warp covers a 128-channel head; one lane takes two four-channel FP32 vectors. A single packed 128-bit BF16 store replaces four 32-bit stores for the same eight channels. V exits after this store. For Q/K, let `p[j]` be the balanced sum of squares of the four rounded BF16 channels starting at `4*j`. Lane `l` keeps `p[2*l]` and `p[2*l+1]` separate. XOR 8, 4, 2, 1 on each sequence reproduces the old XOR 16, 8, 4, 2. Only the old XOR 1 becomes a local add. There is no early even/odd addition. The OpSpec names SiLU directly, models both subtrees, and flattens the dense output to `[tokens,4096]` for coverage; element order, byte stride and argument order are unchanged. The unit test checks exact FP32 sum bits on 4,096 heads. The payload still totals 16,106,127,360 logical bytes at 8K over 30 layers, or 8.99 ms at 1,792 GB/s if all bytes cross DRAM. The old 11.077 ms was already close to that streaming estimate.
- **[Direct convolution](src/gdn.rs):** four tap IDs now share one row address with byte offsets 0, 4, 8 and 12. The 48-register cap yielded 45 registers. With 65,536 registers and eight-register allocation granularity, the register ceiling rises from four to five resident 256-thread blocks per SM. Actual occupancy was not measured. Both source guards, vector data loads, all four ordered FMAs per channel, zero padding and output stores remain intact. A 40-register cap spilled and was rejected.
- **[QSA index score](src/topk.rs):** four warps per CTA instead of two, still four groups per warp. Each valid eight-lane group reads the same two stripes per head, accumulates 16 FP32 FMAs per lane/head, uses XOR 4, 2, 1, then sums the four ReLUs in the original order. Invalid ranks suppress the query loads as well as the key loads, but all lanes still execute the FMAs and shuffles. Masked outputs are `-1`; out-of-range tail groups never store. The OpSpec is unchanged. Adjacent tokens may belong to different sequences and hence address different keys. No common-key assumption or tensor-core reassociation was introduced. This scorer also runs in decode.

For a fresh 8K sequence with the [planner's](../src/plan.rs) identity ranks and width 2,048, only `sum(ceil(floor(n/4)/4), n=1..8192) = 2,099,712` of 4,194,304 warps per layer need the query. Counting 1 KiB of unique query addresses per such warp, not per lane, the change removes **21,448,622,080 requested bytes across ten layers** before cache reuse. This is **not** physical traffic saved. The added predication and zero initialization increase static code size. This is the principal regression risk, particularly for mostly valid ranks and decode. Measure it separately.

## Resource and verification evidence

`cuobjdump -sass -res-usage` counts all static instruction sites, including padding and slow paths. SMEM is application static bytes per CTA, excluding the extra 1,024 bytes that `cuobjdump` reports for entries using shared memory. CTA counts are per layer with `tokens=8192`, `chunks=128`, `max_groups=2048`. Spills are store/load bytes. The times are supplied **old** totals only.

| `vk_` suffix | Old ms | CTAs before → after | Threads | SASS sites | Regs | SMEM | Spills | Z3 obligations |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `gdn_wy_gather_out` | 7.356 | 262,144 → 65,536 | 128 | 160 → 296 | 22 → 31 | 16 → 0 | 0/0 → 0/0 | 31 |
| `fused_gdn_silu_qk_norm_prefill` | 11.077 | 131,072 → 65,536 | 128 | 240 → 368 | 21 → 27 | 0 | 0/0 → 0/0 | 15 |
| `gdn_conv_prefill_direct` | 8.025 | 32,768 | 256 | 304 → 296 | 53 → 45 | 0 | 0/0 → 0/0 | 44 |
| `qsa_index_score_fast` | 10.683 | 2,097,152 → 1,048,576 | 64 → 128 | 312 → 368 | 46 → 48 | 0 | 0/0 → 0/0 | 25 |
| `gdn_wy_pack_chunk_fast` | 11.284 | 16,384 | 256 | 848 | 40 | 24,576 | 0/0 | unchanged |
| `moe_group_merge` | 9.705 | 8,192 | 256 | 376 | 40 | 0 | 0/0 | unchanged |

Gather removes two `BAR.SYNC`, one `STS` and one `LDS.128` site and keeps 20 `SHFL.BFLY` per head. SiLU uses two `LDG.E.128` and three `STG.E.128` sites (one store on V), with eight instead of ten shuffles per two normalized heads. Convolution reduces `IMAD.WIDE.U32` from 14 to 11 and keeps 32 `FFMA` sites. Score has eight predicated query `LDG.E.128` sites instead of eight unconditional ones; 64 `FFMA` and 12 shuffles remain.

**Not deployed:** [Pack](src/gdn_wy.rs) reads K both for compact panels and for three transposed outputs. Its 192 `LDS` and 96 scalar `STG` sites span eight mutually exclusive reader paths, not 192 reads and 96 stores per executing warp. The pinned CLI's fresh check of the old pack was already inconclusive for `q_chunk` and `k_chunk` (`UninvertibleOutputCoverage`). Reusing K for compact stores, pairing tokens in registers, and staging packed BF16 pairs did not clear all five domains. The original files and existing certificate remain byte-identical. [MoE merge](src/moe_group.rs) already has ten `LDG.E.128` sites, one `STG.E.128`, zero barriers and a 40-register allocation. Its eight routed input rows dominate the payload. A 32-register probe did not reduce the 376 SASS sites or raise the 48-warp thread ceiling. Neither kernel is claimed as a new proof or speedup.

The default `localhost/makos-verify:13.0.2` image used CLI SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. The pinned compiler issues Z3 certificates (its `compile` command has no solver flag). Each changed entry also passed independent `verify --solver z3` for contract, memory, sync, functional and numerics, **115 obligations** total. The release generator reproduced all 28 files and the four updated deployment records. Independent `ptxas -arch=sm_120a -O3 -v --warn-on-spills` reassembly matched both revisions' four cubins with zero stack and spill bytes. No `.cu` files. All 500 bound hashes and 100 candidate aliases matched the [deployment manifest](out_sm_120a/manifest.json), SHA-256 `443948e326f60b5e301b0378a1f282c4d8e6f4fbc1800468558703ec4d234037`.

## Differential PTX replay

[The test](tests/prefill_bit_parity.rs) uses `verikernel-sim`, not a mathematical replacement for either PTX. Both revisions run full grids from their own launch files, with identical inputs and different output poison bytes. Results are compared by raw element bytes. The test is explicitly selected because it requires the historical PTX and launch files. Seed `0x13674fa2` covers 128 GDN tokens, all heads, mixed signs and exponents, masked rows, current/history/padded convolution taps, non-unit weights, nonzero gates and permuted sources across three WY chunks. Seed `0x35bac431` covers eight queries, two valid sequences and an invalid sequence, out-of-plane rows, permuted ranks and a partial CTA at width 513. Width 1,024 additionally runs the deployed Top-512 selector on both score buffers.

| Output | Mismatches / elements |
|---|---:|
| FP32 convolution | 0 / 1,048,576 |
| BF16 activated QKV | 0 / 1,048,576 |
| FP32 normalized Q/K | 0 / 524,288 |
| BF16 gathered output | 0 / 524,288 |
| FP32 scores, widths 513 and 1,024 | 0 / 4,104 and 0 / 8,192 |
| Top-512 indices | 0 / 4,096 |

**Negative control:** changing only the final gather merge in a temporary PTX copy to `((s0+s1)+s2)+s3` produced **4 differing BF16 words out of 524,288** and failed the same replay. The balanced merge above is required, not an interchangeable choice.

These finite fixtures complement the algebraic certificates; they do not establish silicon SFU behavior or full-model parity. Both packages passed formatting and all-target Clippy with warnings denied. All 61 kernel unit tests, both differential tests and the package audit passed. With mandatory certificates, all three capacities passed 12 library tests and 26 CPU gates each. The reference CLI checked 100 modules, four programs and 6,692 calls with zero errors at each capacity. Arena bytes were 2,809,299,968 (`8192/64/128`), 3,056,505,856 (`8192/96/160`) and 1,719,608,064 (`4096/31/32`).

## Reproduce from the package root

```bash
mkdir -p kernels/target/baseline
for op in gdn_wy_gather_out fused_gdn_silu_qk_norm_prefill gdn_conv_prefill_direct qsa_index_score_fast; do
  for ext in ptx launch.json cubin; do
    name=vk_$op.$ext
    git show "55f9a18:kernels/out_sm_120a/$name" >"kernels/target/baseline/$name"
  done
done
pkg=models/wt-wave15b-prefill-speed
../../script/verify exec bash -ec '
  cd "$1/kernels"
  export VERIKERNEL=$PWD/target/release/verikernel-z3 CARGO_TARGET_DIR=$PWD/target
  echo "a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline --bin qwen4-vk-kernels
  cargo test --locked --offline --test prefill_bit_parity -- --ignored --nocapture
  cargo build --release --locked --offline
  for op in gdn_wy_gather_out fused_gdn_silu_qk_norm_prefill gdn_conv_prefill_direct qsa_index_score_fast; do
    target/release/qwen4-vk-kernels build --out target/rebuild --filter "$op" --manifest-out selection_manifest.json
    f=vk_$op
    for ext in cubin cubin.vkcert.json ptx spec.json launch.json cand.json candidate.json; do
      cmp "target/rebuild/$f.$ext" "out_sm_120a/$f.$ext"
    done
    x=out_sm_120a/$f
    "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
      --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
    for dir in target/baseline out_sm_120a; do
      ptxas -arch=sm_120a -O3 -v --warn-on-spills "$dir/$f.ptx" -o target/rebuild/check.cubin
      cmp target/rebuild/check.cubin "$dir/$f.cubin"
      cuobjdump -res-usage -sass "$dir/$f.cubin"
    done
  done
' sh "$pkg"
../../script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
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
(cd ../.. && just audit package "$pkg")
```

Before promotion, compare the original verification prompt on allocated sm_120a hardware, especially the BF16 margin between 687 and 198. Measure 4K/8K per-kernel and whole-step CUPTI spans, plus short and long decode score latency. Check cache hit rates and achieved occupancy rather than interpreting logical request counts as DRAM savings.
