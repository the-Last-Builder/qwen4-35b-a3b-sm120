# Grouped FP8 gate and up in one launch on sm_120a

**80 → 40 projection launches per grouped program, 127 registers/thread, 20 KiB static shared memory, zero spills.** The fused grid matched both separate projection grids on every simulated output: **0 / 131,072 BF16 mismatches**. The new entry passed all five Z3 domains. The change does **not** halve total activation requests: the same eight CTAs per live tile still stage A. No GPU timings, DRAM traffic, L2 hit rates or checkpoint logits were measured.

## Launch and numerical contract

[Grouped dispatch](../src/steps.rs) now binds both original weight/scale pairs and two separate BF16 destinations to [`vk_moe_fp8_grouped_gate_up_fused_mma`](src/moe_mma.rs). No repacking, workspace views or routing changes. Against `e93387a`, `prefill_grouped` falls from 2,105 to 2,065 calls and `decode_grouped` from 1,661 to 1,621. Direct prefill and decode keep 1,705 and 1,221 calls. The 40 `moe_group_swiglu` launches remain: each quantization block spans 128 columns, twice the columns per projected output in this CTA. Grouped down and `moe_fp8_gate_up_decode` are unchanged.

- Grid `[8, tiles, 1]`, 128 threads. CTA `bx` covers 32 rows and 64 matching columns in each of gate and up. Warp `w` owns columns `64*bx + 16*w + [0,16)` of **both** projections. All four warps cooperate on the copies, and each reuses its two A register fragments across both weight banks. This avoids warp-dependent stores. A split-warp prototype could not certify the separate output coverage; it was not deployed.
- For K128, the two K64 copy groups each stage 2 KiB A, 4 KiB gate weights and 4 KiB up weights with `cp.async.cg`. `wait_group 1`, then `wait_group 0`, each precede a CTA barrier and two K32 products. Each lane has 16 FP32 running totals per projection, plus the corresponding block partials. Expert 256 skips the whole loop, including all staging and scale reads, and writes zeros to both outputs.
- For column `n`, the scale group is `floor(n/128) = bx >> 1`. Each bank uses its own weight and scale pointers. Each scalar still receives four consecutive K32 QMMA updates from zero, then one `fma(partial, x_scale * w_scale, total)` for each of 16 successive K128 blocks. There is no cross-warp reduction or change in summation order. The packed BF16 round-to-nearest-even store remains after the last block, before SwiGLU.

## Native code and traffic

Static SASS sites from `cuobjdump -sass`, **not** dynamic counts. `ptxas -arch=sm_120a -O3 -v --warn-on-spills` reproduced both cubins byte-for-byte. The old column describes the one entry previously called twice.

| Per entry | Separate | Fused |
|---|---:|---:|
| Grid x per launch | 4 | 8 |
| `QMMA.16832.F32.E4M3.E4M3` | 32 | 32 |
| `LDGSTS.E.BYPASS.128` | 10 | 10 |
| `LDSM.16.M88.4` | 16 | 16 |
| `LDG.E` (tile ID and scales) | 6 | 7 |
| `FFMA` / `STG.E` | 32 / 16 | 32 / 16 |
| `BAR.SYNC` / `DEPBAR.LE` | 3 / 2 | 3 / 2 |
| Registers/thread | 128 | 127 |
| Static / dynamic shared bytes | 20,480 / 0 | 20,480 / 0 |
| Stack / spill stores / spill loads, bytes | 0 / 0 / 0 | 0 / 0 / 0 |

`cuobjdump -res-usage` reports 21,504 B including the device reservation in both cases. The register allocation rounded to 128 registers/thread fits four 128-thread CTAs (16 warps) in 65,536 registers; this is a residency ceiling, not measured occupancy. There are no `.cu` sources.

For each K32, each warp issues eight QMMA instructions, four per projection. That is **32 per warp per K128**. The extra `LDG.E` site reads the second weight scale. Global activation bytes requested per live 32-row tile are `(4+4)*32*2048 = 8*32*2048 = 524,288` before and after. Four warps read each shared A panel, so shared A read bytes are 2,097,152 in both versions. At 8,192 tokens the 65,536 real routes alone span 2,048 tiles before padding. Across 40 layers, 5.37 GB is **one** logical read of those codes; both grids request eight reads (42.95 GB before padding). Cache reuse can change actual HBM traffic; the launch count alone does not establish a saving or a speedup.

## Evidence

- [Full-grid PTX test](src/moe_mma/simulation.rs): two `[4,4,1]` launches versus one `[8,4,1]`, with tile IDs `[1,0,1,256]`, independently seeded dense signed E4M3 coefficients including subnormals, row/block and bank/group/block scales, and different output poison bytes. The test-only single-bank generator at K=2048 reproduced the old PTX, launch and spec byte-for-byte after normalizing its test entry name (baseline PTX SHA-256 `19b2a8132c60976e923b27acac5111bc1fbd320561bac6ba00d3fb6fb1571949`). All 65,536 gate and 65,536 up elements matched, including the inactive rows. The simulator trace checked zero uninitialized shared reads, no sentinel input reads except the expert ID, and 1,572,864 global A bytes / 6,291,456 shared A read bytes for either full pair of outputs. [Scalar checks](src/moe_mma.rs) independently exercise the lane layout on exactly representable block products.
- Native compile and independent `verify --solver z3` used `verikernel-z3` SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. Contract, memory, synchronization, functional and numerics: **PASS, 256 obligations, no failures**. The [native certificate](out_sm_120a/vk_moe_fp8_grouped_gate_up_fused_mma.cubin.vkcert.json) names `z3`. A second filtered build matched all seven artifacts and its filtered manifest. The old M32 entry was removed; only one record changed in each deployment, grouped and padded inventory. [Deployment manifest](out_sm_120a/manifest.json) SHA-256 `8dc8b22fa30a291664b070b70d0c00bdc702bf0f4b5791ed1f94a90ca1cc00a8`.
- Both crates passed formatting and all-target Clippy with warnings denied. All 62 kernel tests and the model-package audit passed. With `MAKOS_REQUIRE_VK_CERTS=1`, each capacity passed 12 library tests, 26 [CPU gates](../tests/cpu_gate.rs) and weightless `verify --check-artifacts` (100 modules, 6,612 calls, zero errors).

| Tokens / sequences / slots | Arena bytes |
|---|---:|
| 8192 / 64 / 128 | 2,809,299,968 |
| 8192 / 96 / 160 | 3,056,505,856 |
| 4096 / 31 / 32 | 1,719,608,064 |

The proofs depend on the [ABI](../KERNEL_ABI.md#grouped-experts) and finite OpSpec ranges. The bitwise result is a simulated grid comparison, not a whole-model GPU result. The supplied T=128 KL of 0.04368 was not remeasured. Before deployment, replay identical routes and logits on an allocated sm_120a GPU and compare CUPTI durations and memory counters, including grouped decode and both prefill sizes.

## Reproduction from the enclosing checkout

```sh
pkg=models/wt-wave16a-moe-fused-gate-up
export MAKOS_ONLINE=0 MAKOS_CARGO_CACHE="$PWD/$pkg/target/cargo"
old=vk_moe_fp8_grouped_gate_up_mma
mkdir -p "$pkg/kernels/target/baseline"
for ext in ptx cubin; do
  git -C "$pkg" show "e93387a:kernels/out_sm_120a/$old.$ext" > "$pkg/kernels/target/baseline/$old.$ext"
done
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel-z3
  sha256sum "$VERIKERNEL"
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo test --locked --offline --bin qwen4-vk-kernels
  cargo build --release --locked --offline
  f=vk_moe_fp8_grouped_gate_up_fused_mma
  target/release/qwen4-vk-kernels build --out target/recheck --filter "$f"
  for p in target/recheck/$f.*; do cmp "$p" "out_sm_120a/${p##*/}"; done
  "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
    --ptx out_sm_120a/$f.ptx --spec out_sm_120a/$f.spec.json \
    --launch out_sm_120a/$f.launch.json --timeout-ms 30000 --json
  for p in target/baseline/$2 out_sm_120a/$f; do
    ptxas -arch=sm_120a -O3 -v --warn-on-spills $p.ptx -o target/rebuilt.cubin
    cmp target/rebuilt.cubin $p.cubin
    cuobjdump -res-usage $p.cubin
    cuobjdump -sass $p.cubin | grep -oE "QMMA.16832|LDGSTS|LDSM|FFMA|BAR.SYNC|DEPBAR.LE" | sort | uniq -c
  done
' sh "$pkg" "$old"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --locked --offline --all-targets -- -D warnings
  cargo build --locked --offline --bin makos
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
