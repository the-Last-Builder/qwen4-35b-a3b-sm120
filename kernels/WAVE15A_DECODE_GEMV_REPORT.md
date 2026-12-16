# BF16 decode projections for 1–8 rows on sm_120a

**All 365 dense projections in each decode program now dispatch one kernel per projection at M=1–8.** Twelve static weight shapes share the same [batch generator](src/gemv.rs), with a symbolic `m=1..8`. Five new single-token entries specialize the large projections. All 17 additions passed five-domain Z3 verification, compilation, spill checks and PTX simulation. Both prefill programs retain their original calls and modules.

This is a CPU and static-code result, **not a GPU latency measurement**. No GPU, cloud instance or checkpoint logits run was used. The supplied traces reported 6.25 / 8.38 / 9.72 ms total and 3.516 / 4.275 / 4.383 ms for the five listed dense groups at b1 / b4 / b8. Those groups cover 325 graph sites; another 40 scalar router projections bring the graph total to 365. The reported 486 launches at b4/b8 include 40 + 40 + 81 extra split-K launches. The new dispatch cannot issue those reductions: there is no cuBLASLt action active at M=2–8. The 161-launch difference is a comparison to the supplied trace, not a new CUPTI count.

## Exact crossover

The [step](../src/steps.rs) binds `m=tokens` for 364 projections and `m=seqs` for the head. Both decode programs use one token per sequence. Each row below is an inclusive, non-overlapping `when(m, min, max)` range in the [op declarations](../src/ops.rs). The graph maximum is 8192; runtime capacities can be smaller.

| Programs | M=1 | M=2–8 | M=9–8192 |
|---|---|---|---|
| `decode`, `decode_grouped` | `_single`, except the scalar router uses the original `k2048_1r` | `_n{N}_batch` | cuBLASLt `X Wᵀ` |
| `prefill`, `prefill_grouped` | Original GEMV, including the one-sequence LM head | Original cuBLASLt `X Wᵀ` | Original cuBLASLt `X Wᵀ` |

Previously, **all four** programs used the prefill row. In particular, a 128-token prefill with one sequence must keep its original M=1 LM head. The `--emit-graph` comparison against `55f9a18` at 8192/64/128 found identical prefill and grouped-prefill program objects (1,705 / 2,105 calls), all variables, buffers, groups and states, and all original 92 op and 100 module definitions in their original positions. In decode and grouped decode (1,221 / 1,661 calls) only the op IDs of the 365 projections changed. Their arguments and fallback GEMM actions are identical. No pre-existing cubin, PTX, proof input or sidecar was replaced.

| K | Static N (calls per program) | M=1 threads / CTA | M=2–8 threads / CTA | Batch grid X |
|---:|---|---:|---:|---|
| 256 | 8192 (81) | 256 | 128 | `cdiv(n, 4)` |
| 512 | 2048 (40) | 256 | 128 | `cdiv(n, 4)` |
| 2048 | 1 (40) | 256 | 32 | `n` |
| 2048 | 1280 (40), 2048 (1), 8192 (1), 9856 (10), 12352 (30), 248320 (1) | 128 | 128 | `cdiv(n, 4)` |
| 4096 | 2048 (40) | 128 | 128 | `cdiv(n, 4)` |
| 8192 | 256 (1), 260 (80) | 256 | 32 | `n` |

## Weight reuse and proof layout

- Batch grid Y and Z are one. Each warp owns one weight row `j` across all live tokens. Lane `l` loads eight consecutive BF16 values starting at `256*step + 8*l` using `ld.global.v4.b32`. Up to four weight vectors per lane are loaded **outside** the token guards. The same registers feed each active row's FP32 FMA chain. Only `r<m` reads an activation vector or writes an output. The activation footprint is `2*m*K` bytes, at most 128 KiB, shared by the output columns through the normal cache path. Cache hit rates and physical DRAM reads are not inferred from PTX.
- Each 2,048-element or shorter stripe has eight FP32 dot accumulators and a five-shuffle warp reduction per accumulator. K=4096 and K=8192 keep running FP32 totals across two or four stripes in the **same warp**, not separate CTAs or kernels. The reduction instructions also execute for inactive accumulators. Lane zero rounds once and stores `out[r*N+j]`. No shared memory, CTA barrier, reduction buffer, second grid or extra workspace is involved in any batch entry.
- With a symbolic output stride `n`, eight stores to different outer rows did not admit the verifier's dense coverage inverse. The final OpSpecs bind `n` to the actual weight shape and express the same contiguous destination as `[N*m]`, with constant row offsets. This proves coverage of exactly the active rows without padding. `n` and `m` remain ordered scalar arguments. See the [ABI](../KERNEL_ABI.md) and [manifest](out_sm_120a/manifest.json).
- The 365 projections read **4,630,151,168 logical weight bytes** per pass, excluding inputs and stores. The 83 wide K=2048 sites account for 3,190,292,480 bytes. At the supplied 2.232 ms this is 1,429 GB/s of logical weight bandwidth, about 80% of 1,792 GB/s peak. Actual DRAM traffic requires hardware counters.

## SASS and occupancy

`cuobjdump -sass` and `-res-usage` on the deployed cubins, before → after. Counts are static instruction sites, not executions. `LDG` is `LDG.E.128`; `FFMA` is scalar FP32. The before symbols are `vk_decode_gemv_bf16_k{K}` with `_1r` where noted. The M=1 fast paths remove token addressing and, for wide projections, the output tail test using a certified `n` multiple. They retain the same reduction grouping and omit the initial add of zero. The single-token K=8192 projection retains the existing one-barrier block reduction; shrinking this grid to one warp per output would remove much of its parallelism.

| M=1 K | LDG | FFMA | FADD | SHFL | CTA barriers | Registers | Spill B | Warps/SM ceiling |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 2 → 2 | 8 → 8 | 13 → 12 | 5 → 5 | 0 → 0 | 24 → 23 | 0 → 0 | 48 → 48 |
| 512 | 4 → 4 | 16 → 16 | 13 → 12 | 5 → 5 | 0 → 0 | 34 → 32 | 0 → 0 | 48 → 48 |
| 2048 | 16 → 16 | 64 → 64 | 13 → 12 | 5 → 5 | 0 → 0 | 48 → 78 | 0 → 0 | 40 → 24 |
| 2048 `_1r` | 2 → 2 | 8 → 8 | 12 → 12 | 5 → 5 | 1 → 1 | 20 → 20 | 0 → 0 | 48 → 48 |
| 4096 | 32 → 32 | 128 → 128 | 26 → 25 | 10 → 10 | 0 → 0 | 90 → 66 | 0 → 0 | 20 → 28 |
| 8192 `_1r` → `_single` | 8 → 8 | 32 → 32 | 19 → 19 | 5 → 5 | 1 → 1 | 48 → 48 | 0 → 0 | 40 → 40 |

The register/thread ceiling assumes 65,536 registers per SM, 256-register warp allocation granularity, whole blocks and a 48-warp cap, not measured occupancy. At K=2048 the new schedule issues **16** vector loads before consuming any, versus **6** before. Reusing the 48-register cap in the new schedule spilled; the 80-register limit compiled to 78 with no spills. The tradeoff is fewer resident warps. At K=4096, the corresponding load counts are 16 → 10 with a higher occupancy ceiling. Either tradeoff could regress on hardware.

For M=2–8 the baseline was a runtime-selected library GEMM, not a package cubin with a fixed disassembly. The batch entries below have **zero** barriers, stack, local or spill bytes. All weight and activation loads remain 128-bit in SASS. Static counts include all eight token paths; the executed vector loads per lane are `(1+M)*K/256`, including only `K/256` weight vectors.

| Batch K | N | LDG | FFMA | FADD | SHFL | Registers | Spill B |
|---:|---|---:|---:|---:|---:|---:|---:|
| 256 | 8192 | 9 | 64 | 40 | 40 | 40 | 0 |
| 512 | 2048 | 18 | 128 | 40 | 40 | 40 | 0 |
| 2048 | all seven | 72 | 512 | 40 | 40 | 64 | 0 |
| 4096 | 2048 | 144 | 1024 | 88 | 80 | 72 | 0 |
| 8192 | 256, 260 | 288 | 2048 | 184 | 160 | 75 | 0 |

## Validation

- Default `localhost/makos-verify:13.0.2`, pinned `verikernel-z3` SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. The binary's `compile` is Z3-only and takes no solver flag. Independent `verify --solver z3` passed contract, memory, synchronization, functional and numerics for all **17** new entries (**1,977 obligations**). Rechecking the six unchanged GEMVs gave **23/23** passes and **2,113 obligations** altogether. The compiler emitted native `solver: z3` sidecars for each addition; the 100 existing certificates remain unchanged. A second filtered build matched all 119 generated files byte for byte. Standalone `ptxas -arch=sm_120a -O3 -v --warn-on-spills` also reproduced all 17 new cubins. No `.cu` source was added.
- Manifest SHA-256 `8190057a1a5a475f2c68c85054f8c3cfb6c3e1076825cc04ed581e4a399fc46e`. Verified all 585 bound file hashes and 117 candidate aliases. The generated-input tests compare deployed PTX, spec and launch bytes to the generator.
- [PTX simulation](src/gemv/simulation.rs) covered every shape's actual M=1 path plus **M=1,2,3,4,5,6,7,8** for each batch entry. It ran the first two complete CTAs (one for N=1) at the real output stride with full K. All **2,865 BF16 results** across 108 simulations matched a scalar left-to-right FP32 `mul_add` reference rounded once to BF16, bit for bit. Traces checked exactly one 16-byte weight load per vector, the active activation count and one 2-byte store per result. The signed BF16 fixture uses seeds `0x43db5821` and `0x895257fd`. Equality on this fixture is not a universal bitwise guarantee: the OpSpec checks exact algebraic equivalence under finite input bounds, and floating-point addition is not associative.
- Both crates passed formatting and all-target Clippy with warnings denied. All 61 kernel binary tests and the model-package redline audit passed. With `MAKOS_REQUIRE_VK_CERTS=1`, each configuration passed the following checks:

| Tokens / sequences / slots | Library | CPU gate | Weightless CLI | Arena bytes |
|---|---:|---:|---|---:|
| 8192 / 64 / 128 | 12/12 | 26/26 | 117 modules, 6692 calls, 0 errors | 2,809,299,968 |
| 8192 / 96 / 160 | 12/12 | 26/26 | 117 modules, 6692 calls, 0 errors | 3,056,505,856 |
| 4096 / 31 / 32 | 12/12 | 26/26 | 117 modules, 6692 calls, 0 errors | 1,719,608,064 |

Before deployment, compare against `55f9a18` on an allocated RTX PRO 6000. Check T=128 prefill and continuation logits, routes and recurrent state; then capture b1/b2/b4/b7/b8/b9 with the same context and capture policy. Measure bandwidth, cache hits, occupancy, instruction stalls and per-symbol latency, particularly the K=2048 register tradeoff and the small K=8192 grids. The requested 3.0–3.2 ms b1 and 3.55–3.65 ms b4/b8 dense times are **targets**, not measured improvements.

## Reproduce from the shared checkout root

```sh
pkg=models/wt-wave15a-decode-gemv
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel-z3
  echo "a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo test --offline --locked --bin qwen4-vk-kernels
  cargo build --offline --locked
  for file in out_sm_120a/vk_decode_gemv_bf16_k*_{single,batch}.ptx; do
    x=${file%.ptx}
    "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
      --ptx "$file" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
    target/debug/qwen4-vk-kernels build --out target/recheck --manifest-out check_manifest.json --filter "${x##*/}"
    for ext in ptx launch.json spec.json cubin cubin.vkcert.json candidate.json cand.json; do
      cmp "$x.$ext" "target/recheck/${x##*/}.$ext"
    done
    cuobjdump -sass "$x.cubin"
    cuobjdump -res-usage "$x.cubin"
  done
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<<"$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --offline --locked --lib
    cargo test --offline --locked --test cpu_gate
    cargo run --offline --locked --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```
