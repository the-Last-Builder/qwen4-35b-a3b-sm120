# Two-stage paged QSA attention on sm_120a

Both [prefill](out_sm_120a/vk_qsa_attention.ptx) and [split decode](out_sm_120a/vk_qsa_attention_split.ptx) now prefetch the next 16 keys and values while computing the current tile. **All 172,288 simulated FP32 results, including split LSE, matched the one-stage PTX from `6f7afe7` bit for bit.** The supplied 64.38 ms at 8K and 28.22 ms at 4K are one-stage timings. No GPU timing, checkpoint or cloud run was performed.

## Schedule and resources

The [shared emitter](src/qsa.rs) primes stage 0 once. Each stage contains 16 K and 16 V rows at a 528-byte pitch. When `j + 16 < kv_lens`, all warps commit the next gather to `1 - stage` and wait for all but the newest copy group. The last iteration instead waits for all groups without issuing another gather. A CTA barrier publishes the current stage; a second protects reuse before `stage ^= 1`. The loop exit drains outstanding copies. Page and K/V addresses are formed in the issue path; retaining the old three adjusted pointers across the loop caused a 4-byte prefill spill.

The [prefill](out_sm_120a/vk_qsa_attention.spec.json) and [split](out_sm_120a/vk_qsa_attention_split.spec.json) OpSpecs are byte-identical to the baseline. Grids remain `[2,tokens,1]` and `[2,16*tokens,1]`, both with `[128,1,1]` threads. Only static shared size changed in the launch files. Candidate arguments, dynamic shared memory (zero), score masking, online FP32 softmax, BF16 conversion before PV, output normalization and split `out_lse = (m + log2(l)) * ln(2)` are unchanged. No model `src/`, pack, merge or gate changes.

CUDA 13.0.2, `ptxas` 13.0.88 and `cuobjdump` 13.0.85. Counts are static SASS sites per entry, not dynamic warp counts. Reassembling each old and new PTX with `-arch=sm_120a -O3 -v --warn-on-spills` reproduced its cubin byte for byte.

| Metric | Prefill before → after | Split before → after |
|---|---:|---:|
| `HMMA.16816.F32.BF16` (QK + PV) | 40 → 40 | 40 → 40 |
| `LDGSTS.E.BYPASS.128` (prime + loop) | 0 + 8 → 8 + 8 | 0 + 8 → 8 + 8 |
| `LDSM.16.M88.2` / `LDSM.16.MT88.2` | 32 / 8 → 32 / 8 | 32 / 8 → 32 / 8 |
| `LDGDEPBAR` / `DEPBAR.LE` | 1 / 1 → 2 / 3 | 1 / 1 → 2 / 3 |
| `BAR.SYNC.DEFER_BLOCKING` | 2 → 2 | 2 → 2 |
| `MUFU.LG2` | 0 → 0 | 1 → 1 |
| Registers per thread | 128 → 128 | 128 → 128 |
| Static shared bytes per CTA | 16,896 → 33,792 | 16,896 → 33,792 |
| Shared bytes including reserve | 17,920 → 34,816 | 17,920 → 34,816 |
| Stack / spill stores / spill loads / local bytes | 0 / 0 / 0 / 0 → 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 → 0 / 0 / 0 / 0 |

In both new cubins `DEPBAR.LE SB0, 0x1` at `0xe10` leaves the prefetch in flight. The tail takes `DEPBAR.LE SB0, 0x0` at `0xe30` instead. The barriers at `0xe40` and `0x19c0` bracket the 32 QK and eight PV products. For `N` tiles each warp still issues `8*N` copies, with `N-1` opportunities for overlap. At 100 KiB shared per SM including the per-CTA reserve, theoretical residency falls from four to two CTAs (16 to eight warps). Single-tile splits have no overlap opportunity. Measure both prefill lengths and short/long split decode on an allocated Blackwell GPU before claiming a speedup.

## PTX simulation

A worktree-local CPU probe ran VeriKernel `simulate_grid_with_spec` on both revisions' PTX, launch and spec files. It simulated every CTA, all 16 query heads, both KV heads and all 256 channels. The output bytes started at `0xff`; all results were finite. The bit comparison included every normalized FP32 value and, for split, every natural-log partition sum.

| Entry | Keys per batch row | CTAs | Exact `out` | Exact `lse` |
|---|---|---:|---:|---:|
| Prefill | 1 through 17, 31, 32, 33, 35, 48, 64, 512, 2048, 2051 | 52 | 106,496 / 106,496 | — |
| Split (one token, 16 splits) | 1, 3, 4, 5, 15, 16, 17, 31, 32, 33, 35, 63, 64, 127, 128, 132 | 32 | 65,536 / 65,536 | 256 / 256 |

The fixture uses `kv_pages_m1 = 64`. For batch row `r` and table column `i`, set `g = (67*i + 91 + 17*r) % 520` and `selected[r,i] = 165*(g/8) + g%8` (integer division). This crosses physical pages, tests all first-tile tails, and exercises reuse up to 129 tiles. Per entry start with `s = 0x41de1234`; each draw updates `s = 1664525*s + 1013904223` modulo 2³² and returns the signed high byte divided by 128. Fill Q in row order except zero heads 0 and 8 (no draws); then alternate K and V draws in element order for the eight live groups of each of 65 pages, leaving gaps zero.

An independent head-by-head reference computed exact FP32 QK dots on this grid, the tiled FP32 max and quad mass reductions, BF16-rounded probabilities and FP32-accumulating PV using VeriKernel's `eval_mma_dot` for sm_120a. It matched all 172,288 values bitwise too. A separate scalar softmax with **unrounded** probabilities and natural `exp`/`ln` is not bit-exact by design: maximum absolute output differences were `1.3035862e-3` prefill and `1.5154481e-3` split, with `4.7683716e-7` split LSE error. Uniform-weight and one-key outputs were exact against the scalar reference.

SHA-256 of the simulated little-endian FP32 bytes, identical for both schedules:

- `out` (425,984 bytes): `de70cc65c320ba099710a9c5f4452bb5d5fb1d85ea9a09665997e61886d4af35`
- Split `out` followed by `lse` (263,168 bytes): `194aa46531db71ad4a054c13cde7ba12a0d54ddd5490b37a28dfcc16833300fa`

## Verification and deployment

The original CLI (`3758a7e664d18f504ed1c889744ef1b9af33fbcbfe017a1ebc568b573825ffda`) issued both cubins and native dual-solver sidecars before the verifier environment changed. Those files were retained **without rewriting certificate metadata**. The final default-image verification used Z3 4.16.0 alone and CLI `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. Both the generator's `--verify-only` and direct `verify --solver z3` passed contract, memory, sync, functional and numerics. The generator now checks the requested solver separately from native certificate issuance. No `.cu` files.

| Entry | Z3 obligations before → after | New cubin SHA-256 |
|---|---:|---|
| `vk_qsa_attention` | 342 → 872 | `8005ae4e0b12c2387eaa9c9f2be7dc787e517beee62d8b669d829c72cc45363e` |
| `vk_qsa_attention_split` | 346 → 876 | `ff3047b7f9bed08554a792ae373bfb1a34556b79c5e7e1a165b644871936cbd3` |

Seven negative controls were rejected by Z3: changing the steady-state wait to 2, tail wait to 1, or removing the publication barrier failed sync in each entry; changing `ln(2)` by one bit failed split functional verification. All 510 [deployment](out_sm_120a/manifest.json) hashes and 102 candidate aliases matched. Only the two QSA records and their corresponding inventory references changed. An optional full rebuild with the earlier CLI was inconclusive on 10 **unchanged** modules (including `qsa_attention_pack`); their original inputs gave the same inconclusive verdicts in isolation. The retained 102-module deployment passed the strict artifact gates; this is not a claim that every unrelated module was recertified.

Both crates passed formatting and all-target Clippy with warnings denied. All 60 kernel tests and `just audit package models/wt-wave14c-qsa-2stage` passed. With `MAKOS_REQUIRE_VK_CERTS=1`, all three configurations passed 12 library and 26 CPU-gate tests each. Weightless `reference_sm120a` verification checked four programs and 102 modules per configuration with zero errors, without a logits baseline.

| Tokens / sequences / slots | Calls | Workspace bytes |
|---|---:|---:|
| 8192 / 64 / 128 | 21,992 | 3,073,815,552 |
| 8192 / 96 / 160 | 21,992 | 3,262,297,088 |
| 4096 / 31 / 32 | 14,312 | 2,092,934,144 |

## Recheck the deployed pair

From the shared checkout root, with the final CLI installed in this worktree:

```sh
pkg=models/wt-wave14c-qsa-2stage
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  echo "a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf  $VERIKERNEL" | sha256sum -c -
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo test
  cargo build --release
  target/release/qwen4-vk-kernels build --verify-only --manifest-out qsa_vec_smem_manifest.json --out target/z3-check
  for x in out_sm_120a/vk_qsa_attention{,_split}; do
    "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
      --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
    ptxas -arch=sm_120a -O3 -v --warn-on-spills "$x.ptx" -o "target/${x##*/}.cubin"
    cmp "$x.cubin" "target/${x##*/}.cubin"
    cuobjdump -res-usage -sass "$x.cubin"
  done
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_OPT_LEVEL=2 MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --lib
    cargo test --test cpu_gate
    target/debug/makos verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```
