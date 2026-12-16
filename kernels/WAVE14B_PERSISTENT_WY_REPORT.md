# Persistent Gated DeltaNet WY prefill on sm_120a

**At 8,192 tokens in a single sequence, 30 persistent recurrent launches replace 7,680 project/update launches.** The default CPU-planned arena shrinks by **264,515,584 bytes**. No GPU timing, HBM counter, checkpoint logits or cloud run was performed. A 35–42 ms speedup is a target, not a measured result.

## Schedule and state layout

- [Planning](../src/plan.rs) packs each sequence's chunks contiguously, without sorting or per-depth variables. `wy_seq_counts[s] = max(1, ceil(query_lens[s]/64))`; `wy_seq_starts` is the exclusive prefix sum ending at `gdn_chunks`. Empty queries get a whole sentinel chunk and null matrix IDs. At least one query has a token, so the upper bound is `ceil(max_tokens/64) + max_seqs - 1`, at most 223. `gdn_source_rows` inverts the padded table for real tokens.
- [The graph](../src/steps.rs) uses existing row-major `gdn_matrix_load` and `gdn_matrix_commit` for `256*seqs` transfers of 8 KiB per layer. Both skip a 1,024-byte reserved prefix of the ID tables. The prefix still supplies zero IDs to the three sentinel clears. The matrix has exactly `[seqs,32,128,128]` FP32 elements, in physical `[key,value]` order, without a reserved scratch row. Source zero resets the matrix, destination zero suppresses commit. Real slots are spaced by 7,880 transfer units. The old transposing adapters, global BF16 mirror, V-new, prior and both depth kernels are gone.
- Prefix, pack, Gram, triangular inverse and transform are unchanged and independent per flat chunk. Pack already writes `K_tail` in `[chunks,32,128,64]`, with contiguous token columns. Q is `[chunks,16,64,128]`, indexed by `h/2`. A is `[chunks,32,64,64]`, W/U/O are `[chunks,32,64,128]`, and log prefixes and decay are `[chunks,32,64]` and `[chunks,32]`. Non-indexed panels now use the configured chunk dimension. The indexed gather retains its full 224-chunk view.
- [The new kernel](src/gdn_wy/chunked.rs) launches `[seqs,32,8]` blocks of 128 threads. Each CTA holds a `[128,16]` strip of FP32 state in registers. For each chunk it stages `B(S)` and `V_new = B(U - W @ B(S))` locally, computes `prior = B(exp(p) * (Q @ B(S)))`, stores `O = B(prior + A @ V_new)`, and advances `S = decay * S + K_tail @ V_new` with FP32 accumulation. `B` denotes BF16 nearest rounding. Only the final state is written back. Gather applies RMS normalization, weight and sigmoid gate in original token order. No transpose launch is needed.

For a single 8K sequence, a matrix is 2,097,152 bytes per layer. Counting one read and one write per recurrent step, FP32 state payload falls from `30 × 128 × 2 × 2,097,152` to `30 × 2 × 2,097,152`, saving **15,980,298,240 bytes**. This excludes the load/commit adapters, eliminated BF16 intermediates and any cache effects. It is not measured physical HBM traffic.

## Verification

The original pinned CLI SHA-256 `3758a7e664d18f504ed1c889744ef1b9af33fbcbfe017a1ebc568b573825ffda` issued the [native dual certificate](out_sm_120a/vk_gdn_wy_chunked_mma.cubin.vkcert.json) before the switch to Z3-only verification. A second build reproduced all seven files byte-for-byte. Contract, memory, synchronization, functional and numerics passed with **749 obligations**. Default-image Z3-only verification also passed all five domains and 749 obligations, including with the replacement CLI SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. No certificates were rewritten for the backend switch.

`ptxas -arch=sm_120a -O3 -v --warn-on-spills` reproduced the cubin (`f009e55dd53e4fe400af3c4218357706ca21943fd62679d55a0d1fd9098f7cd6`), reporting **76 registers, 9,216 bytes static shared memory, zero stack and zero spill loads/stores**. `cuobjdump` counted **56 HMMA.16816.F32.BF16** sites and reported 10,240 shared bytes including the device reservation. No `.cu` sources. The two reused matrix adapters also passed independent five-domain checks (5 and 11 obligations). The [deployment manifest](out_sm_120a/manifest.json) SHA-256 is `40a2a8e2919b5d4aa5239e3869120750b7d5c2f1176564d5987705fc77b5169d`; all 500 bound hashes and 100 candidate aliases matched.

**Proof scope.** The requested [OpSpec](out_sm_120a/vk_gdn_wy_chunked_mma.spec.json) covers 1–256 chunks and 1–96 sequences under a valid nonempty partition. It assumes `|U|, |Q|, |A|, |S| ≤ 1`, `|W|, |K_tail| ≤ 0.001`, `−16 ≤ p ≤ 0`, and `0 ≤ decay ≤ 1.01`. Upstream normalization and gate computation do not guarantee these bounds. In particular, realistic normalized keys and log prefixes can exceed them. This is a conditional kernel proof, not end-to-end model certification. No clipping was added.

**Unchanged pack.** The deployed `pack_chunk_fast` files are byte-identical to `6f7afe7` and their existing dual certificate passed package validation. A separate fresh check with the original pinned CLI was **inconclusive** in the functional domain (`UninvertibleOutputCoverage` for `q_chunk` and `k_chunk`, PTX lines 147 and 165). The other four domains passed. This is not a fresh five-domain pass for pack. Its actual PTX was exercised in both full-grid tests below.

## End-to-end CPU simulation

[The integration tests](tests/gdn_wy_chunked_mma.rs) simulate every CTA in the deployed PTX: matrix load → prefix → pack → Gram → all eight inverse stages → transform → persistent WY → gather → matrix commit. They cover all 32 value heads and eight strips, normalized Q/K, distinct BF16 values and gates, nonzero carried matrices and reversed physical slots. The middle ragged sequence resets despite stale physical bytes. Seed `0x41de1234`. The independent sequential FP64 oracle decays the matrix, projects the key, makes the rank-one update, then reads with the scaled query.

| Query lengths | Chunk counts | Max abs BF16 O vs FP64, before RMS | Max abs committed FP32 S vs FP64 |
|---|---|---:|---:|
| 256 | 4 | 1.952984957e-4 | 1.093657903e-3 |
| 141, 21, 87 | 3, 1, 2 | 1.815888239e-4 | 1.255176222e-3 |
| Limit | | 2e-4 | 2.5e-3 |

Gather matched the CPU RMS reduction from the simulated BF16 O exactly for unit weights and zero gate logits. Physical matrix bytes matched the final compact state. The existing FP32 four-chunk test also passed (1.717247069e-4 output, 2.112284303e-3 state). These fixtures are not universal error bounds.

## CPU gates and workspace

Both crates passed formatting and all-target Clippy with warnings denied. The kernel tests cover 60 unit tests plus the two PTX simulations. The external package audit passed. At each capacity, 12 library and 26 CPU gate tests passed with mandatory certificates; weightless verification checked all 100 modules with zero errors. Baseline is `6f7afe7`.

| Tokens / sequences / slots | Prefill calls | Grouped prefill calls | All four programs | Arena before → after (bytes) | Bytes saved |
|---|---:|---:|---:|---:|---:|
| 8192 / 64 / 128 | 9,355 → 1,705 | 9,755 → 2,105 | 21,992 → 6,692 | 3,073,815,552 → 2,809,299,968 | 264,515,584 |
| 8192 / 96 / 160 | 9,355 → 1,705 | 9,755 → 2,105 | 21,992 → 6,692 | 3,262,297,088 → 3,056,505,856 | 205,791,232 |
| 4096 / 31 / 32 | 5,515 → 1,705 | 5,915 → 2,105 | 14,312 → 6,692 | 2,092,934,144 → 1,719,608,064 | 373,326,080 |

Graph counts include formerly guarded calls, not simultaneous executions of both prefill programs. The default `--emit-graph` comparison resolved IDs to resource, dimension, operation and module definitions and found identical decode and grouped decode calls (1,221 and 1,661). Before deployment, compare checkpoint continuation logits and measure end-to-end latency and memory counters on allocated sm_120a hardware.

## Recheck from the shared checkout root

```sh
pkg=models/wt-wave14b-persistent-wy
./script/verify exec bash -ec '
  cd "$1/kernels"
  export CARGO_TARGET_DIR=$PWD/target VERIKERNEL=$PWD/target/release/verikernel
  sha256sum "$VERIKERNEL"
  x=out_sm_120a/vk_gdn_wy_chunked_mma
  "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
    --ptx "$x.ptx" --spec "$x.spec.json" --launch "$x.launch.json" --timeout-ms 30000 --json
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  cargo test --offline --locked -- --nocapture
' sh "$pkg"
./script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target CARGO_PROFILE_DEV_OPT_LEVEL=2 CARGO_PROFILE_DEV_DEBUG=0 MAKOS_REQUIRE_VK_CERTS=1
  cargo fmt --check
  cargo clippy --offline --locked --all-targets -- -D warnings
  for shape in 8192/64/128 8192/96/160 4096/31/32; do
    IFS=/ read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$shape"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --offline --locked --lib
    cargo test --offline --locked --test cpu_gate
    target/debug/makos verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' sh "$pkg"
just audit package "$pkg"
```
