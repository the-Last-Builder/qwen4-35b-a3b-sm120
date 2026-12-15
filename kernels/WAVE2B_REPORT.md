# Ranked selection and logits · sm_120a

> **Historical report.** The figures and signatures below describe the original build. Use the [deployed ABI](../KERNEL_ABI.md) for current indexed capacities, sentinel rows and launch bindings.

[Inventory](out_sm_120a/wave2b_manifest.json) · [Rust DSL source](src/topk.rs) · [Reference ABI](../KERNEL_ABI.md) · [QSA state layout](WAVE2A_REPORT.md)

All five entries passed `compile` and a separate `verify --solver dual` on the published inputs for **contract, memory, sync, functional and numerics** (Z3 and CVC5). Spill bytes are zero. `verify_ms` is the independent verifier's `duration_ms`, not GPU latency. The original `vk_logits_argmax`, `wave1_manifest.json` and `wave2a_manifest.json` are unchanged. There is no complete `manifest.json`.

| Symbol / OpSpec | Variant | Grid | Block | Static shared B | Regs | Spills B | Obligations | verify_ms |
|---|---|---|---|---:|---:|---:|---:|---:|
| [vk_gather_tail_masked](out_sm_120a/vk_gather_tail_masked.spec.json) | indexed | `[S,1,1]` | `[256,1,1]` | 0 | 18 | 0 | 5 | 26 |
| [vk_logits_argmax_parallel](out_sm_120a/vk_logits_argmax_parallel.spec.json) | parallel | `[S,1,1]` | `[256,1,1]` | 64 | 16 | 0 | 18 | 53 |
| [vk_moe_route](out_sm_120a/vk_moe_route.spec.json) | reference | `[T,1,1]` | `[256,1,1]` | 0 | 40 | 0 | 100 | 205 |
| [vk_qsa_index_score](out_sm_120a/vk_qsa_index_score.spec.json) | paged | `[G,T,1]` | `[32,1,1]` | 0 | 30 | 0 | 29 | 71 |
| [vk_qsa_topk_select](out_sm_120a/vk_qsa_topk_select.spec.json) | ranked | `[T,1,1]` | `[512,1,1]` | 4096 | 16 | 0 | 51 | 53 |

## Ordered launch signatures

`R` and `W` mean read-only and write-all device pointers. Bare `u32` arguments are by value. `S=seqs` and `T=tokens` are in `[1,32768]`; skip empty launches. `G=max_groups` is in `[512,262144]`. Arrays are contiguous row-major; singleton axes can be dropped without a copy. Use disjoint outputs, 64-bit byte offsets, zero dynamic shared memory, no clusters and no PDL. The BF16 input envelope in the specs is finite `[-65536,65536]`.

```text
vk_gather_tail_masked(R x:bf16[32768,2048], R tail_indices:u32[S], W tail:bf16[S,2048], seqs:u32)
vk_logits_argmax_parallel(R raw:bf16[S,248320], W logits:f32[S,248320], W sampled:u32[S,1], seqs:u32)
vk_moe_route(R scores:bf16[T,256], W experts:u32[T,8], W weights:bf16[T,8], tokens:u32)
vk_qsa_index_score(R iq:bf16[T,1,4,128], R positions:u32[T,1], R token_seq_indices:u32[T], R i_rows:u32[32,G], R plane:bf16[129758648,128], R ranks:u32[G], W scores:f32[T,G], tokens:u32, max_groups:u32)
vk_qsa_topk_select(R scores:f32[T,G], R positions:u32[T,1], R ranks:u32[512], W groups:u32[T,512], tokens:u32, max_groups:u32)
```

### Tail and logits

- **Tail:** the caller computes checked packed ends. Pass `tail_indices[s]=end-1` for nonempty queries and **32768** for empty ones. The latter is a virtual zero row: the branch skips the load and writes all 2048 zeros. No physical sentinel row is needed, even with all 32768 rows occupied. The older `vk_gather_tail_rows` only accepts `0..32767` and needs a real zero row to handle empties. Neither indexed stage accepts raw `query_lens` or computes a ragged prefix sum.
- **ArgMax:** same argument layout as `vk_logits_argmax`. Each thread visits `tid + 256*j` for 970 tiles and stores the widened FP32 value in the same pass. Strict `>` retains the first local maximum. Paired score/index butterfly shuffles at `16,8,4,2,1` resolve ties by minimum absolute ID. Lane zero publishes each warp's pair, the CTA synchronizes, and lanes reload slot `laneid & 7`. A second paired tree at `4,2,1` gives thread zero the winning ID.

### Fused routing

One CTA per token; thread zero performs the ordered reference scan. Compute the row maximum, then the FP32 sum of `exp(score - maximum)` in ascending expert order. Both exponential passes use the shared CUDA 13 libdevice range reduction (`fma.rm`, compensated high/low FMAs, `ex2.approx.ftz` and power-of-two scaling). Multiply by one `rcp.rn` of the sum, compare **probabilities** with strict `>`, and shift eight register pairs backward so earlier expert IDs win ties. Sum the chosen probabilities in rank order, divide each by that sum with `div.rn`, and round only the final weights to BF16.

The explicit nonnegative bounds on `maximum-score`, exponentials and chosen probabilities are identities for finite valid inputs. The maximum contributes `exp(0)=1`, so the first denominator is at least one. The largest probability is at least `1/256` in real arithmetic; the selected-mass floor of `1/512` leaves rounding margin. These guards expose finite nonzero denominators even under extreme underflow; they are not additive smoothing.

### QSA: score, select, then resolve K/V

1. For each token `t`, require `0 <= positions[t] < 1048576` and `s=token_seq_indices[t] < 32`. Let `n[t]=(positions[t]+1)/4` (integer floor). Choose `G >= max(512, max_t n[t])` and use identical `G`, `T` and positions for both launches. Set **`ranks[g]=g`** for `0 <= g < G`; pass the first 512 entries to selection. The caller must enforce these identities and the capacity relation, not just the scalar ranges in the specs.
2. After completed I writes, bind `plane` at `qsa_kv + 67584*q + 65536` bytes for layer ordinal `q`. For each valid logical group, `P=page_table[s,g/8]` with `P < 49152`; set **`i_rows[s,g]=2640*P+g%8`**. This is `2640*P+r/4` for `r=(4*g)%32`, in **256-byte rows**. Initialize unused entries to safe zero codes. The view ends after the last page's eight compressed keys. Do not substitute K/V's `165*P+g%8` codes, which count 4096-byte groups.
3. The scoring grid assigns one warp to each `(g,t)`. If `g>=n[t]`, it writes **-1** without reading the key or query. Otherwise each lane reads four key stripes and reuses them for all four heads. Four FP32 warp reductions produce the 128-wide dots. Clamp each dot at zero, sum the four results in head order and multiply by `1/sqrt(128)` before ranking. The workspace is `4*T*G` bytes; bucket or chunk tokens to limit its size. `-1` is finite and strictly below any valid score, including zero; the valid bound is less than `2e11` for the input envelope.
4. Order `vk_qsa_topk_select` after scoring. For `n<=512`, all threads directly write `rank<n ? rank : 0`, without reading scores. For an entirely dense launch the scorer can be omitted if a correctly sized, initialized, finite score buffer is bound. For `n>512`, one writer scans the `G` columns in ascending order, inserting by strict `>` into two 512-element shared arrays. Lower IDs win ties. Padding cannot enter the first 512. The output is **logical** IDs, ready for `vk_qsa_attn_score_gather` with `counts=min(n,512)` and K/V group codes as in the earlier report. There is no monolithic `vk_qsa_topk` entry in this inventory.

The certificates prove each launch against its own `exact_algebraic` OpSpec, not metadata construction, scheduling, bitwise parity or GPU throughput. In particular the sparse insertion scan is serial and costs `512*G` comparisons per sparse token. The indexer dots use a warp tree, not a sequential FP32 accumulation. Hardware checks should include score ties and near-cutoff ranking before enabling a production path.

## Reproduction and validation

From the workspace root using the supplied snapshot (SHA-256 `47c06e18b7f37b8e2908021defb543b36d6002ee3193d542985aafec516806a5`):

```sh
./script/verify exec sh -ec '
  cd models/qwen4-35b-a3b-sm120/kernels
  export VERIKERNEL=/workspace/models/qwen4-35b-a3b-sm120/kernels/target/release/verikernel_topk
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out out_sm_120a --manifest-out wave2b_manifest.json
  "$bin" build --verify-only --manifest-out wave2b_manifest.json
  cargo fmt --check
  cargo test --offline --locked
  cargo clippy --all-targets --offline --locked -- -D warnings
  cd out_sm_120a
  test ! -e manifest.json
  for sym in vk_gather_tail_masked vk_logits_argmax_parallel vk_moe_route vk_qsa_index_score vk_qsa_topk_select; do
    "$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
      --ptx "$sym.ptx" --spec "$sym.spec.json" --launch "$sym.launch.json" --timeout-ms 30000 --json
    cmp "$sym.cand.json" "$sym.candidate.json"
  done
'
```

Each `.ptx` is the direct DSL `finish()` result. The builder checks every domain, target, entry, register/spill report and the unmodified certificate's bindings to the PTX, spec, launch and cubin before publishing. The manifest records cubin and certificate digests. The 13 Rust tests, formatting and Clippy passed. Additional local CPU simulations of the unmodified PTX passed for all five entries: cross-warp and cross-tile ArgMax ties with full logits, equal/underflowing router probabilities and an eighth-place tie, empty tail indices, two signed page-strided keys with invalid-group masking, and mixed `n=0,2,512,513` selection including zero ties and padding. No GPU was used.
