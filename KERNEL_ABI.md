# Qwen4 text kernel ABI · sm_120a

The package requires **123 custom entries** and cuBLASLt. Each entry uses its own module. Only a complete, validated `kernels/out_sm_120a/manifest.json` enables the CLI. The canonical manifest includes only graph-reachable symbols, including direct and grouped FP8 expert projections and four BF16 boundary variants.

## Artifact contract

The manifest is UTF-8 JSON with `target_sm: "sm_120a"` and `kernels: [...]`. A unique `op_name` denotes `symbol = "vk_" + op_name`. Each record specifies `variant` (`reference`, `stage`, `decode`, `prefill`, `strided`, `paged`, `parallel`, `ranked`, `indexed`, `window`, `decode_opt` or `fused`), `cubin`, `vkcert`, `candidate` (canonical `<symbol>.cubin`, `<symbol>.cubin.vkcert.json`, `<symbol>.candidate.json`), `cubin_sha256`, `vkcert_sha256`, ordered `params` names, string `grid` axes, integer `block` axes, `regs` in 1–255 and `spills` equal to zero. The candidate is not loaded as executable code.

The native certificate has `format_version=1`, `solver="z3"` or `solver="dual"`, `target_sm="sm_120a"`, `entry=symbol`, `multicast_verified=false`, and binds the cubin and mandatory sibling `.ptx`, `.spec.json`, and `.launch.json` by nonzero lowercase SHA-256. All five file hashes are checked against actual bytes. The launch must agree with the manifest and the package; ordered parameter names, scalar vs pointer kind, types and access modes must match the certified OpSpec. VeriKernel issues this sidecar after the five verification domains pass; a `status` string is not a certificate. The loader does not rerun solvers, sign manifests or prove cross-launch data invariants.

## Caller contracts

- Row-major, little endian; a shape denotes a 64-bit device pointer. Bare `u32` arguments are by value. Pointers are read-only unless marked `out` (write) or `io` (read/write). Adjacent axes may flatten. Each block has size `[threads,1,1]`. All calls are on lane zero with no dynamic shared memory, clusters or PDL. Preserve finite-value, range and uniqueness preconditions in the corresponding OpSpecs. Compute byte addresses wide.
- Sequence-major packing: `a=sum(query_lens[..s])`, `L=query_lens[s]`, `b=seq_lens[s]-L`, `p=b+i` at packed row `a+i`. Enforce `0<=p<1048576`, `token_ids<248320`, `1<=tokens<=8192`, `1<=seqs<=96`. Real sequences use distinct nonzero slots. Padding uses slot zero, one token at position zero, zero state source/destination codes and `active=0`. Each isolated padding page receives one K/V pair at offset zero. Repeated pads on that page emit `[173014444,173014444]`, the `unique_except` null code just past the largest certified plane (`660*262143+64`). All other scatter destinations must be unique. No pad completes a compressed group. Empty queries suppress updates and use virtual tail row 8192. Real pages cannot alias any pad page or another writer. The raw `page_table` and `slot_ids`, `seq_lens`, `query_lens` serving roles are op-level dependencies of `qsa_kv_scatter` and `gdn_conv_load` or `gdn_conv_decode_direct`; these extra inputs do **not** enter native kernel arguments.
- The runtime supplies `kv_pool_pages_m1` (0–262143) and `per_seq_slots_m1` (1–255, counting slot zero in the physical pool). Bind the minus-one values to `kv_pages_m1` and `seq_slots_m1`, not the number of frames touched. One page binds zero. QSA score and gather use `seq_slots=max(2,seqs)` for their zero-based packed sequence tables. This dimension depends only on the existing `seqs` bucket, including padding, never on physical slot IDs. In automatic mode the CPU uses the certified page upper bound until the GPU runner overrides it with the physical page count minus one.
- A page holds 32 tokens. Slot stride is **64552960 bytes** (985 heads of 65536 bytes, or 7880 chunks of 8192 bytes). Recreate the state pool and discard cached frames from the previous layout before serving. GDN matrix at `2097152*g`, convolution at `62914560+49152*g`, `g=0..29`. The old token-history range at 64389120 is reserved; PLE convolution starts at 64389248. Indexer tail at `64536704+512*q`, `q=0..9`. Page stride is **675840 bytes**. K, V and compressed I start at `67584*q + {0,32768,65536}` respectively. All state arguments point to the appropriate plane within frame zero, not the current slot/page.
- For slot `u`, compact metadata slot `r=s+1`, use physical chunk addresses `7880*u+c` for matrix (`c=0..255`) and histories (two chunks per row, oldest first). Compact slot zero is reserved. Source zero synthesizes zeros, including fresh matrices and unavailable lags. Destination zero suppresses writes. In prefill, matrix load/commit skips the 256 reserved IDs in each table and transfers `256*seqs` chunks. A chunk call must process each nonempty segment in increasing position order with its own matrix, not treat tokens from the same slot as independent. Decode has one token per sequence. Direct GDN decode convolution skips the 24-byte reserved history prefix. Direct recurrence uses a separate `gdn_direct_dests[tokens,32]` table without a prefix. For token `t` in slot `u` and head `h`, emit zero for a null slot, otherwise `985*u+h`. Row `i`, column `j` is at `matrix_base + 65536*id + 512*i + 4*j` bytes. Four CTAs per head own disjoint columns `j=32*ctaid.z+tid.x`. IDs in the destination table must be unique except zero. The kernel suppresses reads and writes to null and out-of-range heads. A fresh real slot still has nonzero destinations; position zero resets the recurrence. Supply zero-backed fresh and null slots and maintain finite matrix state.
- For history depth `D`, let `R(i)=a+i` for `i>=0` and `R(i)=tokens+H+D+i` otherwise. Tap `j` reads `R(i-D+j*D/3)`; commit half `h` reads `2*R(L-D+j)+h`. Both vector convolutions view adjacent pairs of four-tap weight rows as `[4096,8]` without reordering the checkpoint.
- GDN prefill uses `D=3`, `H=1+3*s`. The virtual table concatenates `projected[:,0:8192]` and `previous[hist_cap,8192]`, `hist_cap=1+3*seqs`. `gdn_conv_load` skips the first four reserved half-row source IDs and writes `2*hist_cap` chunks at byte offset `tokens*16384` in the released mixer normalization buffer. The first row is zero. `gdn_conv_prefill_direct` and `gdn_conv_commit` use this same subview, reading current rows directly at the 24,704-byte projection stride. Commit still processes `6*(1+seqs)` chunks, including the six null destinations, and preserves old lags for short continuations. The subsequent fused activation writes only the first `tokens` BF16 rows of mixer scratch, preserving WY's zero sentinel. Decode GDN updates physical history in place, masking unavailable lags by position.
- PLE uses `D=9`, `H=9*r`, with normalized gates and lags 9,6,3,0 in a single physical table (`row_cap=10240`). Both prefill programs use `gdn_conv_prefill_vec` for PLE; decode retains `gdn_conv_prefill`. `ple_silu_add_bf16` consumes the FP32 sum.
- PLE takes I64 multipliers, sizes and offsets from the checkpoint on the CPU. At position zero use two sentinel IDs 248044. For current `x`, previous `y` and two-back `z`, set `z=248044` if `y=248044`. Compute `a=(x*m0) XOR (y*m1)` and `b=a XOR (z*m2)` modulo 2^64. Head `j` uses `offset[j]+(j<8?a:b)%size[j]`. The per-slot pair advances across contiguous batches. To resume on a different slot supply `seq_custom_inputs[s]["prefix_tail_tokens_u32"]` as two LE u32 IDs `[prev2,prev1]` (`u32::MAX` maps to 248044), or the legacy `ple_prev_ids` with explicit sentinel IDs. An unknown continuation is rejected, not reset.
- RoPE: two evaluations per step, shared across ten QSA layers. The CPU reduces `p*10000000^(-2*j/64)` modulo `2π` in FP64, then rounds the angle to FP32. Use `4*floor(p/4)` for compressed keys. The trig kernel computes approximate FP32 cosines in channels 0–31 and sines in 32–63; only IK rounds trig to BF16. No per-step full-context table upload or external weight conversion.
- For physical page `P=page_table[s,p/32]`, position `r=p%32`, scatter K/V rows `[660*P+r,660*P+32+r]` and only completed I rows `2640*P+r/4`. Decode updates tail row `126080*u`. Prefill gathers new index rows per touched group, adding the previous FP32 sum only for a continuation of a partial group. Bind `max_rows=8192` to the indexed tables. Missing group members and empty gather tails use the virtual zero row at `max_rows`; no extra allocation or initialization is required. Commit the final sum once per segment. Guard I scatter by `completed_groups>0`; publishing an incomplete group would leak future state.
- `n=floor((p+1)/4)`. Round `max(512,max n)` up to a power of two, capped at `max(512,ceil(max_model_len/4))`, to obtain the score stride `max_groups`. A 16,384-token context therefore uses only 512, 1024, 2048 and 4096 as score strides. Positions and valid group counts stay exact: ranks at or above `n` receive score `-1`. For logical group `g` on page `P=page_table[s,g/8]`, use `i_rows=2640*P+g%8` and `group_rows=165*P+g%8` with respective strides `max_groups` and `group_stride`. Gather rounds `max_groups` up to the first supported stride in 512, 1024, 2048, 4096, 262144. Its trailing `max_groups` guard is op-local. Ranks are identity indices. Select `min(n,512)` complete groups, then append the partial tail if `(p+1)%4>0`. `kv_lens=4*min(n,512)+(p+1)%4`. The attention gate follows the FP32 online softmax. Unused page codes are zeroed.
- The four fixed-width `qsa_topk_select` launches require `max_groups` equal to their suffix. Other strides use the variable-width kernel. For `n<=512` return the identity prefix and zero-fill; otherwise sort scores descending with lower IDs first on ties. The router uses the same bitonic ordering on 256 probabilities and renormalizes the first eight in rank order before rounding to BF16. Its warp sum and approximate base-two exponential can round differently from the serial router.
- Dense BF16 `X Wᵀ` uses `m=tokens`, except `m=seqs` at the LM head. **Prefill is unchanged**: the original GEMV for `m=1`, cuBLASLt for `m>=2`. In both decode programs, `m=1` selects `_single` except for the scalar router (`k=2048,n=1`), which retains `_1r`. All wide `_single` projections require `n` divisible by the CTA row count (8 for `k=256,512`, 4 for `k=2048,4096`); `k=8192` still uses a 256-thread block per output. The vocabulary head uses 62,080 CTAs at `m=1`.
- **Decode `2<=m<=8`** uses the static `[n,k]` weight shape to select a `_batch` entry. Each warp computes one output column for every active token. `x` and `w` require 16-byte alignment. The certified flat output `[n*m]` is row-major `out[r*n+j]` with no padding. No grid axis depends on `m`. At `m>=9` decode uses cuBLASLt. FP32 reduction orders can change BF16 rounding. See the [decode GEMV report](kernels/WAVE15A_DECODE_GEMV_REPORT.md).
- Both decode programs use `hc_mix` with one channel per thread. Both prefill programs use `hc_mix_prefill` with eight adjacent channels per thread. The four streams are accumulated in the same order, scaled by 0.25 and rounded to BF16.
- `WeightBind::concat(0, ...)` packs independent BF16 weight rows. Each `projected` argument points to the **start** of the matching row-major output matrix, not to a column offset. Within each row the GDN boundaries are `[0,8192,12288,12320,12352]` for QKV/Z/A/B, QSA `[0,8192,8704,9216,9856]` for Q-with-gate/K/V/index QK, shared MoE `[0,512,1024,1280]` for gate/up/router, and HC `[0,256,260]` for down/inject. The shared scalar router and final read-only mixer stay independent. In prefill `gdn_log_gates` reads only A and B from the projection and writes only FP32 log decay and beta. Both prefill and decode read QKV directly from the packed row.
- FP8 expert scales are per 128×128 weight block and dynamic per 1×128 activation block. Direct projections use 16 output rows per CTA and quantize packed inputs and post-SwiGLU activations with E4M3 rounding widened to BF16. For each contraction multiply each FP32 block partial by both scales. Eight 512-wide ranks flatten into two 2048-wide rows per token: quantize in two contiguous halves, each with `tokens` rows. The shared expert uses BF16 projections. Direct decode and ungrouped prefill assign eight lanes to each expert output row and sum them by XOR distances 4, 2 and 1. Reassociation can change FP32 rounding.
- The logits kernel widens eight BF16 scores per vector, then scans the same input in 512 strided partitions for the lowest-ID maximum.

The [QSA index scorer](kernels/WAVE15B_PREFILL_SPEED_REPORT.md) assigns eight lanes to each of 16 groups per CTA. Each lane reads two 128-bit vectors per head without shared staging. The four BF16 dot products accumulate in FP32, followed by per-head ReLU, summation and scaling by `1/sqrt(128)`. Groups with `ranks[g] >= (positions[t]+1)/4` (integer division) skip both query and key vector reads and store `-1`. Tail lanes participate in the shuffles but never store. The lane-local FMA sequence and subgroup reductions are unchanged.

For QSA, [prefill](kernels/QSA_PREFILL_OPT_REPORT.md) and [split decode](kernels/WAVE10B_QSA_SPLIT_HMMA_REPORT.md) use one four-warp block per KV head and batch row. The row is `token` for prefill and `16*token + split` for decode. Each warp computes scores for all eight query heads and writes its own 64-channel stripe. A 16-key tile uses 16,896 bytes of shared memory. BF16 Tensor Core products accumulate in FP32. The online softmax uses FP32 maxima and denominators; only the numerator contracts probabilities rounded to BF16 with V. The prefill gate and split reducer accept FP32 results in `[-131072,131072]` to allow for probability rounding.

Both `decode` and `decode_grouped` assign virtual group rank `r` to split `r % 16`, local group `r / 16`. `split_indices[seqs,16,33]` contains the corresponding ranks into `selected`. `split_kv_lens[seqs,16]` counts keys, including only the live part of the last group. Each empty split uses a one-key dummy from rank zero and `split_active[seqs,16]=0`; nonempty splits use `1`. `pack` physically replicates the query for each split and gathers its page table. `split` produces normalized FP32 partial vectors and natural-log partition sums. `reduce_gate` masks the inactive splits, weights each vector by `exp(lse - max_active_lse)`, divides by the weight sum, rounds to BF16, multiplies by the sigmoid gate, and rounds to BF16 again. Decode binds `tokens=seqs` and `splits=16`. Splitting is equivalent in real arithmetic. Different tile maxima, BF16 probability rounding and FP32 regrouping can move a result across a BF16 midpoint.

BF16 materialization boundaries are explicit: PLE rounds elementwise key/query products, their sum, the scaled dot, magnitude and sigmoid before gating. Its convolution epilogue rounds the convolution, SiLU and residual delta before accumulation. GDN rounds the attention result *before* RMS normalization (not the normalized result), and QSA before its sigmoid output gate. WY stores BF16 attention directly; the decode interface still accepts FP32 accumulators. The deployment variants coexist with their original inventory entries.

## Chunked Gated DeltaNet prefill

In both prefill programs, run `fused_gdn_silu_qk_norm_prefill` **after** committing the raw convolution history. It overwrites only the first `tokens` rows with `BF16(active * SiLU(conv))`, leaving the sentinel intact. Grid Z selects Q/K (0) or V (1). Each half warp normalizes one rounded Q/K head in FP32 with `rsqrt(sum(x*x) + 1e-6)`; V is not normalized. WY pack reads the FP32 Q/K and only columns `[4096,8192)` of the BF16 rows. Each lane reduces two separate four-channel groups. The two half-warp reductions merge only at the last addition, preserving the original prefill FP32 tree, which differs from decode.

Use the [persistent WY schedule](kernels/WAVE14B_PERSISTENT_WY_REPORT.md) with C=64, D=128 and 32 value heads. In packed sequence order, emit `wy_seq_counts[s]=max(1,ceil(query_lens[s]/64))`, `wy_seq_starts[s]=sum(wy_seq_counts[..s])`, and `gdn_chunks=sum(wy_seq_counts)`. These nonempty contiguous intervals partition the flat chunk axis. Append real token indices in order, then pad each segment to the end of its interval with the `tokens` sentinel. Empty queries have one all-sentinel chunk and null matrix IDs. The inverse map is `gdn_source_rows[token]=64*chunk+row`. Bind `max_rows=8192` to prefix.

The FP32 matrix stays row-major `[seqs,32,128,128]` with key rows and value columns, without a reserved scratch row or BF16 mirror. Load fresh and null slots as zero; continuation sources and real destinations use physical stride 7,880 chunks of 8 KiB. Pack emits one BF16 Q/K pair per two value heads (`[chunks,16,64,128]`, viewed as 16 groups of four tokens per head), transposed raw W/U and transposed decayed K. Gram uses the first 64 entries of `ranks` to apply the strict and causal masks. `gdn_indices` concatenates 32*n lower-left offsets for each half-width n in 1, 2, 4, 8, 16. The last triangular inverse merge writes a dense BF16 matrix, while the earlier levels keep their FP32 interleaved layout. Transform writes BF16 W and U.

One `gdn_wy_chunked_mma` per layer processes all sequences. A CTA keeps a 128×16 FP32 strip in registers across the entire interval; only BF16 projection operands and residuals use shared memory. Each iteration publishes a BF16 attention tile. Gather reads valid rows from the fixed 224-chunk output view and applies RMS normalization, learned weight and sigmoid gate. One warp reduces four independent 32-channel stripes per head and merges their totals as `(s0+s1)+(s2+s3)`. Commit writes final FP32 matrices only to nonzero destinations. The recurrent proof permits 1–256 chunks and 1–96 sequences; serving uses at most 223 chunks. Its [OpSpec](kernels/out_sm_120a/vk_gdn_wy_chunked_mma.spec.json) imposes finite input bounds, including `|W|,|K_tail|<=0.001` and `-16<=p<=0`, not guaranteed by upstream normalization or the host. The certificate is conditional on these bounds. Decode uses no WY launch.

In both prefill programs, `hc_silu_inject_prefill` computes `beta = 2·sigmoid(inject/4)` with the split-exponent sigmoid once per token and stream. Keep `beta` in FP32 in `[0,2]` until `fused_hc_add_norm_prefill` reads it, stores the updated BF16 residual and normalizes the same rounded values in registers. The 40 attention branches feed the MLP norms. The 40 MoE branches feed 38 subsequent attention norms, the PLE query norm before layer 1 and the final mixer. PLE updates the residual again before layer 1 attention. Use `hc_norm_v4` for layer 0 and layer 1 attention and the PLE key and convolution norms. Both vector norms sum eight adjacent squares per thread, changing the FP32 reduction order relative to strided prefill. See the [prefill report](kernels/WAVE10A_HC_PREFILL_REPORT.md).

For decode, fuse convolution SiLU with Q/K normalization, attention residual addition with the MLP norm, and the rank-ordered MoE merge with residual addition. `fused_hc_add_norm` consumes the attention injection before the MLP overwrites it and normalizes the stored BF16 residual. Its short exponential sigmoid and the vectorized standalone norm's reduction order may differ from the unfused FP32 computations. Check routing, state and logits on hardware; algebraic certificates do not imply bitwise parity.

## Ordered launch signatures

### Small-batch dense projections

* **`vk_decode_gemv_bf16_k256` · `vk_decode_gemv_bf16_k256.cubin` · grid `[cdiv(n, 8),m,1]` · 256 threads**
  `x:bf16[m,256], w:bf16[n,256], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k512` · `vk_decode_gemv_bf16_k512.cubin` · grid `[cdiv(n, 8),m,1]` · 256 threads**
  `x:bf16[m,512], w:bf16[n,512], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048` · `vk_decode_gemv_bf16_k2048.cubin` · grid `[cdiv(n, 4),m,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_1r` · `vk_decode_gemv_bf16_k2048_1r.cubin` · grid `[n,m,1]` · 256 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k4096` · `vk_decode_gemv_bf16_k4096.cubin` · grid `[cdiv(n, 4),m,1]` · 128 threads**
  `x:bf16[m,4096], w:bf16[n,4096], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k8192_1r` · `vk_decode_gemv_bf16_k8192_1r.cubin` · grid `[n,m,1]` · 256 threads**
  `x:bf16[m,8192], w:bf16[n,8192], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k256_single` · `vk_decode_gemv_bf16_k256_single.cubin` · grid `[cdiv(n, 8),1,1]` · 256 threads**
  `x:bf16[m,256], w:bf16[n,256], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k512_single` · `vk_decode_gemv_bf16_k512_single.cubin` · grid `[cdiv(n, 8),1,1]` · 256 threads**
  `x:bf16[m,512], w:bf16[n,512], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_single` · `vk_decode_gemv_bf16_k2048_single.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k4096_single` · `vk_decode_gemv_bf16_k4096_single.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,4096], w:bf16[n,4096], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k8192_single` · `vk_decode_gemv_bf16_k8192_single.cubin` · grid `[n,1,1]` · 256 threads**
  `x:bf16[m,8192], w:bf16[n,8192], out out:bf16[m,n], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k256_n8192_batch` · `vk_decode_gemv_bf16_k256_n8192_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,256], w:bf16[n,256], out out:bf16[8192*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k512_n2048_batch` · `vk_decode_gemv_bf16_k512_n2048_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,512], w:bf16[n,512], out out:bf16[2048*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n12352_batch` · `vk_decode_gemv_bf16_k2048_n12352_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[12352*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n1280_batch` · `vk_decode_gemv_bf16_k2048_n1280_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[1280*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n1_batch` · `vk_decode_gemv_bf16_k2048_n1_batch.cubin` · grid `[n,1,1]` · 32 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[1*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n2048_batch` · `vk_decode_gemv_bf16_k2048_n2048_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[2048*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n248320_batch` · `vk_decode_gemv_bf16_k2048_n248320_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[248320*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n8192_batch` · `vk_decode_gemv_bf16_k2048_n8192_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[8192*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k2048_n9856_batch` · `vk_decode_gemv_bf16_k2048_n9856_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,2048], w:bf16[n,2048], out out:bf16[9856*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k4096_n2048_batch` · `vk_decode_gemv_bf16_k4096_n2048_batch.cubin` · grid `[cdiv(n, 4),1,1]` · 128 threads**
  `x:bf16[m,4096], w:bf16[n,4096], out out:bf16[2048*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k8192_n256_batch` · `vk_decode_gemv_bf16_k8192_n256_batch.cubin` · grid `[n,1,1]` · 32 threads**
  `x:bf16[m,8192], w:bf16[n,8192], out out:bf16[256*m], n:u32, m:u32`
* **`vk_decode_gemv_bf16_k8192_n260_batch` · `vk_decode_gemv_bf16_k8192_n260_batch.cubin` · grid `[n,1,1]` · 32 threads**
  `x:bf16[m,8192], w:bf16[n,8192], out out:bf16[260*m], n:u32, m:u32`

### Embedding and hyper-connections

* **`vk_embed` · `vk_embed.cubin` · grid `[4*tokens,1,1]` · 256 threads**
  `ids:u32[tokens], weight:bf16[248320,2048], out h:bf16[4*tokens,2048], tokens:u32`
* **`vk_hc_norm_v4` · `vk_hc_norm_v4.cubin` · grid `[4*tokens,1,1]` · 256 threads**
  `x:bf16[tokens,4,2048], weight:bf16[4,2048], out y:bf16[tokens,4,2048], tokens:u32`
* **`vk_fused_hc_add_norm` · `vk_fused_hc_add_norm.cubin` · grid `[4*tokens,1,1]` · 256 threads**
  `io h:bf16[tokens,4,2048], y:bf16[tokens,2048], inject:bf16[tokens,4], weight:bf16[4,2048], out norm:bf16[tokens,4,2048], tokens:u32`
* **`vk_fused_hc_add_norm_prefill` · `vk_fused_hc_add_norm_prefill.cubin` · grid `[4,tokens,1]` · 256 threads**
  `io h:bf16[tokens,4,2048], y:bf16[tokens,2048], beta:f32[tokens,4], weight:bf16[4,2048], out norm:bf16[tokens,4,2048], tokens:u32`
* **`vk_hc_silu` · `vk_hc_silu.cubin` · grid `[tokens,1,1]` · 256 threads**
  `io x:bf16[tokens,256], tokens:u32`
* **`vk_hc_silu_inject` · `vk_hc_silu_inject.cubin` · grid `[tokens,1,1]` · 256 threads**
  `projected:bf16[tokens,260], out low:bf16[tokens,256], out inject:bf16[tokens,4], tokens:u32`
* **`vk_hc_silu_inject_prefill` · `vk_hc_silu_inject_prefill.cubin` · grid `[tokens,1,1]` · 256 threads**
  `projected:bf16[tokens,260], out low:bf16[tokens,256], out beta:f32[tokens,4], tokens:u32`
* **`vk_hc_mix` · `vk_hc_mix.cubin` · grid `[tokens,16,1]` · 128 threads**
  `norm:bf16[tokens,4,2048], up:bf16[tokens,4,2048], out x:bf16[tokens,2048], tokens:u32`
* **`vk_hc_mix_prefill` · `vk_hc_mix_prefill.cubin` · grid `[tokens,1,1]` · 256 threads**
  `norm:bf16[tokens,4,2048], up:bf16[tokens,4,2048], out x:bf16[tokens,2048], tokens:u32`

### Per-layer embedding

* **`vk_ple_ngram_gather` · `vk_ple_ngram_gather.cubin` · grid `[tokens,16,1]` · 32 threads**
  `table:e4m3[160003584,128], rows:u32[tokens,16], scale:bf16[1], out embedding:bf16[tokens,2048], tokens:u32`
* **`vk_ple_gate_bf16` · `vk_ple_gate_bf16.cubin` · grid `[4*tokens,1,1]` · 256 threads**
  `key:bf16[tokens,4,2048], query:bf16[tokens,4,2048], value:bf16[tokens,1,2048], out gate:bf16[4*tokens,2048], tokens:u32`
* **`vk_ple_conv_load` · `vk_ple_conv_load.cubin` · grid `[chunks,1,1]` · 512 threads**
  `history:bf16[7880 * seq_slots_m1 + 18,4096], sources:u32[chunks], out rows:bf16[chunks,4096], chunks:u32, seq_slots_m1:u32`
* **`vk_ple_conv_commit` · `vk_ple_conv_commit.cubin` · grid `[chunks,1,1]` · 512 threads**
  `rows:bf16[2 * row_cap,4096], tail:u32[chunks], destinations:u32[chunks], io history:bf16[7880 * seq_slots_m1 + 18,4096], chunks:u32, seq_slots_m1:u32, row_cap:u32`
* **`vk_ple_silu_add_bf16` · `vk_ple_silu_add_bf16.cubin` · grid `[32*tokens,1,1]` · 256 threads**
  `gate:bf16[32*tokens,256], conv:f32[32*tokens,256], io h:bf16[32*tokens,256], tokens:u32`

### Gated DeltaNet

* **`vk_gdn_conv_load` · `vk_gdn_conv_load.cubin` · grid `[chunks,1,1]` · 512 threads**
  `history:bf16[7880 * seq_slots_m1 + 6,4096], sources:u32[chunks], out rows:bf16[chunks,4096], chunks:u32, seq_slots_m1:u32`
* **`vk_gdn_conv_decode_direct` · `vk_gdn_conv_decode_direct.cubin` · grid `[tokens,16,2]` · 256 threads**
  `projected:bf16[tokens,12352], weight:bf16[8192,4], destinations:u32[tokens,3,2], positions:u32[tokens], io history:bf16[7880 * seq_slots_m1 + 6,4096], out conv:f32[tokens,8192], tokens:u32, seq_slots_m1:u32`
* **`vk_fused_gdn_silu_qk_norm` · `vk_fused_gdn_silu_qk_norm.cubin` · grid `[32,tokens,1]` · 128 threads**
  `conv:f32[tokens,64,128], active:f32[tokens,1,1], out qkv:bf16[tokens,8192], out qk:f32[tokens,32,128], tokens:u32`
* **`vk_gdn_conv_prefill` · `vk_gdn_conv_prefill.cubin` · grid `[tokens,32,1]` · 256 threads**
  `rows:bf16[row_cap,8192], weight:bf16[8192,4], taps:u32[tokens,4], out conv:f32[tokens,8192], tokens:u32, row_cap:u32`
* **`vk_gdn_conv_prefill_vec` · `vk_gdn_conv_prefill_vec.cubin` · grid `[tokens,4,1]` · 256 threads**
  `rows:bf16[row_cap,8192], weight:bf16[4096,8], taps:u32[tokens,4], out conv:f32[tokens,8192], tokens:u32, row_cap:u32`
* **`vk_gdn_conv_prefill_direct` · `vk_gdn_conv_prefill_direct.cubin` · grid `[tokens,4,1]` · 256 threads**
  `projected:bf16[tokens,12352], previous:bf16[hist_cap,8192], weight:bf16[4096,8], taps:u32[tokens,4], out conv:f32[tokens,8192], tokens:u32, hist_cap:u32`
* **`vk_gdn_conv_commit` · `vk_gdn_conv_commit.cubin` · grid `[chunks,1,1]` · 512 threads**
  `projected:bf16[tokens,12352], previous:bf16[hist_cap,8192], tail:u32[chunks], destinations:u32[chunks], io history:bf16[7880 * seq_slots_m1 + 6,4096], chunks:u32, seq_slots_m1:u32, tokens:u32, hist_cap:u32`
* **`vk_fused_gdn_silu_qk_norm_prefill` · `vk_fused_gdn_silu_qk_norm_prefill.cubin` · grid `[4,tokens,2]` · 128 threads**
  `conv:f32[tokens,64,128], active:f32[tokens,1,1], out qkv:bf16[tokens,8192], out qk:f32[tokens,4096], tokens:u32`
* **`vk_gdn_gates` · `vk_gdn_gates.cubin` · grid `[tokens,1,1]` · 32 threads**
  `projected:bf16[tokens,12352], a_log:bf16[32], dt_bias:bf16[32], out decay:f32[tokens,32], out beta:f32[tokens,32], tokens:u32`
* **`vk_gdn_matrix_load` · `vk_gdn_matrix_load.cubin` · grid `[chunks,1,1]` · 512 threads**
  `state:f32[7880 * seq_slots_m1 + 256,2048], sources:u32[chunks], out matrix:f32[chunks,2048], chunks:u32, seq_slots_m1:u32`
* **`vk_gdn_recurrent_decode_direct` · `vk_gdn_recurrent_decode_direct.cubin` · grid `[32,tokens,4]` · 32 threads**
  `qk:f32[tokens,32,128], qkv:bf16[tokens,64,128], decay:f32[tokens,32], beta:f32[tokens,32], destinations:u32[tokens,32], positions:u32[tokens], io matrix:f32[985 * seq_slots_m1 + 32,128,128], out o:f32[tokens,32,128], tokens:u32, seq_slots_m1:u32`
* **`vk_gdn_log_gates` · `vk_gdn_log_gates.cubin` · grid `[tokens,1,1]` · 32 threads**
  `projected:bf16[tokens,12352], a_log:bf16[32], dt_bias:bf16[32], out g:f32[tokens,32], out beta:f32[tokens,32], tokens:u32`
* **`vk_gdn_wy_prefix` · `vk_gdn_wy_prefix.cubin` · grid `[chunks,64,1]` · 32 threads**
  `g:f32[max_rows,32], beta:f32[max_rows,32], chunk_rows:u32[chunks,64], tril:f32[64,64], out prefix:f32[chunks,32,64], out beta_chunk:f32[chunks,32,64], sentinel:u32[1], chunks:u32, max_rows:u32`
* **`vk_gdn_wy_pack_chunk_fast` · `vk_gdn_wy_pack_chunk_fast.cubin` · grid `[chunks,16,8]` · 256 threads**
  `qk:f32[8193,32,128], qkv:bf16[8193,64,128], chunk_rows:u32[chunks,64], prefix:f32[chunks,32,64], beta_chunk:f32[chunks,32,64], out q_chunk:bf16[chunks,16,16,512], out k_chunk:bf16[chunks,16,16,512], out w_raw:bf16[chunks,32,128,64], out u_raw:bf16[chunks,32,128,64], out k_scaled_t:bf16[chunks,32,128,64], out chunk_decay:f32[chunks,32], sentinel:u32[1], chunks:u32`
* **`vk_gdn_wy_gram_mma` · `vk_gdn_wy_gram_mma.cubin` · grid `[32*chunks,2,2]` · 128 threads**
  `q_chunk:bf16[1024*chunks,128], k_chunk:bf16[1024*chunks,128], prefix:f32[32*chunks,64], beta_chunk:f32[32*chunks,64], ranks:u32[64], out a_kk:f32[32*chunks,64,64], out a_qk:bf16[32*chunks,64,64], chunks:u32`
* **`vk_gdn_wy_tril_inv2` · `vk_gdn_wy_tril_inv2.cubin` · grid `[32*chunks,1,1]` · 32 threads**
  `a_kk:f32[32*chunks,4096], indices:u32[32,1,1], out inverse:f32[32*chunks,32,4], chunks:u32`
* **`vk_gdn_wy_tril_inv4` · `vk_gdn_wy_tril_inv4.cubin` · grid `[32*chunks,2,1]` · 32 threads**
  `a_kk:f32[32*chunks,4096], indices:u32[16,2,2], diag:f32[32*chunks,1,32,4], out inverse:f32[32*chunks,2,32,4], chunks:u32`
* **`vk_gdn_wy_tril_inv8` · `vk_gdn_wy_tril_inv8.cubin` · grid `[32*chunks,4,1]` · 32 threads**
  `a_kk:f32[32*chunks,4096], indices:u32[8,4,4], diag:f32[32*chunks,2,32,4], out inverse:f32[32*chunks,4,32,4], chunks:u32`
* **`vk_gdn_wy_tril_inv16` · `vk_gdn_wy_tril_inv16.cubin` · grid `[32*chunks,8,1]` · 32 threads**
  `a_kk:f32[32*chunks,4096], indices:u32[4,8,8], diag:f32[32*chunks,4,32,4], out inverse:f32[32*chunks,8,32,4], chunks:u32`
* **`vk_gdn_wy_tril_inv32_product` · `vk_gdn_wy_tril_inv32_product.cubin` · grid `[32*chunks,16,1]` · 32 threads**
  `a_kk:f32[32*chunks,4096], indices:u32[2,16,16], diag:f32[32*chunks,8,32,4], out left_rows:f32[32*chunks,16,2,16], out right_rows:f32[32*chunks,16,2,16], out mid:f32[32*chunks,16,2,16], chunks:u32`
* **`vk_gdn_wy_tril_inv32` · `vk_gdn_wy_tril_inv32.cubin` · grid `[32*chunks,16,1]` · 32 threads**
  `mid:f32[32*chunks,16,2,16], left_rows:f32[32*chunks,16,2,16], right_rows:f32[32*chunks,16,2,16], out inverse:f32[32*chunks,16,32,4], chunks:u32`
* **`vk_gdn_wy_inverse_product` · `vk_gdn_wy_inverse_product.cubin` · grid `[32*chunks,1,1]` · 256 threads**
  `a_kk:f32[32*chunks,64,64], diag:f32[32*chunks,16,32,4], out left_rows:f32[32*chunks,1024], out right_rows:f32[32*chunks,1024], out mid:f32[32*chunks,1024], chunks:u32`
* **`vk_gdn_wy_inverse` · `vk_gdn_wy_inverse.cubin` · grid `[32*chunks,4,2]` · 256 threads**
  `mid:f32[32*chunks,32,32], left_rows:f32[32*chunks,32,32], right_rows:f32[32*chunks,32,32], out inverse:bf16[32*chunks,2,32,64], chunks:u32`
* **`vk_gdn_wy_transform_mma` · `vk_gdn_wy_transform_mma.cubin` · grid `[64*chunks,4,1]` · 128 threads**
  `inverse:bf16[2048*chunks,64], w_raw:bf16[4096*chunks,64], u_raw:bf16[4096*chunks,64], out w:bf16[2048*chunks,128], out u:bf16[2048*chunks,128], chunks:u32`
* **`vk_gdn_wy_chunked_mma` · `vk_gdn_wy_chunked_mma.cubin` · grid `[seqs,32,8]` · 128 threads**
  `u:bf16[chunks,32,64,128], w:bf16[chunks,32,64,128], q:bf16[chunks,16,64,128], a:bf16[chunks,32,64,64], kt:bf16[chunks,32,128,64], p:f32[chunks,32,64], decay:f32[chunks,32], starts:u32[seqs], counts:u32[seqs], io state:f32[seqs,32,128,128], out out:bf16[chunks,32,64,128], chunks:u32, seqs:u32`
* **`vk_gdn_wy_gather_out` · `vk_gdn_wy_gather_out.cubin` · grid `[8,tokens,1]` · 128 threads**
  `o_chunk:bf16[224,32,64,128], source_rows:u32[tokens], projected:bf16[tokens,12352], weight:bf16[128], out y:bf16[tokens,32,128], tokens:u32`
* **`vk_gdn_matrix_commit` · `vk_gdn_matrix_commit.cubin` · grid `[chunks,1,1]` · 512 threads**
  `matrix:f32[chunks,2048], destinations:u32[chunks], io state:f32[7880 * seq_slots_m1 + 256,2048], chunks:u32, seq_slots_m1:u32`
* **`vk_gdn_output_bf16` · `vk_gdn_output_bf16.cubin` · grid `[32,tokens,1]` · 128 threads**
  `o:f32[tokens,32,128], projected:bf16[tokens,12352], weight:bf16[128], out y:bf16[tokens,32,128], tokens:u32`

### Sparse attention

* **`vk_rope_trig_eval` · `vk_rope_trig_eval.cubin` · grid `[tokens,1,1]` · 32 threads**
  `angles_rad:f32[tokens,32], out trig:f32[tokens,64], tokens:u32`
* **`vk_qsa_q_rope` · `vk_qsa_q_rope.cubin` · grid `[16,tokens,1]` · 32 threads**
  `projected:bf16[tokens,9856], q_norm:bf16[256], trig:f32[tokens,64], out q:bf16[tokens,16,256], tokens:u32`
* **`vk_qsa_k_rope` · `vk_qsa_k_rope.cubin` · grid `[2,tokens,1]` · 32 threads**
  `projected:bf16[tokens,9856], k_norm:bf16[256], trig:f32[tokens,64], out k:bf16[tokens,2,256], tokens:u32`
* **`vk_qsa_iq_rope` · `vk_qsa_iq_rope.cubin` · grid `[4,tokens,1]` · 32 threads**
  `projected:bf16[tokens,9856], iq_norm:bf16[128], trig:f32[tokens,64], out iq:bf16[tokens,4,128], tokens:u32`
* **`vk_qsa_kv_scatter` · `vk_qsa_kv_scatter.cubin` · grid `[tokens,1,1]` · 64 threads**
  `k:bf16[tokens,1,512], projected:bf16[tokens,9856], rows:u32[tokens,2], io kv:bf16[660 * kv_pages_m1 + 64,512], tokens:u32, kv_pages_m1:u32`
* **`vk_qsa_index_decode` · `vk_qsa_index_decode.cubin` · grid `[tokens,1,1]` · 128 threads**
  `projected:bf16[tokens,9856], positions:u32[tokens], tail_rows:u32[tokens], io tail:f32[126080 * seq_slots_m1 + 1,128], out mean:bf16[tokens,128], tokens:u32, seq_slots_m1:u32`
* **`vk_qsa_index_prefill` · `vk_qsa_index_prefill.cubin` · grid `[groups,1,1]` · 128 threads**
  `projected:bf16[max_rows,9856], rows:u32[groups,4], sources:u32[groups], tail:f32[126080 * seq_slots_m1 + 1,128], out sums:f32[groups,128], out mean:bf16[groups,128], groups:u32, seq_slots_m1:u32, max_rows:u32`
* **`vk_qsa_index_commit` · `vk_qsa_index_commit.cubin` · grid `[seqs,1,1]` · 128 threads**
  `sums:f32[max_rows,128], last:u32[seqs], tail_rows:u32[seqs], io tail:f32[126080 * seq_slots_m1 + 1,128], seqs:u32, seq_slots_m1:u32, max_rows:u32`
* **`vk_qsa_ik_rope` · `vk_qsa_ik_rope.cubin` · grid `[tokens,1,1]` · 32 threads**
  `mean:bf16[tokens,1,128], ik_norm:bf16[128], trig:f32[tokens,64], out ik:bf16[tokens,1,128], tokens:u32`
* **`vk_qsa_ik_scatter` · `vk_qsa_ik_scatter.cubin` · grid `[groups,1,1]` · 128 threads**
  `ik:bf16[max_rows,128], completed:u32[groups], rows:u32[groups], io plane:bf16[2640 * kv_pages_m1 + 8,128], groups:u32, kv_pages_m1:u32, max_rows:u32`
* **`vk_qsa_index_score_fast` · `vk_qsa_index_score_fast.cubin` · grid `[cdiv(max_groups, 16),tokens,1]` · 128 threads**
  `iq:bf16[tokens,1,4,128], positions:u32[tokens,1], token_seq_indices:u32[tokens], i_rows:u32[seq_slots,max_groups], plane:bf16[2640 * kv_pages_m1 + 8,128], ranks:u32[max_groups], out scores:f32[tokens,max_groups], tokens:u32, max_groups:u32, kv_pages_m1:u32, seq_slots:u32`
* **`vk_qsa_topk_select` · `vk_qsa_topk_select.cubin` · grid `[tokens,1,1]` · 512 threads**
  `scores:f32[tokens,max_groups], positions:u32[tokens,1], ranks:u32[512], out groups:u32[tokens,512], tokens:u32, max_groups:u32`
* **`vk_qsa_topk_select_512` · `vk_qsa_topk_select_512.cubin` · grid `[tokens,1,1]` · 256 threads**
  `scores:f32[tokens,max_groups], positions:u32[tokens,1], ranks:u32[512], out groups:u32[tokens,512], tokens:u32, max_groups:u32`
* **`vk_qsa_topk_select_1024` · `vk_qsa_topk_select_1024.cubin` · grid `[tokens,1,1]` · 512 threads**
  `scores:f32[tokens,max_groups], positions:u32[tokens,1], ranks:u32[512], out groups:u32[tokens,512], tokens:u32, max_groups:u32`
* **`vk_qsa_topk_select_2048` · `vk_qsa_topk_select_2048.cubin` · grid `[tokens,1,1]` · 1024 threads**
  `scores:f32[tokens,max_groups], positions:u32[tokens,1], ranks:u32[512], out groups:u32[tokens,512], tokens:u32, max_groups:u32`
* **`vk_qsa_topk_select_4096` · `vk_qsa_topk_select_4096.cubin` · grid `[tokens,1,1]` · 1024 threads**
  `scores:f32[tokens,max_groups], positions:u32[tokens,1], ranks:u32[512], out groups:u32[tokens,512], tokens:u32, max_groups:u32`
* **`vk_qsa_attn_score_gather` · `vk_qsa_attn_score_gather.cubin` · grid `[tokens,1,1]` · 512 threads**
  `group_rows:u32[seq_slots,262144], token_seq_indices:u32[tokens], groups:u32[tokens,512], ranks:u32[512], counts:u32[tokens,1], tails:u32[tokens,1], out selected:u32[tokens,513], tokens:u32, seq_slots:u32`
* **`vk_qsa_attn_score_gather_512` · `vk_qsa_attn_score_gather_512.cubin` · grid `[tokens,1,1]` · 512 threads**
  `group_rows:u32[seq_slots,512], token_seq_indices:u32[tokens], groups:u32[tokens,512], ranks:u32[512], counts:u32[tokens,1], tails:u32[tokens,1], out selected:u32[tokens,513], tokens:u32, seq_slots:u32`
* **`vk_qsa_attn_score_gather_1024` · `vk_qsa_attn_score_gather_1024.cubin` · grid `[tokens,1,1]` · 512 threads**
  `group_rows:u32[seq_slots,1024], token_seq_indices:u32[tokens], groups:u32[tokens,512], ranks:u32[512], counts:u32[tokens,1], tails:u32[tokens,1], out selected:u32[tokens,513], tokens:u32, seq_slots:u32`
* **`vk_qsa_attn_score_gather_2048` · `vk_qsa_attn_score_gather_2048.cubin` · grid `[tokens,1,1]` · 512 threads**
  `group_rows:u32[seq_slots,2048], token_seq_indices:u32[tokens], groups:u32[tokens,512], ranks:u32[512], counts:u32[tokens,1], tails:u32[tokens,1], out selected:u32[tokens,513], tokens:u32, seq_slots:u32`
* **`vk_qsa_attn_score_gather_4096` · `vk_qsa_attn_score_gather_4096.cubin` · grid `[tokens,1,1]` · 512 threads**
  `group_rows:u32[seq_slots,4096], token_seq_indices:u32[tokens], groups:u32[tokens,512], ranks:u32[512], counts:u32[tokens,1], tails:u32[tokens,1], out selected:u32[tokens,513], tokens:u32, seq_slots:u32`
* **`vk_qsa_attention` · `vk_qsa_attention.cubin` · grid `[2,tokens,1]` · 128 threads**
  `q:bf16[tokens,16,1,256], k:bf16[165 * kv_pages_m1 + 8,4,2,256], v:bf16[165 * kv_pages_m1 + 8,4,2,256], selected:u32[tokens,513], kv_lens:u32[tokens], out out:f32[tokens,16,1,256], tokens:u32, kv_pages_m1:u32`
* **`vk_qsa_attention_pack` · `vk_qsa_attention_pack.cubin` · grid `[16*tokens,1,1]` · 512 threads**
  `q:bf16[tokens,1,4096], selected:u32[tokens,513], indices:u32[tokens,16,33], out queries:bf16[tokens,16,4096], out pages:u32[tokens,16,33], tokens:u32`
* **`vk_qsa_attention_split` · `vk_qsa_attention_split.cubin` · grid `[2,16*tokens,1]` · 128 threads**
  `q:bf16[16*tokens,16,1,256], k:bf16[165 * kv_pages_m1 + 8,4,2,256], v:bf16[165 * kv_pages_m1 + 8,4,2,256], selected:u32[16*tokens,33], kv_lens:u32[16*tokens], out out:f32[16*tokens,16,1,256], out lse:f32[16*tokens,16,1], tokens:u32, kv_pages_m1:u32`
* **`vk_qsa_attention_reduce_gate` · `vk_qsa_attention_reduce_gate.cubin` · grid `[16,tokens,1]` · 256 threads**
  `parts:f32[tokens,16,16,256], lse:f32[tokens,16,16,1], active:u32[tokens,16,1,1], projected:bf16[tokens,9856], out y:bf16[tokens,16,256], tokens:u32, splits:u32`
* **`vk_qsa_attention_gate_bf16` · `vk_qsa_attention_gate_bf16.cubin` · grid `[16*tokens,1,1]` · 256 threads**
  `out:f32[16*tokens,256], projected:bf16[tokens,9856], out y:bf16[16*tokens,256], tokens:u32`

### Experts and output

* **`vk_moe_route` · `vk_moe_route.cubin` · grid `[tokens,1,1]` · 128 threads**
  `projected:bf16[tokens,1280], out experts:u32[tokens,8], out weights:bf16[tokens,8], tokens:u32`
* **`vk_moe_fp8_quant_act_bf16` · `vk_moe_fp8_quant_act_bf16.cubin` · grid `[tokens,16,1]` · 32 threads**
  `x:bf16[tokens,16,128], out x_q:bf16[tokens,16,128], out x_scale:f32[tokens,16,1], tokens:u32`
* **`vk_moe_fp8_gate_up_decode` · `vk_moe_fp8_gate_up_decode.cubin` · grid `[tokens,8,32]` · 128 threads**
  `x:bf16[tokens,2048], experts:u32[tokens,8], x_scale:f32[tokens,16], gate:e4m3[256,512,2048], gate_scale:f32[256,4,16], up:e4m3[256,512,2048], up_scale:f32[256,4,16], out act:bf16[tokens,8,512], tokens:u32`
* **`vk_moe_fp8_down_decode` · `vk_moe_fp8_down_decode.cubin` · grid `[tokens,8,128]` · 128 threads**
  `act:bf16[tokens,8,512], experts:u32[tokens,8], act_scale:f32[tokens,8,4], down:e4m3[256,2048,512], down_scale:f32[256,16,4], out routed:bf16[tokens,8,2048], tokens:u32`
* **`vk_swiglu` · `vk_swiglu.cubin` · grid `[tokens,2,1]` · 256 threads**
  `projected:bf16[tokens,1280], out act:bf16[tokens,512], tokens:u32`
* **`vk_fused_moe_merge_hc_add` · `vk_fused_moe_merge_hc_add.cubin` · grid `[tokens,8,1]` · 256 threads**
  `routed:bf16[tokens,8,8,256], weights:bf16[tokens,8,1,1], shared:bf16[tokens,8,256], shared_gate:bf16[tokens,1,1], io h:bf16[32*tokens,256], inject:bf16[tokens,4], tokens:u32`
* **`vk_moe_merge` · `vk_moe_merge.cubin` · grid `[8*tokens,1,1]` · 256 threads**
  `routed:bf16[tokens,8,8,256], weights:bf16[tokens,8,1,1], shared:bf16[tokens,8,256], shared_gate:bf16[tokens,1,1], out y:bf16[8*tokens,256], tokens:u32`
* **`vk_gather_tail_masked` · `vk_gather_tail_masked.cubin` · grid `[seqs,1,1]` · 256 threads**
  `x:bf16[max_rows,2048], tail_indices:u32[seqs], out tail:bf16[seqs,2048], seqs:u32, max_rows:u32`
* **`vk_logits_argmax_parallel` · `vk_logits_argmax_parallel.cubin` · grid `[seqs,1,1]` · 512 threads**
  `raw:bf16[seqs,248320], out logits:f32[seqs,248320], out sampled:u32[seqs,1], seqs:u32`

### Grouped experts

Both paths use direct projections below 16 tokens. Otherwise, use `chunks=ceil(T/16)`, `groups=ceil(chunks/16)` and `R=M*tiles`. Bind immutable iota prefixes from `moe_ids[2304]` and `ceil_tiles[n]=ceil(n/M)` for `0<=n<=65536`.

- Grouped prefill (`T<=8192`): `M=32`, `tiles=min(8*T,248+ceil(T/4))`.
- Captured grouped decode (`T=seqs<=96`): `M=16`, `tiles=2*ceil(min(8*T,240+floor(T/2))/2)`. Use the six `_m16` entries below in place of the corresponding unsuffixed entries. Bind `tiles/2` to the unchanged `vk_moe_group_swiglu` because it consumes 32 rows at a time. The [decode report](kernels/WAVE15C_DECODE_MOE_M16_REPORT.md) derives the bound.

Pad `[T,8]` to `[chunks,128]` with expert 256. Histogram and sort consume the padded IDs. Scan sixteen chunks at a time, with virtual zeros for missing chunks. `local` has room for `16*groups` rows of 256 expert bins; sort reads just the first `chunks` rows as `prefix`. The second scan writes `bases` for 32 groups and `counts` for all 256 experts. For each real slot, add its earlier matches in the chunk, the local prefix, the base for `chunk/16`, and the expert's starting row. Only the first `8*T` destinations reach pack, decode unpack or grouped prefill merge. They must be distinct and below `R`.

Initialize the first `R` rows of packed codes and scales once per grouped program, before the first pack. Retain the same buffers across layers. Later layers use `pad_rows[e,j] = M*offsets[e] + counts[e] + j` if `counts[e] + j < M*sizes[e]`, else zero. The nonzero destinations must be distinct and below `R`; row zero is always a real route. Clear just those nonzero rows before pack. One CTA per token copies all eight routes. Both scatters bind `padded_rows=R`; the physical packed buffers and BF16 down view have capacity 73728 rows. Empty experts own zero tiles. Surplus tiles have expert ID 256 and may retain stale packed data; neither projection reads it. Both bypass the K loop and write zero outputs.

Call `vk_moe_fp8_grouped_gate_up_mma` separately for gate and up, each with its own weights, scales and BF16 output. `vk_moe_group_swiglu` rounds the SwiGLU product to BF16 before quantizing it to E4M3: four 512-wide rows form a 2048-wide quantizer row, preserving 128-column scale boundaries.

* **`vk_moe_fp8_quant_act_e4m3` · `vk_moe_fp8_quant_act_e4m3.cubin` · grid `[tokens,4,1]` · 128 threads**
  `x:bf16[tokens,16,128], out x_q:e4m3[tokens,16,128], out x_scale:f32[tokens,16,1], tokens:u32`
* **`vk_moe_pad_experts_16` · `vk_moe_pad_experts_16.cubin` · grid `[chunks,1,1]` · 128 threads**
  `experts:u32[tokens,8], out experts_pad:u32[chunks,128], tokens:u32, chunks:u32`
* **`vk_moe_group_histogram` · `vk_moe_group_histogram.cubin` · grid `[chunks,16,1]` · 128 threads**
  `experts:u32[chunks,128], expert_ids:u32[256], out hist:f32[chunks,256], chunks:u32`
* **`vk_moe_group_prefix` · `vk_moe_group_prefix.cubin` · grid `[groups,8,1]` · 32 threads**
  `hist:f32[chunks,256], out local:f32[groups,4096], out sums:f32[groups,256], chunks:u32, groups:u32`
* **`vk_moe_group_counts` · `vk_moe_group_counts.cubin` · grid `[8,1,1]` · 32 threads**
  `sums:f32[groups,256], out bases:f32[8192], out counts:u32[256], groups:u32`
* **`vk_moe_group_sizes` · `vk_moe_group_sizes.cubin` · grid `[1,1,1]` · 256 threads**
  `counts:u32[256], ceil_tiles:f32[65537], out sizes:f32[256]`
* **`vk_moe_group_offsets` · `vk_moe_group_offsets.cubin` · grid `[256,1,1]` · 256 threads**
  `sizes:f32[256], expert_ids:u32[256], counts:u32[256], row_ids:u32[32], out pad_rows:u32[256,32], out offsets:f32[256], out ends:f32[256]`
* **`vk_moe_group_sort` · `vk_moe_group_sort.cubin` · grid `[chunks,8,1]` · 128 threads**
  `experts:u32[chunks,128], prefix:f32[chunks,256], bases:f32[32,256], offsets:f32[256], slot_ids:u32[128], out destinations:u32[chunks,128], chunks:u32`
* **`vk_moe_group_tiles` · `vk_moe_group_tiles.cubin` · grid `[tiles,1,1]` · 256 threads**
  `ends:f32[256], tile_ids:u32[tiles], out tile_expert_ids:u32[tiles], tiles:u32`
* **`vk_moe_group_init` · `vk_moe_group_init.cubin` · grid `[tiles,32,1]` · 256 threads**
  `tile_ids:u32[tiles,1,1], row_ids:u32[1,32,1], column_ids:u32[1,1,2048], out sorted:e4m3[tiles,32,2048], out scales:f32[32*tiles,16], tiles:u32`
* **`vk_moe_group_clear` · `vk_moe_group_clear.cubin` · grid `[256,32,1]` · 256 threads**
  `pad_rows:u32[256,32], column_ids:u32[1,1,2048], io sorted:e4m3[padded_rows,2048], io scales:f32[padded_rows,16], padded_rows:u32`
* **`vk_moe_pack_e4m3` · `vk_moe_pack_e4m3.cubin` · grid `[tokens,1,1]` · 256 threads**
  `x:e4m3[tokens,1,2048], scale:f32[tokens,1,16], destinations:u32[tokens,8], io sorted:e4m3[padded_rows,2048], io scales:f32[padded_rows,16], tokens:u32, padded_rows:u32`
* **`vk_moe_fp8_grouped_gate_up_mma` · `vk_moe_fp8_grouped_gate_up_mma.cubin` · grid `[4,tiles,1]` · 128 threads**
  `x:e4m3[tiles*32,2048], tile_expert_ids:u32[tiles], x_scale:f32[tiles*32,16], w:e4m3[131072,2048], w_scale:f32[256,4,16], out y:bf16[tiles*32,512], tiles:u32`
* **`vk_moe_group_swiglu` · `vk_moe_group_swiglu.cubin` · grid `[8*tiles,4,1]` · 128 threads**
  `gate:bf16[8*tiles,16,128], up:bf16[8*tiles,16,128], out x_q:e4m3[8*tiles,16,128], out x_scale:f32[8*tiles,16,1], tiles:u32`
* **`vk_moe_fp8_grouped_down_mma` · `vk_moe_fp8_grouped_down_mma.cubin` · grid `[16,tiles,1]` · 128 threads**
  `x:e4m3[tiles*32,512], tile_expert_ids:u32[tiles], x_scale:f32[tiles*32,4], w:e4m3[524288,512], w_scale:f32[256,16,4], out y:bf16[tiles*32,2048], tiles:u32`
* **`vk_moe_unpack_bf16` · `vk_moe_unpack_bf16.cubin` · grid `[tokens,8,1]` · 256 threads**
  `sorted:bf16[73728,2048], destinations:u32[tokens,8], out routed:bf16[tokens,8,2048], tokens:u32`
* **`vk_moe_group_merge` · `vk_moe_group_merge.cubin` · grid `[tokens,1,1]` · 256 threads**
  `sorted:bf16[73728,2048], destinations:u32[tokens,8], weights:bf16[tokens,8], shared:bf16[tokens,2048], shared_gate:bf16[tokens,1], out y:bf16[tokens,2048], tokens:u32`

#### Decode-only 16-row entries

* **`vk_moe_group_offsets_m16` · `vk_moe_group_offsets_m16.cubin` · grid `[256,1,1]` · 256 threads**
  `sizes:f32[256], expert_ids:u32[256], counts:u32[256], row_ids:u32[16], out pad_rows:u32[256,16], out offsets:f32[256], out ends:f32[256]`
* **`vk_moe_group_sort_m16` · `vk_moe_group_sort_m16.cubin` · grid `[chunks,8,1]` · 128 threads**
  `experts:u32[chunks,128], prefix:f32[chunks,256], bases:f32[32,256], offsets:f32[256], slot_ids:u32[128], out destinations:u32[chunks,128], chunks:u32`
* **`vk_moe_group_init_m16` · `vk_moe_group_init_m16.cubin` · grid `[tiles,16,1]` · 256 threads**
  `tile_ids:u32[tiles,1,1], row_ids:u32[1,16,1], column_ids:u32[1,1,2048], out sorted:e4m3[tiles,16,2048], out scales:f32[16*tiles,16], tiles:u32`
* **`vk_moe_group_clear_m16` · `vk_moe_group_clear_m16.cubin` · grid `[256,16,1]` · 256 threads**
  `pad_rows:u32[256,16], column_ids:u32[1,1,2048], io sorted:e4m3[padded_rows,2048], io scales:f32[padded_rows,16], padded_rows:u32`
* **`vk_moe_fp8_grouped_gate_up_mma_m16` · `vk_moe_fp8_grouped_gate_up_mma_m16.cubin` · grid `[4,tiles,1]` · 128 threads**
  `x:e4m3[tiles*16,2048], tile_expert_ids:u32[tiles], x_scale:f32[tiles*16,16], w:e4m3[131072,2048], w_scale:f32[256,4,16], out y:bf16[tiles*16,512], tiles:u32`
* **`vk_moe_fp8_grouped_down_mma_m16` · `vk_moe_fp8_grouped_down_mma_m16.cubin` · grid `[16,tiles,1]` · 128 threads**
  `x:e4m3[tiles*16,512], tile_expert_ids:u32[tiles], x_scale:f32[tiles*16,4], w:e4m3[524288,512], w_scale:f32[256,16,4], out y:bf16[tiles*16,2048], tiles:u32`
