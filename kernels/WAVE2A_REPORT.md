# Gated DeltaNet and sparse attention · sm_120a

> **Historical report.** The linked subset was recertified with common masked output stores for GDN and per-token RoPE trig rows. The four `vk_qsa_*_rope` entries now consume `trig:f32[tokens,64]` without an `angles` argument. Use the [unified inventory and current signatures](WAVE2C_REPORT.md) for launch bindings, resources and reproduction; the table and signatures below describe the original build.

[Inventory](out_sm_120a/wave2a_manifest.json): **25 stage kernels**, all compiled by the isolated VeriKernel CLI with `solver=dual`, PASS for **contract, memory, sync, functional and numerics**, and zero spill bytes. These are **not** the monolithic reference ABIs in [KERNEL_ABI.md](../KERNEL_ABI.md). Even `vk_qsa_attention` here is a `paged` stage with an FP32 output and a separate gate. `wave1_manifest.json` is unchanged; there is no complete `manifest.json`.

## Reproduce

From the workspace root, using the existing `kernels/target/release/verikernel` (SHA-256 `90def38b716e9ba3c7304621eb534d3b20957b638ef476a2d3682544049861f9`) and the DSL with `KernelBuilder::lg2_approx_ftz_f32`:

```sh
./script/verify exec sh -ec '
  cd models/qwen4-35b-a3b-sm120/kernels
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out out_sm_120a --manifest-out wave2a_manifest.json
  "$bin" build --verify-only --manifest-out wave2a_manifest.json
  "$bin" build --out target/audit --manifest-out wave1_manifest.json
  cmp target/audit/wave1_manifest.json out_sm_120a/wave1_manifest.json
  cargo fmt --check
  cargo test --offline --locked
  cargo clippy --all-targets --offline --locked -- -D warnings
'
```

Use `--filter vk_gdn_recurrent_decode` for a single entry. Without a filter or explicit manifest the original inventory is built. `--verify-only` does not publish. Every `.ptx` is the direct `finish()` result. Each symbol below links its exact `OpSpec`; the matching `.launch.json` gives block, grid and static shared bytes, `.candidate.json` is CLI-generated (`.cand.json` is its byte-identical copy), and `.cubin.vkcert.json` is the unmodified certificate binding the launch, spec, PTX and cubin. The manifest records hashes of both cubin and certificate. The separate verification run's `duration_ms` is shown below, not GPU latency or a deterministic build input. Grid Z and block Y/Z are 1.

| Symbol / spec | Variant | Grid X, Y | Threads | Regs | Spill bytes | Verify ms |
|---|---|---|---:|---:|---:|---:|
| [`vk_gdn_conv_commit`](out_sm_120a/vk_gdn_conv_commit.spec.json) | strided | `chunks, 1` | 512 | 18 | 0 | 56 |
| [`vk_gdn_conv_decode`](out_sm_120a/vk_gdn_conv_decode.spec.json) | decode | `tokens, 32` | 256 | 21 | 0 | 38 |
| [`vk_gdn_conv_load`](out_sm_120a/vk_gdn_conv_load.spec.json) | strided | `chunks, 1` | 512 | 14 | 0 | 27 |
| [`vk_gdn_conv_prefill`](out_sm_120a/vk_gdn_conv_prefill.spec.json) | prefill | `tokens, 32` | 256 | 28 | 0 | 40 |
| [`vk_gdn_conv_silu`](out_sm_120a/vk_gdn_conv_silu.spec.json) | stage | `tokens, 32` | 256 | 16 | 0 | 25 |
| [`vk_gdn_gates`](out_sm_120a/vk_gdn_gates.spec.json) | stage | `tokens, 1` | 32 | 20 | 0 | 37 |
| [`vk_gdn_matrix_commit`](out_sm_120a/vk_gdn_matrix_commit.spec.json) | strided | `chunks, 1` | 512 | 14 | 0 | 53 |
| [`vk_gdn_matrix_load`](out_sm_120a/vk_gdn_matrix_load.spec.json) | strided | `chunks, 1` | 512 | 14 | 0 | 26 |
| [`vk_gdn_output`](out_sm_120a/vk_gdn_output.spec.json) | stage | `32, tokens` | 128 | 20 | 0 | 32 |
| [`vk_gdn_output_prefill`](out_sm_120a/vk_gdn_output_prefill.spec.json) | prefill | `32, tokens` | 128 | 19 | 0 | 47 |
| [`vk_gdn_qk_norm`](out_sm_120a/vk_gdn_qk_norm.spec.json) | stage | `32, tokens` | 128 | 18 | 0 | 30 |
| [`vk_gdn_recurrent_decode`](out_sm_120a/vk_gdn_recurrent_decode.spec.json) | decode | `32, tokens` | 128 | 40 | 0 | 362 |
| [`vk_gdn_recurrent_prefill`](out_sm_120a/vk_gdn_recurrent_prefill.spec.json) | prefill | `32, tokens` | 128 | 40 | 0 | 363 |
| [`vk_qsa_attention`](out_sm_120a/vk_qsa_attention.spec.json) | paged | `16, tokens` | 32 | 56 | 0 | 151 |
| [`vk_qsa_attention_gate`](out_sm_120a/vk_qsa_attention_gate.spec.json) | stage | `16*tokens, 1` | 256 | 14 | 0 | 25 |
| [`vk_qsa_attn_score_gather`](out_sm_120a/vk_qsa_attn_score_gather.spec.json) | paged | `tokens, 1` | 512 | 20 | 0 | 42 |
| [`vk_qsa_ik_rope`](out_sm_120a/vk_qsa_ik_rope.spec.json) | stage | `tokens, 1` | 32 | 26 | 0 | 51 |
| [`vk_qsa_ik_scatter`](out_sm_120a/vk_qsa_ik_scatter.spec.json) | paged | `groups, 1` | 128 | 16 | 0 | 38 |
| [`vk_qsa_index_commit`](out_sm_120a/vk_qsa_index_commit.spec.json) | prefill | `seqs, 1` | 128 | 14 | 0 | 47 |
| [`vk_qsa_index_decode`](out_sm_120a/vk_qsa_index_decode.spec.json) | decode | `tokens, 1` | 128 | 16 | 0 | 64 |
| [`vk_qsa_index_prefill`](out_sm_120a/vk_qsa_index_prefill.spec.json) | prefill | `groups, 1` | 128 | 28 | 0 | 53 |
| [`vk_qsa_iq_rope`](out_sm_120a/vk_qsa_iq_rope.spec.json) | stage | `4, tokens` | 32 | 30 | 0 | 49 |
| [`vk_qsa_k_rope`](out_sm_120a/vk_qsa_k_rope.spec.json) | stage | `2, tokens` | 32 | 38 | 0 | 93 |
| [`vk_qsa_kv_scatter`](out_sm_120a/vk_qsa_kv_scatter.spec.json) | paged | `tokens, 1` | 64 | 22 | 0 | 54 |
| [`vk_qsa_q_rope`](out_sm_120a/vk_qsa_q_rope.spec.json) | stage | `16, tokens` | 32 | 40 | 0 | 96 |

## Ordered launch signatures

Here `R` = read-only, `W` = write all, `RW` = in/out; arrays are device pointers to row-major storage. Bare `u32` is passed by value. Dimensions name the trailing scalars; unit axes and flattened adjacent axes require no copy. Tokens/groups/seqs are positive and at most 32768, compact conv `slots` is 2–32768, matrix `chunks` is 1–8192 and history `chunks` is 1–196608. Skip a zero-size launch. The exact fixed-capacity shapes are part of the proof, not just suggestions for workspace sizing.

```text
vk_gdn_conv_commit(R rows:bf16[131072,4096], R tail:u32[chunks], R destinations:u32[chunks], RW history:bf16[244255,4096], chunks:u32)
vk_gdn_conv_decode(R raw:bf16[tokens,8192], R weight:bf16[8192,4], R slot_ids:u32[tokens], R positions:u32[tokens], RW history:bf16[slots,3,8192], W conv:f32[tokens,8192], tokens:u32, slots:u32)
vk_gdn_conv_load(R history:bf16[244255,4096], R sources:u32[chunks], W rows:bf16[chunks,4096], chunks:u32)
vk_gdn_conv_prefill(R rows:bf16[65536,8192], R weight:bf16[8192,4], R taps:u32[tokens,4], W conv:f32[tokens,8192], tokens:u32)
vk_gdn_conv_silu(R conv:f32[tokens,8192], R active:f32[tokens,1], W qkv:bf16[tokens,8192], tokens:u32)
vk_gdn_gates(R a:bf16[tokens,32], R b:bf16[tokens,32], R a_log:bf16[32], R dt_bias:bf16[32], W decay:f32[tokens,32], W beta:f32[tokens,32], tokens:u32)
vk_gdn_matrix_commit(R matrix:f32[chunks,2048], R destinations:u32[chunks], RW state:f32[244505,2048], chunks:u32)
vk_gdn_matrix_load(R state:f32[244505,2048], R sources:u32[chunks], W matrix:f32[chunks,2048], chunks:u32)
vk_gdn_output_prefill(R o:f32[tokens,32,128], R z_table:bf16[32768,32,128], R rows:u32[tokens], R weight:bf16[128], RW y:bf16[32768,32,128], tokens:u32)
vk_gdn_output(R o:f32[tokens,32,128], R z:bf16[tokens,32,128], R weight:bf16[128], W y:bf16[tokens,32,128], tokens:u32)
vk_gdn_qk_norm(R qkv:bf16[tokens,64,128], W qk:f32[tokens,32,128], tokens:u32)
vk_gdn_recurrent_decode(R qk:f32[tokens,32,128], R qkv:bf16[tokens,64,128], R decay:f32[tokens,32], R beta:f32[tokens,32], R slot_ids:u32[tokens], R positions:u32[tokens], RW matrix:f32[32,32,128,128], W o:f32[tokens,32,128], tokens:u32)
vk_gdn_recurrent_prefill(R qk_table:f32[32768,32,128], R qkv_table:bf16[32768,64,128], R decay_table:f32[32768,32], R beta_table:f32[32768,32], R rows:u32[tokens], R slot_ids:u32[tokens], R positions:u32[tokens], RW matrix:f32[32,32,128,128], W o:f32[tokens,32,128], tokens:u32)
vk_qsa_attention_gate(R out:f32[16*tokens,256], R qg:bf16[16*tokens,512], W y:bf16[16*tokens,256], tokens:u32)
vk_qsa_attention(R q:bf16[tokens,16,1,256], R k:bf16[8109923,4,2,256], R v:bf16[8109923,4,2,256], R selected:u32[tokens,513], R kv_lens:u32[tokens], W out:f32[tokens,16,1,256], tokens:u32)
vk_qsa_attn_score_gather(R group_rows:u32[32,262144], R token_seq_indices:u32[tokens], R groups:u32[tokens,512], R ranks:u32[512], R counts:u32[tokens,1], R tails:u32[tokens,1], W selected:u32[tokens,513], tokens:u32)
vk_qsa_ik_rope(R mean:bf16[tokens,1,128], R ik_norm:bf16[128], R trig:f32[1048576,64], R angles:u32[tokens], W ik:bf16[tokens,1,128], tokens:u32)
vk_qsa_ik_scatter(R ik:bf16[32768,128], R completed:u32[groups], R rows:u32[groups], RW plane:bf16[129758648,128], groups:u32)
vk_qsa_index_commit(R sums:f32[32768,128], R last:u32[seqs], R tail_rows:u32[seqs], RW tail:f32[3907985,128], seqs:u32)
vk_qsa_index_decode(R index:bf16[tokens,5,128], R positions:u32[tokens], R tail_rows:u32[tokens], RW tail:f32[3907985,128], W mean:bf16[tokens,128], tokens:u32)
vk_qsa_index_prefill(R index:bf16[32769,5,128], R rows:u32[groups,4], R sources:u32[groups], R tail:f32[3907985,128], W sums:f32[groups,128], W mean:bf16[groups,128], groups:u32)
vk_qsa_iq_rope(R index:bf16[tokens,5,128], R iq_norm:bf16[128], R trig:f32[1048576,64], R angles:u32[tokens], W iq:bf16[tokens,4,128], tokens:u32)
vk_qsa_k_rope(R key:bf16[tokens,2,256], R k_norm:bf16[256], R trig:f32[1048576,64], R angles:u32[tokens], W k:bf16[tokens,2,256], tokens:u32)
vk_qsa_kv_scatter(R k:bf16[tokens,1,512], R v:bf16[tokens,1,512], R rows:u32[tokens,2], RW kv:bf16[32439724,512], tokens:u32)
vk_qsa_q_rope(R qg:bf16[tokens,16,512], R q_norm:bf16[256], R trig:f32[1048576,64], R angles:u32[tokens], W q:bf16[tokens,16,256], tokens:u32)
```

## Caller contracts and composition

These are algebraic proofs, not a bitwise equivalence or GPU performance result. The `value_range` and `elem_invariant` declarations are **preconditions**. Provide initialized finite inputs within each spec, including any padding, and distinct writable destinations. Nonzero compact slots are unique per step; zero is reserved. `unique_except(0)` permits multiple null updates but no other collision. Keep all mutable planes disjoint from inputs and order all producer/consumer launches on the stream. Use only unsealed, uniquely owned target coordinates. Compute byte addresses and page products wide. Fixed state views cover **32 slots including zero** and **49,152 pages**, stopping at the end of the last addressed plane, not the end of a further frame. Do not bind a smaller allocation to these views. For a different capacity, regenerate the bounds and recertify.

The caller constructs the index arrays below from checked sequence metadata. For each packed segment let `a` be its start, `L` its length, `b = seq_len - L`; row `a+i` has position `p=b+i` and sequence `s`. Omit empty segments, keep rows in chronological order within each segment and enforce `0 <= p < 1048576`. Map **all** chunks of a null slot to index 0 (not `0*stride+offset`). Suppress QSA writes for inactive segments by excluding them or using isolated padding pages as specified by the model. No kernel computes ragged prefix sums, validates arbitrary external addresses, or establishes that a caller-provided rank list is causal.

### GDN state and convolution

For layer ordinal `g=0..29`, bind history at `seq_state + 62914560 + 49152*g`, matrix at `seq_state + 2097152*g`. Both use virtual **8192-byte** chunks; `64544768 / 8192 = 7879`. The physical chunk code for slot `u>0` is `7879*u+c`. History uses `c=0..5` (two chunks per row, oldest first); matrix uses `c=0..255`. The adapters accept these bounded codes, **not** slot numbers. Provide zero source codes on reset and for invalid history lags. Loads synthesize zeros without touching the corresponding state. For writeback, destinations are real physical codes for active slots, zero for suppressed chunks. Fresh active slots must still be written.

1. `gdn_conv_load` reads the old three rows once. For decode, lay out compact slot `r` at output chunks `6*r..6*r+6`; reserve zero. `gdn_conv_decode` takes compact `slot_ids`, guards `0 < slot < slots`, ignores previous taps when `p < lag`, shifts the two newer history rows and appends **raw** QKV. Load a zero history when `p=0` so even the shifted-out-of-window rows remain zero. It returns the FP32 four-tap sum, not an activation. Use the same history storage as the `rows` view for `gdn_conv_commit` with `tail=6*r+c` in this case.
2. For parallel prefill, put raw rows at `rows[0..T]` and append three immutable rows per segment from `gdn_conv_load` at `rows[T+3*s..T+3*s+3]`; include a zero row if needed. For segment `s`, define `R(i)=a+i` for `i>=0` and `R(i)=T+3*s+3+i` for `-3<=i<0`. `taps[a+i,j]=R(i+j-3)` for `j=0..3`. `gdn_conv_prefill` runs across all tokens, reading no mutable history. After all reads, `gdn_conv_commit` consumes the same allocation viewed as half-rows. For `j=0..2`, `h=0..1`, use `tail=2*R(L-3+j)+h` and `destination=7879*u+2*j+h` for active slots. This selects the last three rows even when `L=1` or `2`. Commit exactly once per nonempty segment. The writeback reads a snapshot, never its own destination.
3. In either case `gdn_conv_silu` applies the libdevice-style range-reduced sigmoid and returns `B(active * silu(conv))`; set `active[t]=1` for real slots, `0` for nulls. No intermediate BF16 convolution rounding. The common `rows` capacity is 65536 full rows (1 GiB); `gdn_conv_commit` sees 131072 half-rows of the same capacity.

### GDN recurrence and output

- `gdn_matrix_load` builds the compact FP32 matrix once per chunk or decode batch. Map compact slot `r` to 256 consecutive output chunks starting at `256*r`; reserve slot zero. On fresh requests supply 256 zero source codes instead of reading stale state. Keep the matrix live through all steps. `gdn_matrix_commit` scatters its 256 chunks per active slot after the final step. The fully populated per-layer compact view is 64 MiB. This is extra traffic vs a direct strided update; no speedup is claimed.
- `gdn_qk_norm` views the 8192 BF16 channels as 64 heads: 16 Q, 16 K, 32 V. It emits FP32 Q/K divided by `sqrt(sum(x*x)+1e-6)`. `gdn_gates` computes `u=a+dt_bias`, `e=exp(-abs(u))`, `r=1+e`, `softplus=max(u,0)+max(log(r)-((r-1)-e)/r,0)`. The correction is zero in real arithmetic and recovers small terms lost in the FP32 addition. `decay=exp(-exp(a_log)*softplus)` and `beta=sigmoid(b)`. The log uses `lg2.approx.ftz.f32` on `[1,2]`; `a_log` is bounded by ±16. These two independent stages run across the whole packed chunk.
- For decode use `gdn_recurrent_decode` with one row per compact slot. For prefill, at depth `i` build the unique `rows` list of `a+i` for all `L>i`, and matching **step-local** `slot_ids` and `positions`. Call `gdn_recurrent_prefill` with `tokens=len(rows)` and the packed tables, then `gdn_output_prefill` with the same `rows`. The temporary `o` is in step order, the latter gathers `z` and scatters `y` in packed order. Advance in increasing depth; no two steps for one slot may overlap. The one-step certificate does not prove host scheduling or the full scan by induction.
- One 128-thread CTA owns `(t,h)`, lane/thread `j` owns column `j`. Q/K use head `h/2`; Q alone is scaled by `1/sqrt(128)`. Two eight-way unrolled coalesced passes use shared FP32 Q/K. First compute `D=d*M`, `proj[j]=sum_i K[i]*D[i,j]`, `delta[j]=beta*(V[j]-proj[j])`; then recompute D, store `M'=D+K*delta` and accumulate `o[j]=sum_i Q[i]*M'[i,j]`. `p=0` forces `d=0`; slot zero stores zero output and returns before state access. `gdn_output` and its prefill counterpart store `B(B(o*rsqrt(mean(o²)+1e-6))*weight*sigmoid(z))` with direct weight. Keep `o` FP32 up to this stage.

### QSA rotation, state and indexer

For layer ordinal `q=0..9`, `base=qsa_kv+67584*q`, `P=page_table[s,p/32]`, `r=p%32`. The page stride is 675840 bytes. Bind `kv` and read-only K at `base`, read-only V at `base+32768`, compressed I (`plane`) at `base+65536`, and FP32 `tail` at `seq_state+64536704+512*q`.

- Precompute `trig[a,j]=cos(a*10000000^(-2*j/64))`, `trig[a,32+j]=sin(...)` for `j=0..31`, with accurate argument reduction before rounding to FP32. The full table is 256 MiB (4 MiB for its first 16K rows). Pass checked `angles=p+rope_delta[s]` for Q/K/IQ and `angles=4*floor(p/4)+rope_delta[s]` for I. All indices must be in `[0,1048576)`. `qsa_{q,k,iq,ik}_rope` each normalize only their own heads by `B(x*rsqrt(mean(x²)+1e-6)*(1+w))`. Q reads half of each interleaved 512-vector; IQ reads heads 0–3. Rotate split pairs `(j,j+32)` only, rounding normalized inputs before rotation and rounding **only I's** cosine and sine to BF16. Remaining channels are the normalized BF16 values. `qsa_kv_scatter` takes `rows[t]=[660*P+r,660*P+32+r]` in 1024-byte units for rotated K and raw V.
- Decode: `tail_rows=126064*slot` (512-byte units); `qsa_index_decode` skips nulls, resets at `p%4=0`, adds the fifth index head and persists the FP32 sum. `mean=B(sum/4)` is valid for I publication **only** when `p%4=3` and active.
- Prefill: one `qsa_index_prefill` block per touched group, including incomplete groups. Give row indices of only the new tokens in chronological order, using a zero-filled extra `index[32768]` for missing entries. `sources=126064*slot` only for the first group of a continuation with `b%4!=0`, otherwise zero. All groups read the old tail without writing it. `qsa_index_commit` writes `sums[last[s]]` once per nonempty active sequence to its `tail_rows` after the gather, including a final completed group.
- Run `qsa_ik_rope` on the means (`tokens` is the number of means); incomplete rows need only safe angle indices. `qsa_ik_scatter` uses `completed` to gather **only** groups newly completed by this launch, with `rows=2640*P+r/4` in 256-byte units. There is no write for a partial group, previously sealed group or null sequence. Skip the scatter when none complete. Order all K/V/I writes before dependent reads.

### Sparse lookup and attention

- A four-token K or V group is one **4096-byte virtual page**. Set `group_rows[s,g]=165*page_table[s,g/8]+g%8` for valid logical groups; initialize unused entries with safe zeros. For each query let `n=(p+1)/4`, `counts=min(n,512)`, `tail=(p+1)%4` and `kv_lens=4*counts+tail`. Use `ranks[i]=i` for `0..511`. The input `groups` lists the selected distinct complete logical group IDs `<n`, ascending if `n<=512`, otherwise in score rank order, with zero padding. **Scoring and TopK selection are external to this inventory.** `tails` holds the virtual page for group `n` if `tail>0`, else zero (do not look up a nonexistent page). `qsa_attn_score_gather` resolves group IDs through `token_seq_indices`, inserts the incomplete group at rank `counts` and also supplies entry 512 for a full ranked prefix. Unused entries are never attended. This works for mixed dense and sparse rows without copying K/V into a dense workspace.
- `qsa_attention` reads `selected[t,j/4]` and offset `j%4` for `j<kv_lens[t]` (1–2051). One warp handles a head, eight 32-lane stripes span 256 channels, KV head is `h/8`. The list already encodes causality, so there is no second causal mask on reordered positions. The online max/denominator/numerator recurrence uses `score=dot(Q,K)*log2(e)/16`, `m'=max(m,score)`, `l'=l*2^(m-m')+2^(score-m')`, `o'=o*2^(m-m')+V*2^(score-m')`. Initial `m=-1e30` is below every allowed score, `l=o=0`. Output is FP32 `o/l`; `qsa_attention_gate` writes `B((o/l)*sigmoid(qg[...,256:512]))`. No BF16 attention intermediate.

## Rejected alternatives and limits

The following isolated DSL outputs and unmodified JSON reports are retained under `target/diagnostics/` (local, ignored by git), **not** in the inventory. From `kernels/` inside `script/verify exec`, set `stem` as below and run:

```sh
stem=target/diagnostics/gdn_conv_fused/vk_gdn_conv_decode
# or: stem=target/diagnostics/gdn_recurrent_strided/vk_gdn_recurrent_decode
target/release/verikernel verify --solver dual --require contract,memory,sync,functional,numerics \
  --ptx "$stem.ptx" --spec "$stem.spec.json" --launch "$stem.launch.json" --timeout-ms 30000 --json
```

- Fused `CausalConv1d` + SiLU: `OpaqueFunctionalExpr`, Z3 `unknown` on `QF_UFNRA` (exit 2); split at full FP32 `conv`.
- Padded `[32,126064,128]` `InOut` matrix with a 4096-row mutable prefix and identity suffix: `IncompleteOutputCoverage` for the scatter (exit 1). Do not treat the padded proof as valid; use the certified compact matrix plus verified strided load/commit.

All published entries passed the five requested domains. That does not establish that an entire model or a particular plan is ready to run. Bindings, index construction, finite input envelopes (including state on later steps), trig generation, ranking, hardware parity and throughput still require integration checks. No model graph, runtime or GPU workload was changed or run here.
