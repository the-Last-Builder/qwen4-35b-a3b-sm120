# Certified kernel inventory · sm_120a

> **Historical report.** The figures and signatures below describe the original build. Use the [deployed ABI](../KERNEL_ABI.md) for current indexed capacities, sentinel rows and launch bindings.

[Unified manifest](out_sm_120a/wave2c_manifest.json) · SHA-256 `77e02c504a5210fde03ee2de5025c6d3e7fc63db4c2fd44f067cc8e6e4a7bad3`

**63 unique symbols, zero spill bytes.** Every entry passed `verikernel compile` and an independent `verify --solver dual` on the published files. All 315 domain results (contract, memory, sync, functional, numerics) were PASS with Z3 and CVC5; the verification reports counted 2,304 obligations. Two full builds produced identical manifests. The 26, 25 and 5 entries of the three prior subsets are all included, plus seven new symbols. The 25-entry subset was refreshed for four RoPE ABIs and four GDN implementations. This inventory includes staged kernels and alternative implementations; it is not a list of mandatory launches or a claim of full-model verification. `manifest.json` is reserved for the subsequent inventory including the GDN chunk kernel, which is not present here.

The manifest gives the ordered ABI, launch dimensions, resource counts and SHA-256 digests of each cubin and its unmodified `.cubin.vkcert.json`. The latter binds the PTX, OpSpec, launch and cubin to the entry, architecture and dual solver. Domain verdicts and durations come from CLI reports, not added certificate fields. `.candidate.json` is the compiler output; `.cand.json` is byte-identical. All PTX comes directly from Rust `verikernel-dsl` `finish()`.

## Integration changes

- **[PLE lookup](src/ple.rs).** Pre-resolve `rows[t,h]` to `0..160003584` (exclusive upper bound). Each of 32 lanes loads one aligned word, widens the four E4M3 bytes in increasing address order and stores two BF16 pairs. The `128*row` product uses `mul.wide.u32`; the full table occupies 20,480,458,752 bytes. The result is `B(table[rows[t,h],j] * scale[0])` at column `128*h+j`. `B` denotes round-to-nearest-even BF16. Hash computation and row validation are caller responsibilities.
- **[MoE projections](src/moe_fp8.rs).** CTA `(t,rank,tile)` selects `e=experts[t,rank]` in `[0,255]`; lane `l` owns row `r=32*tile+l`. Every 128-column block uses eight 16-byte E4M3 loads per weight row. Each step reads two 16-byte BF16 vectors once and reuses the widened activations for both projections in gate/up. For each weight tensor, reset an FP32 partial per block, accumulate 128 products in order, then `total=fma(partial,scale[e,r/128,b],total)`. The spec exposes the 16 lanes and reduces eight vectors before multiplying by the block scale. Gate/up performs 16 blocks and writes `B(silu(B(gate_total))*B(up_total))` using the shared CUDA 13 libdevice-style sigmoid; no scratch projection buffers or separate SwiGLU are needed. Down reads the selected rank's activation, performs four blocks and writes `B(down_total)`. This is BF16 activation × E4M3 weight, not the separate dynamically quantized activation candidate. `cuobjdump -sass` found four `LDG.E.128` sites in gate/up and three in down.
- **[PLE history](src/conv_history.rs).** Bind `history` at `seq_state + 64389248` bytes. The physical view spans 32 slots, ending exactly after nine BF16 rows in slot 31. Each row consists of two 8192-byte chunks. Address chunk `h=0,1` of row `j=0..8` (oldest first) in active slot `u` with `7879*u+2*j+h`. A zero source synthesizes zeros without reading state. Use zero for missing absolute positions, reset history and null sources. Zero destinations suppress writes, not fresh active updates. Nonzero destinations must be unique. The caller must enforce valid slot and plane membership, not just the numeric index bound.
- **History composition.** Place current normalized rows at `rows[0..T]` and load nine prior rows per nonempty segment into the same immutable workspace starting at `T+9*s` for segment `s`. Require `T+9*segments <= 65536`. With segment start `a` and length `L`, let `R(i)=a+i` if `i>=0`, else `T+9*s+9+i` for `-9<=i<0`. Use `taps[a+i,j]=R(i+j-9)` to gather `windows` for `vk_ple_dilated_conv(norm,weight,history,conv,tokens)`; bind `history=windows`. The convolution reads taps 0, 3, 6 and the current norm. Keep `conv` FP32 for `vk_ple_silu_add`. Commit once per nonempty segment with `tail=2*R(L-9+j)+h`. This also works for `L<9`. Keep the snapshot immutable and order all reads before reusing storage. The optional window output needs `147456*T` bytes; use wide byte arithmetic and chunk large batches.
- **[RoPE](src/qsa.rs).** All four `vk_qsa_*_rope` entries now take `trig:f32[tokens,64]` directly; there is no `angles` index argument or static 1M-row table. Compute `angles_rad[t,j]=(p*10000000^(-2*j/64)).rem_euclid(2π)` in FP64 before converting to FP32, with `p=position+rope_delta` for Q/K/IQ or `4*floor(position/4)+rope_delta` for compressed I. Supply group-aligned rows in I launch order. `vk_rope_trig_eval` accepts `[-6.3,6.3]`, writes cosine to `j` and sine to `32+j` using PTX `cos.approx.f32`/`sin.approx.f32`. Only the I rotation rounds trig values to BF16. The certificate is algebraic, not a bit-exact FP64 trigonometric guarantee.
- **GDN null slots.** History and matrix loads, plus both single-step recurrent implementations, now initialize output registers to zero, guard state access with the nonzero index and perform a single common output store. This makes the masked value explicit to the current verifier. Their signatures and null-slot semantics are unchanged. See [state layout and recurrence](WAVE2A_REPORT.md) and [ranked selection](WAVE2B_REPORT.md) for composition details; use the updated RoPE signatures below.

## Complete launch inventory

`verify_ms` is the independent CPU verifier's `duration_ms`, not a GPU timing. Static shared memory and spills are bytes. Each symbol links to its exact input assumptions and math graph.

| Symbol / OpSpec | Variant | Grid | Block | Static shared | Regs | Spills | verify_ms |
|---|---|---|---|---:|---:|---:|---:|
| [vk_add_sigmoid_gated](out_sm_120a/vk_add_sigmoid_gated.spec.json) | stage | `[8*tokens,1,1]` | `[256,1,1]` | 0 | 14 | 0 | 27 |
| [vk_decode_gemv_bf16_k2048](out_sm_120a/vk_decode_gemv_bf16_k2048.spec.json) | decode_opt | `[n,1,1]` | `[256,1,1]` | 32 | 21 | 0 | 38 |
| [vk_decode_gemv_bf16_k256](out_sm_120a/vk_decode_gemv_bf16_k256.spec.json) | decode_opt | `[n,1,1]` | `[32,1,1]` | 0 | 19 | 0 | 34 |
| [vk_decode_gemv_bf16_k4096](out_sm_120a/vk_decode_gemv_bf16_k4096.spec.json) | decode_opt | `[n,1,1]` | `[512,1,1]` | 64 | 22 | 0 | 47 |
| [vk_decode_gemv_bf16_k512](out_sm_120a/vk_decode_gemv_bf16_k512.spec.json) | decode_opt | `[n,1,1]` | `[64,1,1]` | 8 | 21 | 0 | 34 |
| [vk_decode_gemv_bf16_k8192](out_sm_120a/vk_decode_gemv_bf16_k8192.spec.json) | decode_opt | `[n,1,1]` | `[1024,1,1]` | 128 | 38 | 0 | 64 |
| [vk_embed](out_sm_120a/vk_embed.spec.json) | reference | `[4*tokens,1,1]` | `[256,1,1]` | 0 | 16 | 0 | 26 |
| [vk_embed_lookup](out_sm_120a/vk_embed_lookup.spec.json) | stage | `[tokens,1,1]` | `[256,1,1]` | 0 | 16 | 0 | 23 |
| [vk_expand_4stream](out_sm_120a/vk_expand_4stream.spec.json) | stage | `[tokens,1,1]` | `[256,1,1]` | 0 | 12 | 0 | 33 |
| [vk_fused_gated_shared_hc_combine](out_sm_120a/vk_fused_gated_shared_hc_combine.spec.json) | fused | `[32*tokens,1,1]` | `[256,1,1]` | 0 | 17 | 0 | 100 |
| [vk_gather_tail_masked](out_sm_120a/vk_gather_tail_masked.spec.json) | indexed | `[seqs,1,1]` | `[256,1,1]` | 0 | 18 | 0 | 25 |
| [vk_gather_tail_rows](out_sm_120a/vk_gather_tail_rows.spec.json) | indexed | `[seqs,1,1]` | `[256,1,1]` | 0 | 16 | 0 | 23 |
| [vk_gdn_conv_commit](out_sm_120a/vk_gdn_conv_commit.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 18 | 0 | 54 |
| [vk_gdn_conv_decode](out_sm_120a/vk_gdn_conv_decode.spec.json) | decode | `[tokens,32,1]` | `[256,1,1]` | 0 | 21 | 0 | 38 |
| [vk_gdn_conv_load](out_sm_120a/vk_gdn_conv_load.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 18 | 0 | 25 |
| [vk_gdn_conv_prefill](out_sm_120a/vk_gdn_conv_prefill.spec.json) | prefill | `[tokens,32,1]` | `[256,1,1]` | 0 | 28 | 0 | 39 |
| [vk_gdn_conv_silu](out_sm_120a/vk_gdn_conv_silu.spec.json) | stage | `[tokens,32,1]` | `[256,1,1]` | 0 | 16 | 0 | 23 |
| [vk_gdn_gates](out_sm_120a/vk_gdn_gates.spec.json) | stage | `[tokens,1,1]` | `[32,1,1]` | 0 | 20 | 0 | 35 |
| [vk_gdn_matrix_commit](out_sm_120a/vk_gdn_matrix_commit.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 14 | 0 | 52 |
| [vk_gdn_matrix_load](out_sm_120a/vk_gdn_matrix_load.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 18 | 0 | 24 |
| [vk_gdn_output](out_sm_120a/vk_gdn_output.spec.json) | stage | `[32,tokens,1]` | `[128,1,1]` | 16 | 20 | 0 | 32 |
| [vk_gdn_output_prefill](out_sm_120a/vk_gdn_output_prefill.spec.json) | prefill | `[32,tokens,1]` | `[128,1,1]` | 16 | 19 | 0 | 45 |
| [vk_gdn_qk_norm](out_sm_120a/vk_gdn_qk_norm.spec.json) | stage | `[32,tokens,1]` | `[128,1,1]` | 16 | 18 | 0 | 30 |
| [vk_gdn_recurrent_decode](out_sm_120a/vk_gdn_recurrent_decode.spec.json) | decode | `[32,tokens,1]` | `[128,1,1]` | 1024 | 40 | 0 | 376 |
| [vk_gdn_recurrent_prefill](out_sm_120a/vk_gdn_recurrent_prefill.spec.json) | prefill | `[32,tokens,1]` | `[128,1,1]` | 1024 | 40 | 0 | 362 |
| [vk_hc_add](out_sm_120a/vk_hc_add.spec.json) | reference | `[32*tokens,1,1]` | `[256,1,1]` | 0 | 15 | 0 | 170 |
| [vk_hc_mix](out_sm_120a/vk_hc_mix.spec.json) | reference | `[8*tokens,1,1]` | `[256,1,1]` | 0 | 17 | 0 | 34 |
| [vk_hc_norm](out_sm_120a/vk_hc_norm.spec.json) | reference | `[4*tokens,1,1]` | `[256,1,1]` | 32 | 27 | 0 | 567 |
| [vk_hc_silu](out_sm_120a/vk_hc_silu.spec.json) | reference | `[tokens,1,1]` | `[256,1,1]` | 0 | 15 | 0 | 13 |
| [vk_logits_argmax](out_sm_120a/vk_logits_argmax.spec.json) | reference | `[seqs,1,1]` | `[256,1,1]` | 0 | 12 | 0 | 52 |
| [vk_logits_argmax_parallel](out_sm_120a/vk_logits_argmax_parallel.spec.json) | parallel | `[seqs,1,1]` | `[256,1,1]` | 64 | 16 | 0 | 54 |
| [vk_moe_down](out_sm_120a/vk_moe_down.spec.json) | stage | `[tokens,8,64]` | `[32,1,1]` | 0 | 34 | 0 | 170 |
| [vk_moe_fp8_quant_act_bf16](out_sm_120a/vk_moe_fp8_quant_act_bf16.spec.json) | stage | `[tokens,16,1]` | `[32,1,1]` | 0 | 23 | 0 | 43 |
| [vk_moe_fp8_reduce_topk_bf16](out_sm_120a/vk_moe_fp8_reduce_topk_bf16.spec.json) | stage | `[tokens,8,1]` | `[256,1,1]` | 0 | 40 | 0 | 55 |
| [vk_moe_gate_up](out_sm_120a/vk_moe_gate_up.spec.json) | fused | `[tokens,8,16]` | `[32,1,1]` | 0 | 34 | 0 | 1324 |
| [vk_moe_merge](out_sm_120a/vk_moe_merge.spec.json) | reference | `[8*tokens,1,1]` | `[256,1,1]` | 0 | 40 | 0 | 43 |
| [vk_moe_route](out_sm_120a/vk_moe_route.spec.json) | reference | `[tokens,1,1]` | `[256,1,1]` | 0 | 40 | 0 | 206 |
| [vk_ple_conv_commit](out_sm_120a/vk_ple_conv_commit.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 18 | 0 | 56 |
| [vk_ple_conv_load](out_sm_120a/vk_ple_conv_load.spec.json) | strided | `[chunks,1,1]` | `[512,1,1]` | 0 | 18 | 0 | 25 |
| [vk_ple_conv_window](out_sm_120a/vk_ple_conv_window.spec.json) | window | `[tokens,9,2]` | `[512,1,1]` | 0 | 18 | 0 | 25 |
| [vk_ple_dilated_conv](out_sm_120a/vk_ple_dilated_conv.spec.json) | window | `[tokens,32,1]` | `[256,1,1]` | 0 | 20 | 0 | 30 |
| [vk_ple_gate](out_sm_120a/vk_ple_gate.spec.json) | reference | `[4*tokens,1,1]` | `[256,1,1]` | 32 | 40 | 0 | 5234 |
| [vk_ple_ngram_gather](out_sm_120a/vk_ple_ngram_gather.spec.json) | indexed | `[tokens,16,1]` | `[32,1,1]` | 0 | 18 | 0 | 25 |
| [vk_ple_silu_add](out_sm_120a/vk_ple_silu_add.spec.json) | stage | `[32*tokens,1,1]` | `[256,1,1]` | 0 | 15 | 0 | 14 |
| [vk_qsa_attention](out_sm_120a/vk_qsa_attention.spec.json) | paged | `[16,tokens,1]` | `[32,1,1]` | 0 | 56 | 0 | 154 |
| [vk_qsa_attention_gate](out_sm_120a/vk_qsa_attention_gate.spec.json) | stage | `[16*tokens,1,1]` | `[256,1,1]` | 0 | 14 | 0 | 23 |
| [vk_qsa_attn_score_gather](out_sm_120a/vk_qsa_attn_score_gather.spec.json) | paged | `[tokens,1,1]` | `[512,1,1]` | 0 | 20 | 0 | 40 |
| [vk_qsa_ik_rope](out_sm_120a/vk_qsa_ik_rope.spec.json) | stage | `[tokens,1,1]` | `[32,1,1]` | 0 | 25 | 0 | 45 |
| [vk_qsa_ik_scatter](out_sm_120a/vk_qsa_ik_scatter.spec.json) | paged | `[groups,1,1]` | `[128,1,1]` | 0 | 16 | 0 | 37 |
| [vk_qsa_index_commit](out_sm_120a/vk_qsa_index_commit.spec.json) | prefill | `[seqs,1,1]` | `[128,1,1]` | 0 | 14 | 0 | 49 |
| [vk_qsa_index_decode](out_sm_120a/vk_qsa_index_decode.spec.json) | decode | `[tokens,1,1]` | `[128,1,1]` | 0 | 16 | 0 | 61 |
| [vk_qsa_index_prefill](out_sm_120a/vk_qsa_index_prefill.spec.json) | prefill | `[groups,1,1]` | `[128,1,1]` | 0 | 28 | 0 | 44 |
| [vk_qsa_index_score](out_sm_120a/vk_qsa_index_score.spec.json) | paged | `[max_groups,tokens,1]` | `[32,1,1]` | 0 | 30 | 0 | 73 |
| [vk_qsa_iq_rope](out_sm_120a/vk_qsa_iq_rope.spec.json) | stage | `[4,tokens,1]` | `[32,1,1]` | 0 | 26 | 0 | 47 |
| [vk_qsa_k_rope](out_sm_120a/vk_qsa_k_rope.spec.json) | stage | `[2,tokens,1]` | `[32,1,1]` | 0 | 38 | 0 | 92 |
| [vk_qsa_kv_scatter](out_sm_120a/vk_qsa_kv_scatter.spec.json) | paged | `[tokens,1,1]` | `[64,1,1]` | 0 | 22 | 0 | 53 |
| [vk_qsa_q_rope](out_sm_120a/vk_qsa_q_rope.spec.json) | stage | `[16,tokens,1]` | `[32,1,1]` | 0 | 38 | 0 | 93 |
| [vk_qsa_topk_select](out_sm_120a/vk_qsa_topk_select.spec.json) | ranked | `[tokens,1,1]` | `[512,1,1]` | 4096 | 16 | 0 | 54 |
| [vk_rmsnorm_1pw_2048](out_sm_120a/vk_rmsnorm_1pw_2048.spec.json) | stage | `[tokens,1,1]` | `[256,1,1]` | 32 | 26 | 0 | 372 |
| [vk_rmsnorm_1pw_256](out_sm_120a/vk_rmsnorm_1pw_256.spec.json) | stage | `[tokens,1,1]` | `[256,1,1]` | 32 | 20 | 0 | 34 |
| [vk_rmsnorm_1pw_8192](out_sm_120a/vk_rmsnorm_1pw_8192.spec.json) | stage | `[tokens,1,1]` | `[1024,1,1]` | 128 | 38 | 0 | 226 |
| [vk_rope_trig_eval](out_sm_120a/vk_rope_trig_eval.spec.json) | stage | `[tokens,1,1]` | `[32,1,1]` | 0 | 16 | 0 | 22 |
| [vk_swiglu](out_sm_120a/vk_swiglu.spec.json) | reference | `[2*tokens,1,1]` | `[256,1,1]` | 0 | 16 | 0 | 23 |

## Ordered parameter signatures

`R` = read-only, `W` = write all, `RW` = read/write. Arrays are row-major device buffers, bare scalars are passed by value. Respect the per-symbol bounds, initialized finite inputs and uniqueness requirements in the linked specs. In particular `tokens` is 1–32768, the projection and lookup BF16 inputs use `[-65536,65536]`, and expert scales use `[0,65536]`. Suppress empty launches. Respect vector alignment and use disjoint inputs and outputs unless a parameter explicitly permits mutation.

```text
vk_add_sigmoid_gated(R routed:bf16[tokens,8,256], R shared:bf16[tokens,8,256], R sg:bf16[tokens,1,1], W y:bf16[8*tokens,256], tokens:u32)
vk_decode_gemv_bf16_k2048(R x:bf16[1,2048], R w:bf16[n,2048], W out:bf16[n,1], n:u32)
vk_decode_gemv_bf16_k256(R x:bf16[1,256], R w:bf16[n,256], W out:bf16[n,1], n:u32)
vk_decode_gemv_bf16_k4096(R x:bf16[1,4096], R w:bf16[n,4096], W out:bf16[n,1], n:u32)
vk_decode_gemv_bf16_k512(R x:bf16[1,512], R w:bf16[n,512], W out:bf16[n,1], n:u32)
vk_decode_gemv_bf16_k8192(R x:bf16[1,8192], R w:bf16[n,8192], W out:bf16[n,1], n:u32)
vk_embed(R ids:u32[tokens], R weight:bf16[248320,2048], W h:bf16[4*tokens,2048], tokens:u32)
vk_embed_lookup(R ids:u32[tokens], R weight:bf16[248320,2048], W out:bf16[tokens,2048], tokens:u32)
vk_expand_4stream(R x:bf16[tokens,2048], W out:bf16[tokens,8192], tokens:u32)
vk_fused_gated_shared_hc_combine(R routed:bf16[tokens,8,256], R shared:bf16[tokens,8,256], R sg:bf16[tokens,1,1], RW h:bf16[32 * tokens,256], R inject:bf16[tokens,4], tokens:u32)
vk_gather_tail_masked(R x:bf16[32768,2048], R tail_indices:u32[seqs], W tail:bf16[seqs,2048], seqs:u32)
vk_gather_tail_rows(R x:bf16[32768,2048], R tail_indices:u32[seqs], W tail:bf16[seqs,2048], seqs:u32)
vk_gdn_conv_commit(R rows:bf16[131072,4096], R tail:u32[chunks], R destinations:u32[chunks], RW history:bf16[244255,4096], chunks:u32)
vk_gdn_conv_decode(R raw:bf16[tokens,8192], R weight:bf16[8192,4], R slot_ids:u32[tokens], R positions:u32[tokens], RW history:bf16[slots,3,8192], W conv:f32[tokens,8192], tokens:u32, slots:u32)
vk_gdn_conv_load(R history:bf16[244255,4096], R sources:u32[chunks], W rows:bf16[chunks,4096], chunks:u32)
vk_gdn_conv_prefill(R rows:bf16[65536,8192], R weight:bf16[8192,4], R taps:u32[tokens,4], W conv:f32[tokens,8192], tokens:u32)
vk_gdn_conv_silu(R conv:f32[tokens,8192], R active:f32[tokens,1], W qkv:bf16[tokens,8192], tokens:u32)
vk_gdn_gates(R a:bf16[tokens,32], R b:bf16[tokens,32], R a_log:bf16[32], R dt_bias:bf16[32], W decay:f32[tokens,32], W beta:f32[tokens,32], tokens:u32)
vk_gdn_matrix_commit(R matrix:f32[chunks,2048], R destinations:u32[chunks], RW state:f32[244505,2048], chunks:u32)
vk_gdn_matrix_load(R state:f32[244505,2048], R sources:u32[chunks], W matrix:f32[chunks,2048], chunks:u32)
vk_gdn_output(R o:f32[tokens,32,128], R z:bf16[tokens,32,128], R weight:bf16[128], W y:bf16[tokens,32,128], tokens:u32)
vk_gdn_output_prefill(R o:f32[tokens,32,128], R z_table:bf16[32768,32,128], R rows:u32[tokens], R weight:bf16[128], RW y:bf16[32768,32,128], tokens:u32)
vk_gdn_qk_norm(R qkv:bf16[tokens,64,128], W qk:f32[tokens,32,128], tokens:u32)
vk_gdn_recurrent_decode(R qk:f32[tokens,32,128], R qkv:bf16[tokens,64,128], R decay:f32[tokens,32], R beta:f32[tokens,32], R slot_ids:u32[tokens], R positions:u32[tokens], RW matrix:f32[32,32,128,128], W o:f32[tokens,32,128], tokens:u32)
vk_gdn_recurrent_prefill(R qk_table:f32[32768,32,128], R qkv_table:bf16[32768,64,128], R decay_table:f32[32768,32], R beta_table:f32[32768,32], R rows:u32[tokens], R slot_ids:u32[tokens], R positions:u32[tokens], RW matrix:f32[32,32,128,128], W o:f32[tokens,32,128], tokens:u32)
vk_hc_add(RW h:bf16[32*tokens,256], R y:bf16[8*tokens,256], R inject:bf16[tokens,4], tokens:u32)
vk_hc_mix(R norm:bf16[tokens,4,8,256], R up:bf16[tokens,4,8,256], W x:bf16[8*tokens,256], tokens:u32)
vk_hc_norm(R x:bf16[tokens,4,2048], R weight:bf16[4,2048], W y:bf16[tokens,4,2048], tokens:u32)
vk_hc_silu(RW x:bf16[tokens,256], tokens:u32)
vk_logits_argmax(R raw:bf16[seqs,248320], W logits:f32[seqs,248320], W sampled:u32[seqs,1], seqs:u32)
vk_logits_argmax_parallel(R raw:bf16[seqs,248320], W logits:f32[seqs,248320], W sampled:u32[seqs,1], seqs:u32)
vk_moe_down(R act:bf16[tokens,8,512], R experts:u32[tokens,8], R down:e4m3[256,2048,512], R down_scale:f32[256,16,4], W routed:bf16[tokens,8,2048], tokens:u32)
vk_moe_fp8_quant_act_bf16(R x:bf16[tokens,16,128], W x_q:bf16[tokens,16,128], W x_scale:f32[tokens,16,1], tokens:u32)
vk_moe_fp8_reduce_topk_bf16(R ids:u32[tokens,8], R wts:f32[tokens,8], R partial:bf16[tokens,8,2048], W out:bf16[tokens,2048], tokens:u32, exp_start:u32, exp_count:u32)
vk_moe_gate_up(R x:bf16[tokens,2048], R experts:u32[tokens,8], R gate:e4m3[256,512,2048], R gate_scale:f32[256,4,16], R up:e4m3[256,512,2048], R up_scale:f32[256,4,16], W act:bf16[tokens,8,512], tokens:u32)
vk_moe_merge(R routed:bf16[tokens,8,8,256], R weights:bf16[tokens,8,1,1], R shared:bf16[tokens,8,256], R shared_gate:bf16[tokens,1,1], W y:bf16[8*tokens,256], tokens:u32)
vk_moe_route(R scores:bf16[tokens,256], W experts:u32[tokens,8], W weights:bf16[tokens,8], tokens:u32)
vk_ple_conv_commit(R rows:bf16[131072,4096], R tail:u32[chunks], R destinations:u32[chunks], RW history:bf16[244267,4096], chunks:u32)
vk_ple_conv_load(R history:bf16[244267,4096], R sources:u32[chunks], W rows:bf16[chunks,4096], chunks:u32)
vk_ple_conv_window(R rows:bf16[65536,8192], R taps:u32[tokens,9], W windows:bf16[tokens,9,8192], tokens:u32)
vk_ple_dilated_conv(R norm:bf16[tokens,8192], R weight:bf16[8192,4], R history:bf16[tokens,9,8192], W conv:f32[tokens,8192], tokens:u32)
vk_ple_gate(R key:bf16[tokens,4,2048], R query:bf16[tokens,4,2048], R value:bf16[tokens,1,2048], W gate:bf16[4*tokens,2048], tokens:u32)
vk_ple_ngram_gather(R table:e4m3[160003584,128], R rows:u32[tokens,16], R scale:bf16[1], W embedding:bf16[tokens,2048], tokens:u32)
vk_ple_silu_add(R gate:bf16[32*tokens,256], R conv:f32[32*tokens,256], RW h:bf16[32*tokens,256], tokens:u32)
vk_qsa_attention(R q:bf16[tokens,16,1,256], R k:bf16[8109923,4,2,256], R v:bf16[8109923,4,2,256], R selected:u32[tokens,513], R kv_lens:u32[tokens], W out:f32[tokens,16,1,256], tokens:u32)
vk_qsa_attention_gate(R out:f32[16*tokens,256], R qg:bf16[16*tokens,512], W y:bf16[16*tokens,256], tokens:u32)
vk_qsa_attn_score_gather(R group_rows:u32[32,262144], R token_seq_indices:u32[tokens], R groups:u32[tokens,512], R ranks:u32[512], R counts:u32[tokens,1], R tails:u32[tokens,1], W selected:u32[tokens,513], tokens:u32)
vk_qsa_ik_rope(R mean:bf16[tokens,1,128], R ik_norm:bf16[128], R trig:f32[tokens,64], W ik:bf16[tokens,1,128], tokens:u32)
vk_qsa_ik_scatter(R ik:bf16[32768,128], R completed:u32[groups], R rows:u32[groups], RW plane:bf16[129758648,128], groups:u32)
vk_qsa_index_commit(R sums:f32[32768,128], R last:u32[seqs], R tail_rows:u32[seqs], RW tail:f32[3907985,128], seqs:u32)
vk_qsa_index_decode(R index:bf16[tokens,5,128], R positions:u32[tokens], R tail_rows:u32[tokens], RW tail:f32[3907985,128], W mean:bf16[tokens,128], tokens:u32)
vk_qsa_index_prefill(R index:bf16[32769,5,128], R rows:u32[groups,4], R sources:u32[groups], R tail:f32[3907985,128], W sums:f32[groups,128], W mean:bf16[groups,128], groups:u32)
vk_qsa_index_score(R iq:bf16[tokens,1,4,128], R positions:u32[tokens,1], R token_seq_indices:u32[tokens], R i_rows:u32[32,max_groups], R plane:bf16[129758648,128], R ranks:u32[max_groups], W scores:f32[tokens,max_groups], tokens:u32, max_groups:u32)
vk_qsa_iq_rope(R index:bf16[tokens,5,128], R iq_norm:bf16[128], R trig:f32[tokens,64], W iq:bf16[tokens,4,128], tokens:u32)
vk_qsa_k_rope(R key:bf16[tokens,2,256], R k_norm:bf16[256], R trig:f32[tokens,64], W k:bf16[tokens,2,256], tokens:u32)
vk_qsa_kv_scatter(R k:bf16[tokens,1,512], R v:bf16[tokens,1,512], R rows:u32[tokens,2], RW kv:bf16[32439724,512], tokens:u32)
vk_qsa_q_rope(R qg:bf16[tokens,16,512], R q_norm:bf16[256], R trig:f32[tokens,64], W q:bf16[tokens,16,256], tokens:u32)
vk_qsa_topk_select(R scores:f32[tokens,max_groups], R positions:u32[tokens,1], R ranks:u32[512], W groups:u32[tokens,512], tokens:u32, max_groups:u32)
vk_rmsnorm_1pw_2048(R x:bf16[tokens,1,2048], R weight:bf16[1,2048], W y:bf16[tokens,1,2048], tokens:u32)
vk_rmsnorm_1pw_256(R x:bf16[tokens,1,256], R weight:bf16[1,256], W y:bf16[tokens,1,256], tokens:u32)
vk_rmsnorm_1pw_8192(R x:bf16[tokens,1,8192], R weight:bf16[1,8192], W y:bf16[tokens,1,8192], tokens:u32)
vk_rope_trig_eval(R angles_rad:f32[tokens,32], W trig:f32[tokens,64], tokens:u32)
vk_swiglu(R gate:bf16[2*tokens,256], R up:bf16[2*tokens,256], W act:bf16[2*tokens,256], tokens:u32)
```

## Reproduction

Run from the workspace root with the supplied VeriKernel executable (SHA-256 `1d1cc52257130caf9c21e63aa7e73eb768e419bcafdeac8da1ba2c71453f759f`):

```sh
./script/verify exec sh -ec '
  cd models/qwen4-35b-a3b-sm120/kernels
  export VERIKERNEL=/workspace/models/qwen4-35b-a3b-sm120/kernels/target/release/verikernel
  sha256sum "$VERIKERNEL"
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out out_sm_120a --manifest-out wave2a_manifest.json
  "$bin" build --out out_sm_120a --manifest-out wave2c_manifest.json
  "$bin" build --out out_sm_120a --manifest-out wave2c_manifest.json --verify-only
  sha256sum out_sm_120a/wave2c_manifest.json
  cargo fmt --check
  cargo test --offline --locked
  cargo clippy --all-targets --offline --locked -- -D warnings
'
```

For a single verification, add `--filter vk_moe_gate_up` to the verify-only command. To build a subset, use a separate output directory and a distinct manifest basename ending in `manifest.json`; the unified inventories reject filtered publication. The build fails on missing or non-passing domains, non-dual verification, spills, resource-limit violations, mismatched hashes, targets or entries.

Formatting, Clippy and 17 package tests passed. Additional local CPU simulation smoke tests on unmodified PTX passed for the four-byte lookup, all three history adapters, sine/cosine placement and both projections. Projection samples covered two different expert ranks, a row-group boundary and all K blocks; these were not full-grid performance tests. No GPU was used. The proof does not establish metadata preparation, graph scheduling, cross-kernel input ranges, GPU numerical parity or throughput.
