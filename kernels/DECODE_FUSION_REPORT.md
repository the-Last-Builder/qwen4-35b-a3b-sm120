# Direct GDN state and decode fusions for `sm_120a`

[Candidate inventory](out_sm_120a/fusion_manifest.json) SHA-256: `dd621fe9ac412ad3862d89306c0822ffc498df362ac88a7743926fe736925de1`.

All seven entries passed `verikernel compile` and a separate dual verification of **contract, memory, sync, functional and numerics** (Z3 and CVC5). The final verification checked 1,285 obligations; all entries have zero spill bytes. A clean rebuild in a separate output directory reproduced every published byte. The inventory is separate from production: no StepGraph, state declaration, serving input or deployment manifest changed. The table gives CPU verification time, **not GPU latency**. Neither the 5.5 ms b1 target nor the 10 ms b16 target has been measured.

| Symbol / OpSpec | Grid | Threads | Regs | Spill B | Verify ms | Launches removed per decode step |
|---|---|---:|---:|---:|---:|---:|
| [vk_gdn_recurrent_decode_direct](out_sm_120a/vk_gdn_recurrent_decode_direct.spec.json) | `32,T,1` | 128 | 40 | 0 | 32072 | 60 |
| [vk_gdn_conv_decode_direct](out_sm_120a/vk_gdn_conv_decode_direct.spec.json) | `T,16,2` | 256 | 26 | 0 | 118 | 60 |
| [vk_fused_hc_add_norm](out_sm_120a/vk_fused_hc_add_norm.spec.json) | `4T,1,1` | 256 | 33 | 0 | 10545 | 40 in the combined plan; 79 alone |
| [vk_fused_moe_merge_hc_add](out_sm_120a/vk_fused_moe_merge_hc_add.spec.json) | `T,8,1` | 256 | 40 | 0 | 57 | 40 |
| [vk_fused_gdn_silu_qk_norm](out_sm_120a/vk_fused_gdn_silu_qk_norm.spec.json) | `32,T,1` | 128 | 20 | 0 | 1352 | 30 |
| [vk_hc_norm_v4](out_sm_120a/vk_hc_norm_v4.spec.json) | `4T,1,1` | 256 | 27 | 0 | 2101 | 0 (replacement) |
| [vk_hc_mix_v4](out_sm_120a/vk_hc_mix_v4.spec.json) | `8T,1,1` | 32 | 39 | 0 | 55 | 0 (replacement) |

**230 launches removed** if integrated together: 120 state adapters, 30 GDN activation/normalization launches, 40 attention residual/norm pairs and 40 MoE merge/residual pairs. A post-MoE `hc_add` cannot participate in both fusions. The combined plan does not depend on any three-stage fusion. `cuobjdump --dump-sass` reports 2 `LDG.E.128` and 1 `STG.E.128` sites for vector norm, 8 and 1 for vector mix. Block Y/Z are 1. Static shared storage is 1,024 B for recurrent, 16 B for GDN SiLU/QK and 32 B for each HC norm; other entries use none. No dynamic shared memory.

## State layout: keep the current declaration

```rust
let sequence = b.per_seq_state("seq_state", 64_541_824);
```

Use the existing `State::declare` and existing `qsa_kv` pool. `StepBuilder::per_seq_frame_bytes` in `makos/sdk/api/model.rs` documents **one merged physical stride across all PerSeq declarations**, with 128-byte plane and 4,096-byte frame alignment. Separate declarations of `gdn_matrix` (62,914,560 B) and `gdn_conv` (1,474,560 B) would **not** give independent slot strides. Treating them as compact across slots would address the wrong state. The correct stride here is **64,544,768 B = 7,879 × 8,192 B**, including PLE and index state. The direct kernels use the same strided views as the existing adapters, with no extra layer-ID input or copy. A physical-slot scatter with an identity suffix did not pass coverage; it is not shipped.

For zero-based GDN ordinal `g` in `0..30` (not transformer layer number), pass a pointer at the byte offset of the layer **within frame zero**. The existing `plan.rs` destination arrays already encode physical slots as 8 KiB chunk indices. Skip their initial reserved row with `buf_at`; offsets below are **bytes**, not elements. For physical slot `s` in `1..32`:

- Matrix: base `sequence + g*2_097_152`, `destinations[t,h,r] = 7879*s + 8*h + r`. One code covers rows `16*r..16*r+16` of head `h`, all 128 columns, FP32. The full indexed view ends at chunk `31*7879+256` exclusive.
- Convolution: base `sequence + 62_914_560 + g*49_152`, `destinations[t,j,b] = 7879*s + 2*j + b`. Each tap `j=0..2` (oldest first) has two BF16 half-rows of 4,096 channels. The full view ends at `31*7879+6` exclusive. The final layer ends before PLE history, not in a subsequent frame.
- A null row has **every** code zero. `unique_except(0)` applies across each entire destinations tensor. Both `InOut` state parameters have `null_slot_protected:true` and both scatters use `null_index:0`. Nonzero codes must describe full, disjoint, owned slots; bounds and uniqueness alone do not establish the host's mapping. Do not pass raw `slot_ids`, `compact_slots`, or reset-masked **source** codes. A fresh active row must still write its new state.
- The matrix reads both passes even on reset. Supply initialized, finite backing within the certified range, including the null chunk; use **zero backing for null and fresh state** for byte parity. A fresh position forces `d=0` but does not sanitize a NaN. Nonzero finite stale values may change the sign of exact zeros. Null matrix writes are suppressed per code; the first code of each head masks its readout. Convolution skips invalid reads, masks missing lags with `position < 3-j`, and shifts the masked rows before appending raw QKV. As before, apply `active=0` to suppress null activations.

For steady-state decode, the original matrix load and commit each move `T*30*2 MiB` of active payload across the 30 layers. Together that is **120 MiB at b1, 1,920 MiB at b16**, not a fixed copy of the 32-slot capacity. History adds `2*T*30*49,152` B (2.8125 / 45 MiB). These are payloads, not measured DRAM traffic: copies have both reads and writes, loads also fill the reserved row, and caches and reset masks matter. Direct recurrence still performs its two matrix reads and one matrix update.

## Ordered native ABI and splice

`T = tokens = seqs` for this decode program (`query_lens` all 1, at most 31 active slots). All arguments except the last are device pointers. The last is `tokens:u32` by value. Use row-major layouts, `Read` by default, `W` for `Write`, `RW` for ordinary `Update`, `S` for `MutState`. Preserve the complete certified state spans even though each invocation touches only selected rows. The linked specs are authoritative for dtype, access, bounds and any reshapes. For example, `[T,8,8,256]` is physically `[T,8,2048]` and `[32T,256]` is `[T,4,2048]`.

```text
vk_gdn_conv_decode_direct(raw:bf16[T,8192], weight:bf16[8192,4], destinations:u32[T,3,2], positions:u32[T], S history:bf16[244255,4096], W conv:f32[T,8192], tokens:u32)
vk_fused_gdn_silu_qk_norm(conv:f32[T,64,128], active:f32[T,1,1], W qkv:bf16[T,8192], W qk:f32[T,32,128], tokens:u32)
vk_gdn_recurrent_decode_direct(qk:f32[T,32,128], qkv:bf16[T,64,128], decay:f32[T,32], beta:f32[T,32], destinations:u32[T,32,8], positions:u32[T], S matrix:f32[244505,16,128], W o:f32[T,32,128], tokens:u32)
vk_fused_hc_add_norm(RW h:bf16[T,4,2048], y:bf16[T,2048], inject:bf16[T,4], weight:bf16[4,2048], W norm:bf16[T,4,2048], tokens:u32)
vk_fused_moe_merge_hc_add(routed:bf16[T,8,8,256], weights:bf16[T,8,1,1], shared:bf16[T,8,256], shared_gate:bf16[T,1,1], RW h:bf16[32T,256], inject:bf16[T,4], tokens:u32)
vk_hc_norm_v4(x:bf16[T,4,2048], weight:bf16[4,2048], W y:bf16[T,4,2048], tokens:u32)
vk_hc_mix_v4(norm:bf16[T,4,8,256], up:bf16[T,4,8,256], W x:bf16[8T,256], tokens:u32)
```

1. For an integration branch, include the selected records from `fusion_manifest.json` alongside the deployed inventory, not instead of it. Register `declare_ops!` entries without the `vk_` prefix using the exact parameter names, modes and launch literals above (`4*tokens`, `8*tokens`). Retain prefill/WY, PLE and reference paths. As in the `gdn_conv_load` special case in `ops.rs`, declare the canonical `slot_ids`, `seq_lens`, `query_lens` role dependencies **after** constructing the direct convolution's native argument vector. Bind them after `.dim(b.tokens)` in the graph call; they are not cubin parameters.
2. In decode only, keep the four input projections and use the following calls in `Step::gdn` in place of the three convolution launches, separate SiLU and norm, and the matrix load/recurrent/commit sequence. Leave output normalization and projection unchanged. No compact history or matrix is needed on this path. Preserve dependencies on the same stream, with no other writer to these slots.

```rust
self.program.call(ops.gdn_conv_decode_direct, |c| {
    c.buf(w.raw).buf(g.conv).buf_at(b.gdn.destinations, 24u64).buf(b.positions)
        .state_at(self.state.sequence, state::CONV + layer * state::CONV_LAYER)
        .buf(w.conv).dim(b.tokens)
        .buf(b.slots).buf(b.lengths).buf(b.queries);
});
self.rows(ops.fused_gdn_silu_qk_norm, &[w.conv, b.active, w.rows, w.qk], b.tokens);
self.rows(ops.gdn_gates, &[w.a, w.b, g.a_log, g.dt_bias, w.decay, w.beta], b.tokens);
self.program.call(ops.gdn_recurrent_decode_direct, |c| {
    c.buf(w.qk).buf(w.rows).buf(w.decay).buf(w.beta)
        .buf_at(b.matrix_destinations, 1024u64).buf(b.positions)
        .state_at(self.state.sequence, layer * state::MATRIX_LAYER)
        .buf(w.o).dim(b.tokens);
});
```

3. After each attention projection, use `fused_hc_add_norm(w.h, w.y, w.inject, layer.mlp_connection.mixer.norm, w.norm, T)` instead of `hc_add` and the first `hc_norm` of the MLP read. Resume at the down projection from `w.norm`, including SiLU, up, mix and the MLP inject projection. Do not overwrite `w.inject` before the fused call. The same BF16-rounded residual is stored and normalized, with the reference strided square-sum tree and `(1+weight)` coefficient. **This candidate uses the short `ex2.approx`/`rcp.rn` sigmoid**, not the split libdevice exponent. It is algebraically certified, not bitwise guaranteed.
4. At each MoE exit use `fused_moe_merge_hc_add(w.routed, w.weights, w.shared, w.shared_router, w.h, w.inject, T)` instead of `moe_merge` and the following `hc_add`. A single rank-ordered reduction serves all four streams, retaining BF16 casts both after the routed sum and after the gated shared contribution. Keep the next norm. Alternatively, without merge/add fusion, up to 39 more post-MoE residuals can use add/norm: include the final mixer, but never cross the intervening PLE update before layer 1.
5. Try `hc_mix_v4` at the 81 mix sites and `hc_norm_v4` at remaining standalone norms with 16-byte-aligned buffers. Vector norm changes FP32 accumulation order by assigning eight contiguous elements per thread. The GDN fusion preserves the original split-exponent SiLU and BF16 output, keeping rounded Q/K in registers and writing full QKV for V. It removes the separate **Q/K** reread, not the V read in recurrence.

## Verification and promotion gate

The generator rejects non-dual results, missing domains, mismatched hashes, resource violations and spills before publication. Tests bind generated PTX, launch, OpSpec (or fusion request), cubin and sidecar to each manifest; additional checks cover physical chunk coverage, null protection, vector memory operations and rounded intermediates. `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and all 30 tests passed in the pinned verify container.

A separate worktree-local CPU `simulate_grid` comparison used the published PTX and compact reference paths. With physical slots `[2,1,0]` and positions `[5,0,0]`, recurrence matched all 49,152 output bytes, both active 2 MiB matrices with zero-backed fresh state, and untouched null/gap bytes. Deliberately supplying nonzero finite stale data on reset produced 655 signed-zero differences and no other value differences in the fresh matrix. Convolution matched output and history for short-prefix positions 0, 1, 2 and 3, with null and intervening bytes unchanged. One deterministic token matched the unfused results byte-for-byte for residual, norm, vector norm/mix, MoE merge/add, QKV and QK. These spot checks are not a bitwise proof. Before promotion on an allocated RTX PRO 6000, check fresh and continued state, routing, logits and b1/b16 timings against the reference graph. Ensure the finite input envelopes hold across steps; a single-launch certificate does not establish that invariant.

Reproduce from the shared checkout root, using the worktree-local verifier (SHA-256 `8e746afafe607db5cf8288143038b5ba5188c79d40c395db0c0b3ca203d4d866`):

```sh
./script/verify exec bash -ec '
cd /workspace/models/wt-opt-decode-fusion/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo build --release --locked --offline
bin=target/release/qwen4-vk-kernels
$bin build --manifest-out fusion_manifest.json
$bin build --manifest-out fusion_manifest.json --verify-only
cargo fmt --check
cargo clippy --all-targets --locked --offline -- -D warnings
cargo test --locked --offline
for file in out_sm_120a/vk_hc_{norm,mix}_v4.cubin; do
    cuobjdump --dump-sass "$file" | grep -E "(LDG|STG).E.128"
done'
```
