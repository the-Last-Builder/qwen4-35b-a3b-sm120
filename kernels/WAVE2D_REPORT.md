# Chunked WY Gated DeltaNet prefill · sm_120a

**C = 64, D = 128.** [Unified manifest](out_sm_120a/wave2d_manifest.json) SHA-256 `f7709b29f524cf534504f12846edd9abff243dd32b10e9a95140d7389d2d1441`. All **81** symbols passed `verikernel compile` with zero spill bytes and an independent dual-solver verification of the published inputs. All **405** domain results passed (contract, memory, sync, functional, numerics; Z3 ∧ CVC5), covering 2,734 obligations, 430 of them for the **18 new symbols**. The 26, 25, 5 and 63 records in the four earlier inventories are included unchanged. See the [prior inventory](WAVE2C_REPORT.md) for those ABIs. All new PTX is direct `verikernel-dsl` output from [gdn_wy.rs](src/gdn_wy.rs) and the [shared gate builder](src/gdn.rs).

The selected composition uses **only verified `vk_*` kernels** for these operations: no cuBLASLt dispatches, TF32, reduced-precision MMA, or per-token recurrent launches. The Gram and transform kernels each compute two contractions in one launch. The state path is split into three contractions/epilogues so both reads precede the single mutation. This is an algebraic certificate and a CPU numerical comparison, not a GPU throughput measurement or a bitwise guarantee.

## New symbols in launch order

`H = 32*chunks`. Block Y and Z are 1. Static shared memory is zero for every new kernel. `verify_ms` is a CPU `verify --solver dual` report's `duration_ms`, not device latency. The links give the precise input ranges and mathematical DAGs. Each `.launch.json`, `.ptx`, `.cubin`, `.cubin.vkcert.json`, `.candidate.json` and byte-identical `.cand.json` is alongside its spec.

| Symbol / OpSpec | Grid (X,Y,Z) | Block X | Regs | Spill bytes | verify_ms |
|---|---|---:|---:|---:|---:|
| [vk_gdn_log_gates](out_sm_120a/vk_gdn_log_gates.spec.json) | `tokens,1,1` | 32 | 20 | 0 | 34 |
| [vk_gdn_wy_prefix](out_sm_120a/vk_gdn_wy_prefix.spec.json) | `chunks,64,1` | 32 | 24 | 0 | 39 |
| [vk_gdn_wy_pack_chunk](out_sm_120a/vk_gdn_wy_pack_chunk.spec.json) | `chunks,32,64` | 128 | 27 | 0 | 98 |
| [vk_gdn_wy_gram](out_sm_120a/vk_gdn_wy_gram.spec.json) | `H,64,1` | 64 | 24 | 0 | 43 |
| [vk_gdn_wy_scale_tril](out_sm_120a/vk_gdn_wy_scale_tril.spec.json) | `H,64,1` | 64 | 21 | 0 | 63 |
| [vk_gdn_wy_tril_inv2](out_sm_120a/vk_gdn_wy_tril_inv2.spec.json) | `H,1,1` | 32 | 14 | 0 | 24 |
| [vk_gdn_wy_tril_inv4](out_sm_120a/vk_gdn_wy_tril_inv4.spec.json) | `H,2,1` | 32 | 28 | 0 | 53 |
| [vk_gdn_wy_tril_inv8](out_sm_120a/vk_gdn_wy_tril_inv8.spec.json) | `H,4,1` | 32 | 35 | 0 | 409 |
| [vk_gdn_wy_tril_inv16](out_sm_120a/vk_gdn_wy_tril_inv16.spec.json) | `H,8,1` | 32 | 40 | 0 | 1188 |
| [vk_gdn_wy_tril_inv32_product](out_sm_120a/vk_gdn_wy_tril_inv32_product.spec.json) | `H,16,1` | 32 | 28 | 0 | 184 |
| [vk_gdn_wy_tril_inv32](out_sm_120a/vk_gdn_wy_tril_inv32.spec.json) | `H,16,1` | 32 | 22 | 0 | 42 |
| [vk_gdn_wy_tril_inv64_product](out_sm_120a/vk_gdn_wy_tril_inv64_product.spec.json) | `H,32,1` | 32 | 28 | 0 | 197 |
| [vk_gdn_wy_tril_inv64](out_sm_120a/vk_gdn_wy_tril_inv64.spec.json) | `H,32,1` | 32 | 22 | 0 | 78 |
| [vk_gdn_wy_transform](out_sm_120a/vk_gdn_wy_transform.spec.json) | `H,64,1` | 128 | 22 | 0 | 97 |
| [vk_gdn_wy_vnew](out_sm_120a/vk_gdn_wy_vnew.spec.json) | `seqs,32,64` | 128 | 20 | 0 | 32 |
| [vk_gdn_wy_out](out_sm_120a/vk_gdn_wy_out.spec.json) | `seqs,32,64` | 128 | 22 | 0 | 38 |
| [vk_gdn_wy_state_update](out_sm_120a/vk_gdn_wy_state_update.spec.json) | `seqs,32,128` | 128 | 22 | 0 | 56 |
| [vk_gdn_wy_unpack_out](out_sm_120a/vk_gdn_wy_unpack_out.spec.json) | `valid,32,1` | 128 | 14 | 0 | 38 |

## Ordered launch signatures

`R`, `W`, `RW` are read-only, write-all and read/write device pointers. Bare `u32` is by value. Shapes are row-major physical views; singleton axes can be inserted or removed without a copy. Respect the full capacities on indexed views and keep buffers disjoint within each launch.

```text
vk_gdn_log_gates(R a:bf16[tokens,32], R b:bf16[tokens,32], R a_log:bf16[32], R dt_bias:bf16[32], W g:f32[tokens,32], W beta:f32[tokens,32], tokens:u32)
vk_gdn_wy_prefix(R g:f32[32769,32], R beta:f32[32769,32], R chunk_rows:u32[chunks,64], R tril:f32[64,64], W prefix:f32[chunks,32,64], W beta_chunk:f32[chunks,32,64], R sentinel:u32[1], chunks:u32)
vk_gdn_wy_pack_chunk(R qk:f32[32769,32,128], R qkv:bf16[32769,64,128], R chunk_rows:u32[chunks,64], R prefix:f32[chunks,32,64], R beta_chunk:f32[chunks,32,64], W q_chunk:f32[chunks,32,64,128], W k_chunk:f32[chunks,32,64,128], W w_raw:f32[chunks,32,64,128], W u_raw:f32[chunks,32,64,128], W q_scaled:f32[chunks,32,64,128], W k_scaled:f32[chunks,32,64,128], W chunk_decay:f32[chunks,32], R sentinel:u32[1], chunks:u32)
vk_gdn_wy_gram(R q_chunk:f32[chunks,32,64,128], R k_chunk:f32[chunks,32,64,128], W kk:f32[chunks,32,64,64], W qk:f32[chunks,32,64,64], chunks:u32)
vk_gdn_wy_scale_tril(R kk:f32[chunks,32,64,64], R qk:f32[chunks,32,64,64], R prefix:f32[chunks,32,64], R beta_chunk:f32[chunks,32,64], R ranks:u32[64], W a_kk:f32[chunks,32,64,64], W a_qk:f32[chunks,32,64,64], chunks:u32)
vk_gdn_wy_tril_inv2(R a_kk:f32[32*chunks,4096], R indices:u32[32,1,1], W inverse:f32[32*chunks,32,4], chunks:u32)
vk_gdn_wy_tril_inv4(R a_kk:f32[32*chunks,4096], R indices:u32[16,2,2], R diag:f32[32*chunks,1,32,4], W inverse:f32[32*chunks,2,32,4], chunks:u32)
vk_gdn_wy_tril_inv8(R a_kk:f32[32*chunks,4096], R indices:u32[8,4,4], R diag:f32[32*chunks,2,32,4], W inverse:f32[32*chunks,4,32,4], chunks:u32)
vk_gdn_wy_tril_inv16(R a_kk:f32[32*chunks,4096], R indices:u32[4,8,8], R diag:f32[32*chunks,4,32,4], W inverse:f32[32*chunks,8,32,4], chunks:u32)
vk_gdn_wy_tril_inv32_product(R a_kk:f32[32*chunks,4096], R indices:u32[2,16,16], R diag:f32[32*chunks,8,32,4], W left_rows:f32[32*chunks,16,2,16], W right_rows:f32[32*chunks,16,2,16], W mid:f32[32*chunks,16,2,16], chunks:u32)
vk_gdn_wy_tril_inv32(R mid:f32[32*chunks,16,2,16], R left_rows:f32[32*chunks,16,2,16], R right_rows:f32[32*chunks,16,2,16], W inverse:f32[32*chunks,16,32,4], chunks:u32)
vk_gdn_wy_tril_inv64_product(R a_kk:f32[32*chunks,4096], R indices:u32[1,32,32], R diag:f32[32*chunks,16,32,4], W left_rows:f32[32*chunks,32,1,32], W right_rows:f32[32*chunks,32,1,32], W mid:f32[32*chunks,32,1,32], chunks:u32)
vk_gdn_wy_tril_inv64(R mid:f32[32*chunks,32,1,32], R left_rows:f32[32*chunks,32,1,32], R right_rows:f32[32*chunks,32,1,32], W inverse:f32[32*chunks,32,32,4], chunks:u32)
vk_gdn_wy_transform(R inverse:f32[32*chunks,32,32,4], R w_raw:f32[chunks,32,64,128], R u_raw:f32[chunks,32,64,128], W w:f32[chunks,32,64,128], W u:f32[chunks,32,64,128], chunks:u32)
vk_gdn_wy_vnew(R w:f32[544,32,64,128], R u:f32[544,32,64,128], R chunk_ids:u32[seqs], R slot_ids:u32[seqs], R reset_mask:u32[seqs], R matrix:f32[32,32,128,128], W v_new:f32[seqs,32,64,128], seqs:u32)
vk_gdn_wy_out(R q_scaled:f32[544,32,64,128], R a_qk:f32[544,32,64,64], R v_new:f32[seqs,32,64,128], R chunk_ids:u32[seqs], R slot_ids:u32[seqs], R reset_mask:u32[seqs], R matrix:f32[32,32,128,128], W o_chunk:f32[seqs,32,64,128], seqs:u32)
vk_gdn_wy_state_update(R k_scaled:f32[544,32,64,128], R chunk_decay:f32[544,32], R v_new:f32[seqs,32,64,128], R chunk_ids:u32[seqs], R slot_ids:u32[seqs], R reset_mask:u32[seqs], RW matrix:f32[32,32,128,128], seqs:u32)
vk_gdn_wy_unpack_out(R o_chunk:f32[32,32,64,128], R source_rows:u32[valid], R rows:u32[valid], RW o:f32[32768,32,128], valid:u32)
```

## Prefill recipe

### Build the chunk tables once per packed batch

Use `1 <= tokens <= 32768`, `1 <= chunks <= 544`. Omit empty segments and skip empty launches. Split each sequence's incoming segment into **consecutive** runs of up to 64 tokens, never across sequence boundaries. `chunks = sum_s ceil(L_s/64)`; 4,096 tokens from one segment use 64 chunks, while multiple tails can require more. For chunk `c` beginning at packed row `a` with `l` valid tokens, set `chunk_rows[c,t] = a+t` for `t<l`, else `tokens`. Pass **device** `sentinel[0] = tokens`. Initialize the extra row at index `tokens` in the 32,769-row input tables with finite zeros: both gather kernels read it and select zero branchlessly. Prepare `tril[t,s] = f32(t>=s)` and `ranks[t]=t` once. These metadata values and sequence ordering are caller obligations.

Use [the existing prefill convolution and matrix adapters](WAVE2A_REPORT.md) unchanged. For each layer, load the prior history, run `vk_gdn_conv_prefill → vk_gdn_conv_silu → vk_gdn_qk_norm` over packed rows, and commit the new history once per segment. Load the compact matrix once via `vk_gdn_matrix_load` with zero source codes for fresh and null slots. Keep this view alive across all chunk depths. Slot zero is reserved, so at most 31 non-null slot IDs can participate at once. **Replace** the previous gate + recurrent prefill + per-step output path as follows.

### All chunks in parallel

1. Run `vk_gdn_log_gates` once on packed rows, independently of convolution. The stable softplus and sigmoid match `vk_gdn_gates`, except that `g = -exp(a_log) * softplus(a+dt_bias)` is stored **before** the final exponential. `vk_gdn_wy_prefix` multiplies `tril` by padded log gates in increasing time order and transposes the result and padded beta to `[chunks,32,64]`. Thus `G[t]=sum_{s<=t}g[s]`; padding leaves the prefix unchanged.
2. `vk_gdn_wy_pack_chunk` consumes the FP32 **unscaled** `vk_gdn_qk_norm` result (`qk`), widened BF16 values from `qkv`, and the prefix and beta. For value head `h`, use Q head `h/2`, K head `16+h/2`, V head `32+h`. Multiply Q by `1/sqrt(128)` **once here**. In addition to zero-padded Q and K, emit `W_raw=beta*exp(G)*K`, `U_raw=beta*V`, `Q_scaled=exp(G)*Q`, `K_scaled=exp(G[63]-G)*K`, `chunk_decay=exp(G[63])`. No separate V or per-token log-gate workspace is needed after these stages.
3. `vk_gdn_wy_gram` computes `KK=K@Kᵀ` and `QK=Q@Kᵀ` (its `qk` output is a **different buffer** from the packed norm input). `vk_gdn_wy_scale_tril` sets `A_kk[t,s]=beta[t]*exp(G[t]-G[s])*KK[t,s]` for `t>s`, and `A_qk[t,s]=exp(G[t]-G[s])*QK[t,s]` for `t>=s`, zero elsewhere. Both this stage and K scaling use `min(diff,0)` **before** exponentiation. This is the identity for valid causal differences and prevents overflow even in discarded upper-triangle lanes.
4. Run `tril_inv2 → tril_inv4 → tril_inv8 → tril_inv16 → tril_inv32_product → tril_inv32 → tril_inv64_product → tril_inv64` (all prefixed `vk_gdn_wy_`). The **six** levels use half-widths `n=1,2,4,8,16,32`, `B=32/n` independent pairs per head. At each level the immutable `indices[B,n,n]` table selects the original lower-left blocks from flattened `A_kk`:

   ```text
   indices[b,i,j] = (2*n*b+n+i)*64 + 2*n*b+j    (b<B, i,j<n)
   ```

   These six tables total 2,016 `u32` values. Bind `diag` to the preceding level's `inverse`. If `L` and `R` are the two diagonal inverses and `A` the selected block, form `mid=A@L` then `[[L,0],[-R@mid,R]]`. For `n=1` this is simply `[1,0,-A,1]`. Through width 16 the small inner products are recomputed in registers. At widths 32 and 64 the `_product` pass emits `left_rows`, `right_rows`, `mid` with layout `[H,n,B,n]` (row before block); bind those three by **name** to the following pass, whose first argument is `mid`. No data-dependent loop bound or approximate inverse is used.

   Each level stores four interleaved FP32 quadrants. For one head and block `b`, logical element `(i,j)` of the `2n × 2n` inverse is `inverse[i%n, b*n+j%n, 2*(i/n)+(j/n)]` using integer division. At width 64 this is the full logical `T=(I+A_kk)⁻¹`, **not** a conventional row-major GEMM operand. `vk_gdn_wy_transform` reads that layout directly and emits row-major `W=T@W_raw`, `U=T@U_raw`.

### Serial only across chunk depths

At depth `d`, select one chunk for each sequence that still has input. Build `chunk_ids[seqs]` in `[0,chunks)`, corresponding compact `slot_ids[seqs]` and `reset_mask[seqs]` (`1` iff absolute chunk start position is zero, **not** merely `d==0`). `1 <= seqs <= 32`. A zero slot is the inactive mask: it returns zero and does not read or write state. All other slot IDs must be distinct in `[1,31]`. With effective `M` zero on reset, execute in order:

```text
vk_gdn_wy_vnew         V_new = U[cid] - W[cid] @ M[slot]
vk_gdn_wy_out          O     = Q_scaled[cid] @ M[slot] + A_qk[cid] @ V_new
vk_gdn_wy_state_update M'    = chunk_decay[cid] * M[slot] + K_scaled[cid]ᵀ @ V_new
vk_gdn_wy_unpack_out   o[rows[k]] = O[source_rows[k]/64, :, source_rows[k]%64, :]
```

For step-local sequence `s` and valid local row `t`, append `source_rows[k]=64*s+t` and `rows[k]=chunk_rows[chunk_ids[s],t]`. Include each real packed destination exactly once, no padding or duplicates; `1 <= valid <= 2048`. The scatter can overlap the state update after `out` if dependencies and buffer lifetimes are enforced. Do not overlap successive updates to the same slot. Run `vk_gdn_output(o,z,weight,y,tokens)` once over all packed rows; use `vk_gdn_matrix_commit` once for each active slot's final state. The new path is **14 batch-wide launches plus four per nonempty depth**, excluding existing adapters, convolution, normalization and final output.

`W`, `U`, `Q_scaled`, `K_scaled`, `A_qk` and `chunk_decay` need the **544-chunk capacities** in the step signatures even when their producers write only `chunks` entries. Each capacity-sized `[544,32,64,128]` FP32 buffer is 544 MiB. The step-local `o_chunk` allocation must support 32 sequences for unpack. Bind initialized finite buffers satisfying every linked `value_range`, including matrix carry on subsequent steps. The caller, not an individual certificate, is responsible for metadata, capacity, cross-stage ranges, aliasing and launch order.

## Numerical checks

The [Rust unit test](src/gdn_wy.rs) compares the interleaved inverse and FP32 WY computation to an independent sequential update at D=128. It checks all 128 outputs per valid row, zero padded outputs and all 16,384 state entries after every chunk. Lengths **1, 7, 19, 63, 64 and 141** run both as continuations and fresh resets with nonzero initial memory. Maximum absolute errors were **1.676380634e-8** for output and **1.788139343e-7** for state, both below `1e-4`.

An additional local CPU simulator smoke test ran the published PTX of all 18 new stages on a restricted single-head grid with 51 real rows and 13 pads, checked `(I+A_kk)@T` against identity and compared outputs and final state to sequential FP32. Maximum output/state errors were `1.3969839e-8 / 5.2154064e-8` on carry and `1.4901161e-8 / 4.4703484e-8` on reset; the null-slot case preserved state and returned zeros. This is not full-grid hardware validation. No GPU workload, model graph or profile was changed or run.

## Reproduction

From the workspace root, with the supplied CLI SHA-256 `1d1cc52257130caf9c21e63aa7e73eb768e419bcafdeac8da1ba2c71453f759f`:

```sh
./script/verify exec sh -ec '
  cd models/qwen4-35b-a3b-sm120/kernels
  export VERIKERNEL=/workspace/models/qwen4-35b-a3b-sm120/kernels/target/release/verikernel
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --out out_sm_120a --manifest-out wave2d_manifest.json
  "$bin" build --out out_sm_120a --manifest-out wave2d_manifest.json --verify-only
  sha256sum out_sm_120a/wave2d_manifest.json
  cargo fmt --check
  cargo test --offline --locked
  cargo test --offline --locked chunked_wy_matches_sequential -- --nocapture
  cargo clippy --all-targets --offline --locked -- -D warnings
'
```

For the exact domain statuses and obligation counts on any published entry, run the following inside the same container from `kernels/` with `VERIKERNEL` exported as above. Timings vary across runs.

```sh
stem=out_sm_120a/vk_gdn_wy_tril_inv64
"$VERIKERNEL" verify --solver dual --require contract,memory,sync,functional,numerics \
  --ptx "$stem.ptx" --spec "$stem.spec.json" --launch "$stem.launch.json" \
  --timeout-ms 30000 --json
```
