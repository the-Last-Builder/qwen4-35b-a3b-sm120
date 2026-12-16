# BF16 up projection and mixing for long prefill on sm_120a

**Result:** `vk_fused_hc_up_mix_prefill` passed all five Z3 domains with 98 registers, zero spills and 0 mismatches in 266,240 simulated BF16 outputs. Only packed prefill batches of 4,097–8,192 tokens select it. The four original programs from `e93387a` remain intact.

**Hardware status:** The supplied Eval #25 result (27.09 → 20.26 ms for the 8K projection/mix subtotal, reported saving about 6.84 ms) was for the earlier `30a241f1` implementation without intermediate rounding. It is not a measurement of this cubin or of end-to-end latency. No GPU, checkpoint logits, KL evaluation or cloud instance was used here. Neither a latency guarantee nor the supplied T=128 KL and logits numbers can be established by these CPU checks.

## Dispatch and scope

[The planner](../src/plan.rs) selects by the validated **total packed query rows**, not context length or the longest sequence. The existing one-token-per-sequence decode rule takes precedence. The same five programs are declared at every capacity; the 4,096-token configuration rejects larger inputs before dispatch.

| Program | Selection | Graph calls | Mixer path |
|---|---|---:|---|
| `decode` / `decode_grouped` | All queries have one row | 1,221 / 1,661 | Existing projection and `hc_mix` |
| `prefill` | Other batches below 16 rows | 1,705 | Existing projection and `hc_mix_prefill` |
| `prefill_grouped` | Other batches of 16–4,096 rows | 2,105 | Existing cuBLASLt and `hc_mix_prefill` |
| `prefill_grouped_long` | 4,097–8,192 rows | 2,024 | Fused projection and mix |

A single launch-level `when` cannot describe this two-launch versus one-launch choice. The static verifier rejects overlapping ranges within an op and incomplete coverage across individually guarded ops. Instead the planner selects a separate eager grouped program. [The graph](../src/steps.rs) generates it with the same builder and replaces exactly 40 attention, 40 MLP and one final mixer pair. The [CPU gate](../tests/cpu_gate.rs) compares every other call and its arguments, checks the 81 replacement bindings and rejects any reference to `mix_up` in the long program. There are no placeholder launches. No shared core, weight layout or runtime changes were needed.

At 8,192 tokens the intermediate is 128 MiB. Removing a write and a read at 81 sites eliminates `2 × 81 × 8192 × 8192 × 2 = 21,743,271,936` logical bytes and 81 launches. This is not a measurement of HBM traffic, cache misses or arena savings. The short programs still need their original scratch.

## Kernel and proof

[The generator](src/hc/up_mix.rs) reuses the 64×64 tile from `30a241f1`. Eight warps share a 64×256 BF16 activation tile and double-buffer K=64 weight panels from the original `[8192,256]` weights. Inactive rows use zero-filled asynchronous copies and guarded norm reads and stores. The grid is `[32,ceil(tokens/64),1]`, with 256 threads per CTA.

The [OpSpec](out_sm_120a/vk_fused_hc_up_mix_prefill.spec.json) explicitly casts each FP32 contraction to BF16 **before** sigmoid. For adjacent output channels `cvt.rn.bf16x2.f32` performs two independent round-to-nearest-even casts, then two `cvt.f32.bf16` widen the operands in registers. This is the packed equivalent of separate scalar casts, not a global store/reload. The existing split-exponent sigmoid and four ordered FP32 FMAs are followed by scaling by 0.25 and the final BF16 cast. Matching the rounding boundary does not prove the GPU reduction order is identical to the selected cuBLASLt implementation.

- Default `localhost/makos-verify:13.0.2`; `verikernel-z3` SHA-256 `a354200acdedf75e23f0c257b33597c8e893b1c0ce72ab74ce16aca3d8eb0dbf`. Only Z3 was run. [Certificate](out_sm_120a/vk_fused_hc_up_mix_prefill.cubin.vkcert.json): `solver=z3`. Independent `verify --solver z3` on the deployed inputs checked 757 obligations in 74,747 ms, no failures: contract, memory, sync, functional, numerics all PASS.
- `ptxas` 13.0.88: 98 registers, 49,152 bytes static shared memory, 0 bytes stack, spill loads and spill stores. Reassembly with `-v --warn-on-spills -O3 -arch=sm_120a` byte-matched the issued cubin. `cuobjdump` reports zero local bytes, 50,176 shared bytes including overhead, and static counts of 256 `HMMA.16816`, 192 `LDSM.16.M88.4`, 40 `LDGSTS`, 32 `LDG.E`, 8 `STG.E`, 64 `MUFU.EX2`, 30 `BAR.SYNC`. No `.cu` files.
- [Manifest](out_sm_120a/manifest.json) SHA-256 `12a62446cfd446425278dba7147dda252541347e6cf433131935a49d6773930e`. All 505 bound file hashes checked. The prior 100 records and artifacts, including `vk_fused_hc_add_norm_prefill`, `vk_gdn_wy_gather_out` and `vk_qsa_attention`, are unchanged. The new cubin SHA-256 is `8d96907e1eeb432868871844faaa3de59dbd0bbec6306d2af3d92b77b57b673c`.

## Numerical and dispatch evidence

[Full-grid parity test](tests/prefill_bit_parity.rs): the simulator parses the deployed PTX and launch, directly exercising the kernel below its serving threshold. Dense, deterministic dyadic inputs make the 256-product FP32 sums exact. The scalar reference computes `BF16(0.25 × Σ sigmoid(f32(BF16(dot_fp32))) × norm)` with the standalone mixer's split exponential and ordered FMAs. A control omits only the projection cast.

| T | CTAs | BF16 outputs | Bit mismatches | Outputs changed by omitting the cast |
|---:|---:|---:|---:|---:|
| 1 | 32 | 2,048 | 0 | 72 |
| 64 | 32 | 131,072 | 0 | 4,869 |
| 65 | 64 | 133,120 | 0 | 4,946 |

A separate worktree-local diagnostic built the `e93387a` and current package sources and serialized `reference_graph()` at all three capacities. Removing just the appended module, op and program records from the new JSON yielded the original bytes. For fresh one-sequence prompts of token ID 42, serialized `(program_name, vars, buffers)` matched at T=1, 2, 128, 1,024 and 4,096. At T=4,097 and 8,192 only the name changed on the two 8K configurations; both requests were rejected on the 4K configuration. These are host inputs and graph comparisons, not logits comparisons.

## Validation

Both crates passed `cargo fmt --check` and `cargo clippy --all-targets -- -D warnings`; the generator passed 62 binary tests. `just audit package models/wt-wave16b-hc-upmix-bf16` passed. All rows below used `MAKOS_REQUIRE_VK_CERTS=1`, `MAKOS_MAX_MODEL_LEN=16384`, `QWEN4_PLE_ON_HOST=0` and the reference profile with `--check-artifacts`. Weightless CLI: 101 modules, 5 programs, 8,716 total graph calls, 0 errors in each case.

| Max tokens / sequences / slots | Library | CPU gate | CLI | Arena bytes |
|---|---:|---:|---|---:|
| 8192 / 64 / 128 | 12 passed | 27 passed | PASS | 2,809,299,968 |
| 8192 / 96 / 160 | 12 passed | 27 passed | PASS | 3,056,505,856 |
| 4096 / 31 / 32 | 12 passed | 27 passed | PASS | 1,719,608,064 |

Reproduce from the package root, with the supplied Z3-only executable installed:

```sh
export MAKOS_CARGO_CACHE=$PWD/target/cargo MAKOS_ONLINE=0
../../script/verify exec bash -ec '
  cd "$1/kernels"
  export VERIKERNEL=$PWD/target/release/verikernel-z3 CARGO_TARGET_DIR=$PWD/target
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  cargo build --release --locked --offline
  op=fused_hc_up_mix_prefill
  target/release/qwen4-vk-kernels build --out target/recheck --manifest-out check_manifest.json --filter "$op"
  p=out_sm_120a/vk_$op
  for ext in ptx spec.json launch.json cubin cubin.vkcert.json candidate.json cand.json; do
    cmp "$p.$ext" "target/recheck/vk_$op.$ext"
  done
  "$VERIKERNEL" verify --solver z3 --require contract,memory,sync,functional,numerics \
    --ptx "$p.ptx" --spec "$p.spec.json" --launch "$p.launch.json" --timeout-ms 30000 --json
  cargo test --bin qwen4-vk-kernels
  cargo test --test prefill_bit_parity fused_hc_up_mix_prefill -- --nocapture
' _ "/workspace/models/${PWD##*/}"
../../script/dev exec bash -ec '
  cd "$1"
  export CARGO_TARGET_DIR=$PWD/target MAKOS_REQUIRE_VK_CERTS=1 MAKOS_MAX_MODEL_LEN=16384 QWEN4_PLE_ON_HOST=0
  cargo fmt --check
  cargo clippy --all-targets -- -D warnings
  for config in 8192:64:128 8192:96:160 4096:31:32; do
    IFS=: read -r MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS <<< "$config"
    export MAKOS_MAX_BATCH_TOKENS MAKOS_MAX_BATCH_SEQS MAKOS_PER_SEQ_SLOTS
    cargo test --lib
    cargo test --test cpu_gate
    target/debug/makos verify --profile profiles/reference_sm120a.toml --check-artifacts
  done
' _ "/workspace/models/${PWD##*/}"
```

Next hardware check: compare this exact artifact against `e93387a` on an allocated RTX PRO 6000, including T=128 logits/KL, 1K and 4K timings, 4,097-row tails, long-prompt routing and state, and 8K mixer and whole-step timings.
