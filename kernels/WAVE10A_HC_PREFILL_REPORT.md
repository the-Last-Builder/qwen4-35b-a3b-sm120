# Prefill hyper-connections and indexed convolution on sm_120a

Both prefill programs remove **80 launches and one full four-stream residual read per branch** relative to `49962f7`. This removes 10 GiB of logical reads at 8,192 tokens and 5 GiB at 4,096. The mix kernel keeps the same arithmetic and payload but issues the next pair of loads earlier. Indexed convolution now processes eight channels per thread. These are static results, **not** measured latency gains. The supplied CUPTI numbers describe the previous graph.

## Which residual feeds which norm

| Consumer in each prefill program | Fused calls | Standalone calls |
|---|---:|---:|
| Attention → MLP | 40 | 0 |
| MoE → next attention, layers 2–39 | 38 | 0 |
| First MoE → PLE query | 1 | 0 |
| Last MoE → final mixer | 1 | 0 |
| Layer 0 attention, post-PLE layer 1 attention, PLE key and convolution | 0 | 4 |

The [graph](../src/steps.rs) leaves the MoE output in `branch` and consumes it with `hc_beta` before either is replaced. Layer 1 is special: PLE must query the updated residual, then `ple_silu_add_bf16` modifies it again. Fusing directly into layer 1 attention would bypass PLE's input dependency. The final mixer emits no new injection, but it still consumes layer 39's residual. Both decode programs already fold MoE residuals into `fused_moe_merge_hc_add`; adding them again would be wrong.

[Prefill fusion](src/hc.rs) moves `2·sigmoid(inject/4)` into the last four projected channels of `hc_silu_inject_prefill`. Four lanes compute the original split-exponent sigmoid once each, rather than recomputing a uniform coefficient in 256 lanes per stream. The `[T,4]` coefficients stay FP32, with no extra BF16 rounding or launch. `fused_hc_add_norm_prefill` uses explicit stream and token CTA axes to keep broadcast indices affine. Each lane applies the FP32 residual FMA, packs eight updated BF16 values, writes them to `h`, then unpacks the **same bits** for RMS normalization without a global reload. The normalization uses the `hc_norm_v4` reduction tree, including its warp-sum merge. Eight adjacent channels per lane replace eight strided channels, so FP32 reassociation can change BF16 results. The decode-only fused kernel retains its short exponential and strided tree. The old standalone `hc_add` and `hc_norm` remain in comparison inventories, not in the deployment graph or manifest.

## Memory traffic and feasible speedup

The RTX PRO 6000 Blackwell uses GDDR7. The following is a streaming model at **1,792 GB/s**, not DRAM counter data. Count each distinct tensor once per read or write per launch, assuming within-launch reuse of broadcast inputs and no cross-launch caching. At `T` tokens, `H = T·4·2048·2` bytes, `X = H/4`, injection `I = 8T` bytes and norm weight `W = 16,384` bytes.

| Logical traffic | 8,192 tokens | 4,096 tokens | 8,192 streaming time at peak |
|---|---:|---:|---:|
| Old: `80(2H+X+I) + 84(2H+W)` | 46.714 GB | 23.358 GB | 26.07 ms |
| New: `80(3H+X+2I+W) + 4(2H+W)` | 35.982 GB | 17.992 GB | 20.08 ms |
| Mix, both versions: `81(2H+X)` | 24.461 GB | 12.231 GB | 13.65 ms |

Fusion still reads `h` and writes **both** `h` and `norm`. It removes the second **read**, not a write. At 8K this saves 10,737,418,240 residual bytes. Replacing BF16 injection with FP32 beta costs another 5 MiB of reads in the table and 5 MiB of producer writes outside the table, for a net saving of 10,726,932,480 bytes (5.99 ms at peak). A 10–12 ms residual-plus-norm total would require substantial cache reuse or fewer materializations. The new HC streaming total is 33.73 ms at peak versus the supplied 44.90 ms baseline. The requested 22–28 ms saving does not follow from this traffic reduction.

`hc_mix_prefill` reads two full BF16 `[T,4,2048]` tensors (`norm`, `up`) and writes only `[T,2048]` (`x`). At 8K this is 301,989,888 bytes per call. The supplied 16.60 ms corresponds to **1,474 GB/s, 82.2%** of peak in this model, already above 80%. At 80% the estimated time is 17.06 ms, not 8–9 ms. At 4K the supplied 3.85 ms implies 3,177 GB/s of logical bandwidth, above DRAM peak. Cache hits and the actual measurement scope matter; do not scale a DRAM-only estimate to that run.

## Kernel changes

- **Mix:** One CTA per token, eight adjacent BF16 channels per thread. Adjacent lanes transfer contiguous 16-byte vectors. All eight split-exponent denominators are issued before `rcp.rn`; the next stream's packed inputs are fetched before the last two reciprocals. This keeps the four FMA terms in stream order, the 0.25 scale and the final BF16 rounding. The launch and OpSpec are byte-identical to the baseline. A worktree-local comparison of the straight-line PTX store dependency tree, replacing register names with the ordered defining instructions, matched across all 860 register definitions. The emitted cubin has **927 vs 985** non-NOP SASS instruction sites, counting the entire disassembly, not dynamic execution. The second stream's first load moves from offset `0xeb0` to `0xbc0`. The 39→40 register change stays in the same 40-register allocation bucket: six 256-thread CTAs, 48 warps per SM by thread and register limits, not measured occupancy.
- **[Indexed convolution](src/gdn.rs):** All 30 GDN calls and the single PLE call per prefill program share the vector entry. A lane reads four adjacent pairs of four-tap weight rows, four guarded activation vectors and four scalar row IDs, then writes two FP32 vectors. The certified `[4096,8]` weight view reshapes to `[8192,4]`; no repacking or state-layout change. The four FP32 FMAs per channel retain tap order and the existing virtual zero row. The grid shrinks from 32 to 4 CTAs per token. PLE in decode retains the original scalar entry. This is an instruction and indexing reduction, not an eightfold reduction in activation bytes. At 8K, even reading each raw row once and writing FP32 once across 31 calls amounts to about 12.48 GB before history and metadata.

## Disassembly and certification

`cuobjdump -sass` and `-res-usage`, 256 threads per CTA. Counts are static instruction sites. SMEM is the kernel's declared allocation in bytes; `cuobjdump` reports 1,056 bytes for the norms including the reserved 1,024 bytes. All entries below support `1 ≤ T ≤ 32768`, above the serving cap of 8,192.

| Entry (`vk_` omitted) | Grid X,Y | Regs | SMEM | `LDG.E.128` / `STG.E.128` | Other global loads / stores |
|---|---|---:|---:|---:|---|
| `hc_add` (old) | `4T,1` | 31 | 0 | 2 / 1 | 1 BF16 load |
| `hc_norm` (old) | `4T,1` | 27 | 32 | 0 / 0 | 16 / 8 BF16 |
| `hc_norm_v4` | `4T,1` | 27 | 32 | 2 / 1 | None |
| `fused_hc_add_norm` (decode only) | `4T,1` | 33 | 32 | 0 / 0 | 25 / 16 BF16 |
| `hc_silu_inject_prefill` | `T,1` | 16 | 0 | 0 / 0 | 2 / 1 BF16, 1 FP32 store |
| `fused_hc_add_norm_prefill` | `4,T` | 33 | 32 | 3 / 2 | 1 FP32 load |
| `hc_mix_prefill` | `T,1` | 40 | 0 | 8 / 1 | None |
| `gdn_conv_prefill` (decode PLE) | `T,32` | 30 | 0 | 0 / 0 | 4 index and 8 BF16 loads, 1 FP32 store |
| `gdn_conv_prefill_vec` | `T,4` | 40 | 0 | 8 / 2 | 4 index loads |

- Pinned VeriKernel CLI SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`.
- [Deployment manifest](out_sm_120a/manifest.json) SHA-256: `ed8107bf9a0f936b19c3ed444c545da094c3a05a4284dfe3d185285b6600aa39`.
- In `script/verify exec`, `kernels/`: `cargo build --release --locked --offline`, then `target/release/qwen4-vk-kernels build --out target/deploy --manifest-out manifest.json` and a separate `build --out target/independent --manifest-out manifest.json --verify-only`. **101/101** passed both runs, all five domains (contract, memory, sync, functional, numerics) under Z3 and CVC5. Recomputed all **505** PTX, OpSpec, launch, cubin and certificate digests and checked register counts against the actual cubins: maximum 128 registers, zero spills, zero local/stack bytes and no `.cu` files. All 97 unaffected records and their artifacts matched the prior deployment byte for byte. `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test` (54 passed) also passed.
- A worktree-local comparison of the default StepGraph before and after the change matched the serialized `decode` and `decode_grouped` programs and their op declarations exactly: 1,221 and 1,661 calls. Both prefill programs matched the expected substitutions, argument order and lane assignments. The [CPU gate](../tests/cpu_gate.rs) checks injection lifetime, PLE order, norm weight and destination at all 80 sites, per-program counts, reachability and the [ordered ABI](../KERNEL_ABI.md).

## Weightless checks

`script/dev exec`, `MAKOS_MAX_MODEL_LEN=16384`, `QWEN4_PLE_ON_HOST=0`, `MAKOS_REQUIRE_VK_CERTS=1`. `cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts` checked all 101 modules with zero errors in each configuration.

| Max tokens / active sequences / physical slots | Prefill / grouped prefill calls | Calls across four programs | Workspace bytes |
|---|---:|---:|---:|
| 8192 / 64 / 128 | 9,385 / 9,785 | 22,052 | 2,927,424,512 |
| 8192 / 96 / 160 | 9,385 / 9,785 | 22,052 | 3,156,800,512 |
| 4096 / 31 / 32 | 5,545 / 5,945 | 14,372 | 1,928,733,696 |

Compared with the [capacity baseline](WAVE9B_SCALE_BATCH_REPORT.md), workspace grows by 65,536 bytes at 8K and 32,768 bytes at 4K. These are graph workspace estimates, not live GPU memory measurements.

The package passed `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `just audit package models/wt-wave10a-hc-prefill-fusion`. In each configuration, with certificates required, `cargo test --lib` passed **12/12** and `cargo test --test cpu_gate` passed **25/25**, including zero dead graph operations and a one-to-one match with all 101 deployed modules.

No GPU or cloud instance was used. On an allocated RTX PRO 6000, compare against `49962f7` with identical 4K and 8K prompts, mixed and continued sequences, and both decode paths. Check routing, PLE and GDN state and logits before timing. Measure all HC calls **including** the coefficient producer, indexed convolution, full prefill latency and decode latency. Collect actual DRAM bytes and L2 hit rates to separate reuse from bandwidth. Neither the 8K nor the 4K latency target is established by CPU checks or disassembly.
