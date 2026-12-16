# Qwen4-35B-A3B-FP8 for Makos · sm_120a

Standalone **text-only** model package for one NVIDIA RTX PRO 6000 Blackwell 96 GB. Both profiles select a VeriKernel BF16 GEMV for one projection row, cuBLASLt for multiple rows, and one VeriKernel cubin per custom entry. See [KERNEL_ABI.md](KERNEL_ABI.md) for the 99 required symbols, argument order, launch geometry, state offsets and numerical contract. No vision tower, speculative head, weight conversion, or alternative kernel backend is required.

**An offline CPU pass is not a deployment certificate.** A complete `kernels/out_sm_120a/manifest.json` plus matching artifacts is required for CLI execution, including weightless `verify`. `--help` and argument errors are handled first. The CPU test harness alone can construct a graph with zero SHA-256s when the manifest is absent. A present but incomplete or invalid manifest always fails. Set `MAKOS_REQUIRE_VK_CERTS=1` to prohibit the offline path.

The [deployment manifest](kernels/out_sm_120a/manifest.json) includes a parallel 256-to-8 router, four fixed-width bitonic group selectors and matching page gathers, full-context fallbacks, [Tensor Core GQA prefill](kernels/QSA_PREFILL_OPT_REPORT.md), [16-way split decode attention](kernels/QSA_VEC_SMEM_REPORT.md), [direct-state GDN and decode fusions](kernels/DECODE_FUSION_REPORT.md), [subgroup QSA scoring](kernels/WAVE8D_QSA_INDEX_MMA_REPORT.md), [BF16 Tensor Core WY prefill with FP32 recurrent state](kernels/WAVE8C_WY_PERSISTENT_REPORT.md), direct FP8 projections and the [15 grouped expert kernels](kernels/WAVE8B_MOE_FUSED_REPORT.md). The [hierarchical Top-512 kernels](kernels/LONGCTX_TOPK_REPORT.md) remain separate candidates, not part of the execution graph. The static weight scales cover 128×128 tiles; both the expert input and the post-SwiGLU activation use dynamic 1×128 E4M3 scaling. Intermediate rounding follows the checkpoint execution conventions, not a guarantee that another inference engine will return bit-identical logits.

## Package map

| File | Responsibility |
|---|---|
| `src/config.rs` | Check the compiled text architecture against HF `config.json`; validate independent serving limits. |
| `src/weights.rs` | Bind 62,460 language tensors directly from safetensors, including 128 numerically ordered PLE shards and expert-group sharding with world size one. |
| `src/ple.rs` | Read three I64 tensors (280 bytes), hash the n-grams on CPU and track the last two token IDs per slot. |
| `src/state.rs` | Declare both permanent VMM arenas and plane offsets. Physical strides come from the graph. |
| `src/manifest.rs`, `src/ops.rs` | Validate native certificates, digests, entry/parameter names and grids; declare the GPU operations. |
| `src/steps.rs` | Four residual streams, PLE before the second layer, 30 gated delta layers and every fourth layer QSA. Each of 40 layers routes to 8 of 256 FP8 experts with 128×128 scales plus a shared BF16 expert. The final mixer owns the final grouped RMS norm. |
| `src/plan.rs`, `src/lib.rs` | `ModelPackage`, semantic roles, packed positions, sequence metadata, page tables and dispatch. |
| `src/main.rs` | Makos CLI, `TextFrontend` as the tokenizer, runtime bundle and HTTP/SSE serving with trace support. |
| `tests/cpu_gate.rs` | Verify the graph and roles, profile resolution, `when` tiling, mixed batches, exact-boundary cache reuse, checkpoint metadata and the artifact policy. |

The graph declares 46 inputs, two outputs and two state arenas. Each program stages only its own inputs and returns one FP32 logits row and one greedy token per sequence. All four programs use the same 365 BF16 projections, including the packed shared gate, up and router weights. All calls use lane zero. Counts include inactive WY guards.

| Program | Dispatch | Active inputs | Calls at 2,048 / 4,096 token limits |
|---|---|---:|---:|
| `decode` | All queries have length one, 1–23 tokens; captured direct GDN, split QSA and direct MoE | 29 | 1,221 / 1,221 |
| `decode_grouped` | All queries have length one, 24–31 tokens; captured direct GDN, split QSA and grouped MoE | 31 | 1,621 / 1,621 |
| `prefill_grouped` | Otherwise, 16–4,096 tokens; eager WY and sentinel-padded grouped FP8 MMA | 42 | 4,065 / 5,985 |
| `prefill` | Other packed or mixed queries below 16 tokens; eager WY and direct FP8 projections | 40 | 3,705 / 5,625 |

`plan_step` checks token IDs, positions, sequence packing, slots and writable page ownership before computing PLE rows, convolution taps, matrix transfer codes or direct 64 KiB head IDs, compressed-key group and tail indices, causal attention lengths and ranks. Invalid batches return an unbound `invalid_batch` dispatch with empty inputs. Text uses zero RoPE deltas: the CPU reduces angles in FP64, then two `vk_rope_trig_eval` launches generate per-step FP32 trig tables shared across QSA layers. PLE reuses the certified four-tap convolution with dilation-three indices instead of copying nine history rows per token.

Use one package instance per ordered stream of slot updates. Position zero resets real-slot PLE history. A continuation uses matching history or `seq_custom_inputs[s]["prefix_tail_tokens_u32"]` from VeriCache (two little-endian u32 IDs, oldest first; `u32::MAX` denotes the sentinel). The legacy `ple_prev_ids` override is also accepted. Planning advances history; after a failed enqueue the caller must restore it or restart at zero. CUDA Graph padding uses slot zero, isolated KV pages and sentinel PLE IDs without advancing any slot history.

## Run the CPU gates

From the shared checkout root, using its pinned container:

```sh
./script/dev exec bash -lc 'set -e; cd models/qwen4-35b-a3b-sm120
cargo fmt --check
cargo clippy --all-targets -- -D warnings
MAKOS_REQUIRE_VK_CERTS=1 cargo test --lib
MAKOS_REQUIRE_VK_CERTS=1 cargo test --test cpu_gate'
just audit package models/qwen4-35b-a3b-sm120
```

The container mounts the host model store at `/models` read-only. The checkpoint test discovers `/models/Qwen4-35B-A3B-FP8` or `/data/nvme2/lvjf/models/Qwen4-35B-A3B-FP8` if available. Set `MAKOS_MODEL_DIR` to require a specific directory. It compares the full text key set, types, resolved shapes and byte counts against the index and all shard headers, reading only the three small PLE hash tensors as payloads. The bundled `tokenizer-compat` frontend is exercised when present.

To rebuild the complete deployment inventory using the pinned VeriKernel CLI, verify it independently, then check all sidecars and the deployment graph:

```sh
./script/verify exec bash -ec '
cd /workspace/models/qwen4-35b-a3b-sm120/kernels
export VERIKERNEL=$PWD/target/release/verikernel CARGO_TARGET_DIR=$PWD/target
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out out_sm_120a --manifest-out manifest.json
$bin build --out out_sm_120a --manifest-out manifest.json --verify-only
cargo test --offline --locked'
./script/dev exec bash -lc 'set -e; cd models/qwen4-35b-a3b-sm120
MAKOS_REQUIRE_VK_CERTS=1 cargo test --test cpu_gate
cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts'
```

The native compiler issues a sidecar only after all five domains pass. Its schema has `solver = "dual"`, **not** a separate `status` field. The gate checks issuance metadata and file hashes; it does not rerun the solvers or establish numerical agreement with Hugging Face. Run GPU parity before freezing any logits baseline. `profiles/optimized_sm120a.toml` inherits the same `when` guards as the reference graph. The CPU gate checks each projection’s static output width and both sides of the packed-row split for all five GEMV widths. See the [decode GEMV and prefill mixer report](kernels/WAVE8A_DECODE_GEMV_REPORT.md) for the current launch policy, proof results and hardware checks still needed.

## Capacity and serving

The default `MAKOS_KV_POOL_PAGES=0` asks Makos to size paged KV from live free VRAM at GPU startup. Makos samples after allocating weights, workspace and recurrent state, leaving utilization headroom and a CUDA Graph reserve. The checkpoint headers account for **54.34 GiB** of text weights (19.07 GiB n-gram table, 35.27 GiB other tensors). Each 32-token page occupies **675,840 bytes**. Each sequence slot occupies **64,552,960 bytes**, including the reserved zero slot in the count. At 4,096 tokens, 31 sequences and 16,384 positions the CPU planner reports **1,343,049,728 bytes** (1.251 GiB) of workspace. This is not a measured GPU peak. Recheck the `verify` workspace report for other limits; the score workspace scales as `4*tokens*max_groups` bytes.

The [current launch contract](KERNEL_ABI.md) supersedes the pool sizes, launch shapes and row codes in earlier kernel reports. **Restart with a cold state pool**: the sequence frame is now aligned to 64 KiB for direct matrix addressing. The graph accepts up to 262,144 pages and 256 physical slots without recompiling kernels. The compact WY workspace limits active batches to 31 sequences regardless of the physical slot count. No device probe runs in package construction.

QSA rounds the score stride up to a power of two between 512 and the configured group capacity. The page gather uses a certified stride of 512, 1024, 2048, 4096 or 262144. With the default 128 slots its `group_rows` input costs 256 KiB at 2,048 positions and 2 MiB at 16,384 positions, instead of 128 MiB. A single request is limited to 1,048,576 positions and must also fit the available pool.

| Environment | Default | Meaning |
|---|---|---|
| `MAKOS_MODEL_DIR` | `/models/Qwen4-35B-A3B-FP8` | HF checkpoint; use its `tokenizer.json` or `tokenizer-compat/` automatically. |
| `QWEN4_PLE_ON_HOST` | `false` | `true` or `1` maps the table through pinned host memory instead of keeping it on GPU. This saves VRAM at the cost of PCIe traffic. |
| `MAKOS_MAX_MODEL_LEN` | `16384` | Serving context limit. Caps the page-table stride and score workspace, not the physical state arenas. |
| `MAKOS_MAX_BATCH_TOKENS` | `4096` | Packed token limit, at most 4,096. |
| `MAKOS_MAX_BATCH_SEQS` | `31` | At most 31, no more than the token limit and strictly less than the slot count. |
| `MAKOS_KV_POOL_PAGES` | `0` | Automatic live sizing; set 1–262,144 to request an explicit count of KV and compressed indexer K frames. |
| `MAKOS_PER_SEQ_SLOTS` | `128` | 2–256 physical slots, including reserved slot zero. Set `32` for the smaller pool without changing the 31-sequence batch limit. |
| `MAKOS_DRAM_FRAMES` | Makos default | `serve` host cache capacity. Explicit `--vericache-dram-frames` takes precedence. Size `--vericache-per-seq-dram-frames` separately for the larger recurrent frames. |

In the package directory inside an **allocated** single-GPU container, after the deployment gate:

```sh
export MAKOS_MAX_MODEL_LEN=16384 MAKOS_MAX_BATCH_TOKENS=4096 MAKOS_MAX_BATCH_SEQS=31 QWEN4_PLE_ON_HOST=0
cargo run --release --bin makos -- run --profile profiles/reference_sm120a.toml --prompt 'Hello' --max-tokens 16
cargo run --release --bin makos -- serve --profile profiles/reference_sm120a.toml --host 127.0.0.1 --port 8080 --trace-dir /tmp/qwen4-traces
```

Use `makos serve --help` for scheduler, cache and frontend options. On graceful shutdown Makos flushes `step_trace.jsonl` and `request_trace.jsonl` to the trace directory.
