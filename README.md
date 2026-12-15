# Qwen4-35B-A3B-FP8 for Makos · sm_120a

Standalone **text-only** model package for one NVIDIA RTX PRO 6000 Blackwell 96 GB. Both profiles select a VeriKernel BF16 GEMV for one to eight projection rows, cuBLASLt for larger projections, and one VeriKernel cubin per custom entry. See [KERNEL_ABI.md](KERNEL_ABI.md) for the 69 required symbols, argument order, launch geometry, state offsets and numerical contract. No vision tower, speculative head, weight conversion, or alternative kernel backend is required.

**An offline CPU pass is not a deployment certificate.** A complete `kernels/out_sm_120a/manifest.json` plus matching artifacts is required for CLI execution, including weightless `verify`. `--help` and argument errors are handled first. The CPU test harness alone can construct a graph with zero SHA-256s when the manifest is absent. A present but incomplete or invalid manifest always fails. Set `MAKOS_REQUIRE_VK_CERTS=1` to prohibit the offline path.

The [deployment manifest](kernels/out_sm_120a/manifest.json) contains 61 entries from the 81-entry [certified inventory](kernels/WAVE2D_REPORT.md), including all 18 C=64 WY stages, plus eight certified variants: separate decode and prefill versions of two scale-aware FP8 expert projections and four BF16 materialization boundaries. The static weight scales cover 128×128 tiles; both the expert input and the post-SwiGLU activation use dynamic 1×128 E4M3 scaling. Intermediate rounding follows the checkpoint execution conventions, not a guarantee that another inference engine will return bit-identical logits.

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

`prefill` is eager and handles mixed or chunked queries. It runs 14 batch-wide WY stages and four guarded calls per nonempty depth for each GDN layer, then gathers the last row per sequence before the vocabulary projection. The graph declares 5,945 prefill calls at the default 2,048-token limit and 9,785 at 4,096 tokens, including inactive guards. `decode` (1,721 calls) is graph-capturable when every query has one token; it uses single-step recurrence, not WY. Both return one FP32 logits row and one greedy token per sequence. Sampling is delegated to Makos. The graph declares 46 inputs, two outputs and two state arenas. All calls use lane zero. Enqueue, synchronization and scheduling stay in Makos.

`plan_step` checks token IDs, positions, sequence packing, slots and writable page ownership before computing PLE rows, convolution taps, matrix chunk codes, compressed-key group and tail indices, causal attention lengths and ranks. Invalid batches return an unbound `invalid_batch` dispatch with empty inputs. Text uses zero RoPE deltas: the CPU reduces angles in FP64, then two `vk_rope_trig_eval` launches generate per-step FP32 trig tables shared across QSA layers. PLE reuses the certified four-tap convolution with dilation-three indices instead of copying nine history rows per token.

Use one package instance per ordered stream of slot updates. Position zero resets the CPU PLE history. Nonzero continuations require matching slot history or `seq_custom_inputs[s]["ple_prev_ids"]` (eight little-endian bytes, two u32 token IDs oldest first). For restored or reassigned slots supply that override explicitly: a recurrent GPU checkpoint alone does not transfer CPU history. Planning advances the CPU history; after failed or replayed enqueues the caller must restore it or restart at position zero. Generic cache reuse without those IDs is not supported.

## Run the CPU gates

From the shared checkout root, using its pinned container:

```sh
./script/dev exec bash -lc 'set -e; cd models/qwen4-35b-a3b-sm120
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --lib
cargo test --test cpu_gate'
just audit package models/qwen4-35b-a3b-sm120
```

The container mounts the host model store at `/models` read-only. The checkpoint test discovers `/models/Qwen4-35B-A3B-FP8` or `/data/nvme2/lvjf/models/Qwen4-35B-A3B-FP8` if available. Set `MAKOS_MODEL_DIR` to require a specific directory. It compares the full text key set, types, resolved shapes and byte counts against the index and all shard headers, reading only the three small PLE hash tensors as payloads. The bundled `tokenizer-compat` frontend is exercised when present.

To rebuild the complete deployment inventory using the pinned VeriKernel CLI, verify it independently, then check all sidecars and the deployment graph:

```sh
./script/verify exec bash -ec '
cd models/qwen4-35b-a3b-sm120/kernels
cargo build --release --offline --locked
bin=target/release/qwen4-vk-kernels
$bin build --out out_sm_120a --manifest-out manifest.json
$bin build --out out_sm_120a --manifest-out manifest.json --verify-only
cargo test --offline --locked'
./script/dev exec bash -lc 'set -e; cd models/qwen4-35b-a3b-sm120
MAKOS_REQUIRE_VK_CERTS=1 cargo test --test cpu_gate
cargo run --bin makos -- verify --profile profiles/reference_sm120a.toml --check-artifacts'
```

The native compiler issues a sidecar only after all five domains pass. Its schema has `solver = "dual"`, **not** a separate `status` field. The gate checks issuance metadata and file hashes; it does not rerun the solvers or establish numerical agreement with Hugging Face. Run GPU parity before freezing any logits baseline. `profiles/optimized_sm120a.toml` inherits the same `when` guards as the reference graph. The CPU gate checks both sides of the row-count split for each of the five GEMV widths.

## Capacity and serving

The checkpoint headers account for **54.34 GiB** of text weights (19.07 GiB n-gram table, 35.27 GiB other tensors). The required 49,152 pages of 32 tokens occupy 30.94 GiB; 32 recurrent slots occupy 1.92 GiB. At 4,096 batch tokens, 31 sequences and 16,384 positions, static workspace planning reserves another 5.71 GiB, excluding graph capture, CUDA libraries and allocator overhead. The convolution rows become QKV storage after history commit; the first reserved zero row supplies WY padding. This avoids a second 512 MiB allocation. The score workspace alone scales as `4*tokens*max_groups` bytes. The planner rounds the required score stride up to a power of two between 512 and the configured group capacity to avoid a new decode graph shape every four tokens. Invalid groups retain score `-1` and cannot win against any valid group. The full certified group-row input costs 32 MiB of host-to-device traffic per step. A single request is limited to 1,048,576 positions and must also fit the available pool. Changing physical state capacities requires new certified views, not just an environment override. No device probe runs in package construction.

| Environment | Default | Meaning |
|---|---|---|
| `MAKOS_MODEL_DIR` | `/models/Qwen4-35B-A3B-FP8` | HF checkpoint; use its `tokenizer.json` or `tokenizer-compat/` automatically. |
| `QWEN4_PLE_ON_HOST` | `false` | `true` or `1` maps the table through pinned host memory instead of keeping it on GPU. This saves VRAM at the cost of PCIe traffic. |
| `MAKOS_MAX_MODEL_LEN` | `1048576` | Serving context limit. Caps the page-table stride and score workspace, not the physical state arenas. |
| `MAKOS_MAX_BATCH_TOKENS` | `2048` | Packed token limit, at most 32,768. |
| `MAKOS_MAX_BATCH_SEQS` | `16` | Active sequence limit, at most 31 and no more than the token limit. |
| `MAKOS_KV_POOL_PAGES` | `49152` | Fixed certified count of paged KV and compressed indexer K frames. |
| `MAKOS_PER_SEQ_SLOTS` | `32` | Fixed certified slot count, including reserved slot zero. |
| `MAKOS_DRAM_FRAMES` | Makos default | `serve` host cache capacity. Explicit `--vericache-dram-frames` takes precedence. Size `--vericache-per-seq-dram-frames` separately for the larger recurrent frames. |

In the package directory inside an **allocated** single-GPU container, after the deployment gate:

```sh
export MAKOS_MAX_MODEL_LEN=16384 MAKOS_MAX_BATCH_TOKENS=4096 QWEN4_PLE_ON_HOST=0
cargo run --release --bin makos -- run --profile profiles/reference_sm120a.toml --prompt 'Hello' --max-tokens 16
cargo run --release --bin makos -- serve --profile profiles/reference_sm120a.toml --host 127.0.0.1 --port 8080 --trace-dir /tmp/qwen4-traces
```

Use `makos serve --help` for scheduler, cache and frontend options. On graceful shutdown Makos flushes `step_trace.jsonl` and `request_trace.jsonl` to the trace directory.
