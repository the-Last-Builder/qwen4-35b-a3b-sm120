# Packed batch capacity on sm_120a

The package now defaults to **8,192 tokens, 64 active sequences and 128 physical sequence slots**. Set `MAKOS_MAX_BATCH_SEQS=96 MAKOS_PER_SEQ_SLOTS=160` for the larger configuration. `MAKOS_MAX_BATCH_TOKENS` can lower the token budget; the certified ceilings are 8,192 tokens, 96 active sequences and 256 physical slots. Sequences must not exceed tokens and must be fewer than slots. Slot zero is reserved, so both configurations leave 63 nonreserved slots beyond the live batch at full occupancy.

## Workspace and capacity

Weightless `verify --profile profiles/reference_sm120a.toml --check-artifacts` at `MAKOS_MAX_MODEL_LEN=16384`, PLE on device, automatic KV pool:

| Tokens / active / slots | Calls in four programs | Workspace bytes | Workspace GiB | Sequence bytes | Weights + sequence + workspace GiB |
|---|---:|---:|---:|---:|---:|
| 8192 / 64 / 128 | 22,212 | 2,927,358,976 | 2.726 | 8,262,778,880 | 64.765 |
| 8192 / 96 / 160 | 22,212 | 3,156,734,976 | 2.940 | 10,328,473,600 | 66.903 |
| 4096 / 31 / 32 | 14,532 | 1,928,700,928 | 1.796 | 2,065,694,720 | 58.064 |

Both larger arenas fit under 3.5 GiB. The smaller setting retains the larger certified indexed views, so its arena is not the former 1.289 GiB. Weights total 58,351,282,434 bytes; each sequence frame is 64,552,960 bytes. A hypothetical 3.8 GiB graph reserve and 26,500 pages (675,840 bytes each, 848,000 token positions) bring the first two totals to 85.245 and 87.383 GiB respectively, before other runtime overhead. These are arithmetic estimates, **not** a GPU memory measurement, KV allocation guarantee or throughput result. The GPU runner sizes the pool at startup. CPU tests using 96 disjoint 16K histories exercise index bounds, not admission under a particular live pool.

## Capacity audit

- `RuntimeOptions` feeds graph limits and the existing CLI batch/state bindings. Dense projections still use GEMV only for `m=1` and cuBLASLt through 8,192. The LM head uses `seqs`. Direct decode remains below 24 tokens; grouped decode covers 24–96. Both skip WY. Prefill switches at 16.
- **WY:** a single segment can use 128 depths. Across `S` nonempty segments, `sum(ceil(len/64)) <= S + floor((tokens-S)/64)`, so even 8,192 / 96 needs at most 222 chunks. The physical 224-chunk view exposes 14,336 gather rows. Project/update use up to 96 active rows; the two matrix transfers include the reserved prefix, up to `32*(96+1)=3104` heads. Pack's indexed QK and QKV views have 8,193 rows, including the sentinel. The fast pack implementation, PTX and launch are unchanged. Prefix already allowed 768 chunks and 32,768 rows.
- **Convolution:** PLE needs `8192+9*(96+1)=9065` rows including the reserved history prefix, GDN needs 8,483. The common 10,240-row view fits the existing 65,536-row OpSpecs. Load/commit use at most 1,746 or 582 half-row chunks. The zeroing adapter still has space for 64 gate rows past the last token.
- **Grouped MoE:** up to 512 chunks of 16 tokens and 65,536 real routes. `tiles=min(8*T,248+ceil(T/4))` is at most 2,296; the physical capacity is 2,304 tiles or 73,728 rows. Tile IDs now exceed the 2,048 column IDs: `moe_ids` supplies 2,304 entries and `ceil_tiles` supplies 65,537, including the endpoint. CPU permutation tests include skew, partial tiles and 8,192 tokens. The two grouped MMA projections still use the same 128-register, zero-spill cubins.
- **QSA:** the 4,096 score stride at 16K context is a group count, not a token limit. The symbolic indexed row views allow 32,768; pack/split allow 256 queries and reduce-gate now allows 96. `i_rows` and `group_rows` use `seq_slots=max(2,seqs)` because the kernels index packed sequences, not physical frames. Their shapes and launch arguments derive directly from the existing padded `seqs` variable: no new independent capture key. Both tables together occupy 64 KiB at one query or 2 MiB at 64 queries with a 4,096-column stride, versus 4 MiB for 128 physical slots. Physical state still uses `per_seq_slots_m1` and `kv_pool_pages_m1`.
- **Graph padding:** one isolated KV page cannot accept more than 32 unique K/V pairs. All pads attend to position zero. The first pad on each page initializes that pair; repeats use null row `660*262143+64=173014444` for both destinations. This is outside every physical plane, including the largest, and the existing bounds predicate skips both stores. The OpSpec declares `unique_except` and the same scatter `null_index`; real row zero is still writable. A pad never completes a four-token group, so `qsa_ik_scatter` needs no change. The CPU gate covers all-pad buckets at 64 and 96, and alias tests reject overlap with real readers or writers while allowing shared read-only prefixes.

## Release CPU planning

`cargo test --release --test cpu_gate grouped_decode_at_capacity -- --nocapture` under `script/dev`, with `MAKOS_REQUIRE_VK_CERTS=1`. Times are p50 / p95 in microseconds over 201 calls after an initial correctness call, reusing `StepInputs`. The fixture uses one token per sequence, explicit prefix tails, distinct pages, high physical slots and the 16,384-position configuration. Timings include validation, packing and dispatch, not H2D, graph capture or kernel execution.

| Batch | End position count 2,048 | 4,096 | 16,384 |
|---:|---:|---:|---:|
| 24 | 56.1 / 68.7 | 67.0 / 69.8 | 135.0 / 157.9 |
| 32 | 68.9 / 84.1 | 83.7 / 87.6 | 172.6 / 211.0 |
| 64 | 117.3 / 134.4 | 147.4 / 151.1 | **318.9 / 371.2** |
| 96 | 164.4 / 257.0 | 211.5 / 231.6 | 479.5 / 569.1 |

All four batches dispatched `decode_grouped`; the test checks the final compressed group of every sequence, split length, grouped metadata, and all 32 direct GDN head destinations per token. At batch 64 with 16K histories the initial widened planner took 3,556 µs p50. A bounded per-page access map replaces ordered reader/writer sets, group rows are emitted eight codes per page, split ranks are packed from fixed prefixes, and the immutable FP32 tile table is encoded once. CPU timing varies with host contention; the gate reports rather than asserts a wall-clock threshold.

## Certificates and gates

Pinned VeriKernel executable SHA-256: `b35f0e6b523b563b4501cf5116c4a16d585f87f1aa0348555f3272ea076f3adb`. Deployment manifest SHA-256: `a589f068ca11917b2b9075661fa72ad8280d6c7ae09cb85ade813c63a49bbaf3`.

The vectorized `vk_gdn_wy_pack_chunk_fast` passed all five domains at 8,193 rows and 224 chunks (2,391 obligations). Its PTX and cubin match `aefc3fb` byte for byte: 40 registers, zero spills, seven `LDG.E.128` and no `STG.E.U16`. The new certificate SHA-256 is `80a40223989195ea7848ebce24a659e1581717f64d422cd56ed165943983b9a6`.

Only changed OpSpecs were recompiled. All 39 passed contract, memory, sync, functional and numerics under Z3 and CVC5 with zero spills. PTX, launches and cubins were byte-identical. The 33 deployed entries are listed below (common `vk_` prefix omitted):

- `gdn_wy_`: `gather_out`, `gram_mma`, `inverse`, `inverse_product`, `matrix_commit`, `matrix_load`, `pack_chunk_fast`, `project_mma`, `transform_mma`, `tril_inv2`, `tril_inv4`, `tril_inv8`, `tril_inv16`, `tril_inv32`, `tril_inv32_product`, `update_mma`.
- `moe_`: `fp8_grouped_down_mma`, `fp8_grouped_gate_up_mma`, `fp8_quant_act_e4m3`, `group_clear`, `group_counts`, `group_histogram`, `group_merge`, `group_prefix`, `group_sizes`, `group_sort`, `group_swiglu`, `group_tiles`, `pack_e4m3`, `pad_experts_16`, `unpack_bf16`.
- `qsa_`: `attention_reduce_gate`, `kv_scatter`.

Six nondeployed comparison entries share WY constants and were reissued for their existing inventories: `gdn_wy_gram`, `gdn_wy_pack_chunk`, `gdn_wy_scale_tril`, `gdn_wy_transform`, `gdn_wy_tril_inv64`, `gdn_wy_tril_inv64_product`. None was added to deployment.

- `script/verify exec`, `kernels/`: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `cargo test` (51 passed), and `target/release/qwen4-vk-kernels build --out target/capacity/verify --manifest-out manifest.json --verify-only` with the pinned `VERIKERNEL`. Independent dual five-domain PASS for **100/100** deployed kernels, zero spills, no `.cu`, maximum 128 registers. Recomputed all 500 deployment hashes (PTX, spec, launch, cubin and certificate). Inventory tests also compare generator output and candidate bindings.
- `script/dev exec`, package: `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings`, `MAKOS_REQUIRE_VK_CERTS=1 cargo test --lib`, `MAKOS_REQUIRE_VK_CERTS=1 cargo test --test cpu_gate` and the weightless CLI verification above. All 12 library and 24 CPU gate tests passed in each of the three configurations in the workspace table. The certificate audit checks all graph operations are called and all 100 modules are referenced.
- `just audit package models/qwen4-35b-a3b-sm120`: model-package redline audit passed.

No GPU or cloud instance was used. On allocated hardware, compare the default and 96/160 settings on the same trace, including all-pad capture, logits and state parity, actual KV pages, peak memory, TTFT and decode throughput. Certificates and CPU timings alone do not establish an improvement in requests per second.
