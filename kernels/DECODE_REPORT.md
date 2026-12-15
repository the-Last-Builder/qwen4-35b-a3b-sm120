# Direct decode kernels on `sm_120a`

The [deployment ABI](../KERNEL_ABI.md) and [manifest](out_sm_120a/manifest.json) apply to both profiles. **Start with a cold sequence pool**: the new frame stride is incompatible with previous state images. No change to page geometry or the physical-slot limits.

## Certification and static instructions

All five kernels passed contract, memory, sync, functional and numerics with Z3 and CVC5, both at compilation and at independent verification. The ten other kernels referencing the changed sequence stride passed the same checks. The worktree-local VeriKernel CLI SHA-256 was `295a8ecb55b3db8e7182f4c82d024d5369fc43497332ae609b9b2cf54e29b6a6`. Times below are CPU `--verify-only` durations, **not device latencies**. Instruction counts are static SASS sites from `cuobjdump -sass`, not DRAM transactions. Each of the five entries has zero static and dynamic shared memory and no CTA barrier.

| Symbol | Grid | Threads | Regs | Spill B | Verify ms | LDG.E.128 | STG.E.128 |
|---|---|---:|---:|---:|---:|---:|---:|
| `vk_gdn_recurrent_decode_direct` | `32,T,1` | 32 | 44 | 0 | 681 | 22 | 9 |
| `vk_hc_mix` | `8*T,1,1` | 32 | 39 | 0 | 59 | 8 | 1 |
| `vk_decode_gemv_bf16_k2048` | `cdiv(n,4),m,1` | 128 | 70 | 0 | 527 | 16 | 0 |
| `vk_moe_fp8_gate_up_decode` | `T,8,32` | 128 | 40 | 0 | 1,303 | 4 | 0 |
| `vk_moe_fp8_down_decode` | `T,8,128` | 128 | 38 | 0 | 187 | 3 | 0 |

## Addressing and dispatch

- **GDN.** The old 64,544,768-byte stride was not an integral number of 64 KiB heads. Distinct starting row IDs do not guarantee disjoint 128-row writes, and clamping can make different IDs collide. Rounding up by 8 KiB gives 64,552,960 bytes = 985 heads = 7,880 transfer chunks = 126,080 indexer rows. Layer offsets stay unchanged. The planner uploads `985*slot+h` for real heads, zero for padding. At 31 sequences this is 3,968 bytes instead of 507,904. Each warp loads **one destination ID** before either loop, checks `0 < id < 985*seq_slots_m1+32` and addresses a contiguous head. The other setup `u32` reads are two BF16 pairs of V and one position. Neither loop loads any IDs. In both passes all 32 lanes fetch four adjacent FP32 columns each, eight rows at a time; the second pass writes those rows back. The update preserves increasing row order and the fresh-position decay reset. Sequence and KV bounds remain runtime scalars.
- **Mixer.** One warp per 256-channel tile gives eight independently schedulable CTAs per token rather than one eight-warp CTA. The four-stream sigmoid, accumulation order and 16-byte loads/stores are unchanged.
- **Dense.** The large-N K=2048 kernel assigns one weight row per warp, with four warps per CTA. It streams the 4 KiB activation through cache rather than staging an 8 KiB FP32 copy. This exchanges shared-memory traffic and synchronization for more cache reads and registers. The 73 calls actually cover 2,904,555,520 weight bytes, including 1,017,118,720 bytes for `[248320,2048]`; 2.08 ms corresponds to about 1.40 TB/s of logical weight reads. The 250 K=2048 `_1r` calls cover only 69,800 rows (285,900,800 bytes), about 0.60 TB/s at 0.48 ms. Call counts alone do not compare efficiency. All dense ops now use GEMV at `m=1`, cuBLASLt for `m>=2`; the LM head still uses sequence count. The old grid issued `m` sets of weight loads, not necessarily `m` DRAM reads. GEMM allows reuse across tokens; actual reloads and library overhead depend on shape and cache behavior.
- **Experts.** The previous gate/up and down kernels already issued packed 128-bit weight loads. The replacements stream the two BF16 activation vectors per lane and read the activation scale directly instead of staging data and scales. They use 16 output rows per CTA instead of 32, doubling the CTA count at equal warp count (256 and 1,024 CTAs at `T=1`). The eight-lane reduction and 128-column scaling order are unchanged. Gate/up reuses both activation vectors across its two projections. The direct path in `steps.rs` remains active for all decode sizes. At `T=16` the existing grouped path would process `32*(4*ceil(T/16)+256)=8,320` rows for 128 routes; at `T=31`, 8,448 for 248. It also requires padding, sorting, packing and unpacking. These counts explain retaining direct decode pending a measured crossover, not a claim that it wins on every routing distribution.

## Reproduction and limits

Run the [pinned package and kernel gates](../README.md#run-the-cpu-gates). To repeat a single proof, in the verify container from `kernels/` run `target/release/qwen4-vk-kernels build --manifest-out manifest.json --filter vk_gdn_recurrent_decode_direct --verify-only`, substituting the desired symbol. For instruction counts run `cuobjdump -sass out_sm_120a/<symbol>.cubin`.

The CPU gates check aligned frame size, head IDs including the last physical slot and repeated null slots, the prefill chunk correspondence, generated PTX and deployment geometry, and the packed-row split.

An additional local CPU `simulate_grid` spot check compared direct GDN against `vk_gdn_recurrent_decode` on slots `[2,1,0]`, positions `[5,0,0]`, with a seeded continuing matrix and zero-backed fresh and null slots. All 49,152 output bytes and both 2 MiB updates matched, including unchanged null and gap bytes in the 131,203,072-byte physical view. Against the previous PTX, the simulator found no differing bytes for three mixer rows (12,288 bytes), a single K=2048 GEMV with N=1,025 (2,050 bytes, including a partial CTA), or one token routed to experts 0–7 (8,192 gate/up and 32,768 down output bytes). These deterministic inputs are not a logits comparison or a proof of cross-engine bitwise parity.

No GPU was allocated. Before promotion, measure warm graph latency and CUPTI traffic at batches 1, 2, 4, 8, 16 and 31, including a comparison of the GEMV/GEMM split for small N and of the complete expert paths. Check fresh and continued state, routes and logits, particularly where cuBLASLt replaces GEMV. Neither a crossover nor an end-to-end speedup follows from the certificates.
