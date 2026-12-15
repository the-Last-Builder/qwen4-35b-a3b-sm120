# Tiled QSA scoring and WY prefill on `sm_120a`

The [three-entry inventory](out_sm_120a/qsa_score_wy_manifest.json) is a subset of the [deployment manifest](out_sm_120a/manifest.json). The [deployment ABI](../KERNEL_ABI.md) gives the ordered arguments. The previous score, pack and separate projections remain in historical inventories only.

The two WY generators use the serving package's **4,097 input rows** (including the zero sentinel) and **96 indexed chunks**, not the original candidates' 32,769 rows and 544 chunks. The pack table and sentinel are bounded by 4,096; the projection's chunk IDs are bounded by 95. These changes require new OpSpecs and dual-solver certificates even though the PTX and launch geometry are unchanged. Do not substitute the wider certificates or enlarge the workspace.

## Certification and resources

All three cubins match the original candidates byte for byte. Compilation and an independent `verify --solver dual` passed all **15/15** domain checks (contract, memory, sync, functional and numerics with Z3 and CVC5). Subset manifest SHA-256: `48e49403d71df34bdf81416465b10c92be8c7d40d344d2a78e94122bf42a975b`.

| Symbol / OpSpec | Grid | Threads | Static KiB | Regs | Spill bytes | Verify ms | LDG / STG |
|---|---|---:|---:|---:|---:|---:|---:|
| [vk_qsa_index_score_fast](out_sm_120a/vk_qsa_index_score_fast.spec.json) | `cdiv(max_groups, 8),tokens,1` | 256 | 2 | 44 | 0 | 6,319 | 1 / 0 |
| [vk_gdn_wy_pack_chunk_fast](out_sm_120a/vk_gdn_wy_pack_chunk_fast.spec.json) | `chunks,32,8` | 128 | 0 | 48 | 0 | 127 | 5 / 12 |
| [vk_gdn_wy_vnew_out](out_sm_120a/vk_gdn_wy_vnew_out.spec.json) | `seqs,32,2` | 512 | 40 | 72 | 0 | 830,033 | 14 / 4 |

Verification times measure CPU proof work, not GPU latency. LDG / STG counts are static SASS `LDG.E.128` / `STG.E.128` sites, not executed transactions.

## Work per 4,096-token prefill

- [Index score](src/topk.rs): with `max_groups=1024`, each of the ten calls drops from 4,194,304 to 524,288 CTAs. Eight warps share one 1 KiB BF16 query, widened to two 256-word FP32 planes. The barrier precedes the tail guard. Each valid group loads the key in 16 lanes; all lanes participate in the original shuffle tree. Invalid ranks skip the key load and store `-1`.
- [Pack](src/gdn_wy.rs): for 64 chunks the grid drops from 131,072 to 16,384 CTAs per layer. Each half warp packs one row; each lane loads two FP32 vectors per Q and K and one BF16 vector for V. The last tile's thread zero writes `exp(prefix[63])`, not the prefix for its own row 56. Sentinel handling and the six dense outputs are unchanged.
- [Fused projections](src/gdn_wy.rs): two CTAs per sequence and head split the 128 columns. Both `W @ M` and `Q_scaled @ M` share the same state panels. The CTA stages `V_new = U - W @ M` in shared memory for `A_qk @ V_new` and also writes it for the state update. `O = Q_scaled @ M + A_qk @ V_new` keeps a separate FP32 delta accumulator. Null slots emit two zero tiles; resets skip the old matrix, not U or attention.

At each active depth [the graph](../src/steps.rs) runs the fused projection, then state update, then unpack. Only the update mutates the matrix. The three launches share the op-local `depth_active` guard, which is not a PTX argument. Across 30 layers and 64 active depths, fusion removes **1,920 launches**. Short and mixed batches retain the [chunk ordering, initialization and range requirements](WAVE2D_REPORT.md).

## Numerical checks and reproduction

CPU tests observed maximum absolute errors of **0** for score vs. dense BF16-representable dots, **5.960464478e-8** for vector vs. scalar packing with padded tails, and **0** for both fused outputs vs. separate projections with null, reset and continuing slots. These are arithmetic models, not GPU runs. Check GPU logits and state parity, including near-tied scores, before drawing latency or throughput conclusions.

From the shared workspace root with the pinned VeriKernel CLI (SHA-256 `56226ae456f78d0c08a8034035a2dbfd543e6414beddaffeb78475dd04d811f5`):

```sh
./script/verify exec bash -ec '
  cd /workspace/models/qwen4-35b-a3b-sm120/kernels
  export VERIKERNEL=$PWD/target/release/verikernel
  cargo build --release --offline --locked
  bin=target/release/qwen4-vk-kernels
  "$bin" build --manifest-out qsa_score_wy_manifest.json
  "$bin" build --manifest-out qsa_score_wy_manifest.json --verify-only
  for sym in vk_qsa_index_score_fast vk_gdn_wy_pack_chunk_fast vk_gdn_wy_vnew_out; do
    echo "$sym"
    cuobjdump -sass "out_sm_120a/$sym.cubin" | grep -Eo "(LDG|STG)\.E\.128" | sort | uniq -c
  done
'
```
