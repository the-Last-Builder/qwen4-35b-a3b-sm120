//! Checked sequence-major packing and the row codes consumed by the certified stages.
use crate::{
    Qwen4Config,
    config::{
        CONTEXT, EXPERTS, MAX_BATCH_SEQS, MAX_BATCH_TOKENS, MAX_KV_PAGES, MAX_SEQ_SLOTS,
        RuntimeOptions, VOCAB,
    },
    ple::SlotHistory,
    state::{KV, MATRIX_HEAD, SEQUENCE, SEQUENCE_BYTES, TOKENS_PER_PAGE},
};
use makos::model::{
    BatchRole, InputRole, OutputRole, ServingBindings, StepBatch, StepDispatch, StepInputs,
};
use makos::step::{BufId, DType, DimExpr, StepBuilder, VarId};
use std::collections::BTreeSet;
use std::sync::{Mutex, OnceLock};

pub const PREFILL: &str = "prefill";
pub const PREFILL_GROUPED: &str = "prefill_grouped";
pub const PREFILL_GROUPED_M64: &str = "prefill_grouped_m64";
pub const DECODE: &str = "decode";
pub const DECODE_GROUPED: &str = "decode_grouped";
const DECODE_GROUPED_MIN_TOKENS: usize = 24;
const PREFILL_GROUPED_MIN_TOKENS: usize = 16;
const PREFILL_M64_MIN_TOKENS: usize = 1025;
pub const QSA_SPLITS: u64 = 16;
pub const QSA_SPLIT_GROUPS: u64 = 513u64.div_ceil(QSA_SPLITS);
const TOKENS: &str = "tokens";
const SEQS: &str = "seqs";
const KV_POOL_PAGES_M1: &str = "kv_pool_pages_m1";
const PER_SEQ_SLOTS_M1: &str = "per_seq_slots_m1";
const GDN_DIRECT_DESTS: &str = "gdn_direct_dests";
const GROUPS: &str = "groups";
const MAX_GROUPS: &str = "max_groups";
const GROUP_STRIDE: &str = "group_stride";
const MOE_IDS: &str = "moe_ids";
const CEIL_TILES: &str = "ceil_tiles";
// Tile IDs outnumber the 2048 column IDs used by the clear kernel.
const MAX_MOE_TILES: u64 = 4 * MAX_BATCH_TOKENS.div_ceil(16) + EXPERTS;
const TILE_COUNTS: u64 = MAX_BATCH_TOKENS * 8 + 1;
const COMPLETED: &str = "completed_groups";
const PAGES: &str = "page_table";
const SLOTS: &str = "slot_ids";
const IDS: &str = "token_ids";
const POSITIONS: &str = "positions";
const INDICES: &str = "token_seq_indices";
const LENGTHS: &str = "seq_lens";
const QUERIES: &str = "query_lens";
const LOGITS: &str = "logits";
const SAMPLED: &str = "sampled_tokens";
const GROUP_CAPACITY: usize = CONTEXT / 4;
const CHUNK_STRIDE: u32 = (SEQUENCE_BYTES / 8192) as u32;
const ROW_STRIDE: u32 = (SEQUENCE_BYTES / 512) as u32;
const HEAD_STRIDE: u32 = (SEQUENCE_BYTES / MATRIX_HEAD) as u32;
const ZERO_ROW: u32 = MAX_BATCH_TOKENS as u32;
const CHUNKS: &str = "gdn_chunks";
const DEPTHS: &str = "gdn_num_chunks";
pub const CHUNK: usize = 64;
const INVERSE_INDICES: usize = 32 * (1 + 2 + 4 + 8 + 16);
// The one-past-end row of the largest certified K/V plane can never be written.
const NULL_KV_ROW: u32 = (MAX_KV_PAGES - 1) * 660 + 64;

pub struct WyInputs {
    pub chunks: VarId,
    pub depths: VarId,
    pub counts: Vec<(VarId, VarId)>,
    pub chunk_rows: BufId,
    pub sentinel: BufId,
    pub tril: BufId,
    pub indices: BufId,
    pub source_rows: BufId,
}

impl WyInputs {
    fn declare(b: &mut StepBuilder, options: RuntimeOptions, tokens: VarId) -> Self {
        use DType::{F32, U32};
        let limit = options.max_batch_tokens.div_ceil(CHUNK) as u64;
        let seqs = options.max_batch_seqs as u64;
        // Each additional segment can contribute at most one partially filled chunk.
        let chunks = b.var(CHUNKS, limit + seqs - 1);
        Self {
            chunks,
            depths: b.var(DEPTHS, limit),
            counts: (0..limit)
                .map(|d| {
                    (
                        b.var(format!("gdn_seqs_{d}"), seqs),
                        b.var_from_zero(format!("gdn_offset_{d}"), limit + seqs - 2),
                    )
                })
                .collect(),
            chunk_rows: b.input(
                "gdn_chunk_rows",
                U32,
                [DimExpr::var(chunks), (CHUNK as u64).into()],
            ),
            sentinel: b.input("gdn_sentinel", U32, [1u64]),
            tril: b.input("gdn_tril", F32, [64u64, 64]),
            indices: b.input("gdn_indices", U32, [INVERSE_INDICES as u64]),
            source_rows: b.input("gdn_source_rows", U32, [tokens]),
        }
    }
}

pub struct ConvInputs {
    pub sources: BufId,
    pub taps: BufId,
    pub tail: BufId,
    pub destinations: BufId,
    pub chunks: DimExpr,
}

impl ConvInputs {
    fn declare(b: &mut StepBuilder, prefix: &str, t: VarId, s: VarId, history: u64) -> Self {
        let chunks = (s + 1) * (history * 2);
        Self {
            sources: b.input(format!("{prefix}_sources"), DType::U32, [chunks.clone()]),
            taps: b.input(
                format!("{prefix}_taps"),
                DType::U32,
                [t.into(), DimExpr::Const(4)],
            ),
            tail: b.input(format!("{prefix}_tail"), DType::U32, [chunks.clone()]),
            destinations: b.input(
                format!("{prefix}_destinations"),
                DType::U32,
                [chunks.clone()],
            ),
            chunks,
        }
    }
}

pub struct Batch {
    pub tokens: VarId,
    pub seqs: VarId,
    pub kv_pool_pages_m1: VarId,
    pub qsa_rows: DimExpr,
    pub per_seq_slots_m1: VarId,
    pub groups: VarId,
    pub max_groups: VarId,
    pub completed_groups: VarId,
    pub ids: BufId,
    pub pages: BufId,
    pub slots: BufId,
    pub positions: BufId,
    pub indices: BufId,
    pub lengths: BufId,
    pub queries: BufId,
    pub wy: WyInputs,
    pub tail_indices: BufId,
    pub ple_rows: BufId,
    pub ple: ConvInputs,
    pub gdn: ConvInputs,
    pub active: BufId,
    pub matrix_sources: BufId,
    pub matrix_destinations: BufId,
    pub gdn_direct_dests: BufId,
    pub rope_angles: BufId,
    pub ik_rope_angles: BufId,
    pub kv_rows: BufId,
    pub tail_rows: BufId,
    pub index_rows: BufId,
    pub index_sources: BufId,
    pub last: BufId,
    pub completed: BufId,
    pub ik_rows: BufId,
    pub i_rows: BufId,
    pub ranks: BufId,
    pub group_rows: BufId,
    pub counts: BufId,
    pub tails: BufId,
    pub kv_lens: BufId,
    pub split_indices: BufId,
    pub split_kv_lens: BufId,
    pub split_active: BufId,
    pub moe_ids: BufId,
    pub ceil_tiles: BufId,
    pub logits: BufId,
    pub sampled: BufId,
}

impl Batch {
    pub fn declare(b: &mut StepBuilder, options: RuntimeOptions) -> Self {
        use DType::{F32, U32};
        let limit = options.max_batch_tokens as u64;
        let tokens = b.var(TOKENS, limit);
        let seqs = b.var(SEQS, options.max_batch_seqs as u64);
        // These tables use packed sequence indices, not physical slot IDs.
        // The certified minimum is two rows. Reuse the existing graph bucket.
        let qsa_rows = DimExpr::var(seqs).clamp(2, MAX_BATCH_SEQS as u64 - 2) + 2;
        let groups = b.var(GROUPS, limit);
        let completed_groups = b.var_from_zero(COMPLETED, limit);
        let capacity = score_capacity(options.max_model_len);
        let max_groups = b.var(MAX_GROUPS, capacity as u64);
        let stride = b.var(GROUP_STRIDE, group_stride(capacity) as u64);
        let pages = options.max_model_len.div_ceil(TOKENS_PER_PAGE as usize) as u64;
        let t = DimExpr::var(tokens);
        let s = DimExpr::var(seqs);
        let g = DimExpr::var(groups);
        Self {
            tokens,
            seqs,
            kv_pool_pages_m1: b.var_from_zero(KV_POOL_PAGES_M1, u64::from(MAX_KV_PAGES - 1)),
            qsa_rows: qsa_rows.clone(),
            per_seq_slots_m1: b.var(PER_SEQ_SLOTS_M1, u64::from(MAX_SEQ_SLOTS - 1)),
            groups,
            max_groups,
            completed_groups,
            pages: b.input(PAGES, U32, [s.clone(), pages.into()]),
            slots: b.input(SLOTS, U32, [seqs]),
            ids: b.input(IDS, U32, [tokens]),
            positions: b.input(POSITIONS, U32, [tokens]),
            indices: b.input(INDICES, U32, [tokens]),
            lengths: b.input(LENGTHS, U32, [seqs]),
            queries: b.input(QUERIES, U32, [seqs]),
            wy: WyInputs::declare(b, options, tokens),
            tail_indices: b.input("tail_indices", U32, [seqs]),
            ple_rows: b.input("in_ple_rows", U32, [t.clone(), 16.into()]),
            ple: ConvInputs::declare(b, "ple", tokens, seqs, 9),
            gdn: ConvInputs::declare(b, "gdn", tokens, seqs, 3),
            active: b.input("active", F32, [tokens]),
            matrix_sources: b.input("matrix_sources", U32, [(seqs + 1) * 256]),
            matrix_destinations: b.input("matrix_destinations", U32, [(seqs + 1) * 256]),
            // Decode has exactly one token per sequence, unlike packed prefill.
            gdn_direct_dests: b.input(GDN_DIRECT_DESTS, U32, [s.clone(), 32.into()]),
            rope_angles: b.input("in_rope_angles", F32, [t.clone(), 32.into()]),
            ik_rope_angles: b.input("in_ik_rope_angles", F32, [g.clone(), 32.into()]),
            kv_rows: b.input("kv_rows", U32, [t, 2.into()]),
            tail_rows: b.input("tail_rows", U32, [seqs]),
            index_rows: b.input("index_rows", U32, [g, 4.into()]),
            index_sources: b.input("index_sources", U32, [groups]),
            last: b.input("index_last", U32, [seqs]),
            completed: b.input("completed", U32, [groups]),
            ik_rows: b.input("ik_rows", U32, [groups]),
            i_rows: b.input("i_rows", U32, [qsa_rows.clone(), max_groups.into()]),
            ranks: b.input("ranks", U32, [max_groups]),
            group_rows: b.input("group_rows", U32, [qsa_rows, stride.into()]),
            counts: b.input("counts", U32, [tokens]),
            tails: b.input("tails", U32, [tokens]),
            kv_lens: b.input("kv_lens", U32, [tokens]),
            split_indices: b.input(
                "split_indices",
                U32,
                [s.clone(), (QSA_SPLITS * QSA_SPLIT_GROUPS).into()],
            ),
            split_kv_lens: b.input("split_kv_lens", U32, [s.clone(), QSA_SPLITS.into()]),
            split_active: b.input("split_active", U32, [s.clone(), QSA_SPLITS.into()]),
            moe_ids: b.input(MOE_IDS, U32, [MAX_MOE_TILES]),
            ceil_tiles: b.input(CEIL_TILES, F32, [TILE_COUNTS]),
            logits: b.output(LOGITS, F32, [s, VOCAB.into()]),
            sampled: b.output(SAMPLED, U32, [seqs]),
        }
    }
}

pub fn bindings() -> ServingBindings {
    let mut roles = ServingBindings::new()
        .input(InputRole::TokenIds, IDS)
        .input(InputRole::Positions, POSITIONS)
        .input(InputRole::TokenSeqIndices, INDICES)
        .input(InputRole::PageTable { state: KV.into() }, PAGES)
        .input(
            InputRole::SlotIds {
                state: SEQUENCE.into(),
            },
            SLOTS,
        )
        .input(InputRole::SeqLens, LENGTHS)
        .input(InputRole::QueryLens, QUERIES)
        .output(OutputRole::Logits, LOGITS)
        .output(OutputRole::SampledTokens, SAMPLED)
        .program_batch(PREFILL, BatchRole::tokens_and_seqs(TOKENS, SEQS))
        .program_batch(PREFILL_GROUPED, BatchRole::tokens_and_seqs(TOKENS, SEQS))
        .program_batch(
            PREFILL_GROUPED_M64,
            BatchRole::tokens_and_seqs(TOKENS, SEQS),
        )
        .program_batch(DECODE, BatchRole::tokens_and_seqs(TOKENS, SEQS))
        .program_batch(DECODE_GROUPED, BatchRole::tokens_and_seqs(TOKENS, SEQS));
    for name in [
        MOE_IDS,
        CEIL_TILES,
        "gdn_chunk_rows",
        "gdn_sentinel",
        "gdn_tril",
        "gdn_indices",
        "gdn_source_rows",
        "tail_indices",
        "in_ple_rows",
        "active",
        "matrix_sources",
        "matrix_destinations",
        GDN_DIRECT_DESTS,
        "in_rope_angles",
        "in_ik_rope_angles",
        "kv_rows",
        "tail_rows",
        "index_rows",
        "index_sources",
        "index_last",
        "completed",
        "ik_rows",
        "i_rows",
        "ranks",
        "group_rows",
        "counts",
        "tails",
        "kv_lens",
        "split_indices",
        "split_kv_lens",
        "split_active",
        "ple_sources",
        "ple_taps",
        "ple_tail",
        "ple_destinations",
        "gdn_sources",
        "gdn_taps",
        "gdn_tail",
        "gdn_destinations",
    ] {
        roles = roles.input(InputRole::Custom(name.into()), name);
    }
    roles
}

struct Segment<'a> {
    start: u32,
    base: u32,
    len: u32,
    slot: u32,
    pages: &'a [u32],
    duplicate_pad: bool,
}

fn segments<'a>(batch: &'a StepBatch, options: RuntimeOptions) -> Option<Vec<Segment<'a>>> {
    let t = batch.tokens.len();
    let s = batch.seq_lens.len();
    let stride = options.max_model_len.div_ceil(TOKENS_PER_PAGE as usize);
    let slots = batch.slot_ids.get(SEQUENCE)?;
    let pages = batch.page_tables.get(KV)?;
    if !(1..=options.max_batch_tokens).contains(&t)
        || !(1..=options.max_batch_seqs).contains(&s)
        || batch.positions.len() != t
        || batch.token_seq_indices.len() != t
        || batch.query_lens.len() != s
        || slots.len() != s
        || pages.len() != s * stride
        || batch.tokens.iter().any(|&id| u64::from(id) >= VOCAB)
    {
        return None;
    }
    let page_bound = options.page_bound();
    let mut result = Vec::with_capacity(s);
    let mut start = 0;
    let mut active = BTreeSet::new();
    // A byte per physical page bounds alias checking to one pass even when
    // tens of thousands of read-only prefix pages are shared across requests.
    #[derive(Clone, Copy)]
    enum PageAccess {
        Unused,
        Read,
        Write,
        Padding,
    }
    let mut access = vec![PageAccess::Unused; page_bound as usize];
    for (i, row) in pages.chunks_exact(stride).enumerate() {
        let end = batch.seq_lens[i];
        let len = batch.query_lens[i];
        let base = end.checked_sub(len)?;
        let slot = slots[i];
        if end as usize > options.max_model_len
            || slot >= options.per_seq_slots
            || (len != 0 && slot != 0 && !active.insert(slot))
            || (slot == 0 && len != 0 && (len != 1 || base != 0))
        {
            return None;
        }
        let range = start as usize..(start + len) as usize;
        if !batch
            .positions
            .get(range.clone())?
            .iter()
            .copied()
            .eq(base..end)
            || batch
                .token_seq_indices
                .get(range)?
                .iter()
                .any(|&seq| seq != i as u32)
        {
            return None;
        }
        let used = if len == 0 {
            0
        } else {
            end.div_ceil(32) as usize
        };
        let mut duplicate_pad = false;
        for (j, &page) in row[..used].iter().enumerate() {
            let entry = access.get_mut(page as usize)?;
            let use_as = if slot == 0 {
                PageAccess::Padding
            } else if j < (base / TOKENS_PER_PAGE) as usize {
                PageAccess::Read
            } else {
                PageAccess::Write
            };
            match (*entry, use_as) {
                (PageAccess::Unused, _) => *entry = use_as,
                (PageAccess::Read, PageAccess::Read) => (),
                // Every pad attends to key zero. Even when graph warmup repeats
                // one isolated page more than 32 times, write its K/V only once.
                (PageAccess::Padding, PageAccess::Padding) => duplicate_pad = true,
                _ => return None,
            }
        }
        result.push(Segment {
            start,
            base,
            len,
            slot: if len == 0 { 0 } else { slot },
            pages: row,
            duplicate_pad,
        });
        start += len;
    }
    (start as usize == t).then_some(result)
}

// Reserve compact slot zero. Each state row occupies two 8192-byte chunks.
// GDN indexes a virtual concatenation; PLE uses a physical row table.
fn convolution(
    out: &mut StepInputs,
    segments: &[Segment<'_>],
    t: u32,
    prefix: &str,
    dilation: u32,
    decode: bool,
) {
    let depth = 3 * dilation;
    let chunks = || {
        let mut codes = Vec::with_capacity((segments.len() + 1) * (2 * depth) as usize);
        codes.resize((2 * depth) as usize, 0);
        codes
    };
    let mut destinations = chunks();
    for seg in segments {
        destinations.extend((0..2 * depth).map(|i| {
            if seg.slot == 0 {
                0
            } else {
                seg.slot * CHUNK_STRIDE + i
            }
        }));
    }
    out.set_u32_slice(format!("{prefix}_destinations"), &destinations);
    if decode {
        return;
    }
    let mut sources = chunks();
    let mut tail = chunks();
    let mut taps = Vec::with_capacity(t as usize * 4);
    // GDN loads only the final zero row of the reserved prefix.
    let prefix_rows = if dilation == 1 { 1 } else { depth };
    for (i, seg) in segments.iter().enumerate() {
        let compact = prefix_rows + i as u32 * depth;
        // j is shifted by depth, so negative relative indices do not underflow.
        let row = |j: u32| {
            if j < depth {
                t + compact + j
            } else {
                seg.start + j - depth
            }
        };
        for r in 0..seg.len {
            taps.extend((0..4).map(|tap| row(r + tap * dilation)));
        }
        for lag in 0..depth {
            for half in 0..2 {
                let code = seg.slot * CHUNK_STRIDE + 2 * lag + half;
                sources.push(if seg.slot != 0 && seg.base >= depth - lag {
                    code
                } else {
                    0
                });
                tail.push(row(seg.len + lag) * 2 + half);
            }
        }
    }
    out.set_u32_slice(format!("{prefix}_sources"), &sources);
    out.set_u32_slice(format!("{prefix}_tail"), &tail);
    out.set_u32_slice(format!("{prefix}_taps"), &taps);
}

// Claim a recycled StepInputs payload before writing little-endian words.
// Supplying a fresh Vec via set_bytes grows the pool on every decode step.
fn u32_payload<'a>(out: &'a mut StepInputs, name: &str, words: usize) -> &'a mut Vec<u8> {
    out.set_u32_slice(name, &[]);
    let bytes = out.buffers.entry(name.into()).or_default();
    bytes.reserve(words * 4);
    bytes
}

// A launch already points at the layer within frame zero. Only head IDs
// cross the ABI; the two device passes derive all 128 rows from one ID.
fn direct_destinations(out: &mut StepInputs, segments: &[Segment<'_>]) {
    let bytes = u32_payload(out, GDN_DIRECT_DESTS, segments.len() * 32);
    for seg in segments {
        if seg.slot == 0 {
            bytes.resize(bytes.len() + 32 * 4, 0);
        } else {
            let base = HEAD_STRIDE * seg.slot;
            for h in 0..32 {
                bytes.extend_from_slice(&(base + h).to_le_bytes());
            }
        }
    }
}

fn recurrent(out: &mut StepInputs, segments: &[Segment<'_>], t: u32, decode: bool) {
    let mut active = Vec::with_capacity(t as usize);
    for seg in segments {
        active.extend(std::iter::repeat_n(
            f32::from(seg.slot != 0),
            seg.len as usize,
        ));
    }
    out.set_f32_slice("active", &active);
    if decode {
        direct_destinations(out, segments);
    } else {
        let indices: Vec<_> = segments
            .iter()
            .map(|seg| {
                if seg.len == 0 {
                    ZERO_ROW
                } else {
                    seg.start + seg.len - 1
                }
            })
            .collect();
        out.set_u32_slice("tail_indices", &indices);
    }
    convolution(out, segments, t, "ple", 3, false);
    convolution(out, segments, t, "gdn", 1, decode);
}

// Concatenate the immutable lower-left block indices for half-widths 1 through 16.
// The final merge reads the contiguous 32 by 32 block directly.
fn wy_tables() -> &'static (Vec<f32>, Vec<u32>) {
    static TABLES: std::sync::OnceLock<(Vec<f32>, Vec<u32>)> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let tril = (0..CHUNK * CHUNK)
            .map(|i| f32::from(i / CHUNK >= i % CHUNK))
            .collect();
        let mut indices = Vec::with_capacity(INVERSE_INDICES);
        for n in [1, 2, 4, 8, 16] {
            for base in (0..CHUNK).step_by(2 * n) {
                for i in 0..n {
                    for j in 0..n {
                        indices.push(((base + n + i) * CHUNK + base + j) as u32);
                    }
                }
            }
        }
        (tril, indices)
    })
}

fn wy_inputs(out: &mut StepInputs, segments: &[Segment<'_>], tokens: u32, max_tokens: usize) {
    let limit = max_tokens.div_ceil(CHUNK);
    // Only WY is reordered. The longest sequences keep the first compact
    // slots, so every later launch updates a prefix, never a permutation.
    let mut ordered: Vec<_> = segments.iter().collect();
    ordered.sort_by_key(|seg| std::cmp::Reverse((seg.len as usize).div_ceil(CHUNK)));
    let depths = ordered
        .first()
        .map_or(0, |seg| (seg.len as usize).div_ceil(CHUNK));
    let mut destinations = vec![0; (segments.len() + 1) * 256];
    let mut sources = vec![0; destinations.len()];
    for (i, seg) in ordered.iter().enumerate() {
        if seg.slot != 0 {
            let start = (i + 1) * 256;
            let row = &mut destinations[start..start + 256];
            for (c, dst) in row.iter_mut().enumerate() {
                *dst = seg.slot * CHUNK_STRIDE + c as u32;
            }
            if seg.base != 0 {
                sources[start..start + 256].copy_from_slice(row);
            }
        }
    }
    out.set_u32_slice("matrix_sources", &sources);
    out.set_u32_slice("matrix_destinations", &destinations);
    let mut chunk_rows = Vec::new();
    let mut source_rows = vec![0; tokens as usize];
    for d in 0..limit {
        let first = chunk_rows.len() / CHUNK;
        let offset = d * CHUNK;
        for seg in &ordered {
            let len = (seg.len as usize).saturating_sub(offset).min(CHUNK);
            if len == 0 {
                break;
            }
            for t in 0..len {
                let row = seg.start + (offset + t) as u32;
                source_rows[row as usize] = chunk_rows.len() as u32;
                chunk_rows.push(row);
            }
            chunk_rows.resize(chunk_rows.len() + CHUNK - len, tokens);
        }
        let seqs = chunk_rows.len() / CHUNK - first;
        out.set_var(format!("gdn_seqs_{d}"), seqs.max(1) as u64);
        out.set_var(
            format!("gdn_offset_{d}"),
            if seqs == 0 { 0 } else { first as u64 },
        );
    }
    let (tril, indices) = wy_tables();
    out.set_var(DEPTHS, depths as u64);
    out.set_var(CHUNKS, (chunk_rows.len() / CHUNK) as u64);
    out.set_f32_slice("gdn_tril", tril);
    out.set_u32_slice("gdn_indices", indices);
    out.set_u32_slice("gdn_chunk_rows", &chunk_rows);
    out.set_u32_slice("gdn_sentinel", &[tokens]);
    out.set_u32_slice("gdn_source_rows", &source_rows);
}

fn angles(positions: &[u32]) -> Vec<f32> {
    static FREQUENCIES: std::sync::OnceLock<[f64; 32]> = std::sync::OnceLock::new();
    let frequencies = FREQUENCIES
        .get_or_init(|| std::array::from_fn(|j| 10_000_000f64.powf(-2. * j as f64 / 64.)));
    positions
        .iter()
        .flat_map(|&p| frequencies.map(|f| (p as f64 * f).rem_euclid(std::f64::consts::TAU) as f32))
        .collect()
}

fn group_stride(width: usize) -> usize {
    if width <= 4096 {
        width.next_power_of_two()
    } else {
        GROUP_CAPACITY
    }
}

fn score_capacity(context: usize) -> usize {
    context.div_ceil(4).max(512)
}

// Distribute complete virtual pages round-robin, so the longest split is at
// most four keys longer than the shortest. Only the last group may be partial.
fn split_attention(out: &mut StepInputs, lengths: &[u32]) {
    let seqs = lengths.len();
    const SPLITS: usize = QSA_SPLITS as usize;
    const GROUPS: usize = QSA_SPLIT_GROUPS as usize;
    // A full round contributes four keys to every split. The last round
    // adds at most one more group, so each index row is a fixed prefix.
    let ranks: [[_; GROUPS]; SPLITS] = std::array::from_fn(|split| {
        std::array::from_fn(|i| ((i * SPLITS + split) as u32).to_le_bytes())
    });
    let indices = u32_payload(out, "split_indices", seqs * SPLITS * GROUPS);
    let mut lens = Vec::with_capacity(seqs * SPLITS);
    let mut active = Vec::with_capacity(seqs * SPLITS);
    for &len in lengths {
        let rounds = len / (4 * SPLITS as u32);
        let tail = len % (4 * SPLITS as u32);
        for (split, row) in ranks.iter().enumerate() {
            let n = 4 * rounds + tail.saturating_sub(split as u32 * 4).min(4);
            let end = indices.len() + GROUPS * 4;
            indices.extend_from_slice(row[..n.div_ceil(4) as usize].as_flattened());
            indices.resize(end, 0);
            // Empty splits read key zero and get zero mass during the merge.
            active.push(u32::from(n != 0));
            lens.push(n.max(1));
        }
    }
    out.set_u32_slice("split_kv_lens", &lens);
    out.set_u32_slice("split_active", &active);
}

fn group_table(
    out: &mut StepInputs,
    name: &str,
    segments: &[Segment<'_>],
    stride: usize,
    scale: u32,
) {
    let words = segments.len().max(2) * stride;
    let rows = u32_payload(out, name, words);
    for (s, seg) in segments.iter().enumerate() {
        if seg.len != 0 {
            // A physical page supplies eight consecutive group codes. Append
            // whole vectors directly, then zero only the unused row suffix.
            let groups = ((seg.base + seg.len) / 4) as usize;
            for &page in &seg.pages[..groups / 8] {
                let base = scale * page;
                let codes = [0, 1, 2, 3, 4, 5, 6, 7].map(|g| (base + g).to_le_bytes());
                rows.extend_from_slice(codes.as_flattened());
            }
            for g in 0..(groups % 8) as u32 {
                rows.extend_from_slice(&(scale * seg.pages[groups / 8] + g).to_le_bytes());
            }
        }
        rows.resize((s + 1) * stride * 4, 0);
    }
    rows.resize(words * 4, 0);
}

fn attention(
    out: &mut StepInputs,
    segments: &[Segment<'_>],
    positions: &[u32],
    options: RuntimeOptions,
    decode: bool,
) {
    // Bound captured decode shapes without changing the position-based -1 score mask.
    let width = positions
        .iter()
        .map(|&p| (p as usize + 1) / 4)
        .max()
        .unwrap_or(0)
        .max(512)
        .next_power_of_two()
        .min(score_capacity(options.max_model_len));
    let stride = group_stride(width);
    group_table(out, "i_rows", segments, width, 2640);
    group_table(out, "group_rows", segments, stride, 165);
    let tokens = positions.len();
    let seqs = segments.len();
    let mut kv_rows = Vec::with_capacity(tokens * 2);
    let mut tail_rows = Vec::with_capacity(seqs);
    let mut index_rows = Vec::new();
    let mut sources = Vec::new();
    let mut last = Vec::new();
    let mut completed = Vec::with_capacity(tokens);
    let mut ik_rows = Vec::with_capacity(tokens);
    let mut group_positions = Vec::with_capacity(tokens);
    let mut counts = Vec::with_capacity(tokens);
    let mut tails = Vec::with_capacity(tokens);
    let mut kv_lens = Vec::with_capacity(tokens);
    for seg in segments {
        let tail = ROW_STRIDE * seg.slot;
        tail_rows.push(tail);
        if seg.len == 0 {
            last.push(0);
            continue;
        }
        let end = seg.base + seg.len;
        for p in seg.base..end {
            let page = seg.pages[(p / 32) as usize];
            let r = p % 32;
            let k = 660 * page + r;
            kv_rows.extend(if seg.duplicate_pad {
                [NULL_KV_ROW; 2]
            } else {
                [k, k + 32]
            });
            let count = ((p + 1) / 4).min(512);
            let partial = (p + 1) % 4;
            counts.push(count);
            tails.push(if partial == 0 { 0 } else { 165 * page + r / 4 });
            kv_lens.push(4 * count + partial);
            if p == seg.base || p % 4 == 0 {
                group_positions.push(p - p % 4);
                if !decode {
                    sources.push(if p % 4 != 0 { tail } else { 0 });
                    index_rows.extend([ZERO_ROW; 4]);
                }
            }
            let group = group_positions.len() - 1;
            if !decode {
                let first = seg.base.max(p - p % 4);
                index_rows[4 * group + (p - first) as usize] = seg.start + p - seg.base;
            }
            if p % 4 == 3 {
                completed.push(group as u32);
                ik_rows.push(2640 * page + r / 4);
            }
        }
        if !decode {
            last.push(sources.len() as u32 - 1);
        }
    }
    out.set_var(MAX_GROUPS, width as u64);
    out.set_var(GROUP_STRIDE, stride as u64);
    out.set_var(GROUPS, group_positions.len() as u64);
    out.set_var(COMPLETED, completed.len() as u64);
    completed.resize(group_positions.len(), 0);
    ik_rows.resize(group_positions.len(), 0);
    out.set_f32_slice("in_rope_angles", &angles(positions));
    out.set_f32_slice("in_ik_rope_angles", &angles(&group_positions));
    out.set_u32_slice("kv_rows", &kv_rows);
    out.set_u32_slice("tail_rows", &tail_rows);
    if decode {
        split_attention(out, &kv_lens);
    } else {
        out.set_u32_slice("index_rows", &index_rows);
        out.set_u32_slice("index_sources", &sources);
        out.set_u32_slice("index_last", &last);
        out.set_u32_slice("kv_lens", &kv_lens);
    }
    out.set_u32_slice("completed", &completed);
    out.set_u32_slice("ik_rows", &ik_rows);
    out.set_u32_slice("ranks", &(0..width as u32).collect::<Vec<_>>());
    out.set_u32_slice("counts", &counts);
    out.set_u32_slice("tails", &tails);
}

// The graph and the planner must agree on the units of the offsets table.
pub fn moe_tile_rows(program: &str) -> Option<u64> {
    match program {
        PREFILL_GROUPED_M64 => Some(64),
        PREFILL_GROUPED | DECODE_GROUPED => Some(32),
        _ => None,
    }
}

fn grouped_inputs(out: &mut StepInputs, tile_rows: u64) {
    static IDS: OnceLock<Vec<u32>> = OnceLock::new();
    static CEIL_32: OnceLock<Vec<u8>> = OnceLock::new();
    static CEIL_64: OnceLock<Vec<u8>> = OnceLock::new();
    let ids = IDS.get_or_init(|| (0..MAX_MOE_TILES as u32).collect());
    let table = if tile_rows == 64 { &CEIL_64 } else { &CEIL_32 };
    let ceil_tiles = table.get_or_init(|| {
        (0..TILE_COUNTS)
            .flat_map(|n| (n.div_ceil(tile_rows) as f32).to_le_bytes())
            .collect()
    });
    out.set_u32_slice(MOE_IDS, ids);
    // Encode the immutable 65,537-entry FP32 table only once.
    out.set_f32_slice(CEIL_TILES, &[]);
    out.buffers
        .entry(CEIL_TILES.into())
        .or_default()
        .extend_from_slice(ceil_tiles);
}

// Stage large packed tables in contiguous little-endian blocks, including
// unused columns required by the configured context stride.
fn page_table(out: &mut StepInputs, pages: &[u32]) {
    let table = u32_payload(out, PAGES, pages.len());
    let (blocks, tail) = pages.as_chunks::<16>();
    for block in blocks {
        table.extend_from_slice(block.map(u32::to_le_bytes).as_flattened());
    }
    for page in tail {
        table.extend_from_slice(&page.to_le_bytes());
    }
}

pub fn plan_step(
    config: &Qwen4Config,
    history: &Mutex<SlotHistory>,
    batch: &StepBatch,
    out: &mut StepInputs,
) -> StepDispatch {
    out.clear();
    // StepDispatch is infallible. An unbound program cannot enqueue any GPU work.
    let invalid = || StepDispatch::program("invalid_batch");
    let Some(segments) = segments(batch, config.runtime) else {
        return invalid();
    };
    let slots = &batch.slot_ids[SEQUENCE];
    let Ok(mut current) = history.lock() else {
        return invalid();
    };
    let mut next = current.clone();
    let Some(rows) = next.rows(&config.ple, batch, slots) else {
        return invalid();
    };
    let decode = batch.query_lens.iter().all(|&q| q == 1);
    out.set_var(TOKENS, batch.tokens.len() as u64);
    out.set_var(SEQS, segments.len() as u64);
    out.set_var(KV_POOL_PAGES_M1, u64::from(config.runtime.page_bound() - 1));
    out.set_var(
        PER_SEQ_SLOTS_M1,
        u64::from(config.runtime.per_seq_slots - 1),
    );
    page_table(out, &batch.page_tables[KV]);
    out.set_u32_slice(SLOTS, slots);
    out.set_u32_slice(IDS, &batch.tokens);
    out.set_u32_slice(POSITIONS, &batch.positions);
    out.set_u32_slice(INDICES, &batch.token_seq_indices);
    out.set_u32_slice(LENGTHS, &batch.seq_lens);
    out.set_u32_slice(QUERIES, &batch.query_lens);
    out.set_u32_slice("in_ple_rows", &rows);
    recurrent(out, &segments, batch.tokens.len() as u32, decode);
    if !decode {
        wy_inputs(
            out,
            &segments,
            batch.tokens.len() as u32,
            config.runtime.max_batch_tokens,
        );
    }
    // Select the whole projection chain before capture. Small decode steps
    // need neither the grouped metadata launches nor their immutable tables.
    let grouped_min = if decode {
        DECODE_GROUPED_MIN_TOKENS
    } else {
        PREFILL_GROUPED_MIN_TOKENS
    };
    let grouped = batch.tokens.len() >= grouped_min;
    let program = match (decode, grouped) {
        (true, false) => DECODE,
        (true, true) => DECODE_GROUPED,
        (false, false) => PREFILL,
        (false, true) if batch.tokens.len() >= PREFILL_M64_MIN_TOKENS => PREFILL_GROUPED_M64,
        (false, true) => PREFILL_GROUPED,
    };
    if let Some(tile_rows) = moe_tile_rows(program) {
        grouped_inputs(out, tile_rows);
    }
    attention(out, &segments, &batch.positions, config.runtime, decode);
    *current = next;
    StepDispatch::program(program)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn plan_step_binds_auto_and_explicit_physical_capacities() {
        let history = Mutex::default();
        let mut out = StepInputs::default();
        for (pages, slots) in [
            (0, RuntimeOptions::default().per_seq_slots),
            (0, 32),
            (1, 2),
            (16_384, 16),
            (36_864, 32),
            (49_152, 64),
            (262_144, 256),
        ] {
            let config = Qwen4Config::weightless(RuntimeOptions {
                kv_pool_pages: pages,
                per_seq_slots: slots,
                max_batch_seqs: 1,
                max_model_len: 32,
                ..Default::default()
            });
            config.validate().unwrap();
            let last = if pages == 0 { 262_143 } else { pages - 1 };
            let mut batch = StepBatch {
                tokens: vec![42],
                positions: vec![0],
                token_seq_indices: vec![0],
                seq_lens: vec![1],
                query_lens: vec![1],
                page_tables: BTreeMap::from([(KV.into(), vec![last])]),
                slot_ids: BTreeMap::from([(SEQUENCE.into(), vec![slots - 1])]),
                ..Default::default()
            };
            for (len, program) in [(1, DECODE), (2, PREFILL), (16, PREFILL_GROUPED)] {
                batch.tokens.resize(len, 42);
                batch.positions = (0..len as u32).collect();
                batch.token_seq_indices.resize(len, 0);
                batch.seq_lens[0] = len as u32;
                batch.query_lens[0] = len as u32;
                assert_eq!(
                    plan_step(&config, &history, &batch, &mut out).program_name,
                    program
                );
                assert_eq!(out.vars["kv_pool_pages_m1"], u64::from(last));
                assert_eq!(out.vars["per_seq_slots_m1"], u64::from(slots - 1));
                assert_eq!(out.buffers["i_rows"].len(), 2 * 512 * 4);
                assert_eq!(out.buffers["group_rows"].len(), 2 * 512 * 4);
                assert_eq!(&out.buffers["kv_rows"][..4], &(660 * last).to_le_bytes());
                assert_eq!(
                    out.buffers.contains_key("gdn_direct_dests"),
                    program == DECODE
                );
                assert_eq!(
                    out.buffers.contains_key("matrix_destinations"),
                    program != DECODE
                );
                // The final prefill chunk and final decode head end at the same byte.
                let (codes, unit) = if program == DECODE {
                    (GDN_DIRECT_DESTS, MATRIX_HEAD)
                } else {
                    ("matrix_destinations", 8192)
                };
                let last_code = out.buffers[codes].last_chunk::<4>().unwrap();
                assert_eq!(
                    u64::from(u32::from_le_bytes(*last_code) + 1) * unit,
                    u64::from(slots - 1) * SEQUENCE_BYTES + crate::state::MATRIX_LAYER
                );
            }
            batch.page_tables.get_mut(KV).unwrap()[0] = last + 1;
            assert_eq!(
                plan_step(&config, &history, &batch, &mut out).program_name,
                "invalid_batch"
            );
            assert!(out.vars.is_empty() && out.buffers.is_empty());
        }
    }

    #[test]
    fn segments_allow_shared_readers_but_isolate_writes_and_padding() {
        let opts = RuntimeOptions {
            max_model_len: 64,
            kv_pool_pages: 4,
            ..Default::default()
        };
        let mut batch = StepBatch {
            tokens: vec![42; 4],
            positions: vec![0, 32, 32, 0],
            token_seq_indices: vec![0, 1, 2, 3],
            seq_lens: vec![1, 33, 33, 1],
            query_lens: vec![1; 4],
            slot_ids: BTreeMap::from([(SEQUENCE.into(), vec![0, 1, 2, 0])]),
            ..Default::default()
        };
        let valid = [3, 0, 0, 1, 0, 2, 3, 0];
        batch.page_tables.insert(KV.into(), valid.to_vec());
        let rows = segments(&batch, opts).unwrap();
        assert!(!rows[0].duplicate_pad && rows[3].duplicate_pad);
        for (i, page) in [
            (0, 0),
            (0, 1),
            (2, 2),
            (4, 1),
            (5, 1),
            (6, 0),
            (6, 2),
            (6, 4),
        ] {
            let mut pages = valid;
            pages[i] = page;
            batch.page_tables.insert(KV.into(), pages.to_vec());
            assert!(segments(&batch, opts).is_none(), "{pages:?}");
        }
    }

    #[test]
    fn direct_destinations_address_disjoint_heads_without_a_reserved_prefix() {
        let slots = [255, 0, 1, 93, 0];
        let segments: Vec<_> = slots
            .iter()
            .map(|&slot| Segment {
                start: 0,
                base: 0,
                len: 1,
                slot,
                pages: &[],
                duplicate_pad: false,
            })
            .collect();
        let mut out = StepInputs::default();
        direct_destinations(&mut out, &segments);
        let bytes = &out.buffers["gdn_direct_dests"];
        assert_eq!(bytes.len(), slots.len() * 32 * 4);
        let mut seen = BTreeSet::new();
        for (t, &slot) in slots.iter().enumerate() {
            for h in 0..32 {
                let at = (t * 32 + h) * 4;
                let id = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
                if slot == 0 {
                    assert_eq!(id, 0);
                } else {
                    assert!(seen.insert(id));
                    assert_eq!(id, 985 * slot + h as u32);
                    // Eight prefill chunks must exactly cover each decode head.
                    for c in 0..8 {
                        assert_eq!(
                            u64::from(id) * MATRIX_HEAD + c * 8192,
                            (u64::from(slot) * 7880 + h as u64 * 8 + c) * 8192
                        );
                    }
                }
            }
        }
    }
}
