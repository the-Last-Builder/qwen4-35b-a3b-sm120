//! Checked sequence-major packing and the row codes consumed by the certified stages.
use crate::{
    Qwen4Config,
    config::{CONTEXT, RuntimeOptions, VOCAB},
    ple::SlotHistory,
    state::{KV, SEQUENCE, TOKENS_PER_PAGE},
};
use makos::model::{
    BatchRole, InputRole, OutputRole, ServingBindings, StepBatch, StepDispatch, StepInputs,
};
use makos::step::{BufId, DType, DimExpr, StepBuilder, VarId};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

pub const PREFILL: &str = "prefill";
pub const PREFILL_GROUPED: &str = "prefill_grouped";
pub const DECODE: &str = "decode";
pub const QSA_SPLITS: u64 = 16;
pub const QSA_SPLIT_GROUPS: u64 = 513u64.div_ceil(QSA_SPLITS);
const TOKENS: &str = "tokens";
const SEQS: &str = "seqs";
const GROUPS: &str = "groups";
const MAX_GROUPS: &str = "max_groups";
const GROUP_STRIDE: &str = "group_stride";
const MOE_IDS: &str = "moe_ids";
const CEIL_TILES: &str = "ceil_tiles";
const MAX_TILES: u64 = 8448;
const TILE_COUNTS: u64 = 262145;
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
const CHUNK_STRIDE: u32 = 7879;
const ZERO_ROW: u32 = 32768;
const CHUNKS: &str = "gdn_chunks";
const DEPTHS: &str = "gdn_num_chunks";
pub const CHUNK: usize = 64;
pub const DEPTH_SLOTS: usize = 32;
pub const DEPTH_ROWS: usize = DEPTH_SLOTS * CHUNK;

pub struct WyInputs {
    pub chunks: VarId,
    pub depths: VarId,
    pub counts: Vec<(VarId, VarId)>,
    pub chunk_rows: BufId,
    pub sentinel: BufId,
    pub tril: BufId,
    pub indices: BufId,
    pub chunk_ids: BufId,
    pub slots: BufId,
    pub resets: BufId,
    pub source_rows: BufId,
    pub rows: BufId,
}

impl WyInputs {
    fn declare(b: &mut StepBuilder, options: RuntimeOptions) -> Self {
        use DType::{F32, U32};
        let limit = options.max_batch_tokens.div_ceil(CHUNK) as u64;
        let seqs = options.max_batch_seqs as u64;
        // Each additional segment can contribute at most one partially filled chunk.
        let chunks = b.var(CHUNKS, limit + seqs - 1);
        let slots = [limit, DEPTH_SLOTS as u64];
        let rows = [limit, DEPTH_ROWS as u64];
        Self {
            chunks,
            depths: b.var(DEPTHS, limit),
            counts: (0..limit)
                .map(|d| {
                    (
                        b.var(format!("gdn_seqs_{d}"), seqs),
                        b.var(format!("gdn_valid_{d}"), seqs * CHUNK as u64),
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
            indices: b.input("gdn_indices", U32, [2016u64]),
            chunk_ids: b.input("gdn_chunk_ids", U32, slots),
            slots: b.input("gdn_chunk_slots", U32, slots),
            resets: b.input("gdn_reset_mask", U32, slots),
            source_rows: b.input("gdn_source_rows", U32, rows),
            rows: b.input("gdn_rows", U32, rows),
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
    pub compact: BufId,
    pub tail_indices: BufId,
    pub ple_rows: BufId,
    pub ple: ConvInputs,
    pub gdn: ConvInputs,
    pub active: BufId,
    pub matrix_sources: BufId,
    pub matrix_destinations: BufId,
    pub rope_angles: BufId,
    pub ik_rope_angles: BufId,
    pub kv_rows: BufId,
    pub tail_rows: BufId,
    pub zero_row: BufId,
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
            wy: WyInputs::declare(b, options),
            compact: b.input("compact_slots", U32, [seqs]),
            tail_indices: b.input("tail_indices", U32, [seqs]),
            ple_rows: b.input("in_ple_rows", U32, [t.clone(), 16.into()]),
            ple: ConvInputs::declare(b, "ple", tokens, seqs, 9),
            gdn: ConvInputs::declare(b, "gdn", tokens, seqs, 3),
            active: b.input("active", F32, [tokens]),
            matrix_sources: b.input("matrix_sources", U32, [(seqs + 1) * 256]),
            matrix_destinations: b.input("matrix_destinations", U32, [(seqs + 1) * 256]),
            rope_angles: b.input("in_rope_angles", F32, [t.clone(), 32.into()]),
            ik_rope_angles: b.input("in_ik_rope_angles", F32, [g.clone(), 32.into()]),
            kv_rows: b.input("kv_rows", U32, [t, 2.into()]),
            tail_rows: b.input("tail_rows", U32, [seqs]),
            zero_row: b.input("zero_row", U32, [1u64]),
            index_rows: b.input("index_rows", U32, [g, 4.into()]),
            index_sources: b.input("index_sources", U32, [groups]),
            last: b.input("index_last", U32, [seqs]),
            completed: b.input("completed", U32, [groups]),
            ik_rows: b.input("ik_rows", U32, [groups]),
            i_rows: b.input("i_rows", U32, [DimExpr::Const(32), max_groups.into()]),
            ranks: b.input("ranks", U32, [max_groups]),
            group_rows: b.input("group_rows", U32, [DimExpr::Const(32), stride.into()]),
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
            moe_ids: b.input(MOE_IDS, U32, [MAX_TILES]),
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
        .program_batch(DECODE, BatchRole::tokens_and_seqs(TOKENS, SEQS));
    for name in [
        MOE_IDS,
        CEIL_TILES,
        "gdn_chunk_rows",
        "gdn_sentinel",
        "gdn_tril",
        "gdn_indices",
        "gdn_chunk_ids",
        "gdn_chunk_slots",
        "gdn_reset_mask",
        "gdn_source_rows",
        "gdn_rows",
        "compact_slots",
        "tail_indices",
        "in_ple_rows",
        "active",
        "matrix_sources",
        "matrix_destinations",
        "in_rope_angles",
        "in_ik_rope_angles",
        "kv_rows",
        "tail_rows",
        "zero_row",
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
    pad_offset: u32,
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
    let mut result = Vec::with_capacity(s);
    let mut start = 0;
    let mut active = BTreeSet::new();
    let mut writers = BTreeSet::new();
    let mut readers = BTreeSet::new();
    let mut pad_pages = BTreeMap::new();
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
        let mut pad_offset = 0;
        for (j, &page) in row[..used].iter().enumerate() {
            if page >= options.kv_pool_pages {
                return None;
            }
            if slot == 0 {
                // A graph bucket can repeat one isolated page. KV scatter still
                // requires unique rows; at most 31 sequences share a 32-row page.
                let next = pad_pages.entry(page).or_insert(0);
                pad_offset = *next;
                *next += 1;
            } else if j < (base / 32) as usize {
                readers.insert(page);
            } else if !writers.insert(page) {
                return None;
            }
        }
        result.push(Segment {
            start,
            base,
            len,
            slot: if len == 0 { 0 } else { slot },
            pages: row,
            pad_offset,
        });
        start += len;
    }
    (start as usize == t
        && readers.is_disjoint(&writers)
        && pad_pages
            .keys()
            .all(|page| !readers.contains(page) && !writers.contains(page)))
    .then_some(result)
}

// Reserve compact slot zero. Each state row occupies two 8192-byte chunks.
// For parallel convolution the immutable history immediately follows packed rows.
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
    let mut sources = chunks();
    let mut tail = chunks();
    let mut destinations = chunks();
    let mut taps = Vec::with_capacity(if decode { 0 } else { t as usize * 4 });
    for (i, seg) in segments.iter().enumerate() {
        let compact = (i as u32 + 1) * depth;
        // j is shifted by depth, so negative relative indices do not underflow.
        let row = |j: u32| {
            if j < depth {
                t + compact + j
            } else {
                seg.start + j - depth
            }
        };
        if !decode {
            for r in 0..seg.len {
                taps.extend((0..4).map(|tap| row(r + tap * dilation)));
            }
        }
        for lag in 0..depth {
            for half in 0..2 {
                let code = seg.slot * CHUNK_STRIDE + 2 * lag + half;
                sources.push(if seg.slot != 0 && seg.base >= depth - lag {
                    code
                } else {
                    0
                });
                destinations.push(if seg.slot != 0 { code } else { 0 });
                let source = if decode {
                    compact + lag
                } else {
                    row(seg.len + lag)
                };
                tail.push(source * 2 + half);
            }
        }
    }
    for (suffix, values) in [
        ("sources", sources),
        ("tail", tail),
        ("destinations", destinations),
    ] {
        out.set_u32_slice(format!("{prefix}_{suffix}"), &values);
    }
    if !decode {
        out.set_u32_slice(format!("{prefix}_taps"), &taps);
    }
}

fn recurrent(out: &mut StepInputs, segments: &[Segment<'_>], t: u32, decode: bool) {
    let mut sources = vec![0; (segments.len() + 1) * 256];
    let mut destinations = vec![0; sources.len()];
    let mut indices = Vec::with_capacity(segments.len());
    let mut active = Vec::with_capacity(t as usize);
    for (i, seg) in segments.iter().enumerate() {
        active.extend(std::iter::repeat_n(
            f32::from(seg.slot != 0),
            seg.len as usize,
        ));
        indices.push(if decode {
            if seg.slot == 0 { 0 } else { i as u32 + 1 }
        } else if seg.len == 0 {
            ZERO_ROW
        } else {
            seg.start + seg.len - 1
        });
        if seg.slot != 0 {
            let start = (i + 1) * 256;
            for (c, dst) in destinations[start..start + 256].iter_mut().enumerate() {
                *dst = seg.slot * CHUNK_STRIDE + c as u32;
            }
            if seg.base != 0 {
                sources[start..start + 256].copy_from_slice(&destinations[start..start + 256]);
            }
        }
    }
    out.set_u32_slice(
        if decode {
            "compact_slots"
        } else {
            "tail_indices"
        },
        &indices,
    );
    out.set_u32_slice("matrix_sources", &sources);
    out.set_u32_slice("matrix_destinations", &destinations);
    out.set_f32_slice("active", &active);
    convolution(out, segments, t, "ple", 3, false);
    convolution(out, segments, t, "gdn", 1, decode);
}

// Concatenate the immutable lower-left block indices for half-widths 1 through 32.
fn wy_tables() -> &'static (Vec<f32>, Vec<u32>) {
    static TABLES: std::sync::OnceLock<(Vec<f32>, Vec<u32>)> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let tril = (0..CHUNK * CHUNK)
            .map(|i| f32::from(i / CHUNK >= i % CHUNK))
            .collect();
        let mut indices = Vec::with_capacity(2016);
        for n in [1, 2, 4, 8, 16, 32] {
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
    let depths = segments
        .iter()
        .map(|s| (s.len as usize).div_ceil(CHUNK))
        .max()
        .unwrap_or(0);
    let mut chunk_rows = Vec::new();
    let mut ids = vec![0; limit * DEPTH_SLOTS];
    let mut slots = vec![0; ids.len()];
    let mut resets = vec![0; ids.len()];
    let mut source_rows = vec![0; limit * DEPTH_ROWS];
    let mut rows = vec![0; source_rows.len()];
    for d in 0..limit {
        let (mut seqs, mut valid) = (0, 0);
        let offset = d * CHUNK;
        for (s, seg) in segments.iter().enumerate() {
            let len = (seg.len as usize).saturating_sub(offset).min(CHUNK);
            if len == 0 {
                continue;
            }
            let slot = d * DEPTH_SLOTS + seqs;
            ids[slot] = (chunk_rows.len() / CHUNK) as u32;
            slots[slot] = s as u32 + 1;
            resets[slot] = u32::from(seg.base == 0 && d == 0);
            for t in 0..len {
                let at = d * DEPTH_ROWS + valid;
                let row = seg.start + (offset + t) as u32;
                chunk_rows.push(row);
                source_rows[at] = (seqs * CHUNK + t) as u32;
                rows[at] = row;
                valid += 1;
            }
            chunk_rows.resize(chunk_rows.len() + CHUNK - len, tokens);
            seqs += 1;
        }
        // Inactive depths are guarded off; native dimensions always remain positive.
        out.set_var(format!("gdn_seqs_{d}"), seqs.max(1) as u64);
        out.set_var(format!("gdn_valid_{d}"), valid.max(1) as u64);
    }
    let (tril, indices) = wy_tables();
    out.set_var(DEPTHS, depths as u64);
    out.set_var(CHUNKS, (chunk_rows.len() / CHUNK) as u64);
    out.set_f32_slice("gdn_tril", tril);
    out.set_u32_slice("gdn_indices", indices);
    out.set_u32_slice("gdn_chunk_rows", &chunk_rows);
    out.set_u32_slice("gdn_sentinel", &[tokens]);
    out.set_u32_slice("gdn_chunk_ids", &ids);
    out.set_u32_slice("gdn_chunk_slots", &slots);
    out.set_u32_slice("gdn_reset_mask", &resets);
    out.set_u32_slice("gdn_source_rows", &source_rows);
    out.set_u32_slice("gdn_rows", &rows);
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
    let mut indices = vec![0; seqs * SPLITS * GROUPS];
    let mut lens = vec![0; seqs * SPLITS];
    for (t, &len) in lengths.iter().enumerate() {
        for rank in 0..len.div_ceil(4) {
            let split = t * SPLITS + rank as usize % SPLITS;
            indices[split * GROUPS + rank as usize / SPLITS] = rank;
            lens[split] += (len - 4 * rank).min(4);
        }
    }
    // Attention requires a nonempty row: a dummy split reads key zero, then
    // receives exactly zero mass in the merge, including for a one-key row.
    let active: Vec<_> = lens.iter().map(|&n| u32::from(n != 0)).collect();
    for n in &mut lens {
        *n = (*n).max(1);
    }
    out.set_u32_slice("split_indices", &indices);
    out.set_u32_slice("split_kv_lens", &lens);
    out.set_u32_slice("split_active", &active);
}

// Start with a recycled StepInputs payload. Supplying a fresh Vec via set_bytes
// would grow the runner's recycled buffer pool on every decode step.
fn group_table(
    out: &mut StepInputs,
    name: &str,
    segments: &[Segment<'_>],
    stride: usize,
    scale: u32,
) {
    out.set_u32_slice(name, &[]);
    let rows = out.buffers.entry(name.to_owned()).or_default();
    rows.resize(32 * stride * 4, 0);
    for (s, seg) in segments.iter().enumerate() {
        if seg.len == 0 {
            continue;
        }
        // Partial groups have a separate tail code, possibly past the last column.
        for g in 0..((seg.base + seg.len) / 4) as usize {
            let code = scale * seg.pages[g / 8] + (g % 8) as u32;
            let at = (s * stride + g) * 4;
            rows[at..at + 4].copy_from_slice(&code.to_le_bytes());
        }
    }
}

fn attention(
    out: &mut StepInputs,
    segments: &[Segment<'_>],
    positions: &[u32],
    context: usize,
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
        .min(score_capacity(context));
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
        let tail = 126064 * seg.slot;
        tail_rows.push(tail);
        if seg.len == 0 {
            last.push(0);
            continue;
        }
        let end = seg.base + seg.len;
        for p in seg.base..end {
            let page = seg.pages[(p / 32) as usize];
            let r = p % 32;
            let k = 660 * page + r + seg.pad_offset;
            kv_rows.extend([k, k + 32]);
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
        out.set_u32_slice("zero_row", &[ZERO_ROW]);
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

fn grouped_inputs(out: &mut StepInputs) {
    static TABLES: std::sync::OnceLock<(Vec<u32>, Vec<f32>)> = std::sync::OnceLock::new();
    let (ids, ceil_tiles) = TABLES.get_or_init(|| {
        (
            (0..MAX_TILES as u32).collect(),
            (0..TILE_COUNTS).map(|n| n.div_ceil(32) as f32).collect(),
        )
    });
    out.set_u32_slice(MOE_IDS, ids);
    out.set_f32_slice(CEIL_TILES, ceil_tiles);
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
    out.set_u32_slice(PAGES, &batch.page_tables[KV]);
    out.set_u32_slice(SLOTS, slots);
    out.set_u32_slice(IDS, &batch.tokens);
    out.set_u32_slice(POSITIONS, &batch.positions);
    out.set_u32_slice(INDICES, &batch.token_seq_indices);
    out.set_u32_slice(LENGTHS, &batch.seq_lens);
    out.set_u32_slice(QUERIES, &batch.query_lens);
    out.set_u32_slice("in_ple_rows", &rows);
    recurrent(out, &segments, batch.tokens.len() as u32, decode);
    let program = if decode {
        DECODE
    } else {
        wy_inputs(
            out,
            &segments,
            batch.tokens.len() as u32,
            config.runtime.max_batch_tokens,
        );
        if batch.tokens.len().is_multiple_of(16) {
            grouped_inputs(out);
            PREFILL_GROUPED
        } else {
            PREFILL
        }
    };
    attention(
        out,
        &segments,
        &batch.positions,
        config.runtime.max_model_len,
        decode,
    );
    *current = next;
    StepDispatch::program(program)
}
