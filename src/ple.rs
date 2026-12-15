//! The three small I64 hash parameters stay on the host. The FP8 table is still a
//! direct checkpoint binding and never traverses this parser.
use crate::config::{EOS_IDS, MAX_SEQ_SLOTS, VOCAB};
use makos::Diagnostic;
use makos::model::StepBatch;
use serde_json::Value;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

const SENTINEL: u32 = EOS_IDS[0];
const TABLE_ROWS: u64 = 160_003_584;
const PREFIX: &str = "model.language_model.layers.1.ple.ple_embedding";

#[derive(Clone, Debug)]
pub(crate) struct HashParameters {
    multipliers: [u64; 3],
    offsets: [u64; 16],
    sizes: [u64; 16],
}

// Checkpoint values for weightless graph construction and CPU fixtures. Inference
// always uses the tensors read by from_hf_config, even when a shard was repacked.
impl Default for HashParameters {
    fn default() -> Self {
        let sizes = [
            10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
            10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
        ];
        Self {
            multipliers: [23703573157769, 20109073645365, 8052911324071],
            offsets: std::array::from_fn(|i| sizes[..i].iter().sum()),
            sizes,
        }
    }
}

fn invalid(name: &str, actual: impl ToString) -> Diagnostic {
    Diagnostic::weight_artifact(
        name,
        "bounded I64 PLE metadata",
        actual.to_string(),
        "invalid n-gram hash parameters",
    )
}

fn tensor<const N: usize>(dir: &Path, index: &Value, suffix: &str) -> Result<[u64; N], Diagnostic> {
    let name = format!("{PREFIX}.{suffix}");
    let shard = index["weight_map"][&name]
        .as_str()
        .filter(|s| {
            Path::new(s).file_name().and_then(|n| n.to_str()) == Some(*s)
                && s.ends_with(".safetensors")
        })
        .ok_or_else(|| invalid(&name, "missing shard name"))?;
    let io = |e: std::io::Error| invalid(&name, e);
    let mut file = File::open(dir.join(shard)).map_err(io)?;
    let mut bytes = [0; 8];
    file.read_exact(&mut bytes).map_err(io)?;
    let n = u64::from_le_bytes(bytes);
    if !(1..=100_000_000).contains(&n) {
        return Err(invalid(&name, n));
    }
    let mut header = vec![0; n as usize];
    file.read_exact(&mut header).map_err(io)?;
    let header: Value = serde_json::from_slice(&header).map_err(|e| invalid(&name, e))?;
    let tensor = &header[&name];
    let [start, end]: [u64; 2] =
        serde_json::from_value(tensor["data_offsets"].clone()).map_err(|e| invalid(&name, e))?;
    if tensor["dtype"] != "I64"
        || tensor["shape"] != serde_json::json!([N])
        || end.checked_sub(start) != Some(8 * N as u64)
        || end > file.metadata().map_err(io)?.len().saturating_sub(n + 8)
    {
        return Err(invalid(&name, tensor));
    }
    file.seek(SeekFrom::Start(8 + n + start)).map_err(io)?;
    let mut values = [0; N];
    for value in &mut values {
        file.read_exact(&mut bytes).map_err(io)?;
        *value = u64::from_le_bytes(bytes);
    }
    Ok(values)
}

impl HashParameters {
    pub fn load(dir: &Path) -> Result<Self, Diagnostic> {
        let index =
            fs::read(dir.join("model.safetensors.index.json")).map_err(|e| invalid(PREFIX, e))?;
        let index: Value = serde_json::from_slice(&index).map_err(|e| invalid(PREFIX, e))?;
        let params = Self {
            multipliers: tensor(dir, &index, "layer_multipliers")?,
            offsets: tensor(dir, &index, "ngram_heads_offsets")?,
            sizes: tensor(dir, &index, "ngram_heads_vocab_sizes")?,
        };
        for (&start, &size) in params.offsets.iter().zip(&params.sizes) {
            if size == 0 || start.checked_add(size).is_none_or(|end| end > TABLE_ROWS) {
                return Err(invalid(PREFIX, format!("offset={start}, size={size}")));
            }
        }
        Ok(params)
    }

    fn append(&self, rows: &mut Vec<u32>, [older, prev]: [u32; 2], token: u32) {
        let [m0, m1, m2] = self.multipliers;
        let older = if prev == SENTINEL { SENTINEL } else { older };
        let pair = u64::from(token).wrapping_mul(m0) ^ u64::from(prev).wrapping_mul(m1);
        let triple = pair ^ u64::from(older).wrapping_mul(m2);
        for j in 0..16 {
            let hash = if j < 8 { pair } else { triple };
            rows.push((self.offsets[j] + hash % self.sizes[j]) as u32);
        }
    }
}

#[derive(Clone, Copy, Default)]
struct History {
    end: u32,
    ids: [u32; 2],
}

#[derive(Clone)]
pub(crate) struct SlotHistory([History; MAX_SEQ_SLOTS as usize]);

impl Default for SlotHistory {
    fn default() -> Self {
        Self([History::default(); MAX_SEQ_SLOTS as usize])
    }
}

impl SlotHistory {
    pub fn rows(
        &mut self,
        params: &HashParameters,
        batch: &StepBatch,
        slots: &[u32],
    ) -> Option<Vec<u32>> {
        let mut rows = Vec::with_capacity(batch.tokens.len() * 16);
        let mut tokens = batch.tokens.iter();
        for (s, &slot) in slots.iter().enumerate() {
            let query = batch.query_lens[s];
            if query == 0 {
                continue;
            }
            if slot == 0 {
                for &token in tokens.by_ref().take(query as usize) {
                    params.append(&mut rows, [SENTINEL; 2], token);
                }
                continue;
            }
            let history = &mut self.0[slot as usize];
            let start = batch.seq_lens[s] - query;
            let mut ids = if start == 0 {
                [SENTINEL; 2]
            } else if let Some((payload, hydrated)) = batch.seq_custom_inputs.get(s).and_then(|m| {
                m.get("prefix_tail_tokens_u32")
                    .map(|v| (v, true))
                    .or_else(|| m.get("ple_prev_ids").map(|v| (v, false)))
            }) {
                let (older, prev) = payload.split_at_checked(4)?;
                let ids = [
                    u32::from_le_bytes(older.try_into().ok()?),
                    u32::from_le_bytes(prev.try_into().ok()?),
                ]
                .map(|v| {
                    if hydrated && v == u32::MAX {
                        SENTINEL
                    } else {
                        v
                    }
                });
                if ids.iter().any(|&v| u64::from(v) >= VOCAB) || (start == 1 && ids[0] != SENTINEL)
                {
                    return None;
                }
                ids
            } else if history.end == start {
                history.ids
            } else {
                return None;
            };
            for &token in tokens.by_ref().take(query as usize) {
                params.append(&mut rows, ids, token);
                ids = [ids[1], token];
            }
            *history = History {
                end: batch.seq_lens[s],
                ids,
            };
        }
        Some(rows)
    }
}
