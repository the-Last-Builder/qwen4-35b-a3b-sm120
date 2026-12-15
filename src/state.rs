//! VMM planes. The builder aligns physical frames; call sites offset only the first frame.
use crate::config::{CONTEXT, LAYERS, WIDTH};
use makos::step::{StateId, StepBuilder};

pub const KV: &str = "qsa_kv";
pub const SEQUENCE: &str = "seq_state";
pub const TOKENS_PER_PAGE: u32 = 32;
pub const PAGES_PER_SEQUENCE: u64 = (CONTEXT as u64).div_ceil(TOKENS_PER_PAGE as u64);
pub(crate) const QSA_LAYERS: u64 = LAYERS as u64 / 4;
pub(crate) const GDN_LAYERS: u64 = LAYERS as u64 - QSA_LAYERS;
const KV_TOKEN: u64 = 2 * 2 * 256 * 2 + 128 * 2 / 4;
pub(crate) const KV_LAYER: u64 = TOKENS_PER_PAGE as u64 * KV_TOKEN;
pub(crate) const MATRIX_HEAD: u64 = 128 * 128 * 4;
pub(crate) const MATRIX_LAYER: u64 = 32 * MATRIX_HEAD;
pub(crate) const CONV_LAYER: u64 = 3 * WIDTH * 2;
pub(crate) const CONV: u64 = GDN_LAYERS * MATRIX_LAYER;
pub(crate) const PLE_HISTORY: u64 = CONV + GDN_LAYERS * CONV_LAYER;
pub(crate) const PLE_CONV: u64 = PLE_HISTORY + (2_u64 * 4).next_multiple_of(128);
pub(crate) const INDEX_TAIL: u64 = PLE_CONV + 9 * WIDTH * 2;
pub(crate) const INDEX_LAYER: u64 = 128 * 4;
// Physical head IDs must index disjoint 64 KiB regions across slot boundaries.
pub(crate) const SEQUENCE_BYTES: u64 =
    (INDEX_TAIL + QSA_LAYERS * INDEX_LAYER).next_multiple_of(MATRIX_HEAD);

pub(crate) struct State {
    pub kv: StateId,
    pub sequence: StateId,
}

impl State {
    pub fn declare(b: &mut StepBuilder) -> Self {
        Self {
            kv: b.paged_state(KV, KV_TOKEN * QSA_LAYERS, TOKENS_PER_PAGE),
            sequence: b.per_seq_state(SEQUENCE, SEQUENCE_BYTES),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn vmm_strides_and_offsets_match_kernel_abi() {
        let mut b = StepBuilder::new();
        State::declare(&mut b);
        assert_eq!(b.paged_frame_bytes().unwrap(), Some(675840));
        assert_eq!(b.per_seq_frame_bytes().unwrap(), Some(64_552_960));
        assert_eq!(
            [
                KV_LAYER,
                CONV,
                PLE_HISTORY,
                PLE_CONV,
                INDEX_TAIL,
                SEQUENCE_BYTES
            ],
            [67584, 62914560, 64389120, 64389248, 64536704, 64552960]
        );
    }
}
