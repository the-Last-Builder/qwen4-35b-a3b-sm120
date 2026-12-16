//! Fixed checkpoint contract and independently tunable runtime capacity.
use crate::ple::HashParameters;
use std::env;
use std::path::Path;
use std::str::FromStr;

use makos::model::Capabilities;
use makos::{Diagnostic, VerifyErrors};
use serde_json::{Value, json};

pub const VOCAB: u64 = 248_320;
pub const HIDDEN: u64 = 2048;
pub const STREAMS: u64 = 4;
pub const WIDTH: u64 = HIDDEN * STREAMS;
pub const LAYERS: usize = 40;
pub const PLE_LAYER: usize = 1;
pub const EXPERTS: u64 = 256;
pub(crate) const MAX_BATCH_TOKENS: u64 = 8192;
pub(crate) const MAX_BATCH_SEQS: usize = 96;
pub(crate) const MAX_SEQ_SLOTS: u32 = 256;
pub(crate) const MAX_KV_PAGES: u32 = 262_144;
pub const CONTEXT: usize = 1_048_576;
pub const EOS_IDS: [u32; 2] = [248_044, 248_046];

pub fn is_qsa(layer: usize) -> bool {
    (layer + 1).is_multiple_of(4)
}

/// This package has one compiled architecture. Reject incompatible checkpoints before loading weights.
#[derive(Clone, Debug, Default)]
pub struct Qwen4Config {
    pub runtime: RuntimeOptions,
    pub(crate) ple: HashParameters,
}

impl Qwen4Config {
    pub fn weightless(runtime: RuntimeOptions) -> Self {
        Self {
            runtime,
            ..Self::default()
        }
    }

    pub fn from_hf_config(path: &Path, runtime: RuntimeOptions) -> Result<Self, VerifyErrors> {
        let data = std::fs::read(path).map_err(|err| {
            Diagnostic::weight_artifact(
                path.display().to_string(),
                "readable config.json",
                err.to_string(),
                "cannot read checkpoint configuration",
            )
        })?;
        let actual: Value = serde_json::from_slice(&data).map_err(|err| {
            Diagnostic::verify(
                path.display().to_string(),
                "JSON object",
                err.to_string(),
                "invalid checkpoint configuration",
            )
        })?;
        Self::validate_checkpoint(&actual)?;
        let ple = HashParameters::load(path.parent().unwrap_or(Path::new(".")))?;
        Ok(Self { runtime, ple })
    }

    fn validate_checkpoint(actual: &Value) -> Result<(), VerifyErrors> {
        let layers: Vec<_> = (0..LAYERS)
            .map(|i| {
                if is_qsa(i) {
                    "full_attention"
                } else {
                    "linear_attention"
                }
            })
            .collect();
        let expected = json!({
            "model_type": "qwen4_moe",
            "text_config": {
                "model_type": "qwen4_moe_text", "dtype": "bfloat16", "hidden_size": HIDDEN,
                "num_hidden_layers": LAYERS, "layer_types": layers, "vocab_size": VOCAB,
                "max_position_embeddings": CONTEXT, "hidden_act": "silu", "attention_bias": false,
                "rms_norm_eps": 1e-6, "hc_count": STREAMS, "hc_lowrank": 256, "eos_token_id": EOS_IDS[0],
                "linear_conv_kernel_dim": 4, "linear_num_key_heads": 16, "linear_num_value_heads": 32,
                "linear_key_head_dim": 128, "linear_value_head_dim": 128, "mamba_ssm_dtype": "float32"
            },
            "quantization_config": { "quant_method": "fp8", "weight_block_size": [128,128], "activation_scheme": "dynamic" }
        });
        let sparse = json!({
                "head_dim": 256, "num_attention_heads": 16, "num_key_value_heads": 2,
                "indexer_budget": 2048, "indexer_compress_ratio": 4, "indexer_n_heads": 4,
                "indexer_kv_heads": 1, "indexer_head_dim": 128, "output_gate_type": "sigmoid",
                "rope_parameters": { "rope_theta": 10000000, "partial_rotary_factor": 0.25, "rope_type": "default" },
                "num_experts": EXPERTS, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
                "shared_expert_intermediate_size": 512, "ple_layer_ids": [PLE_LAYER+1],
                "ple_embed_dim": HIDDEN, "ple_conv_kernel_size": 4, "ngram_size": 3,
                "heads_per_ngram": 8, "split_ngram_parts": 128, "ngram_vocab_size_base": 10000000,
                "make_ngram_vocab_size_divisible_by": 512, "tie_word_embeddings": false
        });
        fn compare(path: &str, expected: &Value, actual: &Value, errors: &mut VerifyErrors) {
            if let Some(fields) = expected.as_object() {
                for (key, value) in fields {
                    compare(&format!("{path}.{key}"), value, &actual[key], errors);
                }
            } else if expected != actual {
                errors.push(Diagnostic::verify(
                    path,
                    expected.to_string(),
                    actual.to_string(),
                    "incompatible with the compiled text kernels",
                ));
            }
        }
        let mut errors = VerifyErrors::new();
        compare("config", &expected, actual, &mut errors);
        compare(
            "config.text_config",
            &sparse,
            &actual["text_config"],
            &mut errors,
        );
        if let Some(norm) = actual["text_config"].get("norm_topk_prob") {
            compare(
                "config.text_config.norm_topk_prob",
                &Value::Bool(true),
                norm,
                &mut errors,
            );
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    pub fn validate(&self) -> Result<(), Diagnostic> {
        let r = self.runtime;
        if !(1..=CONTEXT).contains(&r.max_model_len) {
            return Err(Diagnostic::verify(
                "max_model_len",
                format!("1..={CONTEXT}"),
                r.max_model_len.to_string(),
                "invalid serving context limit",
            ));
        }
        if r.max_batch_seqs == 0
            || r.max_batch_seqs > r.max_batch_tokens
            || r.max_batch_tokens > MAX_BATCH_TOKENS as usize
        {
            return Err(Diagnostic::verify(
                "batch limits",
                format!("1 <= seqs <= tokens <= {MAX_BATCH_TOKENS}"),
                format!("seqs={}, tokens={}", r.max_batch_seqs, r.max_batch_tokens),
                "invalid packed batch limits",
            ));
        }
        if r.kv_pool_pages > MAX_KV_PAGES
            || !(2..=MAX_SEQ_SLOTS).contains(&r.per_seq_slots)
            || r.max_batch_seqs > MAX_BATCH_SEQS
            || r.max_batch_seqs >= r.per_seq_slots as usize
        {
            return Err(Diagnostic::verify(
                "state capacity",
                format!(
                    "0 (auto) or 1..={MAX_KV_PAGES} pages, 2..={MAX_SEQ_SLOTS} slots, at most {MAX_BATCH_SEQS} sequences and fewer sequences than slots"
                ),
                format!(
                    "pages={}, slots={}, seqs={}",
                    r.kv_pool_pages, r.per_seq_slots, r.max_batch_seqs
                ),
                "certified state views reserve slot zero",
            ));
        }
        Ok(())
    }

    pub fn capabilities(&self) -> Capabilities {
        Capabilities {
            supports_sampling: true,
            supports_logprobs: false,
            supports_logit_mask: false,
            max_context_tokens: self.runtime.max_model_len,
            tool_parser_hint: None,
            requires_turn_boundaries: true,
            max_speculative_tokens: 0,
            supported_modalities: vec![],
            batch_invariant: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct RuntimeOptions {
    pub ple_on_host: bool,
    pub max_model_len: usize,
    pub max_batch_tokens: usize,
    pub max_batch_seqs: usize,
    pub kv_pool_pages: u32,
    pub per_seq_slots: u32,
    pub dram_frames: Option<u32>,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            ple_on_host: false,
            max_model_len: 16_384,
            max_batch_tokens: MAX_BATCH_TOKENS as usize,
            max_batch_seqs: 64,
            kv_pool_pages: 0,
            per_seq_slots: 128,
            dram_frames: None,
        }
    }
}

impl RuntimeOptions {
    // Auto mode has no device sample on the CPU. The GPU runner owns the page
    // table and replaces this certified upper bound with the live capacity.
    pub(crate) fn page_bound(self) -> u32 {
        if self.kv_pool_pages == 0 {
            MAX_KV_PAGES
        } else {
            self.kv_pool_pages
        }
    }

    pub fn from_env() -> Result<Self, Diagnostic> {
        fn read<T: FromStr>(name: &str) -> Result<Option<T>, Diagnostic> {
            let Some(value) = env::var_os(name) else {
                return Ok(None);
            };
            value.to_string_lossy().parse().map(Some).map_err(|_| {
                Diagnostic::caller_api(
                    name,
                    "unsigned integer",
                    value.to_string_lossy(),
                    "invalid runtime setting",
                )
            })
        }
        let defaults = Self::default();
        let ple_on_host = match env::var_os("QWEN4_PLE_ON_HOST")
            .as_deref()
            .and_then(|s| s.to_str())
        {
            None | Some("0" | "false") => false,
            Some("1" | "true") => true,
            Some(value) => {
                return Err(Diagnostic::caller_api(
                    "QWEN4_PLE_ON_HOST",
                    "0/1 or false/true",
                    value,
                    "invalid PLE placement",
                ));
            }
        };
        Ok(Self {
            ple_on_host,
            max_model_len: read("MAKOS_MAX_MODEL_LEN")?.unwrap_or(defaults.max_model_len),
            max_batch_tokens: read("MAKOS_MAX_BATCH_TOKENS")?.unwrap_or(defaults.max_batch_tokens),
            max_batch_seqs: read("MAKOS_MAX_BATCH_SEQS")?.unwrap_or(defaults.max_batch_seqs),
            kv_pool_pages: read("MAKOS_KV_POOL_PAGES")?.unwrap_or(defaults.kv_pool_pages),
            per_seq_slots: read("MAKOS_PER_SEQ_SLOTS")?.unwrap_or(defaults.per_seq_slots),
            dram_frames: read("MAKOS_DRAM_FRAMES")?,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkpoint_reports_independent_geometry_mismatches() {
        let errors = Qwen4Config::validate_checkpoint(&json!({"text_config":{"hidden_size":4096}}))
            .unwrap_err();
        for name in [
            "config.text_config.hidden_size",
            "config.quantization_config.weight_block_size",
        ] {
            assert!(errors.diagnostics.iter().any(|d| d.subject == name));
        }
    }

    #[test]
    fn batch_limit_respects_certified_indexed_views() {
        let mut cfg = Qwen4Config::default();
        cfg.runtime.max_batch_tokens = 8192;
        cfg.runtime.max_batch_seqs = 96;
        cfg.validate().unwrap();
        cfg.runtime.max_batch_tokens += 1;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn automatic_pool_defaults_and_certified_limits() {
        let mut cfg = Qwen4Config::default();
        let r = cfg.runtime;
        assert_eq!((r.kv_pool_pages, r.per_seq_slots), (0, 128));
        assert_eq!(
            (r.max_batch_tokens, r.max_batch_seqs, r.max_model_len),
            (8192, 64, 16_384)
        );
        cfg.validate().unwrap();
        for (seqs, slots) in [(31, 32), (96, 97), (96, 160), (96, 256)] {
            cfg.runtime.max_batch_seqs = seqs;
            cfg.runtime.per_seq_slots = slots;
            cfg.validate().unwrap();
        }
        for (pages, slots, seqs) in [(262_145, 32, 31), (0, 1, 1), (0, 257, 31), (0, 256, 97)] {
            cfg.runtime.kv_pool_pages = pages;
            cfg.runtime.per_seq_slots = slots;
            cfg.runtime.max_batch_seqs = seqs;
            assert!(cfg.validate().is_err());
        }
    }

    #[test]
    fn reserved_slot_is_not_a_sequence() {
        let mut cfg = Qwen4Config::default();
        cfg.runtime.per_seq_slots = cfg.runtime.max_batch_seqs as u32;
        assert!(cfg.validate().is_err());
    }
}
