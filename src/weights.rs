//! Checkpoint names, shapes, bindings and graph handles are declared together.
use crate::config::{EXPERTS, HIDDEN, LAYERS, PLE_LAYER, VOCAB, WIDTH, is_qsa};
use makos::step::{BufId, DType, StepBuilder};
use makos::weights::{WeightBind, WeightBindings};
use std::collections::BTreeSet;

const LM: &str = "model.language_model";
const EP: &str = "ep";

#[derive(Clone, Copy)]
pub struct Linear {
    pub weight: BufId,
    pub n: u64,
    pub k: u64,
}

pub struct Mixer {
    pub norm: BufId,
    pub down: Linear,
    pub up: Linear,
}

pub struct Connection {
    pub mixer: Mixer,
    pub inject: Linear,
}

pub struct Ple {
    pub table: BufId,
    pub scale: BufId,
    pub key: Linear,
    pub value: Linear,
    pub key_norm: BufId,
    pub query_norm: BufId,
    pub conv_norm: BufId,
    pub conv: BufId,
}

pub struct Gdn {
    pub qkv: Linear,
    pub z: Linear,
    pub a: Linear,
    pub b: Linear,
    pub conv: BufId,
    pub a_log: BufId,
    pub dt_bias: BufId,
    pub norm: BufId,
    pub out: Linear,
}

pub struct Qsa {
    pub q: Linear,
    pub k: Linear,
    pub v: Linear,
    pub index: Linear,
    pub q_norm: BufId,
    pub k_norm: BufId,
    pub iq_norm: BufId,
    pub ik_norm: BufId,
    pub out: Linear,
}

pub enum Attention {
    Gdn(Gdn),
    Qsa(Qsa),
}

pub struct ExpertProjection {
    pub weight: BufId,
    pub scale: BufId,
}

pub struct Moe {
    pub router: Linear,
    pub gate: ExpertProjection,
    pub up: ExpertProjection,
    pub down: ExpertProjection,
    pub shared_gate: Linear,
    pub shared_up: Linear,
    pub shared_down: Linear,
    pub shared_router: Linear,
}

pub struct Layer {
    pub attn_connection: Connection,
    pub attention: Attention,
    pub mlp_connection: Connection,
    pub moe: Moe,
}

pub struct Weights {
    pub embedding: BufId,
    pub ple: Ple,
    pub layers: Vec<Layer>,
    pub mixer: Mixer,
    pub head: Linear,
    pub projection_shapes: BTreeSet<[u64; 2]>,
}

struct Checkpoint<'a> {
    graph: &'a mut StepBuilder,
    bindings: WeightBindings,
    projection_shapes: BTreeSet<[u64; 2]>,
}

impl Checkpoint<'_> {
    fn tensor(&mut self, prefix: &str, suffix: &str, dtype: DType, shape: &[u64]) -> BufId {
        let name = format!("{prefix}.{suffix}");
        let id = self.graph.weight(&name, dtype, shape.iter().copied());
        self.bindings
            .bindings
            .insert(name.clone(), WeightBind::tensor(name));
        id
    }

    fn bf16(&mut self, prefix: &str, suffix: &str, shape: &[u64]) -> BufId {
        self.tensor(prefix, suffix, DType::BF16, shape)
    }

    fn linear(&mut self, prefix: &str, projection: &str, n: u64, k: u64) -> Linear {
        self.linear_weight(prefix, &format!("{projection}.weight"), n, k)
    }

    fn linear_weight(&mut self, prefix: &str, suffix: &str, n: u64, k: u64) -> Linear {
        self.projection_shapes.insert([n, k]);
        Linear {
            weight: self.bf16(prefix, suffix, &[n, k]),
            n,
            k,
        }
    }

    fn mixer(&mut self, path: &str) -> Mixer {
        Mixer {
            norm: self.bf16(path, "hc_norm.weight", &[WIDTH]),
            down: self.linear(path, "input_mix_weight_down", 256, WIDTH),
            up: self.linear(path, "input_mix_weight_up", WIDTH, 256),
        }
    }

    fn connection(&mut self, path: &str) -> Connection {
        Connection {
            mixer: self.mixer(path),
            inject: self.linear(path, "block_inject_weight", 4, WIDTH),
        }
    }

    fn ple(&mut self, on_host: bool) -> Ple {
        let path = format!("{LM}.layers.{PLE_LAYER}.ple");
        let embedding = format!("{path}.ple_embedding");
        let name = format!("{embedding}.ngram_embedding");
        let shards = (0..128)
            .map(|i| WeightBind::tensor(format!("{name}.shard_{i}.weight")))
            .collect();
        let shape = [128 * 1_250_028, 128];
        let table = if on_host {
            self.graph.host_weight(&name, DType::FP8E4M3, shape)
        } else {
            self.graph.weight(&name, DType::FP8E4M3, shape)
        };
        self.bindings
            .bindings
            .insert(name.clone(), WeightBind::concat(0, shards));
        Ple {
            table,
            scale: self.bf16(&name, "weight_scale", &[1]),
            key: self.linear(&path, "key_proj", WIDTH, HIDDEN),
            value: self.linear(&path, "value_proj", HIDDEN, HIDDEN),
            key_norm: self.bf16(&path, "norm_key.weight", &[WIDTH]),
            query_norm: self.bf16(&path, "norm_query.weight", &[WIDTH]),
            conv_norm: self.bf16(&path, "norm_conv.weight", &[WIDTH]),
            conv: self.bf16(&path, "conv1d.weight", &[WIDTH, 1, 4]),
        }
    }

    fn gdn(&mut self, path: &str) -> Gdn {
        Gdn {
            qkv: self.linear(path, "in_proj_qkv", 8192, HIDDEN),
            z: self.linear(path, "in_proj_z", 4096, HIDDEN),
            a: self.linear(path, "in_proj_a", 32, HIDDEN),
            b: self.linear(path, "in_proj_b", 32, HIDDEN),
            conv: self.bf16(path, "conv1d.weight", &[8192, 1, 4]),
            a_log: self.bf16(path, "A_log", &[32]),
            dt_bias: self.bf16(path, "dt_bias", &[32]),
            norm: self.bf16(path, "norm.weight", &[128]),
            out: self.linear(path, "out_proj", HIDDEN, 4096),
        }
    }

    fn qsa(&mut self, path: &str) -> Qsa {
        Qsa {
            q: self.linear(path, "q_proj", 8192, HIDDEN),
            k: self.linear(path, "k_proj", 512, HIDDEN),
            v: self.linear(path, "v_proj", 512, HIDDEN),
            index: self.linear(path, "indexer.index_qk_proj", 640, HIDDEN),
            q_norm: self.bf16(path, "q_norm.weight", &[256]),
            k_norm: self.bf16(path, "k_norm.weight", &[256]),
            iq_norm: self.bf16(path, "indexer.q_layernorm.weight", &[128]),
            ik_norm: self.bf16(path, "indexer.k_layernorm.weight", &[128]),
            out: self.linear(path, "o_proj", HIDDEN, 4096),
        }
    }

    fn experts(&mut self, path: &str, projection: &str, n: u64, k: u64) -> ExpertProjection {
        // Concatenate in numeric expert order, not lexicographic safetensors key order.
        let mut bind = |suffix: &str, dtype, rows, columns| {
            let name = format!("{path}.experts.{projection}.{suffix}");
            let tensors = (0..EXPERTS)
                .map(|e| WeightBind::tensor(format!("{path}.experts.{e}.{projection}.{suffix}")))
                .collect();
            let id = self.graph.weight(&name, dtype, [EXPERTS * rows, columns]);
            self.bindings
                .bindings
                .insert(name, WeightBind::concat(0, tensors).shard(EP, 0));
            id
        };
        ExpertProjection {
            weight: bind("weight", DType::FP8E4M3, n, k),
            scale: bind("weight_scale_inv", DType::F32, n / 128, k / 128),
        }
    }

    fn moe(&mut self, path: &str) -> Moe {
        Moe {
            router: self.linear(path, "gate", EXPERTS, HIDDEN),
            gate: self.experts(path, "gate_proj", 512, HIDDEN),
            up: self.experts(path, "up_proj", 512, HIDDEN),
            down: self.experts(path, "down_proj", HIDDEN, 512),
            shared_gate: self.linear(path, "shared_expert.gate_proj", 512, HIDDEN),
            shared_up: self.linear(path, "shared_expert.up_proj", 512, HIDDEN),
            shared_down: self.linear(path, "shared_expert.down_proj", HIDDEN, 512),
            shared_router: self.linear(path, "shared_expert_gate", 1, HIDDEN),
        }
    }

    fn layer(&mut self, i: usize) -> Layer {
        let path = format!("{LM}.layers.{i}");
        Layer {
            attn_connection: self.connection(&format!("{path}.attn_hyper_connection")),
            attention: if is_qsa(i) {
                Attention::Qsa(self.qsa(&format!("{path}.self_attn")))
            } else {
                Attention::Gdn(self.gdn(&format!("{path}.linear_attn")))
            },
            mlp_connection: self.connection(&format!("{path}.mlp_hyper_connection")),
            moe: self.moe(&format!("{path}.mlp")),
        }
    }
}

pub fn declare(graph: &mut StepBuilder, ple_on_host: bool) -> (Weights, WeightBindings) {
    graph.group(EP, 1);
    let mut c = Checkpoint {
        graph,
        bindings: WeightBindings::new(),
        projection_shapes: BTreeSet::new(),
    };
    let weights = Weights {
        embedding: c.bf16(LM, "embed_tokens.weight", &[VOCAB, HIDDEN]),
        ple: c.ple(ple_on_host),
        layers: (0..LAYERS).map(|i| c.layer(i)).collect(),
        mixer: c.mixer(&format!("{LM}.hyper_connection_mixer")),
        head: c.linear_weight("lm_head", "weight", VOCAB, HIDDEN),
        projection_shapes: c.projection_shapes,
    };
    (weights, c.bindings)
}
