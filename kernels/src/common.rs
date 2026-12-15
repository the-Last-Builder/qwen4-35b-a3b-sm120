use serde::Serialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub use verikernel_dsl::{KernelBuilder, Reg32, Reg64, RegF32, SmemAlign};

pub const TARGET: &str = "sm_120a";
pub const HIDDEN: u32 = 2048;
pub const VOCAB: u32 = 248320;
pub const MAX_TOKENS: u32 = 32768;
// Only fixed indexed views require the serving batch cap. Independent dynamic
// launches (including grouped activation quantization) can have more rows.
pub const MAX_BATCH_TOKENS: u32 = 4096;
pub const SLOT_STRIDE_BYTES: u32 = 64_544_768;
pub const EPSILON: f32 = 1e-6;

pub const MAX_SEQ_SLOTS: u32 = 256;
pub const MAX_KV_PAGES: u32 = 262_144;

// The base pointer already includes the layer offset. Count only this
// plane in the last frame, not another whole slot or page.
#[derive(Clone, Copy)]
pub struct StridedRows {
    dim: &'static str,
    min: u32,
    max: u32,
    stride: u32,
    tail: u32,
}

impl StridedRows {
    pub const fn per_seq(bytes: u32, tail: u32) -> Self {
        Self {
            dim: "seq_slots_m1",
            min: 1,
            max: MAX_SEQ_SLOTS - 1,
            stride: SLOT_STRIDE_BYTES / bytes,
            tail,
        }
    }

    pub const fn paged(bytes: u32, tail: u32) -> Self {
        Self {
            dim: "kv_pages_m1",
            min: 0,
            max: MAX_KV_PAGES - 1,
            stride: 675_840 / bytes,
            tail,
        }
    }

    pub fn shape(self) -> String {
        format!("{} * {} + {}", self.stride, self.dim, self.tail)
    }

    pub const fn max(self) -> u32 {
        self.stride * self.max + self.tail
    }

    pub fn bind(self, s: &mut OpSpec, k: &mut KernelBuilder) -> Reg32 {
        let frames = s.dim(k, self.dim, self.min, self.max);
        let tail = k.const_u32(self.tail);
        k.mad_lo_u32_imm(frames, self.stride, tail)
    }
}

#[derive(Serialize)]
pub struct OpSpec {
    pub op_name: String,
    pub dims: BTreeMap<String, Value>,
    pub params: Vec<Value>,
    numerics: Value,
    pub math: Vec<Value>,
}

#[derive(Serialize)]
pub struct LaunchBinding {
    pub entry: String,
    target_sm: &'static str,
    pub grid: [String; 3],
    pub block: [u32; 3],
    static_smem_bytes: u32,
}

pub struct Kernel {
    pub variant: &'static str,
    pub spec: OpSpec,
    pub launch: LaunchBinding,
    pub ptx: String,
    pub fusion: Option<Value>,
}

impl OpSpec {
    pub fn new(op: &str) -> (Self, KernelBuilder) {
        let spec = Self {
            op_name: op.into(),
            dims: BTreeMap::new(),
            params: vec![],
            numerics: json!({"mode":"exact_algebraic", "min_acc_dtype":"f32", "require_finite":true}),
            math: vec![],
        };
        (spec, KernelBuilder::new(format!("vk_{op}")))
    }

    // Declare each PTX argument and its mathematical parameter together: order is ABI.
    pub fn buffer(
        &mut self,
        k: &mut KernelBuilder,
        name: &str,
        dtype: &str,
        shape: &[&str],
        access: &str,
        range: Option<(f64, f64)>,
    ) -> Reg64 {
        let mut param =
            json!({"kind":"buffer", "name":name, "dtype":dtype, "shape":shape, "access":access});
        if let Some((lo, hi)) = range {
            param["value_range"] = json!({"min":lo,"max":hi});
        }
        self.params.push(param);
        k.param_ptr(name)
    }

    pub fn bf16(
        &mut self,
        k: &mut KernelBuilder,
        name: &str,
        shape: &[&str],
        access: &str,
    ) -> Reg64 {
        self.buffer(
            k,
            name,
            "bf16",
            shape,
            access,
            (access != "out").then_some((-65536., 65536.)),
        )
    }

    pub fn dim(&mut self, k: &mut KernelBuilder, name: &str, min: u32, max: u32) -> Reg32 {
        self.dims.insert(
            name.into(),
            if min == max {
                json!({"eq":min})
            } else {
                json!({"min":min,"max":max})
            },
        );
        self.params.push(json!({"kind":"scalar", "name":name, "dtype":"u32", "binds_dim":name, "positive":min>0}));
        k.param_u32(name)
    }

    pub fn tokens(&mut self, k: &mut KernelBuilder) {
        self.dim(k, "tokens", 1, MAX_TOKENS);
    }

    pub fn finish(
        self,
        k: KernelBuilder,
        variant: &'static str,
        grid: [&str; 3],
        threads: u32,
    ) -> Kernel {
        let (ptx, static_smem_bytes) = k.finish();
        let launch = LaunchBinding {
            entry: format!("vk_{}", self.op_name),
            target_sm: TARGET,
            grid: grid.map(str::to_owned),
            block: [threads, 1, 1],
            static_smem_bytes,
        };
        Kernel {
            spec: self,
            variant,
            ptx,
            launch,
            fusion: None,
        }
    }

    pub fn reference(self, k: KernelBuilder, x: &str) -> Kernel {
        self.finish(k, "reference", [x, "1", "1"], 256)
    }
}

pub fn pw(out: &str, func: &str, inputs: &[&str]) -> Value {
    json!({"op":"pointwise","out":out,"func":func,"inputs":inputs})
}

pub fn constant(out: &str, func: &str, input: &str, c: f64) -> Value {
    let mut node = pw(out, func, &[input]);
    node["const_f64"] = json!(c);
    node
}

pub fn reshape(out: &str, input: &str, shape: &[&str]) -> Value {
    json!({"op":"reshape","out":out,"input":input,"shape":shape})
}

pub fn linear_index(k: &mut KernelBuilder) -> Reg32 {
    let block = k.ctaid_x();
    let tid = k.tid_x();
    k.mad_lo_u32_imm(block, 256, tid)
}

pub fn load(k: &mut KernelBuilder, base: Reg64, i: Reg32) -> RegF32 {
    let p = k.global_addr_1d(base, i, 2);
    k.ld_global_bf16_as_f32(p)
}

pub fn store(k: &mut KernelBuilder, base: Reg64, i: Reg32, v: RegF32) {
    let p = k.global_addr_1d(base, i, 2);
    k.st_global_f32_as_bf16(p, v);
}

pub fn load8(k: &mut KernelBuilder, addr: Reg64, offset: i32) -> [RegF32; 8] {
    let pairs = k.ld_global_v4_b32(addr, offset).map(|pair| {
        let (lo, hi) = k.unpack_bf16x2_to_f32(pair);
        [lo, hi]
    });
    std::array::from_fn(|i| pairs[i / 2][i % 2])
}

// Each of 256 threads widens one contiguous BF16 vector once. A separate
// shared plane per vector element lets every warp reuse the FP32 operands.
pub fn stage_bf16_stripe(
    k: &mut KernelBuilder,
    row: Reg64,
    tid: Reg32,
    width: u32,
    stripe: u32,
) -> Vec<Reg32> {
    let values = match width {
        256 => vec![load(k, row, tid)],
        512 => {
            let p = k.global_addr_1d(row, tid, 4);
            let pair = k.ld_global_u32(p);
            let (lo, hi) = k.unpack_bf16x2_to_f32(pair);
            vec![lo, hi]
        }
        _ => {
            let p = k.global_addr_1d(row, tid, 16);
            load8(k, p, (4096 * stripe) as i32).to_vec()
        }
    };
    values
        .into_iter()
        .enumerate()
        .map(|(i, v)| {
            let region = k.declare_shared(format!("x_{stripe}_{i}"), SmemAlign::B16, "f32", 4, 256);
            let base = k.smem_base(&region);
            let addr = k.mad_lo_u32_imm(tid, 4, base);
            k.st_shared_f32(addr, v);
            base
        })
        .collect()
}

pub fn store8(k: &mut KernelBuilder, addr: Reg64, offset: i32, x: [RegF32; 8]) {
    let pairs = std::array::from_fn(|i| k.cvt_rn_bf16x2_f32(x[i * 2 + 1], x[i * 2]));
    k.st_global_v4_b32(addr, offset, pairs);
}

pub fn round_bf16(k: &mut KernelBuilder, x: RegF32) -> RegF32 {
    let pair = k.cvt_rn_bf16x2_f32(x, x);
    k.unpack_bf16x2_to_f32(pair).0
}

pub const NEG_LOG2_E_HI: f32 = f32::from_bits(0xbfb8aa3b);
pub const NEG_LOG2_E_LO: f32 = f32::from_bits(0xb2a57060);

// CUDA 13 libdevice expf(-x) as significand and scale. Keep them separate so
// the final addition of 1 is fused; changing even one FMA can flip MoE routing.
pub fn exp_neg_parts(k: &mut KernelBuilder, x: RegF32) -> (RegF32, RegF32) {
    let slope = k.const_f32(f32::from_bits(0xbbbb989d));
    let half = k.const_f32(0.5);
    let shifted = k.fma_f32(x, slope, half);
    let clamped = k.cvt_sat_f32(shifted);
    let bias = k.const_f32(f32::from_bits(0x4b400001));
    let span = k.const_f32(252.0);
    let packed = k.fma_rm_f32(clamped, span, bias);
    let n = k.add_f32_imm(packed, f32::from_bits(0xcb40007f));
    let neg_n = k.neg_f32(n);
    let hi = k.const_f32(NEG_LOG2_E_HI);
    let lo = k.const_f32(NEG_LOG2_E_LO);
    let rem_hi = k.fma_f32(x, hi, neg_n);
    let rem = k.fma_f32(x, lo, rem_hi);
    let bits = k.f32_to_bits_u32(packed);
    let exponent = k.shl_b32_imm(bits, 23);
    let scale = k.bits_u32_to_f32(exponent);
    (k.ex2_approx_ftz_f32(rem), scale)
}

pub fn sigmoid(k: &mut KernelBuilder, x: RegF32) -> RegF32 {
    let (frac, scale) = exp_neg_parts(k, x);
    let one = k.const_f32(1.);
    let den = k.fma_f32(frac, scale, one);
    k.rcp_rn_f32(den)
}

pub fn silu(k: &mut KernelBuilder, x: RegF32) -> RegF32 {
    let gate = sigmoid(k, x);
    k.mul_f32(x, gate)
}

pub fn block_sum(k: &mut KernelBuilder, acc: RegF32, threads: u32) -> RegF32 {
    let base = write_partials(k, acc, threads);
    let total = read_partials(k, base, threads, threads == 256);
    k.bar_sync();
    total
}

pub fn write_partials(k: &mut KernelBuilder, acc: RegF32, threads: u32) -> Reg32 {
    let sum = k.warp_reduce_sum_f32(acc);
    let warps = threads / 32;
    let smem = k.declare_shared("partials", SmemAlign::B4, "f32", 4, warps);
    let base = k.smem_base(&smem);
    let warp = k.warpid();
    let lane = k.laneid();
    let leader = k.setp_eq_u32_imm(lane, 0);
    k.if_then(leader, |k| {
        let addr = k.mad_lo_u32_imm(warp, 4, base);
        k.st_shared_f32(addr, sum);
    });
    k.bar_sync();
    base
}

// The 256-thread reference kernels use shuffle-down order across the eight
// warp results. Decode candidates instead merge contiguous intervals.
pub fn read_partials(
    k: &mut KernelBuilder,
    base: Reg32,
    threads: u32,
    shuffle_tree: bool,
) -> RegF32 {
    let warps = threads / 32;
    let mut parts: Vec<_> = (0..warps)
        .map(|w| {
            let addr = k.add_u32_imm(base, w * 4);
            k.ld_shared_f32(addr)
        })
        .collect();
    let mut half = parts.len() / 2;
    while half > 0 {
        for i in 0..half {
            let (a, b) = if shuffle_tree {
                (i, i + half)
            } else {
                (2 * i, 2 * i + 1)
            };
            parts[i] = k.add_f32(parts[a], parts[b]);
        }
        half /= 2;
    }
    parts[0]
}

// Keeping the logical warp explicit lets the functional lifter substitute
// the producing warp at each shared-memory read of a partial reduction.
pub fn reduction_thread(k: &mut KernelBuilder) -> Reg32 {
    let lane = k.laneid();
    let warp = k.warpid();
    k.mad_lo_u32_imm(warp, 32, lane)
}

pub fn slice(out: &str, input: &str, axis: u32, start: u32, end: u32) -> Value {
    json!({"op":"slice","out":out,"input":input,"axis":axis,"start":start.to_string(),"end":end.to_string()})
}

pub fn gather(out: &str, table: &str, indices: &str) -> Value {
    json!({"op":"gather","out":out,"table":table,"indices":indices})
}

pub fn scatter(table: &str, indices: &str, values: &str, protected: bool) -> Value {
    let mut node = json!({"op":"scatter","out":table,"base":table,"indices":indices,"values":values,"mode":"write"});
    if protected {
        node["null_index"] = json!(0);
    }
    node
}

impl OpSpec {
    pub fn ids(
        &mut self,
        k: &mut KernelBuilder,
        name: &str,
        shape: &[&str],
        capacity: u32,
    ) -> Reg64 {
        self.buffer(
            k,
            name,
            "u32",
            shape,
            "in",
            Some((0., f64::from(capacity - 1))),
        )
    }

    pub fn destinations(
        &mut self,
        k: &mut KernelBuilder,
        name: &str,
        shape: &[&str],
        capacity: u32,
        protected: bool,
    ) -> Reg64 {
        let p = self.ids(k, name, shape, capacity);
        if let Some(param) = self.params.last_mut() {
            param["elem_invariant"] = if protected {
                json!({"kind":"unique_except","value":0})
            } else {
                json!({"kind":"unique"})
            };
        }
        p
    }

    pub fn state(
        &mut self,
        k: &mut KernelBuilder,
        name: &str,
        dtype: &str,
        shape: &[&str],
        bound: f64,
    ) -> Reg64 {
        let p = self.buffer(k, name, dtype, shape, "in_out", Some((-bound, bound)));
        if let Some(param) = self.params.last_mut() {
            param["null_slot_protected"] = json!(true);
        }
        p
    }
}

pub fn id_at(k: &mut KernelBuilder, ptr: Reg64, index: Reg32) -> Reg32 {
    let addr = k.global_addr_1d(ptr, index, 4);
    k.ld_global_u32(addr)
}

pub fn load_f32(k: &mut KernelBuilder, ptr: Reg64, index: Reg32) -> RegF32 {
    let addr = k.global_addr_1d(ptr, index, 4);
    k.ld_global_f32(addr)
}

pub fn store_f32(k: &mut KernelBuilder, ptr: Reg64, index: Reg32, val: RegF32) {
    let addr = k.global_addr_1d(ptr, index, 4);
    k.st_global_f32(addr, val);
}

pub fn masked(out: &str, valid: &str, input: &str) -> Value {
    let mut node = pw(out, "where", &[valid, input]);
    node["const_f64"] = json!(0.0);
    node
}

// An extra, virtual zero row describes the guarded load without extending
// the physical buffer. Valid callers keep all real indices below capacity.
pub fn padded_table(name: &str, table: &str) -> [Value; 3] {
    let first = format!("{name}_first");
    let zero = format!("{name}_zero");
    [
        slice(&first, table, 0, 0, 1),
        constant(&zero, "scale", &first, 0.),
        json!({"op":"concat","out":name,"inputs":[table,zero],"axis":0}),
    ]
}

pub fn guarded_load8(
    k: &mut KernelBuilder,
    base: Reg64,
    row: Reg32,
    bound: Reg32,
    stride: u32,
    vector: Reg32,
) -> [RegF32; 8] {
    let valid = k.setp_lt_u32(row, bound);
    let values = [(); 8].map(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(base, row, stride, vector, 16);
        for (dst, x) in values.into_iter().zip(load8(k, src, 0)) {
            k.assign_f32(dst, x);
        }
    });
    values
}

// Mask a whole CTA result when an indirect row is outside a symbolic
// table. The broadcast and its single zero suffix are mathematical views,
// not kernel buffers. Selecting the lane's row preserves the inner product
// as one expression (a guard per term would change the reduction proof).
pub fn checked_result(
    s: &mut OpSpec,
    out: &str,
    result: &str,
    table: &str,
    indices: &str,
    batch: &str,
    width: &str,
) {
    let name = |suffix: &str| format!("{out}_{suffix}");
    let head = name("head");
    let row = name("row");
    let col = name("col");
    let axis = name("axis");
    let zeros = name("zeros");
    let value = name("value");
    let broadcast = name("broadcast");
    let padding = name("padding");
    let checked = name("table");
    s.math.extend([
        slice(&head, table, 1, 0, 1),
        slice(&row, &head, 2, 0, 1),
        slice(&col, &row, 3, 0, 1),
        json!({"op":"transpose", "input":col, "out":axis, "perm":[1,0,2,3]}),
        constant(&zeros, "scale", &axis, 0.),
        reshape(&value, result, &[batch, "1", "32", width]),
        pw(&broadcast, "add", &[&value, &zeros]),
        constant(&padding, "scale", &value, 0.),
        json!({"op":"concat", "out":checked, "inputs":[broadcast, padding], "axis":1}),
        json!({"op":"gather", "out":out, "table":checked, "indices":indices, "axis":1,"batch_dims":1}),
    ]);
}
