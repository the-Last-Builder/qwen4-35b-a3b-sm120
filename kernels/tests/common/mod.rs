use serde_json::Value;
use std::{collections::BTreeMap, fs};
use verikernel_sim::ptx::parse_ptx;
use verikernel_sim::sim::{SimConfig, simulate_grid};

pub type Buffers = BTreeMap<String, Vec<u8>>;

// Resolve the deployed launch and output extents rather than duplicating grids
// or substituting a CPU implementation for any intermediate kernel.
pub fn run(op: &str, dims: &[(&str, usize)], data: &mut Buffers) {
    let symbol = format!("vk_{op}");
    let read = |ext: &str| fs::read_to_string(format!("out_sm_120a/{symbol}.{ext}")).unwrap();
    let binding: Value = serde_json::from_str(&read("launch.json")).unwrap();
    let spec: Value = serde_json::from_str(&read("spec.json")).unwrap();
    let dim = |name: &str| dims.iter().find(|&&(n, _)| n == name).unwrap().1;
    let extent = |expr: &Value| {
        expr.as_str()
            .unwrap()
            .split('*')
            .map(|s| s.parse().unwrap_or_else(|_| dim(s)))
            .product::<usize>()
    };
    let mut config = SimConfig {
        grid: std::array::from_fn(|i| extent(&binding["grid"][i]) as u32),
        block: serde_json::from_value(binding["block"].clone()).unwrap(),
        smem_bytes: binding["static_smem_bytes"].as_u64().unwrap() as usize,
        ..Default::default()
    };
    for param in spec["params"].as_array().unwrap() {
        let name = param["name"].as_str().unwrap();
        if param["kind"] == "scalar" {
            config.scalars.insert(name.into(), dim(name) as u64);
            continue;
        }
        let bytes = if param["access"] == "out" {
            let n: usize = param["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(extent)
                .product();
            let width = match param["dtype"].as_str().unwrap() {
                "e4m3" => 1,
                "bf16" => 2,
                "f32" | "u32" => 4,
                other => panic!("{symbol}: unsupported output dtype {other}"),
            };
            vec![0xff; n * width]
        } else {
            data.remove(name)
                .unwrap_or_else(|| panic!("{symbol}: missing {name}"))
        };
        config.buffers.insert(name.into(), bytes);
    }
    let result = simulate_grid(&parse_ptx(&read("ptx")).unwrap(), &symbol, &config)
        .unwrap_or_else(|err| panic!("{symbol}: {err:?}"));
    data.extend(result.buffers);
}

pub fn words(values: impl IntoIterator<Item = usize>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|v| (v as u32).to_le_bytes())
        .collect()
}
