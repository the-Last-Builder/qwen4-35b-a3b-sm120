//! Content-addressed VeriKernel modules. Loading a present manifest always fails closed.
use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use makos::Diagnostic;
use makos::step::sha256_hex;
use serde::Deserialize;
use serde_json::Value;

pub const TARGET: &str = "sm_120a";
pub const ARTIFACTS: &str = "kernels/out_sm_120a";

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ManifestFile {
    target_sm: String,
    kernels: Vec<Kernel>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Kernel {
    op_name: String,
    variant: String,
    symbol: String,
    cubin: String,
    cubin_sha256: String,
    vkcert: String,
    vkcert_sha256: String,
    candidate: String,
    params: Vec<String>,
    grid: [String; 3],
    block: [u32; 3],
    regs: u32,
    spills: u32,
}

// The compiler issues this format only on five-domain PASS. There is no separate status
// field in the native sidecar; accepting an ad hoc {"status":"PASS"} would bypass it.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Certificate {
    format_version: u32,
    cubin_sha256: String,
    ptx_sha256: String,
    spec_sha256: String,
    launch_sha256: String,
    entry: String,
    target_sm: String,
    solver: String,
    multicast_verified: bool,
}

fn invalid(subject: &str, expected: &str, actual: impl ToString) -> Diagnostic {
    Diagnostic::kernel_artifact(
        subject,
        expected,
        actual.to_string(),
        "invalid VeriKernel artifact",
    )
}

fn read(path: &Path) -> Result<Vec<u8>, Diagnostic> {
    fs::read(path).map_err(|e| invalid(&path.display().to_string(), "readable artifact", e))
}

fn checked_file(path: &Path, digest: &str) -> Result<Vec<u8>, Diagnostic> {
    if !valid_digest(digest) {
        return Err(invalid(
            &path.display().to_string(),
            "nonzero lowercase SHA-256",
            digest,
        ));
    }
    let bytes = read(path)?;
    let actual = sha256_hex(&bytes);
    if actual != digest {
        return Err(invalid(&path.display().to_string(), digest, actual));
    }
    Ok(bytes)
}

fn valid_digest(digest: &str) -> bool {
    digest.len() == 64
        && digest
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        && digest.bytes().any(|b| b != b'0')
}

impl Certificate {
    fn validate(&self, symbol: &str, digest: &str) -> Result<(), Diagnostic> {
        if self.format_version != 1
            || self.entry != symbol
            || self.target_sm != TARGET
            || !matches!(self.solver.as_str(), "z3" | "dual")
            || self.multicast_verified
        {
            return Err(invalid(
                symbol,
                "format 1, matching sm_120a entry, z3 or dual solver, no multicast",
                format!(
                    "format={}, entry={}, target={}, solver={}, multicast={}",
                    self.format_version,
                    self.entry,
                    self.target_sm,
                    self.solver,
                    self.multicast_verified
                ),
            ));
        }
        if self.cubin_sha256 != digest || !valid_digest(&self.cubin_sha256) {
            return Err(invalid(symbol, digest, &self.cubin_sha256));
        }
        for (suffix, sha) in [
            ("ptx", &self.ptx_sha256),
            ("spec.json", &self.spec_sha256),
            ("launch.json", &self.launch_sha256),
        ] {
            let file = format!("{symbol}.{suffix}");
            if !valid_digest(sha) {
                return Err(invalid(&file, "nonzero lowercase SHA-256", sha));
            }
        }
        Ok(())
    }
}

impl Kernel {
    fn audit(&self, dir: &Path) -> Result<Vec<Parameter>, Diagnostic> {
        let symbol = format!("vk_{}", self.op_name);
        if self.op_name.is_empty()
            || !self
                .op_name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
            || !matches!(
                self.variant.as_str(),
                "reference"
                    | "stage"
                    | "decode"
                    | "prefill"
                    | "strided"
                    | "paged"
                    | "parallel"
                    | "ranked"
                    | "indexed"
                    | "window"
                    | "decode_opt"
                    | "fused"
            )
            || self.symbol != symbol
            || self.cubin != format!("{symbol}.cubin")
            || self.vkcert != format!("{symbol}.cubin.vkcert.json")
            || self.candidate != format!("{symbol}.candidate.json")
        {
            return Err(invalid(
                &self.op_name,
                "canonical certified entry and file names",
                &self.symbol,
            ));
        }
        if !(1..=255).contains(&self.regs) || self.spills != 0 {
            return Err(invalid(
                &symbol,
                "1..255 registers and zero spills",
                format!("regs={}, spills={}", self.regs, self.spills),
            ));
        }
        checked_file(&dir.join(&self.cubin), &self.cubin_sha256)?;
        let bytes = checked_file(&dir.join(&self.vkcert), &self.vkcert_sha256)?;
        let certificate: Certificate = serde_json::from_slice(&bytes)
            .map_err(|e| invalid(&self.vkcert, "native VeriKernel certificate", e))?;
        certificate.validate(&symbol, &self.cubin_sha256)?;
        checked_file(&dir.join(format!("{symbol}.ptx")), &certificate.ptx_sha256)?;
        let proof = |suffix: &str, sha: &str| {
            let bytes = checked_file(&dir.join(format!("{symbol}.{suffix}.json")), sha)?;
            serde_json::from_slice::<Value>(&bytes).map_err(|e| invalid(&symbol, suffix, e))
        };
        let launch = proof("launch", &certificate.launch_sha256)?;
        let spec = proof("spec", &certificate.spec_sha256)?;
        let params: Vec<Parameter> = serde_json::from_value(spec["params"].clone())
            .map_err(|e| invalid(&symbol, "ordered OpSpec parameters", e))?;
        if spec["op_name"] != self.op_name
            || !params.iter().map(|p| &p.name).eq(&self.params)
            || launch["entry"] != symbol
            || launch["target_sm"] != TARGET
            || launch["grid"] != serde_json::json!(self.grid)
            || launch["block"] != serde_json::json!(self.block)
        {
            return Err(invalid(
                &symbol,
                "certified OpSpec and launch geometry",
                "manifest ABI mismatch",
            ));
        }
        Ok(params)
    }
}

#[derive(Debug, Deserialize)]
struct Parameter {
    name: String,
    dtype: String,
    kind: String,
    access: Option<String>,
}

struct Certified {
    kernel: Kernel,
    params: Vec<Parameter>,
}

pub struct KernelManifest {
    kernels: Option<BTreeMap<String, Certified>>,
}

impl KernelManifest {
    /// Production entry point. Never substitutes missing or invalid binaries.
    pub fn load(dir: &Path) -> Result<Self, Diagnostic> {
        Self::load_file(dir, "manifest.json")
    }

    fn load_file(dir: &Path, file: &str) -> Result<Self, Diagnostic> {
        let bytes = read(&dir.join(file))?;
        let file: ManifestFile =
            serde_json::from_slice(&bytes).map_err(|e| invalid(file, "kernel manifest", e))?;
        if file.target_sm != TARGET {
            return Err(invalid("manifest.target_sm", TARGET, file.target_sm));
        }
        if file.kernels.is_empty() {
            return Err(invalid("manifest.kernels", "certified kernels", "empty"));
        }
        let mut kernels = BTreeMap::new();
        for kernel in file.kernels {
            let params = kernel.audit(dir)?;
            if let Some(duplicate) =
                kernels.insert(kernel.op_name.clone(), Certified { kernel, params })
            {
                return Err(invalid(
                    &duplicate.kernel.op_name,
                    "one entry per symbol",
                    "duplicate",
                ));
            }
        }
        Ok(Self {
            kernels: Some(kernels),
        })
    }

    /// Only for offline CPU graph tests. The CLI never takes this path.
    #[doc(hidden)]
    pub fn for_cpu_tests(dir: &Path) -> Result<Self, Diagnostic> {
        match dir.join("manifest.json").symlink_metadata() {
            Err(e)
                if e.kind() == std::io::ErrorKind::NotFound
                    && !std::env::var_os("MAKOS_REQUIRE_VK_CERTS").is_some_and(|v| v == "1") =>
            {
                Ok(Self { kernels: None })
            }
            _ => Self::load(dir),
        }
    }

    pub(crate) fn digest(
        &self,
        op: &str,
        params: &[(&str, &str, Option<&str>)],
        grid: [&str; 3],
        block_x: u32,
    ) -> Result<String, Diagnostic> {
        let Some(records) = &self.kernels else {
            return Ok("0".repeat(64));
        };
        let certified = records
            .get(op)
            .ok_or_else(|| invalid(op, "certified kernel", "missing from manifest"))?;
        let record = &certified.kernel;
        if !certified
            .params
            .iter()
            .map(|p| (p.name.as_str(), p.dtype.as_str(), p.access.as_deref()))
            .eq(params.iter().copied())
            || certified.params.iter().any(|p| {
                p.kind
                    != if p.access.is_some() {
                        "buffer"
                    } else {
                        "scalar"
                    }
            })
            || record.grid != grid
            || record.block != [block_x, 1, 1]
        {
            return Err(invalid(
                op,
                &format!("{params:?}, grid={grid:?}, block={block_x}"),
                format!(
                    "{:?}, grid={:?}, block={:?}",
                    certified.params, record.grid, record.block
                ),
            ));
        }
        Ok(record.cubin_sha256.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn certified_inventories_bind_every_proof_input() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(ARTIFACTS);
        for (file, count) in [
            ("wave1_manifest.json", 26),
            ("wave2a_manifest.json", 25),
            ("wave2b_manifest.json", 5),
            ("wave2c_manifest.json", 63),
            ("wave2d_manifest.json", 81),
            ("qsa_score_wy_manifest.json", 5),
        ] {
            let inventory = KernelManifest::load_file(&dir, file).unwrap();
            assert!(inventory.kernels.unwrap().len() >= count);
        }
    }

    #[test]
    fn rejects_wrong_parameter_access_grid_block_and_registers() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(ARTIFACTS);
        let inventory = KernelManifest::load_file(&dir, "wave2b_manifest.json").unwrap();
        let params = [
            ("raw", "bf16", Some("in")),
            ("logits", "f32", Some("out")),
            ("sampled", "u32", Some("out")),
            ("seqs", "u32", None),
        ];
        let grid = ["seqs", "1", "1"];
        let symbol = "logits_argmax_parallel";
        assert!(inventory.digest(symbol, &params, grid, 512).is_ok());
        assert!(
            inventory
                .digest(symbol, &params, ["seqs", "2", "1"], 512)
                .is_err()
        );
        assert!(inventory.digest(symbol, &params, grid, 256).is_err());
        let mut wrong = params;
        wrong[0].2 = Some("out");
        assert!(inventory.digest(symbol, &wrong, grid, 512).is_err());
        let mut records = inventory.kernels.unwrap();
        let mut record = records.remove(symbol).unwrap().kernel;
        record.regs = 0;
        assert!(record.audit(&dir).is_err());
        record.regs = 255;
        record.spills = 1;
        assert!(record.audit(&dir).is_err());
        record.spills = 0;
        record.vkcert_sha256 = "0".repeat(64);
        assert!(record.audit(&dir).is_err());
    }

    #[test]
    fn rejects_status_only_unknown_solver_and_unbound_certificates() {
        assert!(serde_json::from_str::<Certificate>(r#"{"status":"PASS"}"#).is_err());
        let sha = sha256_hex(b"input");
        let mut cert = Certificate {
            format_version: 1,
            cubin_sha256: sha.clone(),
            ptx_sha256: sha.clone(),
            spec_sha256: sha.clone(),
            launch_sha256: sha.clone(),
            entry: "vk_embed".into(),
            target_sm: TARGET.into(),
            solver: "unknown".into(),
            multicast_verified: false,
        };
        assert!(cert.validate("vk_embed", &sha).is_err());
        for solver in ["z3", "dual"] {
            cert.solver = solver.into();
            cert.validate("vk_embed", &sha).unwrap();
        }
        assert!(cert.validate("vk_embed", &sha256_hex(b"other")).is_err());
        cert.spec_sha256 = "0".repeat(64);
        assert!(cert.validate("vk_embed", &sha).is_err());
    }
}
