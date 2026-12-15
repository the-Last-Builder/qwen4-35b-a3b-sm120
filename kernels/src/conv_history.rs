use crate::common::*;

// Each virtual row is half a history row. Both the slot stride and
// the caller's plane offset are aligned to this 8 KiB unit.
fn history_chunks(rows: u32) -> u32 {
    (SLOT_COUNT - 1) * (SLOT_STRIDE_BYTES / 8192) + 2 * rows
}

pub fn load(op: &str, rows_per_slot: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(op);
    let chunks = history_chunks(rows_per_slot);
    let history = s.bf16(&mut k, "history", &[&chunks.to_string(), "4096"], "in");
    let ids = s.ids(&mut k, "sources", &["chunks"], chunks);
    let rows = s.bf16(&mut k, "rows", &["chunks", "4096"], "out");
    s.dim(&mut k, "chunks", 1, 196608);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let row = id_at(&mut k, ids, t);
    let valid = k.setp_ne_u32_imm(row, 0);
    let dst = k.global_addr_2d(rows, t, 8192, tid, 16);
    let values = std::array::from_fn(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(history, row, 8192, tid, 16);
        for (dst, x) in values.into_iter().zip(load8(k, src, 0)) {
            k.assign_f32(dst, x);
        }
    });
    store8(&mut k, dst, 0, values);
    s.math = vec![
        gather("prev", "history", "sources"),
        reshape("valid", "sources", &["chunks", "1"]),
        masked("rows", "valid", "prev"),
    ];
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}

pub fn commit(op: &str, rows_per_slot: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(op);
    let chunks = history_chunks(rows_per_slot);
    let rows = s.bf16(
        &mut k,
        "rows",
        &[&(2 * CONV_ROWS).to_string(), "4096"],
        "in",
    );
    let tail = s.ids(&mut k, "tail", &["chunks"], 2 * CONV_ROWS);
    let ids = s.destinations(&mut k, "destinations", &["chunks"], chunks, true);
    let state = s.state(
        &mut k,
        "history",
        "bf16",
        &[&chunks.to_string(), "4096"],
        65536.,
    );
    s.dim(&mut k, "chunks", 1, 196608);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let slot = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(slot, 0);
    k.return_if(null);
    let row = id_at(&mut k, tail, t);
    let src = k.global_addr_2d(rows, row, 8192, tid, 16);
    let dst = k.global_addr_2d(state, slot, 8192, tid, 16);
    let v = k.ld_global_v4_b32(src, 0);
    k.st_global_v4_b32(dst, 0, v);
    s.math = vec![
        gather("last", "rows", "tail"),
        scatter("history", "destinations", "last", true),
    ];
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}
