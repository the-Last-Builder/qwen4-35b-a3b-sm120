use crate::common::*;

// Each virtual row is half a history row. Both the slot stride and
// the caller's plane offset are aligned to this 8 KiB unit.
pub fn history_chunks(rows: u32) -> StridedRows {
    StridedRows::per_seq(8192, 2 * rows)
}

pub fn load(op: &str, rows_per_slot: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(op);
    let chunks = history_chunks(rows_per_slot);
    let history = s.bf16(&mut k, "history", &[&chunks.shape(), "4096"], "in");
    let ids = s.ids(&mut k, "sources", &["chunks"], chunks.max());
    let rows = s.bf16(&mut k, "rows", &["chunks", "4096"], "out");
    s.dim(&mut k, "chunks", 1, 196608);
    let bound = chunks.bind(&mut s, &mut k);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let row = id_at(&mut k, ids, t);
    let active = k.setp_ne_u32_imm(row, 0);
    let in_range = k.setp_lt_u32(row, bound);
    let valid = k.and_pred(active, in_range);
    let dst = k.global_addr_2d(rows, t, 8192, tid, 16);
    let values = std::array::from_fn(|_| k.const_f32(0.));
    k.if_then(valid, |k| {
        let src = k.global_addr_2d(history, row, 8192, tid, 16);
        for (dst, x) in values.into_iter().zip(load8(k, src, 0)) {
            k.assign_f32(dst, x);
        }
    });
    store8(&mut k, dst, 0, values);
    s.math.extend(padded_table("padded", "history"));
    s.math.extend([
        gather("prev", "padded", "sources"),
        reshape("valid", "sources", &["chunks", "1"]),
        masked("rows", "valid", "prev"),
    ]);
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}

pub fn commit(op: &str, rows_per_slot: u32) -> Kernel {
    let (mut s, mut k) = OpSpec::new(op);
    let chunks = history_chunks(rows_per_slot);
    let rows = s.bf16(&mut k, "rows", &["2 * row_cap", "4096"], "in");
    let tail = s.ids(&mut k, "tail", &["chunks"], 4 * MAX_TOKENS);
    let ids = s.destinations(&mut k, "destinations", &["chunks"], chunks.max(), true);
    let state = s.state(
        &mut k,
        "history",
        "bf16",
        &[&chunks.shape(), "4096"],
        65536.,
    );
    s.dim(&mut k, "chunks", 1, 196608);
    let bound = chunks.bind(&mut s, &mut k);
    let row_cap = s.dim(&mut k, "row_cap", 1, 2 * MAX_TOKENS);
    let halves = k.mul_lo_u32_imm(row_cap, 2);
    let t = k.ctaid_x();
    let tid = k.tid_x();
    let slot = id_at(&mut k, ids, t);
    let null = k.setp_eq_u32_imm(slot, 0);
    k.return_if(null);
    let skip = k.setp_ge_u32(slot, bound);
    k.return_if(skip);
    let row = id_at(&mut k, tail, t);
    let values = guarded_load8(&mut k, rows, row, halves, 8192, tid);
    let dst = k.global_addr_2d(state, slot, 8192, tid, 16);
    store8(&mut k, dst, 0, values);
    s.math.extend(padded_table("padded", "rows"));
    s.math.extend([
        gather("last", "padded", "tail"),
        scatter("history", "destinations", "last", true),
    ]);
    s.finish(k, "strided", ["chunks", "1", "1"], 512)
}
