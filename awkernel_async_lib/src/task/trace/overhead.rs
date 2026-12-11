//! Per-event samples of the scheduling-path overheads (journal evaluation,
//! "Scheduling-path overheads").
//!
//! `perf` only keeps totals, counts and maxima, which is not enough for a
//! distribution (box plot). While a trace is recording, this module keeps
//! one sample per event, per CPU, in the same lock-free way as the other
//! trace buffers: the current CPU claims a slot with `fetch_add` and writes
//! only its own buffer.
//!
//! Sample kinds (`TRACE_OVH,<cpu>,<kind>,...` in the dump):
//!
//! | kind | event | fields |
//! |---|---|---|
//! | `C` | context switch, preemption route (`PerfState::ContextSwitch`) | `<ticks>` |
//! | `M` | context switch, queued-resume route (`PerfState::ContextSwitchMain`) | `<ticks>` |
//! | `P` | preemption decision (`invoke_preemption` of a clustered scheduler) | `<ticks>,<1: IPI sent / 0: not>` |
//! | `Q` | release to enqueue of a DAG job (source node) | `<dag_id>,<job>,<release_ns>,<enqueue_ns>` |
//!
//! Ticks are raw CPU counter values; the host converts them with the
//! `TRACE_CAL` points of the same dump.

use super::ENABLED;
use alloc::{format, string::String, vec::Vec};
use array_macro::array;
use awkernel_lib::{console, cpu::NUM_MAX_CPU};
use core::sync::atomic::{AtomicUsize, Ordering};

/// Maximum number of samples per CPU. 8192 x 32 bytes = 256 KiB per CPU,
/// allocated on the first `trace::start()`.
pub const OVH_CAP: usize = 8192;

pub const OVH_CTX_SWITCH: u8 = 0;
pub const OVH_CTX_SWITCH_MAIN: u8 = 1;
pub const OVH_PREEMPT_DECISION: u8 = 2;
pub const OVH_RELEASE_ENQUEUE: u8 = 3;

#[derive(Clone, Copy, Default)]
pub struct OverheadSample {
    pub kind: u8,
    /// `Q`: the DAG id. `P`: 1 if an IPI was sent. Unused otherwise.
    pub id: u32,
    /// `Q`: the job number. Unused otherwise.
    pub aux: u64,
    /// `C`/`M`/`P`: the duration in ticks. `Q`: the release time (ns).
    pub v0: u64,
    /// `Q`: the enqueue time (ns). Unused otherwise.
    pub v1: u64,
}

static OVH_IDX: [AtomicUsize; NUM_MAX_CPU] = array![_ => AtomicUsize::new(0); NUM_MAX_CPU];

static mut OVH_BUFS: [Option<Vec<OverheadSample>>; NUM_MAX_CPU] = [const { None }; NUM_MAX_CPU];

/// Whether samples are being recorded. Lets callers skip reading the
/// counter when no trace is running.
#[inline(always)]
pub fn is_recording() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// Record one sample on the current CPU. Lock-free, like `trace::record`.
#[inline]
pub(crate) fn record(sample: OverheadSample) {
    if !ENABLED.load(Ordering::Acquire) {
        return;
    }
    let cpu_id = awkernel_lib::cpu::cpu_id();
    let i = OVH_IDX[cpu_id].fetch_add(1, Ordering::Relaxed);
    if i >= OVH_CAP {
        return;
    }
    unsafe {
        let bufs = &mut *core::ptr::addr_of_mut!(OVH_BUFS);
        if let Some(slot) = bufs[cpu_id].as_mut().and_then(|buf| buf.get_mut(i)) {
            *slot = sample;
        }
    }
}

/// Record a duration sample (`C`, `M` or `P`).
#[inline]
pub(crate) fn record_ticks(kind: u8, ticks: u64, id: u32) {
    record(OverheadSample {
        kind,
        id,
        aux: 0,
        v0: ticks,
        v1: 0,
    });
}

/// Allocate the buffers (first call only) and reset the indices. Called
/// from `trace::start()` before recording is enabled.
pub(super) fn reset(num_cpu: usize) {
    unsafe {
        let bufs = &mut *core::ptr::addr_of_mut!(OVH_BUFS);
        for buf in bufs.iter_mut().take(num_cpu) {
            if buf.is_none() {
                *buf = Some(alloc::vec![OverheadSample::default(); OVH_CAP]);
            }
        }
    }
    for idx in OVH_IDX.iter().take(num_cpu) {
        idx.store(0, Ordering::Relaxed);
    }
}

/// Dump the samples as `TRACE_OVH` lines (and `TRACE_OVH_DROPPED` per CPU
/// if the buffer overflowed). Called from `trace::dump_to_console()`.
pub(super) fn dump(num_cpu: usize) {
    for cpu_id in 0..num_cpu {
        let n = OVH_IDX[cpu_id].load(Ordering::Relaxed);
        let mut out = String::new();
        unsafe {
            let bufs = &*core::ptr::addr_of!(OVH_BUFS);
            if let Some(buf) = bufs[cpu_id].as_ref() {
                for s in buf.iter().take(n.min(OVH_CAP)) {
                    let line = match s.kind {
                        OVH_CTX_SWITCH => format!("TRACE_OVH,{cpu_id},C,{}\r\n", s.v0),
                        OVH_CTX_SWITCH_MAIN => format!("TRACE_OVH,{cpu_id},M,{}\r\n", s.v0),
                        OVH_PREEMPT_DECISION => {
                            format!("TRACE_OVH,{cpu_id},P,{},{}\r\n", s.v0, s.id)
                        }
                        OVH_RELEASE_ENQUEUE => format!(
                            "TRACE_OVH,{cpu_id},Q,{},{},{},{}\r\n",
                            s.id, s.aux, s.v0, s.v1
                        ),
                        _ => continue,
                    };
                    out.push_str(&line);
                    if out.len() > 4096 {
                        console::print(&out);
                        out.clear();
                    }
                }
            }
        }
        console::print(&out);
        if n > OVH_CAP {
            console::print(&format!("TRACE_OVH_DROPPED,{cpu_id},{}\r\n", n - OVH_CAP));
        }
    }
}
