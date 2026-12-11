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
//! | `Q` | release of a DAG job (source node), seen by the scheduler's `wake_task` | `<dag_id>,<job>,<release_ns>,<wake_ns>` |
//! | `D` | dispatch path of one activation of a DAG node task ([`DispatchStamps`]) | `<dag_id>,<node_id>,<q\|p>,<runnable_ns>,<enqueue_ns>,<dequeue_ns>,<dispatch_ns>` |
//!
//! `Q`'s `wake_ns` is taken in `Dag::get_or_release_job`, i.e. inside the
//! source's `wake_task` after it became `Runnable` and before it is
//! enqueued; the host pairs it with the source's next `D` sample to get the
//! job's real enqueue time.
//!
//! Ticks are raw CPU counter values; the host converts them with the
//! `TRACE_CAL` points of the same dump.

use super::ENABLED;
use alloc::{format, string::String, vec::Vec};
use array_macro::array;
use awkernel_lib::{console, cpu::NUM_MAX_CPU};
use core::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// Maximum number of samples per CPU. 16384 x 48 bytes = 768 KiB per CPU,
/// allocated on the first `trace::start()`.
pub const OVH_CAP: usize = 16384;

pub const OVH_CTX_SWITCH: u8 = 0;
pub const OVH_CTX_SWITCH_MAIN: u8 = 1;
pub const OVH_PREEMPT_DECISION: u8 = 2;
pub const OVH_RELEASE_ENQUEUE: u8 = 3;
pub const OVH_DISPATCH: u8 = 4;

/// `D`: the activation went through a run queue (`queue.push`).
pub const PATH_QUEUE: u8 = 0;
/// `D`: the activation preempted a running task (preemption-pending heap,
/// IPI, `do_preemption`).
pub const PATH_PREEMPT: u8 = 1;

#[derive(Clone, Copy, Default)]
pub struct OverheadSample {
    pub kind: u8,
    /// `Q`/`D`: the DAG id. `P`: 1 if an IPI was sent. Unused otherwise.
    pub id: u32,
    /// `Q`: the job number. `D`: node id | path << 32. Unused otherwise.
    pub aux: u64,
    /// `C`/`M`/`P`: the duration in ticks. `Q`: the release time (ns).
    /// `D`: when the task became `Runnable` (ns).
    pub v0: u64,
    /// `Q`: when `wake_task` registered the job (ns). `D`: enqueue (ns).
    pub v1: u64,
    /// `D`: dequeue (ns). Unused otherwise.
    pub v2: u64,
    /// `D`: dispatch, right before the poll starts (ns). Unused otherwise.
    pub v3: u64,
}

/// Timestamps of one activation of a task on its way to a CPU:
/// `Runnable` (`Task::wake`) -> enqueue (run queue push, or the
/// preemption-pending heap) -> dequeue (taken off either) -> dispatch (the
/// poll starts in `run_main`). Written only while a trace is recording; one
/// `D` sample is emitted at dispatch for DAG node tasks.
///
/// Only the first enqueue/dequeue after `Runnable` counts: a pending task
/// that is re-queued (`do_preemption` declined it) keeps its first enqueue,
/// so enqueue -> dequeue is the whole wait. A preempted task resumed later
/// is not a new activation (`Task::wake` does not make it `Runnable`) and
/// emits nothing. Plain loads and stores suffice: one activation is in
/// flight per task, and its steps are ordered by the scheduler locks.
pub struct DispatchStamps {
    runnable_ns: crate::atomic_u64::AtomicU64,
    enqueue_ns: crate::atomic_u64::AtomicU64,
    dequeue_ns: crate::atomic_u64::AtomicU64,
    path: AtomicU8,
}

impl Default for DispatchStamps {
    fn default() -> Self {
        Self::new()
    }
}

#[inline(always)]
fn now_ns() -> u64 {
    awkernel_lib::delay::uptime_nano() as u64
}

impl DispatchStamps {
    pub const fn new() -> Self {
        Self {
            runnable_ns: crate::atomic_u64::AtomicU64::new(0),
            enqueue_ns: crate::atomic_u64::AtomicU64::new(0),
            dequeue_ns: crate::atomic_u64::AtomicU64::new(0),
            path: AtomicU8::new(PATH_QUEUE),
        }
    }

    /// The task has just become `Runnable` (a new activation).
    #[inline]
    pub(crate) fn on_runnable(&self) {
        if !is_recording() {
            return;
        }
        self.enqueue_ns.store(0, Ordering::Relaxed);
        self.dequeue_ns.store(0, Ordering::Relaxed);
        self.runnable_ns.store(now_ns(), Ordering::Release);
    }

    /// The task is about to be put on a run queue (`PATH_QUEUE`) or on a
    /// CPU's preemption-pending heap (`PATH_PREEMPT`).
    #[inline]
    pub(crate) fn on_enqueue(&self, path: u8) {
        if self.runnable_ns.load(Ordering::Acquire) == 0
            || self.enqueue_ns.load(Ordering::Relaxed) != 0
        {
            return;
        }
        self.path.store(path, Ordering::Relaxed);
        self.enqueue_ns.store(now_ns(), Ordering::Release);
    }

    /// The task has just been taken off a run queue or a pending heap.
    #[inline]
    pub(crate) fn on_dequeue(&self) {
        if self.runnable_ns.load(Ordering::Acquire) == 0
            || self.enqueue_ns.load(Ordering::Acquire) == 0
            || self.dequeue_ns.load(Ordering::Relaxed) != 0
        {
            return;
        }
        self.dequeue_ns.store(now_ns(), Ordering::Release);
    }

    /// The poll of a new activation starts now: emit its `D` sample (DAG
    /// node tasks only) and close the activation.
    #[inline]
    pub(crate) fn on_dispatch(&self, dag: Option<(u32, u32)>) {
        let runnable = self.runnable_ns.load(Ordering::Acquire);
        if runnable == 0 {
            return;
        }
        self.runnable_ns.store(0, Ordering::Relaxed);
        let Some((dag_id, node_id)) = dag else {
            return;
        };
        let dispatch = now_ns();
        record(OverheadSample {
            kind: OVH_DISPATCH,
            id: dag_id,
            aux: u64::from(node_id) | (u64::from(self.path.load(Ordering::Relaxed)) << 32),
            v0: runnable,
            v1: self.enqueue_ns.load(Ordering::Acquire),
            v2: self.dequeue_ns.load(Ordering::Acquire),
            v3: dispatch,
        });
    }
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
        ..Default::default()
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
                        OVH_DISPATCH => format!(
                            "TRACE_OVH,{cpu_id},D,{},{},{},{},{},{},{}\r\n",
                            s.id,
                            s.aux & 0xffff_ffff,
                            if (s.aux >> 32) as u8 == PATH_PREEMPT {
                                'p'
                            } else {
                                'q'
                            },
                            s.v0,
                            s.v1,
                            s.v2,
                            s.v3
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
