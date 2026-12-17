//! Lock-free per-CPU task execution timeline recorder (`perf_timeline`).
//!
//! Shares the measurement window with [`super::report`] when `perf_report` is
//! enabled, or can be driven directly via [`start`], [`stop`], and [`print`].
//! Each CPU writes into its own fixed-capacity slice buffer without locks, and
//! [`print`] serializes the buffer in the compact `TRACE_EVZ` format accepted by
//! `awkernel_script/trace_view/trace_log.py` and `plot_trace.py`.

use super::compact::EvEncoder;
use alloc::{format, string::String, vec::Vec};
use awkernel_lib::{console, cpu::NUM_MAX_CPU, sync::mutex::MCSNode};
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

const fn env_usize_or(value: Option<&str>, default: usize) -> usize {
    let Some(value) = value else {
        return default;
    };
    let bytes = value.as_bytes();
    assert!(!bytes.is_empty(), "AWKERNEL_PERF_TIMELINE_CAP is empty");
    let mut result: usize = 0;
    let mut i = 0;
    while i < bytes.len() {
        let digit = bytes[i];
        assert!(
            digit.is_ascii_digit(),
            "AWKERNEL_PERF_TIMELINE_CAP is not decimal"
        );
        result = match result.checked_mul(10) {
            Some(v) => match v.checked_add((digit - b'0') as usize) {
                Some(v) => v,
                None => panic!("AWKERNEL_PERF_TIMELINE_CAP overflows usize"),
            },
            None => panic!("AWKERNEL_PERF_TIMELINE_CAP overflows usize"),
        };
        i += 1;
    }
    result
}

/// Maximum number of start/end events recorded per CPU.
/// Default: 8192 events x 16 bytes = 128 KiB per CPU, allocated lazily on `start()`.
pub const TIMELINE_CAP: usize = env_usize_or(option_env!("AWKERNEL_PERF_TIMELINE_CAP"), 8192);

pub const KIND_START: u8 = 0;
pub const KIND_END: u8 = 1;

/// One task execution boundary event on a CPU.
#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct TimelineEvent {
    pub tsc: u64,
    pub task_id: u32,
    pub kind: u8,
}

static ENABLED: AtomicBool = AtomicBool::new(false);
static IDX: [AtomicUsize; NUM_MAX_CPU] = [const { AtomicUsize::new(0) }; NUM_MAX_CPU];
static mut BUFS: [Option<Vec<TimelineEvent>>; NUM_MAX_CPU] = [const { None }; NUM_MAX_CPU];

static CAL_START_TSC: AtomicU64 = AtomicU64::new(0);
static CAL_START_US: AtomicU64 = AtomicU64::new(0);
static CAL_END_TSC: AtomicU64 = AtomicU64::new(0);
static CAL_END_US: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn record(cpu_id: usize, task_id: u32, kind: u8) {
    if !ENABLED.load(Ordering::Acquire) || cpu_id >= NUM_MAX_CPU {
        return;
    }
    let i = IDX[cpu_id].fetch_add(1, Ordering::Relaxed);
    if i >= TIMELINE_CAP {
        return;
    }
    let tsc = awkernel_lib::delay::cpu_counter();
    // SAFETY: `start()` allocates `BUFS[cpu_id]` before setting `ENABLED` with
    // `Release` ordering, and only the current CPU writes to `BUFS[cpu_id][i]`
    // while recording.
    unsafe {
        let bufs = &mut *core::ptr::addr_of_mut!(BUFS);
        if let Some(slot) = bufs[cpu_id].as_mut().and_then(|buf| buf.get_mut(i)) {
            *slot = TimelineEvent { tsc, task_id, kind };
        }
    }
}

/// Record that `task_id` began or resumed executing on `cpu_id`.
#[inline(always)]
pub(crate) fn record_start(cpu_id: usize, task_id: u32) {
    record(cpu_id, task_id, KIND_START);
}

/// Record that `task_id` stopped or yielded execution on `cpu_id`.
#[inline(always)]
pub(crate) fn record_end(cpu_id: usize, task_id: u32) {
    record(cpu_id, task_id, KIND_END);
}

struct TaskMeta {
    id: u32,
    dag_id: Option<u32>,
    node_id: Option<u32>,
    cpus: String,
    name: alloc::borrow::Cow<'static, str>,
}

/// Allocate per-CPU buffers (if not yet allocated), reset indices, record start
/// calibration timestamps, and enable timeline recording.
pub fn start() {
    start_for_cpus(awkernel_lib::cpu::num_cpu());
}

fn start_for_cpus(num_cpu: usize) {
    if ENABLED.load(Ordering::Acquire) {
        return;
    }

    let n = num_cpu.min(NUM_MAX_CPU);
    // SAFETY: `ENABLED` is false, so no concurrent writers exist during setup.
    unsafe {
        let bufs = &mut *core::ptr::addr_of_mut!(BUFS);
        for buf in bufs.iter_mut().take(n) {
            if buf.is_none() {
                *buf = Some(alloc::vec![TimelineEvent::default(); TIMELINE_CAP]);
            }
        }
    }
    for idx in IDX.iter().take(n) {
        idx.store(0, Ordering::Relaxed);
    }

    CAL_START_TSC.store(awkernel_lib::delay::cpu_counter(), Ordering::Relaxed);
    CAL_START_US.store(awkernel_lib::delay::uptime(), Ordering::Relaxed);
    ENABLED.store(true, Ordering::Release);
}

/// Stop timeline recording and capture the end calibration point.
pub fn stop() {
    if !ENABLED.swap(false, Ordering::AcqRel) {
        return;
    }
    CAL_END_TSC.store(awkernel_lib::delay::cpu_counter(), Ordering::Relaxed);
    CAL_END_US.store(awkernel_lib::delay::uptime(), Ordering::Relaxed);
}

/// True while timeline recording is enabled.
pub fn is_enabled() -> bool {
    ENABLED.load(Ordering::Acquire)
}

/// Number of dropped timeline events on `cpu_id` due to full buffer.
pub fn num_dropped(cpu_id: usize) -> usize {
    IDX.get(cpu_id).map_or(0, |idx| {
        idx.load(Ordering::Relaxed).saturating_sub(TIMELINE_CAP)
    })
}

/// Return a snapshot of recorded events on `cpu_id`. Must be called after [`stop`].
pub fn events(cpu_id: usize) -> Vec<TimelineEvent> {
    if cpu_id >= NUM_MAX_CPU {
        return Vec::new();
    }
    let n = IDX[cpu_id].load(Ordering::Relaxed).min(TIMELINE_CAP);
    // SAFETY: Caller invokes after `stop()`.
    unsafe {
        let bufs = &*core::ptr::addr_of!(BUFS);
        match bufs[cpu_id].as_ref() {
            Some(buf) => buf[..n].to_vec(),
            None => Vec::new(),
        }
    }
}

fn dump_events_to<F: FnMut(&str)>(
    emit: &mut F,
    num_cpu: usize,
    cal: (u64, u64, u64, u64),
    tasks: &[TaskMeta],
    edges: &[(u32, u32, u32)],
    per_cpu_events: &[Vec<TimelineEvent>],
    dropped_counts: &[usize],
) {
    let (start_tsc, start_us, end_tsc, end_us) = cal;
    emit("TRACE_BEGIN\r\n");
    emit(&format!("TRACE_CAL,start,{start_tsc},{start_us}\r\n"));
    emit(&format!("TRACE_CAL,end,{end_tsc},{end_us}\r\n"));

    for meta in tasks {
        let (dag_id, node_id) = match (meta.dag_id, meta.node_id) {
            (Some(d), Some(n)) => (format!("{d}"), format!("{n}")),
            _ => (String::from("-"), String::from("-")),
        };
        emit(&format!(
            "TRACE_TASK,{},{dag_id},{node_id},{},{}\r\n",
            meta.id, meta.cpus, meta.name
        ));
    }

    for &(dag_id, src, dst) in edges {
        emit(&format!("TRACE_DAG,{dag_id},{src},{dst}\r\n"));
    }

    for cpu_id in 0..num_cpu {
        let evs = &per_cpu_events[cpu_id];
        let mut out = format!("TRACE_EVZ,{cpu_id}\n");
        let mut enc = EvEncoder::default();
        for e in evs {
            let kind = match e.kind {
                KIND_START => 'S',
                KIND_END => 'E',
                _ => 'R',
            };
            enc.push(&mut out, e.task_id, kind, e.tsc, None);
            if out.len() > 4096 {
                emit(&out);
                out.clear();
            }
        }
        if !out.is_empty() {
            emit(&out);
        }
        emit(&format!("TRACE_COUNT,{cpu_id},{}\r\n", evs.len()));
        if dropped_counts[cpu_id] > 0 {
            emit(&format!(
                "TRACE_DROPPED,{cpu_id},{}\r\n",
                dropped_counts[cpu_id]
            ));
        }
    }

    emit("TRACE_END\r\n");
}

/// Dump the recorded timeline to the console in `TRACE_*` (`TRACE_EVZ`) format.
pub fn print() {
    if is_enabled() {
        console::print("timeline is running; stop it before printing\r\n");
        return;
    }

    let cal = (
        CAL_START_TSC.load(Ordering::Relaxed),
        CAL_START_US.load(Ordering::Relaxed),
        CAL_END_TSC.load(Ordering::Relaxed),
        CAL_END_US.load(Ordering::Relaxed),
    );
    if cal.0 == 0 {
        return;
    }

    let num_cpu = awkernel_lib::cpu::num_cpu().min(NUM_MAX_CPU);
    let tasks: Vec<TaskMeta> = super::super::get_tasks()
        .into_iter()
        .map(|t| {
            let dag_ids = {
                let mut node = MCSNode::new();
                let info = t.info.lock(&mut node);
                info.dag_info.as_ref().map(|d| (d.dag_id, d.node_id))
            };
            let cpus = match &t.cpu_set {
                Some(set) => {
                    let mut s = String::new();
                    for cpu in set.iter() {
                        if !s.is_empty() {
                            s.push('|');
                        }
                        s.push_str(&format!("{cpu}"));
                    }
                    s
                }
                None => String::from("-"),
            };
            TaskMeta {
                id: t.id,
                dag_id: dag_ids.map(|(d, _)| d),
                node_id: dag_ids.map(|(_, n)| n),
                cpus,
                name: t.name.clone(),
            }
        })
        .collect();
    let edges = crate::dag::get_all_dag_edges();

    let mut per_cpu_events = Vec::with_capacity(num_cpu);
    let mut dropped = Vec::with_capacity(num_cpu);
    for cpu_id in 0..num_cpu {
        per_cpu_events.push(events(cpu_id));
        dropped.push(num_dropped(cpu_id));
    }

    dump_events_to(
        &mut |chunk| console::print(chunk),
        num_cpu,
        cal,
        &tasks,
        &edges,
        &per_cpu_events,
        &dropped,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{borrow::Cow, vec};

    #[test]
    fn start_record_stop_and_drop_count() {
        stop();
        start_for_cpus(2);
        assert!(is_enabled());

        record_start(0, 7);
        record_end(0, 7);
        for _ in 0..(TIMELINE_CAP + 5) {
            record_start(1, 9);
        }

        stop();
        assert!(!is_enabled());
        assert_eq!(events(0).len(), 2);
        assert_eq!(events(0)[0].task_id, 7);
        assert_eq!(events(0)[0].kind, KIND_START);
        assert_eq!(events(0)[1].kind, KIND_END);
        assert_eq!(events(1).len(), TIMELINE_CAP);
        assert_eq!(num_dropped(0), 0);
        assert_eq!(num_dropped(1), 5);
    }

    #[test]
    fn dump_emits_valid_trace_evz_lines() {
        let tasks = vec![TaskMeta {
            id: 11,
            dag_id: Some(1),
            node_id: Some(2),
            cpus: String::from("1|2"),
            name: Cow::Borrowed("worker"),
        }];
        let edges = vec![(1, 0, 2)];
        let per_cpu = vec![
            vec![
                TimelineEvent {
                    tsc: 1000,
                    task_id: 11,
                    kind: KIND_START,
                },
                TimelineEvent {
                    tsc: 1256,
                    task_id: 11,
                    kind: KIND_END,
                },
            ],
            Vec::new(),
        ];
        let dropped = vec![0, 3];
        let mut out = String::new();
        dump_events_to(
            &mut |s| out.push_str(s),
            2,
            (900, 10, 2000, 20),
            &tasks,
            &edges,
            &per_cpu,
            &dropped,
        );
        assert!(
            out.starts_with("TRACE_BEGIN\r\nTRACE_CAL,start,900,10\r\nTRACE_CAL,end,2000,20\r\n")
        );
        assert!(out.contains("TRACE_TASK,11,1,2,1|2,worker\r\n"));
        assert!(out.contains("TRACE_DAG,1,0,2\r\n"));
        assert!(out.contains("TRACE_EVZ,0\ne11S3e8\ne11E100\nTRACE_COUNT,0,2\r\n"));
        assert!(out.contains("TRACE_EVZ,1\nTRACE_COUNT,1,0\r\nTRACE_DROPPED,1,3\r\n"));
        assert!(out.ends_with("TRACE_END\r\n"));
    }
}
