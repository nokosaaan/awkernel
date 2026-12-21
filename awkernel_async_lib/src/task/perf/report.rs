//! Evaluation report of the perf module (`perf_report`).
//!
//! Ported from the JSA evaluation (`eval/jsa-main`, e0cd7bd4) so that the
//! schedulers of this branch are measured by the same profiler. With
//! `perf_timeline`, the same window also records the execution timeline and
//! the DAG-Fluid measurements of [`super::timeline`], and [`print`] prints
//! its `TRACE_BEGIN` .. `TRACE_END` block before `PERF_END`.
//!
//! The kernel records the statistics below for one window, and the primary
//! CPU prints them afterwards with [`print`] (see `kernel::main`). Nothing is
//! printed while recording, so the serial console does not disturb the
//! measured schedule.
//!
//! # What is recorded
//!
//! - **Perf states** (`PERF_STATE`): for each CPU and each state of the perf
//!   state machine (`Kernel`, `Task`, `ContextSwitch`, `ContextSwitchMain`,
//!   `Interrupt`, `Idle`, and the accounting itself, `Perf`), the number of
//!   intervals, their total, and the longest one, as the perf module already
//!   accounts them (see the definitions in [`super`]).
//! - **Scheduling-path latencies** (`PERF_LAT`): the same three values for the
//!   intervals of [`Latency`]. They are measured for DAG nodes only, which are
//!   the tasks of the clustered schedulers.
//! - **Jobs** (`PERF_JOB`): for each job of a DAG released in the window, its
//!   release (the tick target of the source), the enqueue of the source that
//!   started it, the end of its sink callback, and its absolute deadline. The
//!   response time is `finish - enqueue`.
//! - **DAG labels** (`PERF_DAG`): a label that an application gives to each
//!   DAG ID, e.g. the DAG file it was built from.
//! - **DAG edges** (`PERF_EDGE`): the topology of every DAG, so that the host
//!   finds the source, the sink and the edges of each DAG from the log alone.
//! - **Pub/sub timestamps** (`PERF_PUBSUB`): for each message of a DAG
//!   published or received in the window, keyed by DAG, node and period, the
//!   time of the first publish and the time the subscriber received all its
//!   inputs (`period-index-propagation`). Printed unless the kernel is built
//!   with `AWKERNEL_PERF_PUBSUB=0`.
//!
//! All times are in nanoseconds. The perf states are counted in CPU cycles,
//! and [`print`] converts them with the rate of the cycle counter over the
//! window.
//!
//! # Cost
//!
//! Recording is lock-free: each value is an atomic of the CPU that records
//! it, or of the job slot. The job table is allocated by [`start`], not on
//! the recording paths. The pub/sub timestamps are the exception: they are
//! kept in two locked maps, as in the earlier trace-based evaluation, with at
//! most [`MAX_PUBSUB_ENTRIES`] entries per role.

use alloc::{boxed::Box, collections::BTreeMap, format, string::String, vec::Vec};
use awkernel_lib::{
    console,
    cpu::NUM_MAX_CPU,
    sync::{mcs::MCSNode, mutex::Mutex},
};
use core::{
    fmt::Write,
    sync::atomic::{AtomicBool, AtomicPtr, AtomicU32, AtomicU64, AtomicU8, Ordering},
};

/// The format of the report. Incremented when a line changes.
const REPORT_VERSION: u32 = 2;

static RECORDING: AtomicBool = AtomicBool::new(false);

static WINDOW_START_NS: AtomicU64 = AtomicU64::new(0);
static WINDOW_END_NS: AtomicU64 = AtomicU64::new(0);
static WINDOW_START_CYCLES: AtomicU64 = AtomicU64::new(0);
static WINDOW_END_CYCLES: AtomicU64 = AtomicU64::new(0);

#[inline(always)]
fn now_ns() -> u64 {
    u64::try_from(awkernel_lib::delay::uptime_nano()).unwrap_or(u64::MAX)
}

/// True while the window is open.
#[inline(always)]
pub fn is_recording() -> bool {
    RECORDING.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------
// Count, total, and maximum.

/// The number of intervals, their total, and the longest one.
struct Stat {
    count: AtomicU64,
    total: AtomicU64,
    max: AtomicU64,
}

impl Stat {
    const fn new() -> Self {
        Self {
            count: AtomicU64::new(0),
            total: AtomicU64::new(0),
            max: AtomicU64::new(0),
        }
    }

    #[inline(always)]
    fn add(&self, value: u64) {
        // An interrupt handler on the same CPU can record in between, so the
        // updates are atomic read-modify-writes.
        self.count.fetch_add(1, Ordering::Relaxed);
        self.total.fetch_add(value, Ordering::Relaxed);
        self.max.fetch_max(value, Ordering::Relaxed);
    }

    fn clear(&self) {
        self.count.store(0, Ordering::Relaxed);
        self.total.store(0, Ordering::Relaxed);
        self.max.store(0, Ordering::Relaxed);
    }

    fn get(&self) -> (u64, u64, u64) {
        (
            self.count.load(Ordering::Relaxed),
            self.total.load(Ordering::Relaxed),
            self.max.load(Ordering::Relaxed),
        )
    }
}

// ---------------------------------------------------------------------------
// Per-CPU log2 histograms (Shared Histogram Wire Contract).

const NUM_BUCKETS: usize = 128;
const SUB_BITS: u32 = 2;
const HIST_CPUS: usize = 64;

/// Map `v` to a bucket index in `0..NUM_BUCKETS` (`SUB_BITS = 2` log2 sub-buckets).
#[inline(always)]
fn hist_bucket(v: u64) -> usize {
    if v < (1 << SUB_BITS) {
        v as usize
    } else {
        let exp = 63 - v.leading_zeros();
        let sub = ((v >> (exp - SUB_BITS)) & ((1 << SUB_BITS) - 1)) as usize;
        ((((exp as usize) - 1) << SUB_BITS) + sub).min(NUM_BUCKETS - 1)
    }
}

/// Lock-free per-CPU histogram of [`NUM_BUCKETS`] `AtomicU32` counters.
struct Hist {
    buckets: [AtomicU32; NUM_BUCKETS],
}

impl Hist {
    const fn new() -> Self {
        Self {
            buckets: [const { AtomicU32::new(0) }; NUM_BUCKETS],
        }
    }

    #[inline(always)]
    fn add(&self, value: u64) {
        let bucket = hist_bucket(value);
        if let Some(counter) = self.buckets.get(bucket) {
            counter.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn clear(&self) {
        for bucket in self.buckets.iter() {
            bucket.store(0, Ordering::Relaxed);
        }
    }

    fn format_sparse(&self) -> Option<String> {
        let mut out = String::new();
        for (idx, bucket) in self.buckets.iter().enumerate() {
            let count = bucket.load(Ordering::Relaxed);
            if count == 0 {
                continue;
            }
            if !out.is_empty() {
                out.push(';');
            }
            let _ = write!(out, "{idx}:{count}");
        }
        (!out.is_empty()).then_some(out)
    }
}

/// Allocate a static `AtomicPtr<T>` table lazily if still null and return its
/// base pointer. Allocations are leaked intentionally for the kernel lifetime.
fn ensure_table<T>(slot: &AtomicPtr<T>, len: usize, mut make: impl FnMut() -> T) -> *mut T {
    let ptr = slot.load(Ordering::Acquire);
    if !ptr.is_null() {
        return ptr;
    }
    let items: Box<[T]> = (0..len).map(|_| make()).collect();
    let table = Box::into_raw(items).cast::<T>();
    match slot.compare_exchange(
        core::ptr::null_mut(),
        table,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => table,
        Err(existing) => {
            // SAFETY: `table` came from `Box::into_raw` above and was not published.
            drop(unsafe { Box::from_raw(core::ptr::slice_from_raw_parts_mut(table, len)) });
            existing
        }
    }
}

#[inline(always)]
fn hist_slot(
    slot: &AtomicPtr<Hist>,
    cpu_id: usize,
    kind: usize,
    num_kinds: usize,
) -> Option<&'static Hist> {
    let table = slot.load(Ordering::Acquire);
    if table.is_null() || cpu_id >= HIST_CPUS || kind >= num_kinds {
        return None;
    }
    // SAFETY: `table` points to `HIST_CPUS * num_kinds` `Hist` elements allocated
    // in `start()` and never freed.
    Some(unsafe { &*table.add(cpu_id * num_kinds + kind) })
}

#[inline(always)]
fn state_hist(cpu_id: usize, state: usize) -> Option<&'static Hist> {
    hist_slot(&STATE_HISTS, cpu_id, state, NUM_STATES)
}

#[inline(always)]
fn latency_hist(cpu_id: usize, kind: usize) -> Option<&'static Hist> {
    hist_slot(&LATENCY_HISTS, cpu_id, kind, NUM_LATENCIES)
}

// ---------------------------------------------------------------------------
// Perf states.

/// The perf states, in the order of `PerfState`, and the accounting itself.
const STATE_NAMES: [&str; 8] = [
    "boot",
    "kernel",
    "task",
    "context_switch_yield",
    "context_switch_run_main",
    "interrupt",
    "idle",
    "perf",
];

/// The index of the accounting itself in [`STATE_NAMES`].
pub(super) const STATE_PERF: usize = 7;

const NUM_STATES: usize = STATE_NAMES.len();

static STATES: [[Stat; NUM_STATES]; NUM_MAX_CPU] =
    [const { [const { Stat::new() }; NUM_STATES] }; NUM_MAX_CPU];
/// `HIST_CPUS * NUM_STATES` histograms, allocated in `.bss`-free heap on [`start`].
static STATE_HISTS: AtomicPtr<Hist> = AtomicPtr::new(core::ptr::null_mut());

/// Return `(count, total_cycles, max_cycles)` for `state` on `cpu_id`.
#[inline(always)]
pub(super) fn state_stat(cpu_id: usize, state: usize) -> (u64, u64, u64) {
    STATES
        .get(cpu_id)
        .and_then(|states| states.get(state))
        .map_or((0, 0, 0), Stat::get)
}

/// Record an interval of `cycles` in the state `state` (an index of
/// [`STATE_NAMES`]) on `cpu_id`. Called by the perf state machine.
#[inline(always)]
pub(super) fn record_state(cpu_id: usize, state: usize, cycles: u64) {
    if !is_recording() {
        return;
    }
    if let Some(stat) = STATES.get(cpu_id).and_then(|states| states.get(state)) {
        stat.add(cycles);
    }
    if let Some(hist) = state_hist(cpu_id, state) {
        hist.add(cycles);
    }
}

// ---------------------------------------------------------------------------
// Scheduling-path latencies.

/// The intervals of the scheduling path of a DAG node.
///
/// A woken node becomes runnable (`Task::wake`), is pushed to the run queue
/// of its scheduler (enqueue), is taken from the run queue by a CPU (dequeue),
/// and starts or resumes running its own code (dispatch). A CPU takes it in
/// `run_main` when it looks for its next task (route `queue`), or in the
/// handler of a preemption request (route `preempt`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub enum Latency {
    /// Runnable to enqueue. A preempted node that is put back to the run
    /// queue does not become runnable, so it has no such interval.
    RunnableToEnqueue = 0,
    /// Enqueue to dequeue, route `queue`.
    EnqueueToDequeueQueue,
    /// Enqueue to dequeue, route `preempt`.
    EnqueueToDequeuePreempt,
    /// Dequeue to dispatch, route `queue`.
    DequeueToDispatchQueue,
    /// Dequeue to dispatch, route `preempt`.
    DequeueToDispatchPreempt,
    /// The release of a job (the tick target of the source) to the enqueue of
    /// the source that starts it.
    ReleaseToEnqueue,
    /// The preemption decision of a woken node: choosing the victim CPU and
    /// sending the request (`scheduler::request_preemption`).
    PreemptionDecision,
}

const LATENCY_NAMES: [&str; 7] = [
    "runnable_to_enqueue",
    "enqueue_to_dequeue_queue",
    "enqueue_to_dequeue_preempt",
    "dequeue_to_dispatch_queue",
    "dequeue_to_dispatch_preempt",
    "release_to_enqueue",
    "preemption_decision",
];

const NUM_LATENCIES: usize = LATENCY_NAMES.len();

static LATENCIES: [[Stat; NUM_LATENCIES]; NUM_MAX_CPU] =
    [const { [const { Stat::new() }; NUM_LATENCIES] }; NUM_MAX_CPU];
/// `HIST_CPUS * NUM_LATENCIES` histograms, allocated in heap on [`start`].
static LATENCY_HISTS: AtomicPtr<Hist> = AtomicPtr::new(core::ptr::null_mut());

/// Record an interval of `ns` of `kind` on the calling CPU.
#[inline(always)]
pub(crate) fn record_latency(kind: Latency, ns: u64) {
    if !is_recording() {
        return;
    }
    let cpu_id = awkernel_lib::cpu::cpu_id();
    if let Some(stat) = LATENCIES
        .get(cpu_id)
        .and_then(|latencies| latencies.get(kind as usize))
    {
        stat.add(ns);
    }
    if let Some(hist) = latency_hist(cpu_id, kind as usize) {
        hist.add(ns);
    }
}

/// The route by which a CPU took a node from its run queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Route {
    /// `run_main` took it when it looked for its next task.
    Queue = 1,
    /// The handler of a preemption request took it.
    Preempt = 2,
}

/// The timestamps of the scheduling path of a task. 0 means not stamped.
pub(crate) struct DispatchStamps {
    runnable: AtomicU64,
    enqueue: AtomicU64,
    dequeue: AtomicU64,
    route: AtomicU8,
}

impl DispatchStamps {
    pub(crate) const fn new() -> Self {
        Self {
            runnable: AtomicU64::new(0),
            enqueue: AtomicU64::new(0),
            dequeue: AtomicU64::new(0),
            route: AtomicU8::new(0),
        }
    }

    /// The task has become runnable.
    #[inline(always)]
    pub(crate) fn on_runnable(&self) {
        if is_recording() {
            self.runnable.store(now_ns(), Ordering::Relaxed);
        }
    }

    /// The task has been pushed to the run queue of a clustered scheduler
    /// at `now`.
    #[inline(always)]
    pub(crate) fn on_enqueue(&self, now: u64) {
        let runnable = self.runnable.swap(0, Ordering::Relaxed);
        if runnable != 0 {
            record_latency(Latency::RunnableToEnqueue, now.saturating_sub(runnable));
        }
        self.dequeue.store(0, Ordering::Relaxed);
        self.enqueue.store(now, Ordering::Relaxed);
    }

    /// A CPU has taken the task from its run queue by `route`.
    #[inline(always)]
    pub(crate) fn on_dequeue(&self, route: Route) {
        let enqueue = self.enqueue.swap(0, Ordering::Relaxed);
        if enqueue == 0 {
            return;
        }
        let now = now_ns();
        let kind = match route {
            Route::Queue => Latency::EnqueueToDequeueQueue,
            Route::Preempt => Latency::EnqueueToDequeuePreempt,
        };
        record_latency(kind, now.saturating_sub(enqueue));
        self.route.store(route as u8, Ordering::Relaxed);
        self.dequeue.store(now, Ordering::Relaxed);
    }

    /// The task starts or resumes running its own code.
    #[inline(always)]
    pub(crate) fn on_dispatch(&self) {
        let dequeue = self.dequeue.swap(0, Ordering::Relaxed);
        if dequeue == 0 {
            return;
        }
        let kind = if self.route.load(Ordering::Relaxed) == Route::Preempt as u8 {
            Latency::DequeueToDispatchPreempt
        } else {
            Latency::DequeueToDispatchQueue
        };
        record_latency(kind, now_ns().saturating_sub(dequeue));
    }
}

// ---------------------------------------------------------------------------
// Jobs.

/// The largest DAG ID recorded, plus one.
const MAX_DAGS: usize = 64;

/// Jobs kept per DAG. A DAG with a period of 30 ms or longer fits a 30-second
/// window.
const MAX_JOBS: usize = 1024;

/// One job. `tag` is the job number plus one, and 0 for an empty slot.
struct JobSlot {
    tag: AtomicU64,
    release: AtomicU64,
    deadline: AtomicU64,
    enqueue: AtomicU64,
    finish: AtomicU64,
}

impl JobSlot {
    const fn new() -> Self {
        Self {
            tag: AtomicU64::new(0),
            release: AtomicU64::new(0),
            deadline: AtomicU64::new(0),
            enqueue: AtomicU64::new(0),
            finish: AtomicU64::new(0),
        }
    }
}

/// `MAX_DAGS * MAX_JOBS` slots, allocated by [`start`] and never freed.
static JOBS: AtomicPtr<JobSlot> = AtomicPtr::new(core::ptr::null_mut());

/// Jobs that could not be recorded: a DAG ID of `MAX_DAGS` or more, or a slot
/// whose job had been overwritten.
static JOBS_DROPPED: AtomicU64 = AtomicU64::new(0);

fn job_slot(dag_id: u32, job: u64) -> Option<&'static JobSlot> {
    let table = JOBS.load(Ordering::Acquire);
    if table.is_null() {
        return None;
    }
    let dag = usize::try_from(dag_id).ok().filter(|&dag| dag < MAX_DAGS)?;
    let index = dag
        .checked_mul(MAX_JOBS)?
        .checked_add(usize::try_from(job % MAX_JOBS as u64).ok()?)?;
    // SAFETY: `table` points to `MAX_DAGS * MAX_JOBS` slots that are never
    // freed (see `start`), and `index` is below that.
    Some(unsafe { &*table.add(index) })
}

/// The source of DAG `dag_id` releases job `job` with the release time
/// `release_ns` and the absolute deadline `deadline_ns`.
pub(crate) fn on_job_release(dag_id: u32, job: u64, release_ns: u64, deadline_ns: u64) {
    if !is_recording() {
        return;
    }
    let Some(slot) = job_slot(dag_id, job) else {
        JOBS_DROPPED.fetch_add(1, Ordering::Relaxed);
        return;
    };
    slot.tag.store(0, Ordering::Release);
    slot.release.store(release_ns, Ordering::Relaxed);
    slot.deadline.store(deadline_ns, Ordering::Relaxed);
    slot.enqueue.store(0, Ordering::Relaxed);
    slot.finish.store(0, Ordering::Relaxed);
    slot.tag.store(job.saturating_add(1), Ordering::Release);

    let cpu_id = awkernel_lib::cpu::cpu_id();
    if let Some(last) = LAST_RELEASE.get(cpu_id) {
        last.store(encode_release(dag_id, job), Ordering::Relaxed);
    }
}

/// The slot of `(dag_id, job)` if it still holds that job.
fn live_job_slot(dag_id: u32, job: u64) -> Option<&'static JobSlot> {
    job_slot(dag_id, job).filter(|slot| slot.tag.load(Ordering::Acquire) == job.saturating_add(1))
}

/// The sink of DAG `dag_id` has finished job `job`.
pub(crate) fn on_job_finish(dag_id: u32, job: u64) {
    if let Some(slot) = live_job_slot(dag_id, job) {
        slot.finish.store(now_ns(), Ordering::Relaxed);
    }
}

/// Per CPU, the job that the last call of [`on_job_release`] released, for
/// the enqueue that follows it in the same `wake_task` (see
/// [`take_release`]). 0 if none. The two run with interrupts disabled, under
/// the lock of the task information.
static LAST_RELEASE: [AtomicU64; NUM_MAX_CPU] = [const { AtomicU64::new(0) }; NUM_MAX_CPU];

/// A released job: the DAG ID in the upper 16 bits, the job number plus one
/// in the lower 48 bits.
fn encode_release(dag_id: u32, job: u64) -> u64 {
    (u64::from(dag_id & 0xFFFF) << 48) | (job.saturating_add(1) & 0xFFFF_FFFF_FFFF)
}

/// A job that a wake released, see [`take_release`].
#[derive(Clone, Copy)]
pub(crate) struct Release(u64);

/// Forget the job released on the calling CPU, before a wake decides the
/// deadline of its task.
#[inline(always)]
pub(crate) fn clear_release() {
    if let Some(last) = LAST_RELEASE.get(awkernel_lib::cpu::cpu_id()) {
        last.store(0, Ordering::Relaxed);
    }
}

/// The job that the wake on the calling CPU has released since
/// [`clear_release`], if any.
#[inline(always)]
pub(crate) fn take_release() -> Option<Release> {
    let last = LAST_RELEASE.get(awkernel_lib::cpu::cpu_id())?;
    let value = last.swap(0, Ordering::Relaxed);
    (value != 0).then_some(Release(value))
}

/// The source that released `release` has been enqueued at `now`.
pub(crate) fn on_source_enqueue(release: Release, now: u64) {
    let dag_id = (release.0 >> 48) as u32;
    let Some(job) = (release.0 & 0xFFFF_FFFF_FFFF).checked_sub(1) else {
        return;
    };
    if let Some(slot) = live_job_slot(dag_id, job) {
        slot.enqueue.store(now, Ordering::Relaxed);
        let release_ns = slot.release.load(Ordering::Relaxed);
        record_latency(Latency::ReleaseToEnqueue, now.saturating_sub(release_ns));
    }
}

// ---------------------------------------------------------------------------
// DAG labels.

static DAG_LABELS: Mutex<Vec<(u32, String)>> = Mutex::new(Vec::new());

/// Give DAG `dag_id` a label for the report, e.g. the file it was built from.
/// The label must not contain a newline.
pub fn set_dag_label(dag_id: u32, label: &str) {
    let mut node = MCSNode::new();
    let mut labels = DAG_LABELS.lock(&mut node);
    labels.retain(|(id, _)| *id != dag_id);
    labels.push((dag_id, String::from(label)));
}

// ---------------------------------------------------------------------------
// Pub/sub timestamps.

/// Whether [`print`] prints the `PERF_PUBSUB` lines: `AWKERNEL_PERF_PUBSUB=0`
/// at build time leaves them out and skips recording them. The response-time
/// experiment does not need them, and the serial output takes time.
const PRINT_PUBSUB: bool = match option_env!("AWKERNEL_PERF_PUBSUB") {
    Some(value) => !matches!(value.as_bytes(), b"0"),
    None => true,
};

/// Number of pub/sub roles (`pub_id`/`sub_id`): the source, an intermediate
/// node, and the sink.
const PUBSUB_ROLES: usize = 3;

/// The most entries kept per role and direction in a window. The maps grow
/// on the recording path, so a window cannot grow them without bound.
const MAX_PUBSUB_ENTRIES: usize = 2048 * 8;

/// Timestamps of one direction, keyed by `(period, dag_id, node_id)` per role.
struct PubSubMap {
    maps: [BTreeMap<(u32, u32, u32), u64>; PUBSUB_ROLES],
    full_warned: bool,
}

impl PubSubMap {
    const fn new() -> Self {
        Self {
            maps: [BTreeMap::new(), BTreeMap::new(), BTreeMap::new()],
            full_warned: false,
        }
    }

    fn clear(&mut self) {
        for map in self.maps.iter_mut() {
            map.clear();
        }
        self.full_warned = false;
    }

    fn get(&self, key: &(u32, u32, u32)) -> Option<u64> {
        self.maps.iter().find_map(|map| map.get(key).copied())
    }
}

static PUBLISH: Mutex<PubSubMap> = Mutex::new(PubSubMap::new());
static SUBSCRIBE: Mutex<PubSubMap> = Mutex::new(PubSubMap::new());

/// The direction of a pub/sub timestamp.
#[derive(Clone, Copy)]
pub(crate) enum PubSub {
    Publish,
    Subscribe,
}

/// Record a pub/sub timestamp, if the window is open. The first timestamp of
/// a `(period, dag_id, node_id)` is kept.
pub(crate) fn record_pubsub(
    direction: PubSub,
    period: usize,
    ns: u64,
    role: u32,
    dag_id: u32,
    node_id: u32,
) {
    if !PRINT_PUBSUB || !is_recording() {
        return;
    }
    let Some(role_index) = usize::try_from(role).ok().filter(|&r| r < PUBSUB_ROLES) else {
        log::warn!("pub/sub role out of range: {role}");
        return;
    };
    let period = u32::try_from(period).unwrap_or(u32::MAX);

    let table = match direction {
        PubSub::Publish => &PUBLISH,
        PubSub::Subscribe => &SUBSCRIBE,
    };
    let mut node = MCSNode::new();
    let mut table = table.lock(&mut node);
    let Some(map) = table.maps.get_mut(role_index) else {
        return;
    };
    if map.len() >= MAX_PUBSUB_ENTRIES {
        if !table.full_warned {
            table.full_warned = true;
            log::warn!(
                "perf report: the pub/sub table is full ({MAX_PUBSUB_ENTRIES} entries); later timestamps of this window are not recorded"
            );
        }
        return;
    }
    map.entry((period, dag_id, node_id)).or_insert(ns);
}

fn clear_pubsub() {
    let mut node = MCSNode::new();
    PUBLISH.lock(&mut node).clear();
    let mut node = MCSNode::new();
    SUBSCRIBE.lock(&mut node).clear();
}

/// Print the pub/sub timestamps, one line per `(dag_id, node_id, period)`.
pub fn print_pubsub() {
    line("# PERF_PUBSUB,dag_id,node_id,period,publish_ns,subscribe_ns");
    if !PRINT_PUBSUB {
        line("# PERF_PUBSUB omitted (AWKERNEL_PERF_PUBSUB=0)");
        return;
    }

    let mut node1 = MCSNode::new();
    let publish = PUBLISH.lock(&mut node1);
    let mut node2 = MCSNode::new();
    let subscribe = SUBSCRIBE.lock(&mut node2);

    let mut keys: Vec<(u32, u32, u32)> = publish
        .maps
        .iter()
        .chain(subscribe.maps.iter())
        .flat_map(|map| {
            map.keys()
                .map(|&(period, dag_id, node_id)| (dag_id, node_id, period))
        })
        .collect();
    keys.sort_unstable();
    keys.dedup();

    let fmt = |ns: Option<u64>| match ns {
        Some(ns) => format!("{ns}"),
        None => String::from("-"),
    };
    for (dag_id, node_id, period) in keys {
        let key = (period, dag_id, node_id);
        line(&format!(
            "PERF_PUBSUB,{dag_id},{node_id},{period},{},{}",
            fmt(publish.get(&key)),
            fmt(subscribe.get(&key)),
        ));
    }
}

// ---------------------------------------------------------------------------
// Window.

/// Open the window: clear the statistics and start recording.
pub fn start() {
    ensure_table(&JOBS, MAX_DAGS * MAX_JOBS, JobSlot::new);
    let state_len = HIST_CPUS * NUM_STATES;
    let state_ptr = ensure_table(&STATE_HISTS, state_len, Hist::new);
    let latency_len = HIST_CPUS * NUM_LATENCIES;
    let latency_ptr = ensure_table(&LATENCY_HISTS, latency_len, Hist::new);

    for stat in STATES.iter().flatten().chain(LATENCIES.iter().flatten()) {
        stat.clear();
    }
    // SAFETY: `state_ptr` / `latency_ptr` point to `state_len` / `latency_len`
    // initialized `Hist` elements allocated above and never freed.
    let state_hists = unsafe { core::slice::from_raw_parts(state_ptr, state_len) };
    let latency_hists = unsafe { core::slice::from_raw_parts(latency_ptr, latency_len) };
    for hist in state_hists.iter().chain(latency_hists.iter()) {
        hist.clear();
    }
    JOBS_DROPPED.store(0, Ordering::Relaxed);
    clear_pubsub();

    WINDOW_START_CYCLES.store(awkernel_lib::delay::cpu_counter(), Ordering::Relaxed);
    WINDOW_START_NS.store(now_ns(), Ordering::Relaxed);
    #[cfg(feature = "perf_timeline")]
    super::timeline::start();
    RECORDING.store(true, Ordering::Release);
}

/// Close the window. The recording paths that are running finish within the
/// wait below.
pub fn stop() {
    RECORDING.store(false, Ordering::Release);
    #[cfg(feature = "perf_timeline")]
    super::timeline::stop();
    WINDOW_END_CYCLES.store(awkernel_lib::delay::cpu_counter(), Ordering::Relaxed);
    WINDOW_END_NS.store(now_ns(), Ordering::Relaxed);
    awkernel_lib::delay::wait_millisec(1);
}

// ---------------------------------------------------------------------------
// Print.

fn line(text: &str) {
    console::print(text);
    console::print("\r\n");
}

/// Convert `cycles` of the cycle counter into nanoseconds with the rate over
/// the window.
fn cycles_to_ns(cycles: u64) -> u64 {
    let ns = WINDOW_END_NS
        .load(Ordering::Relaxed)
        .saturating_sub(WINDOW_START_NS.load(Ordering::Relaxed));
    let total_cycles = WINDOW_END_CYCLES
        .load(Ordering::Relaxed)
        .saturating_sub(WINDOW_START_CYCLES.load(Ordering::Relaxed));
    if total_cycles == 0 {
        return 0;
    }
    let converted = u128::from(cycles) * u128::from(ns) / u128::from(total_cycles);
    u64::try_from(converted).unwrap_or(u64::MAX)
}

fn stat_fields(count: u64, total: u64, max: u64) -> String {
    let avg = total.checked_div(count).unwrap_or(0);
    format!("{count},{avg},{max},{total}")
}

/// Print the perf states of every CPU, as count, average, WCET and total.
pub fn print_states() {
    line("# PERF_STATE,cpu,state,count,avg_ns,wcet_ns,total_ns");
    let num_cpu = awkernel_lib::cpu::num_cpu();
    for (cpu_id, states) in STATES.iter().enumerate().take(num_cpu) {
        // `boot` is never left during the window.
        for (state, stat) in states.iter().enumerate().skip(1) {
            let (count, total, max) = stat.get();
            if count == 0 {
                continue;
            }
            let name = STATE_NAMES.get(state).copied().unwrap_or("?");
            line(&format!(
                "PERF_STATE,{cpu_id},{name},{}",
                stat_fields(count, cycles_to_ns(total), cycles_to_ns(max))
            ));
        }
    }
}

/// Print the scheduling-path latencies of every CPU, as count, average, WCET
/// and total.
pub fn print_latencies() {
    line("# PERF_LAT,cpu,kind,count,avg_ns,wcet_ns,total_ns");
    let num_cpu = awkernel_lib::cpu::num_cpu();
    for (cpu_id, latencies) in LATENCIES.iter().enumerate().take(num_cpu) {
        for (kind, stat) in latencies.iter().enumerate() {
            let (count, total, max) = stat.get();
            if count == 0 {
                continue;
            }
            let name = LATENCY_NAMES.get(kind).copied().unwrap_or("?");
            line(&format!(
                "PERF_LAT,{cpu_id},{name},{}",
                stat_fields(count, total, max)
            ));
        }
    }
}

/// Print the per-CPU sparse histograms of perf states and scheduling-path
/// latencies.
pub fn print_histograms() {
    line("# PERF_HIST,group,cpu,kind,buckets");
    let num_cpu = awkernel_lib::cpu::num_cpu().min(HIST_CPUS);
    for cpu_id in 0..num_cpu {
        // `boot` is never left during the window.
        for (state, &name) in STATE_NAMES.iter().enumerate().skip(1) {
            let Some(buckets) = state_hist(cpu_id, state).and_then(Hist::format_sparse) else {
                continue;
            };
            line(&format!("PERF_HIST,state,{cpu_id},{name},{buckets}"));
        }
    }
    for cpu_id in 0..num_cpu {
        for (kind, &name) in LATENCY_NAMES.iter().enumerate() {
            let Some(buckets) = latency_hist(cpu_id, kind).and_then(Hist::format_sparse) else {
                continue;
            };
            line(&format!("PERF_HIST,latency,{cpu_id},{name},{buckets}"));
        }
    }
}

/// Print the DAG labels, the DAG edges and every recorded job.
pub fn print_jobs() {
    {
        let mut node = MCSNode::new();
        let labels = DAG_LABELS.lock(&mut node);
        line("# PERF_DAG,dag_id,label");
        for (dag_id, label) in labels.iter() {
            line(&format!("PERF_DAG,{dag_id},{label}"));
        }
    }

    line("# PERF_EDGE,dag_id,src_node_id,dst_node_id");
    for (dag_id, src, dst) in crate::dag::get_all_dag_edges() {
        line(&format!("PERF_EDGE,{dag_id},{src},{dst}"));
    }

    let fmt = |ns: u64| {
        if ns == 0 {
            String::from("-")
        } else {
            format!("{ns}")
        }
    };

    line("# PERF_JOB,dag_id,job,release_ns,enqueue_ns,finish_ns,deadline_ns");
    let mut jobs: Vec<(u64, &JobSlot)> = Vec::new();
    for dag_id in 0..MAX_DAGS as u32 {
        jobs.clear();
        for job in 0..MAX_JOBS as u64 {
            let Some(slot) = job_slot(dag_id, job) else {
                continue;
            };
            if let Some(job) = slot.tag.load(Ordering::Acquire).checked_sub(1) {
                jobs.push((job, slot));
            }
        }
        jobs.sort_unstable_by_key(|(job, _)| *job);
        for (job, slot) in jobs.iter() {
            line(&format!(
                "PERF_JOB,{dag_id},{job},{},{},{},{}",
                slot.release.load(Ordering::Relaxed),
                fmt(slot.enqueue.load(Ordering::Relaxed)),
                fmt(slot.finish.load(Ordering::Relaxed)),
                slot.deadline.load(Ordering::Relaxed),
            ));
        }
    }
}

/// Print the whole report: the window, the perf states, the scheduling-path
/// latencies, the histograms, the jobs, and the pub/sub timestamps, between
/// `PERF_BEGIN` and `PERF_END`.
pub fn print() {
    line(&format!("PERF_BEGIN,{REPORT_VERSION}"));
    line("# PERF_WINDOW,start_ns,end_ns,num_cpu");
    line(&format!(
        "PERF_WINDOW,{},{},{}",
        WINDOW_START_NS.load(Ordering::Relaxed),
        WINDOW_END_NS.load(Ordering::Relaxed),
        awkernel_lib::cpu::num_cpu()
    ));
    let window_ns = WINDOW_END_NS
        .load(Ordering::Relaxed)
        .saturating_sub(WINDOW_START_NS.load(Ordering::Relaxed));
    let window_cycles = WINDOW_END_CYCLES
        .load(Ordering::Relaxed)
        .saturating_sub(WINDOW_START_CYCLES.load(Ordering::Relaxed));
    line("# PERF_HIST_SCALE,window_ns,window_cycles");
    line(&format!("PERF_HIST_SCALE,{window_ns},{window_cycles}"));
    print_states();
    print_latencies();
    print_histograms();
    print_jobs();
    print_pubsub();
    line(&format!(
        "PERF_DROPPED,jobs,{}",
        JOBS_DROPPED.load(Ordering::Relaxed)
    ));
    #[cfg(feature = "perf_timeline")]
    super::timeline::dump_to_console();
    line("PERF_END");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hist_bucket_mapping_and_boundaries() {
        assert_eq!(hist_bucket(0), 0);
        assert_eq!(hist_bucket(1), 1);
        assert_eq!(hist_bucket(2), 2);
        assert_eq!(hist_bucket(3), 3);

        assert_eq!(hist_bucket(4), 4);
        assert_eq!(hist_bucket(5), 5);
        assert_eq!(hist_bucket(6), 6);
        assert_eq!(hist_bucket(7), 7);

        assert_eq!(hist_bucket(8), 8);
        assert_eq!(hist_bucket(9), 8);
        assert_eq!(hist_bucket(10), 9);
        assert_eq!(hist_bucket(15), 11);
        assert_eq!(hist_bucket(16), 12);

        // Highest exact bucket before clamping: exp = 32 (values in [2^32, 2^33 - 1])
        assert_eq!(hist_bucket(1u64 << 32), 124);
        assert_eq!(hist_bucket((1u64 << 33) - 1), 127);
        // Clamped above 2^33 - 1
        assert_eq!(hist_bucket(1u64 << 33), 127);
        assert_eq!(hist_bucket(u64::MAX), 127);
    }

    #[test]
    fn hist_sparse_formatting_and_clear() {
        let hist = Hist::new();
        assert_eq!(hist.format_sparse(), None);

        hist.add(0);
        hist.add(8);
        hist.add(9);
        hist.add(u64::MAX);
        assert_eq!(hist.format_sparse(), Some(String::from("0:1;8:2;127:1")));

        hist.clear();
        assert_eq!(hist.format_sparse(), None);
    }

    #[test]
    fn start_allocates_hist_tables_and_records() {
        stop();
        start();
        let cpu_id = awkernel_lib::cpu::cpu_id();
        record_state(cpu_id, 1, 64);
        record_latency(Latency::RunnableToEnqueue, 128);
        stop();

        assert!(state_hist(cpu_id, 1)
            .and_then(Hist::format_sparse)
            .is_some());
        assert!(latency_hist(cpu_id, Latency::RunnableToEnqueue as usize)
            .and_then(Hist::format_sparse)
            .is_some());
        assert!(state_hist(HIST_CPUS, 1).is_none());

        start();
        stop();
        assert_eq!(state_hist(cpu_id, 1).and_then(Hist::format_sparse), None);
        assert_eq!(
            latency_hist(cpu_id, Latency::RunnableToEnqueue as usize).and_then(Hist::format_sparse),
            None
        );
    }
}
