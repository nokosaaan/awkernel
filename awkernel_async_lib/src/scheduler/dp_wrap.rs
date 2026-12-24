//! DP-WRAP's core computation (Funk, Levin, Sadowski, Pye, Brandt, "DP-FAIR:
//! a unifying theory for optimal hard real-time multiprocessor scheduling",
//! Real-Time Systems 2011, Section 4.2): McNaughton's wrap-around algorithm,
//! used here as DAG-Fluid's real dispatch mechanism within one Deadline
//! Partition (DP). `dag_sched::planner` lays out every DP of the coming
//! span with [`wrap_blocks`] and publishes each CPU's switch points to
//! [`switch_table`]; [`dp_switch`] applies them on each CPU at their own
//! times.
//!
//! # The algorithm, transcribed from the primary source (Section 4.2)
//!
//! "To schedule jobs in σj, make a 'block' of length δi for each Ti, and
//! line these blocks up along a number line (in any order), starting at
//! zero. Their total length will be no more than m. Split this stack of
//! blocks into length 1 chunks at 1, 2, ..., m − 1, and assign each chunk
//! to its own processor. Each length 1 chunk of tasks represents the
//! scheduling of tasks on the respective processor; tasks which are sliced
//! in two migrate between their two processors [...] To find the actual
//! timing points of context switches [...] within any σj, multiply each
//! length 1 segment by Lj."
//!
//! For DAG-Fluid, each "task" `Ti` in the quote above is one currently-
//! active segment of one admitted DAG-Fluid DAG, and `δi` is that
//! segment's own execution rate `θ_i,j` (`dag_fluid::SegmentSchedule::rate`,
//! computed in Phase 1) rather than a whole periodic task's density -- the
//! DP-FAIR paper's `δi = ei/min(pi,Di)` and DAG-Fluid's `θ_i,j` play the
//! same structural role (a fraction of one processor a unit of work is
//! entitled to for the duration of one scheduling interval), which is why
//! the same wrap-around construction applies directly.
//!
//! # WCET note
//! By explicit user direction (this is a measurement probe for the paper's
//! theory-vs-reality discussion, not a WCET-proven dispatch mechanism),
//! this module does not carry a proven WCET bound. It stays
//! allocation-bounded and panic-free regardless: [`wrap_blocks`] allocates
//! exactly `m` `Vec`s up front (`(0..m).map(...)`, no further reallocation
//! beyond ordinary `Vec::push` growth bounded by `densities.len()`), and
//! every arithmetic path is on plain `f64` (no indexing that can panic: the
//! `proc >= m` case is checked and simply stops emitting further blocks
//! rather than indexing out of bounds -- reachable only if the *caller*
//! violates the `Σdensities <= m` precondition, at which point silently
//! dropping the remainder here is the same "defensive, not expected"
//! posture `dag_fluid::heavy_capacity_and_deadline` documents for its own
//! analogous precondition).

pub mod dp_switch;
pub(crate) mod overrun;
pub mod slot_measure;
pub mod switch_table;

use super::{
    get_priority, perf_wake, request_preemption, start_running, ConditionalNext, Scheduler,
    SchedulerType, Task, GLOBAL_WAKE_GET_MUTEX,
};
use crate::task::NUM_DAG_POOL_TASK_IN_QUEUE;
use crate::{
    dag::calculate_and_update_dag_deadline,
    task::{get_task_running, set_current_task, PriorityValue, State, MAX_TASK_PRIORITY},
};
use alloc::{
    collections::{BTreeMap, BinaryHeap},
    sync::Arc,
    vec::Vec,
};
use array_macro::array;
use awkernel_lib::{
    cpu::NUM_MAX_CPU,
    sync::mutex::{MCSNode, Mutex},
};
use core::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use switch_table::NodeSlot;

/// McNaughton's wrap-around algorithm. `densities` are `(BlockId, density)`
/// pairs in the order to lay them along the number line (Funk et al.'s "in
/// any order" -- see this module's own doc for what `density` means for a
/// DAG-Fluid segment); `Σdensity <= m` is the caller's precondition (the
/// same shared-pool admission check `dag_sched::resource::reserve_dagfluid_capacity`
/// already enforces).
///
/// Returns one `Vec` per processor (`result.len() == m`, `result[p]` is
/// processor `p`'s own dispatch order), each an ordered list of `(index
/// into densities, start, end)`. `start`/`end` are offsets *within that
/// processor's own unit-length chunk* (`0.0..=1.0`), not yet multiplied by
/// the DP's own length `Lj` -- the paper's own "except for this last
/// multiplication, all calculations can be done once as a preprocessing
/// step" (Sect. 4.2); the caller scales by `Lj` (see this module's own
/// tests for a worked example of both steps together).
pub fn wrap_blocks(densities: &[(usize, f64)], m: usize) -> Vec<Vec<(usize, f64, f64)>> {
    let mut result: Vec<Vec<(usize, f64, f64)>> = (0..m).map(|_| Vec::new()).collect();
    let mut pos = 0.0_f64;

    for &(id, density) in densities {
        let mut remaining = density;
        while remaining > 0.0 {
            let proc = pos as usize;
            if proc >= m {
                // Caller violated the `Σdensity <= m` precondition -- see
                // this module's own doc for why this is a defensive stop,
                // not a panic.
                break;
            }
            let chunk_offset = pos - proc as f64;
            let space_in_chunk = 1.0 - chunk_offset;
            let take = remaining.min(space_in_chunk);
            result[proc].push((id, chunk_offset, chunk_offset + take));
            remaining -= take;
            pos += take;
        }
    }

    result
}

/// DAG-Fluid's real dispatch (`SchedulerType::DpWrap`): a task's own CPU
/// affinity is not fixed at spawn time (unlike `EDF`/`ActiveVp`)
/// -- it is *which DAG a CPU is currently entitled to*, set by
/// [`dp_switch`] at each switch point of the CPU's own switch table. Once
/// a CPU is entitled to `dag_id`, any of that DAG's
/// own ready nodes may run there -- entitlement is per-DAG, not per
/// individual node or per-segment (see this crate's own design discussion
/// in `applications/rd_gen_to_dags/src/dag_fluid.rs`'s
/// `segment_completion_gates` doc for why per-segment tracking was ruled
/// out: a node's own execution can legitimately span more than one
/// segment).
const NO_DAG: u32 = u32::MAX;

/// Per-CPU: the `dag_id` this CPU is currently entitled to, or [`NO_DAG`].
/// Read by [`DpWrapScheduler::get_next`] (a plain array load, O(1),
/// alloc-free, panic-free), written only by [`dp_switch`] on the CPU itself
/// (from its `DpSwitch` timer interrupt, or the IPI 255 path after a kick).
static ENTITLEMENT: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(NO_DAG); NUM_MAX_CPU];

/// The `dag_id` `cpu_id` is currently entitled to, if any.
pub(crate) fn entitlement_of(cpu_id: usize) -> Option<u32> {
    match ENTITLEMENT.get(cpu_id) {
        Some(slot) => match slot.load(Ordering::Relaxed) {
            NO_DAG => None,
            dag_id => Some(dag_id),
        },
        None => None,
    }
}

/// The CPUs that are entitled to `dag_id` now and not reserved by clustered
/// tasks. A `DpWrap` task must never preempt a CPU that some *other* DAG
/// currently owns the entitlement for.
pub(super) fn entitled_cpus(dag_id: u32) -> impl Iterator<Item = usize> {
    (1..awkernel_lib::cpu::num_cpu()).filter(move |&cpu| {
        entitlement_of(cpu) == Some(dag_id) && !crate::task::is_cpu_reserved(cpu)
    })
}

/// Whether slots belong to single nodes (the `dagfluid_node` feature): a
/// CPU is then entitled to one node's thread of one job, not to a whole
/// DAG. See [`NODE_SLOT_NODE`].
pub(crate) const NODE_SLOTS: bool = cfg!(feature = "dagfluid_node");

/// The `DpWrap` "DAG" of the per-CPU placeholder tasks (see
/// [`spawn_placeholders`]). Never a real DAG id; such tasks are never queued.
pub(crate) const PLACEHOLDER_DAG: u32 = u32::MAX - 1;

/// Per-CPU: the id of the CPU's placeholder task (0: none).
static PLACEHOLDER_TASK: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(0); NUM_MAX_CPU];

/// With [`NODE_SLOTS`]: spawn one placeholder task per CPU in `cpus`. A
/// placeholder does nothing: polled, it returns `Pending` and is never
/// woken. When a slot's node is not ready, [`dp_switch`] hands the CPU to
/// the placeholder to stop the node running there, through the same
/// preemption path as any switch (a preemption needs a successor task);
/// the CPU then finds nothing to run and idles. Call once, before the first
/// plan.
pub fn spawn_placeholders(cpus: impl Iterator<Item = usize>) {
    if !NODE_SLOTS {
        return;
    }
    for cpu_id in cpus {
        let Some(slot) = PLACEHOLDER_TASK.get(cpu_id) else {
            continue;
        };
        let id = crate::task::spawn(
            alloc::format!("dp_idle cpu{cpu_id}").into(),
            core::future::pending(),
            SchedulerType::DpWrap(PLACEHOLDER_DAG),
        );
        slot.store(id, Ordering::Release);
    }
}

/// `cpu_id`'s placeholder task id, if spawned.
pub(crate) fn placeholder_of(cpu_id: usize) -> Option<u32> {
    match PLACEHOLDER_TASK.get(cpu_id)?.load(Ordering::Acquire) {
        0 => None,
        id => Some(id),
    }
}

/// Stored in [`NODE_SLOT_NODE`] for "no node slot".
const NO_NODE: u32 = u32::MAX;

/// Per-CPU, with [`NODE_SLOTS`]: the node of [`ENTITLEMENT`]'s DAG the CPU
/// is currently entitled to, or [`NO_NODE`]; [`NODE_SLOT_JOB`] is that
/// slot's job. Written together with `ENTITLEMENT` by [`dp_switch`] on the
/// CPU itself (interrupt context). The CPU reads all three with interrupts
/// disabled, so it never sees a mix of two slots; other CPUs only use them
/// as a hint (see `DpWrapScheduler::wake_task`).
static NODE_SLOT_NODE: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(NO_NODE); NUM_MAX_CPU];
static NODE_SLOT_JOB: [AtomicU64; NUM_MAX_CPU] = array![_ => AtomicU64::new(0); NUM_MAX_CPU];

/// Store `cpu_id`'s node slot (`dp_switch` only, on the CPU itself).
fn set_node_slot(cpu_id: usize, node: Option<NodeSlot>) {
    let (node_id, job) = node.map_or((NO_NODE, 0), |slot| (slot.node_id, slot.job));
    if let Some(job_slot) = NODE_SLOT_JOB.get(cpu_id) {
        job_slot.store(job, Ordering::Relaxed);
    }
    if let Some(node_slot) = NODE_SLOT_NODE.get(cpu_id) {
        node_slot.store(node_id, Ordering::Release);
    }
}

/// `cpu_id`'s node slot, if any. See [`NODE_SLOT_NODE`] for when the
/// result is consistent with [`entitlement_of`].
pub(crate) fn node_slot_of(cpu_id: usize) -> Option<NodeSlot> {
    let node_id = NODE_SLOT_NODE.get(cpu_id)?.load(Ordering::Acquire);
    if node_id == NO_NODE {
        return None;
    }
    let job = NODE_SLOT_JOB.get(cpu_id)?.load(Ordering::Relaxed);
    Some(NodeSlot { node_id, job })
}

/// What the calling CPU is entitled to: the DAG, and the node slot if any.
/// Read with interrupts disabled so the switch handler cannot change it
/// halfway.
pub(crate) fn own_slot() -> (Option<u32>, Option<NodeSlot>) {
    let _guard = awkernel_lib::interrupt::InterruptGuard::new();
    let cpu_id = awkernel_lib::cpu::cpu_id();
    (entitlement_of(cpu_id), node_slot_of(cpu_id))
}

/// Whether `dag_id`'s node `node_id` is working on job `job`, i.e. has
/// finished exactly the jobs before it (`dag_sched::node_table`). A node
/// that is not registered counts as ready, so a missing registration never
/// stops a DAG.
fn node_on_job(dag_id: u32, node_id: u32, job: u64) -> bool {
    crate::dag_sched::node_table::node(dag_id, node_id).is_none_or(|entry| entry.done_jobs() == job)
}

/// With [`NODE_SLOTS`]: when `dag_id`'s node `node_id` overruns: every slot of the job it is on has passed (the end of the last
/// segment it is active in, `release + offset + d`) and it has not finished
/// that job. Such a node runs only in time no DAG is entitled to (no-DAG
/// slots). `None` when the job's release cannot be known.
///
/// Before the source has recorded any release, job `k` is taken to be
/// released at `release_origin::t0() + k * period` (the offline table's
/// release origin, which `interval_at` also starts from). Without this, a
/// source that missed its job-0 slot was never overrun, so it never ran,
/// so it never recorded a release: the DAG stopped for good (2026-11-30,
/// `dagfluid_node`, 726 DAGs over 227 trials).
fn overrun_at(dag_id: u32, node_id: u32) -> Option<awkernel_lib::time::Instant> {
    let entry = crate::dag_sched::node_table::node(dag_id, node_id)?;
    let ring = crate::dag_sched::job_table::job_ring(dag_id)?;
    let latest = match ring.latest() {
        Ok(Some(latest)) => latest,
        Ok(None) => crate::dag_sched::job_table::ActiveJob {
            job: 0,
            release: crate::dag_sched::release_origin::t0()?,
        },
        Err(_) => return None,
    };
    let template = ring.template();
    let last_end = template
        .segments()
        .iter()
        // A segment without a node list (`τ_seq`) runs every node.
        .filter(|segment| {
            segment.active_nodes.is_empty() || segment.active_nodes.contains(&node_id)
        })
        .map(|segment| segment.offset + segment.relative_deadline)
        .max()?;
    // Releases are strictly periodic (`job_table`).
    let job = entry.done_jobs();
    let release = if job >= latest.job {
        u32::try_from(job - latest.job)
            .ok()
            .and_then(|k| template.period().checked_mul(k))
            .map(|ahead| latest.release + ahead)
    } else {
        u32::try_from(latest.job - job)
            .ok()
            .and_then(|k| template.period().checked_mul(k))
            .and_then(|back| latest.release.checked_sub(back))
    };
    release.map(|release| release + last_end)
}

/// Whether `dag_id`'s node `node_id` has overrun at `now` (see
/// [`overrun_at`]).
#[cfg_attr(feature = "no_preempt", allow(dead_code))]
fn node_overrun(dag_id: u32, node_id: u32, now: awkernel_lib::time::Instant) -> bool {
    overrun_at(dag_id, node_id).is_some_and(|at| now >= at)
}

/// Per CPU: DAG-Fluid nodes taken from the ready queues right after a sleep
/// that only the idle safety net ended (`awkernel_lib::cpu::NetWake`):
/// nobody had asked the CPU to wake up, or it had been asked and still
/// slept. Each one is a wake-up the scheduler missed, delayed by up to the
/// safety net's interval. A node another CPU is already being woken for
/// ([`overrun::wake_under_way`]) is not counted. Dumped with the trace as
/// `TRACE_NET`.
static NET_PICKUPS: [[AtomicUsize; 2]; NUM_MAX_CPU] =
    array![_ => [const { AtomicUsize::new(0) }; 2]; NUM_MAX_CPU];

fn count_net_pickup(cpu_id: usize, wake: awkernel_lib::cpu::NetWake) {
    let index = match wake {
        awkernel_lib::cpu::NetWake::None => return,
        awkernel_lib::cpu::NetWake::NotRequested => 0,
        awkernel_lib::cpu::NetWake::RequestLost => 1,
    };
    if let Some(count) = NET_PICKUPS.get(cpu_id).and_then(|counts| counts.get(index)) {
        count.fetch_add(1, Ordering::Relaxed);
    }
}

/// `cpu_id`'s [`NET_PICKUPS`] so far: (not requested, request lost).
#[cfg(feature = "perf_timeline")]
pub(crate) fn net_pickups(cpu_id: usize) -> (usize, usize) {
    NET_PICKUPS.get(cpu_id).map_or((0, 0), |[missed, lost]| {
        (missed.load(Ordering::Relaxed), lost.load(Ordering::Relaxed))
    })
}

/// Make the idle `cpu` look at the ready nodes; it may be the calling CPU,
/// which `wake_cpu` ignores.
fn wake_pool_cpu(cpu: usize) {
    let _guard = awkernel_lib::interrupt::InterruptGuard::new();
    if cpu == awkernel_lib::cpu::cpu_id() {
        awkernel_lib::cpu::skip_sleep();
    } else {
        awkernel_lib::cpu::wake_cpu(cpu);
    }
}

/// For `dp_switch`: take the overrun ready node with the earliest deadline.
#[cfg_attr(feature = "no_preempt", allow(dead_code))]
pub(crate) fn take_overrun_node() -> Option<Arc<Task>> {
    let task = {
        let mut node = MCSNode::new();
        let _guard = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
        let mut node_inner = MCSNode::new();
        let mut data = SCHEDULER.data.lock(&mut node_inner);
        (*data)
            .as_mut()
            .and_then(|data| data.take_overrun(awkernel_lib::time::Instant::now()))
    };
    overrun::arm_deferred();
    task
}

/// For `dp_switch`: whether `task` is a DAG-Fluid node that has overrun.
#[cfg_attr(feature = "no_preempt", allow(dead_code))]
pub(crate) fn task_overrun(task: &Task) -> bool {
    let dag_info = {
        let mut node = MCSNode::new();
        let info = task.info.lock(&mut node);
        info.get_dag_info()
    };
    dag_info.is_some_and(|d| node_overrun(d.dag_id, d.node_id, awkernel_lib::time::Instant::now()))
}

/// For the slot record (`slot_measure`): the state of `dag_id`'s slot node
/// `slot` that could not be taken, given whether it is in the ready nodes,
/// and its task id (0 if unknown).
///
/// Only for the trace (`perf_timeline`): the dispatch itself never needs it. It is
/// called on the switch path, in interrupt context, so it must not
/// allocate; it reads `RUNNING` directly instead of `get_tasks_running()`.
#[cfg(feature = "perf_timeline")]
fn classify_slot(dag_id: u32, slot: NodeSlot, in_ready: bool) -> (u8, u32) {
    use slot_measure::{
        SLOT_BEHIND, SLOT_DONE, SLOT_NOT_WOKEN, SLOT_READY, SLOT_RUNNING_ELSEWHERE,
    };
    let Some(entry) = crate::dag_sched::node_table::node(dag_id, slot.node_id) else {
        return (if in_ready { SLOT_READY } else { SLOT_NOT_WOKEN }, 0);
    };
    let done = entry.done_jobs();
    let state = if done > slot.job {
        SLOT_DONE
    } else if done < slot.job {
        SLOT_BEHIND
    } else if crate::task::is_task_running(entry.task_id) {
        SLOT_RUNNING_ELSEWHERE
    } else {
        SLOT_NOT_WOKEN
    };
    (state, entry.task_id)
}

/// Whether `cpu_id` is a DAG-Fluid pool CPU (it has a placeholder task).
fn in_dagfluid_pool(cpu_id: usize) -> bool {
    placeholder_of(cpu_id).is_some()
}

/// One ready DAG-Fluid node, queued under its own `dag_id` (see
/// [`DpWrapData`]). Ordering is identical to `edf.rs`'s run-queue key's (same
/// `(absolute_deadline, node_priority, wake_time)` key, smaller
/// `absolute_deadline` first) -- reused verbatim rather than re-derived,
/// since within one DAG's own ready pool the tie-break rationale is the
/// same one GEDF already documents.
struct DpWrapTask {
    task: Arc<Task>,
    absolute_deadline: u64,
    node_priority: u64,
    wake_time: u64,
    /// With [`NODE_SLOTS`]: [`overrun_at`] when the node became ready. It
    /// does not change while the node waits: the node finishes no job, and
    /// releases are strictly periodic. `None`: not known yet.
    overrun_at: Option<awkernel_lib::time::Instant>,
}

impl PartialOrd for DpWrapTask {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for DpWrapTask {
    fn eq(&self, other: &Self) -> bool {
        self.absolute_deadline == other.absolute_deadline
            && self.node_priority == other.node_priority
            && self.wake_time == other.wake_time
    }
}

impl Ord for DpWrapTask {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        match other.absolute_deadline.cmp(&self.absolute_deadline) {
            core::cmp::Ordering::Equal => match self.node_priority.cmp(&other.node_priority) {
                core::cmp::Ordering::Equal => other.wake_time.cmp(&self.wake_time),
                ord => ord,
            },
            ord => ord,
        }
    }
}

impl Eq for DpWrapTask {}

/// One ready-queue per `dag_id`, rather than one global queue (GEDF) or one
/// queue per fixed `CpuSet` (EDF): the entitled CPU set for a
/// given `dag_id` changes over time (see [`ENTITLEMENT`]), but the queue of
/// *that DAG's own* ready nodes does not need to move when it does.
struct DpWrapData {
    queues: BTreeMap<u32, BinaryHeap<DpWrapTask>>,
    /// With [`NODE_SLOTS`]: every ready node by `(dag_id, node_id)`. A node
    /// is one task, so it is ready at most once. It stays here until a CPU
    /// holding its slot for the job it is on takes it (a node ready early
    /// waits for its own slot).
    ready_nodes: BTreeMap<(u32, u32), DpWrapTask>,
}

impl DpWrapData {
    fn new() -> Self {
        Self {
            queues: BTreeMap::new(),
            ready_nodes: BTreeMap::new(),
        }
    }

    /// Take `dag_id`'s node `slot.node_id` if it is ready and working on
    /// `slot.job`. A terminated entry is dropped. A DAG-level slot
    /// ([`switch_table::ANY_NODE`], `τ_seq`) takes the ready node of the DAG
    /// on `slot.job` with the earliest deadline.
    fn take_node(&mut self, dag_id: u32, slot: NodeSlot) -> Option<Arc<Task>> {
        if slot.node_id == switch_table::ANY_NODE {
            let finished: Vec<(u32, u32)> = self
                .ready_nodes
                .range((dag_id, 0)..=(dag_id, u32::MAX))
                .filter(|(_, entry)| is_finished(&entry.task))
                .map(|(&key, _)| key)
                .collect();
            for key in finished {
                self.remove_node(key);
            }
            let key = self
                .ready_nodes
                .range((dag_id, 0)..=(dag_id, u32::MAX))
                .filter(|(&(_, node_id), _)| node_on_job(dag_id, node_id, slot.job))
                // `DpWrapTask`'s order puts the earliest deadline last.
                .max_by(|(_, a), (_, b)| a.cmp(b))
                .map(|(&key, _)| key)?;
            return self.remove_node(key);
        }
        let key = (dag_id, slot.node_id);
        let entry = self.ready_nodes.get(&key)?;
        if is_finished(&entry.task) {
            self.remove_node(key);
            return None;
        }
        if !node_on_job(dag_id, slot.node_id, slot.job) {
            return None;
        }
        self.remove_node(key)
    }

    /// Remove a ready node, keeping [`NUM_DAG_POOL_TASK_IN_QUEUE`] in step.
    fn remove_node(&mut self, key: (u32, u32)) -> Option<Arc<Task>> {
        let entry = self.ready_nodes.remove(&key)?;
        NUM_DAG_POOL_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);
        Some(entry.task)
    }

    /// For a no-DAG slot: take the overrun ready node (see
    /// [`overrun_at`]) with the earliest deadline, if any. The nodes left
    /// behind are handled by [`overrun::after_look`]; the caller must call
    /// [`overrun::arm_deferred`] once it has released the locks.
    fn take_overrun(&mut self, now: awkernel_lib::time::Instant) -> Option<Arc<Task>> {
        loop {
            let mut scan = overrun::Scan::default();
            let key = self
                .ready_nodes
                .iter_mut()
                .filter_map(|(&key, entry)| {
                    if entry.overrun_at.is_none() {
                        entry.overrun_at = overrun_at(key.0, key.1);
                    }
                    scan.add(entry.overrun_at, now).then_some((key, entry))
                })
                // `DpWrapTask`'s order puts the earliest deadline last.
                .max_by(|(_, a), (_, b)| (**a).cmp(&**b))
                .map(|(key, _)| key);
            if let Some(key) = key {
                if self
                    .ready_nodes
                    .get(&key)
                    .is_some_and(|entry| is_finished(&entry.task))
                {
                    // Terminated while it was ready: drop it and look again.
                    self.remove_node(key);
                    continue;
                }
            }
            overrun::after_look(awkernel_lib::cpu::cpu_id(), scan, key.is_some());
            return self.remove_node(key?);
        }
    }
}

fn is_finished(task: &Task) -> bool {
    let mut node = MCSNode::new();
    let info = task.info.lock(&mut node);
    matches!(info.state, State::Terminated | State::Panicked)
}

pub struct DpWrapScheduler {
    data: Mutex<Option<DpWrapData>>,
    priority: u8,
}

impl Scheduler for DpWrapScheduler {
    fn wake_task(&self, task: Arc<Task>) {
        let (wake_time, absolute_deadline, node_priority, dag_id, node_id, released) = {
            let mut node_inner = MCSNode::new();
            let mut info = task.info.lock(&mut node_inner);
            let dag_info = info.get_dag_info();
            match info.scheduler_type {
                SchedulerType::DpWrap(dag_id) => {
                    let wake_time = awkernel_lib::delay::uptime();
                    perf_wake::begin();
                    let (absolute_deadline, node_priority) = if let Some(ref dag_info) = dag_info {
                        (
                            calculate_and_update_dag_deadline(dag_info, wake_time, info.state),
                            crate::dag::get_node_priority(dag_info.dag_id, dag_info.node_id),
                        )
                    } else {
                        // Every `DpWrap` task is a DAG-Fluid node and should
                        // always carry `dag_info` -- defensive fallback
                        // mirroring GEDF's own "no dag_info" arm rather than
                        // panicking on a should-never-happen case.
                        (wake_time, 0)
                    };
                    let released = perf_wake::take();

                    // `PriorityInfo` cannot hold a later deadline.
                    let absolute_deadline = absolute_deadline.min(MAX_TASK_PRIORITY);

                    task.priority
                        .update_priority_info(self.priority, MAX_TASK_PRIORITY - absolute_deadline);
                    info.update_absolute_deadline(absolute_deadline);

                    let node_id = dag_info.as_ref().map(|dag_info| dag_info.node_id);
                    (
                        wake_time,
                        absolute_deadline,
                        node_priority,
                        dag_id,
                        node_id,
                        released,
                    )
                }
                _ => unreachable!(),
            }
        };

        if dag_id == PLACEHOLDER_DAG {
            // Never queued: it runs only as a switch's successor.
            return;
        }

        // Before the lock: it searches the tables of the DAG.
        let overruns = match node_id {
            Some(node_id) if NODE_SLOTS => overrun_at(dag_id, node_id),
            _ => None,
        };

        let mut node = MCSNode::new();
        let mut guard = GLOBAL_WAKE_GET_MUTEX.lock(&mut node);
        if let (true, Some(node_id)) = (NODE_SLOTS, node_id) {
            // Per-node slots: the node enters the ready set here, and the
            // CPU holding its slot switches to it (no `request_preemption`).
            perf_wake::enqueue(&task, released);
            let task_id = task.id;
            {
                let mut node_inner = MCSNode::new();
                let mut data = self.data.lock(&mut node_inner);
                let replaced = data.get_or_insert_with(DpWrapData::new).ready_nodes.insert(
                    (dag_id, node_id),
                    DpWrapTask {
                        task,
                        absolute_deadline,
                        node_priority,
                        wake_time,
                        overrun_at: overruns,
                    },
                );
                if replaced.is_none() {
                    // A node is one task, queued at most once.
                    NUM_DAG_POOL_TASK_IN_QUEUE.fetch_add(1, Ordering::Relaxed);
                }
            }
            // Ready in the middle of its own slot: the CPU holding the slot
            // switches to it. That CPU checks the slot itself (the values
            // read here may be in the middle of a switch); an idle one is
            // woken up so its run loop picks the node up now.
            for cpu in 1..awkernel_lib::cpu::num_cpu() {
                if entitlement_of(cpu) != Some(dag_id) {
                    continue;
                }
                // The slot's own node, or a DAG-level slot (`τ_seq`).
                let Some(slot_node) =
                    node_slot_of(cpu)
                        .map(|slot| slot.node_id)
                        .filter(|&slot_node| {
                            slot_node == node_id || slot_node == switch_table::ANY_NODE
                        })
                else {
                    continue;
                };
                {
                    slot_measure::ready(cpu, dag_id, slot_node, task_id);
                    if get_task_running(cpu).task_id != 0 {
                        dp_switch::nudge_cpu(cpu);
                    } else {
                        wake_pool_cpu(cpu);
                    }
                }
            }
            drop(guard);
            // Already overrun: an idle CPU in a no-DAG slot runs it now.
            // Otherwise one looks at the time it overruns, in case no slot
            // takes it before.
            let mut scan = overrun::Scan::default();
            if scan.add(overruns, awkernel_lib::time::Instant::now()) {
                overrun::wake_idle_cpu();
            } else if let Some(at) = scan.next {
                overrun::arm(at);
            }
            return;
        }
        perf_wake::enqueue(&task, released);
        {
            let mut node_inner = MCSNode::new();
            let mut data = self.data.lock(&mut node_inner);
            data.get_or_insert_with(DpWrapData::new)
                .queues
                .entry(dag_id)
                .or_default()
                .push(DpWrapTask {
                    task: task.clone(),
                    absolute_deadline,
                    node_priority,
                    wake_time,
                    overrun_at: None,
                });
            NUM_DAG_POOL_TASK_IN_QUEUE.fetch_add(1, Ordering::Relaxed);
        }

        perf_wake::decide(|| request_preemption(&mut guard, &task, None, entitled_cpus(dag_id)));

        // Every enqueue goes through this function, including the re-wakes
        // that bypass `ArcWake::wake`, so notify the primary CPU here to
        // wake an idle worker.
        awkernel_lib::cpu::wake_cpu(0);
    }

    fn get_next(&self) -> Option<Arc<Task>> {
        let cpu_id = awkernel_lib::cpu::cpu_id();
        let mut net_wake = awkernel_lib::cpu::take_net_wake();
        let (dag_id, slot) = own_slot();
        if NODE_SLOTS && dag_id.is_none() && !in_dagfluid_pool(cpu_id) {
            return None;
        }

        let mut node = MCSNode::new();
        let mut data = self.data.lock(&mut node);
        dp_switch::measure::mark(cpu_id, dp_switch::measure::DATA_LOCK);
        let data = (*data).as_mut()?;

        let node_task = match (NODE_SLOTS, dag_id, slot) {
            (true, Some(dag_id), Some(slot)) => {
                #[cfg(feature = "perf_timeline")]
                let in_ready = data.ready_nodes.contains_key(&(dag_id, slot.node_id));
                let task = data.take_node(dag_id, slot);
                #[cfg(feature = "perf_timeline")]
                {
                    let (state, task_id) = match &task {
                        Some(task) => (slot_measure::SLOT_READY, task.id),
                        None => classify_slot(dag_id, slot, in_ready),
                    };
                    slot_measure::observe(cpu_id, dag_id, slot.node_id, state, task_id);
                }
                Some(task)
            }
            // A no-DAG slot runs only overrun nodes.
            (true, None, _) => {
                let now = awkernel_lib::time::Instant::now();
                if overrun::wake_under_way(now) {
                    net_wake = awkernel_lib::cpu::NetWake::None;
                }
                Some(data.take_overrun(now))
            }
            _ => None,
        };
        if let Some(task) = node_task {
            let task = task?;
            {
                let mut node = MCSNode::new();
                let mut task_info = task.info.lock(&mut node);
                task_info.state = State::Running;
                set_current_task(cpu_id, task.id);
                dp_switch::measure::decided(cpu_id, task.id);
            }
            count_net_pickup(cpu_id, net_wake);
            return Some(task);
        }

        let queue = data.queues.get_mut(&dag_id?)?;

        loop {
            let task = queue.pop()?;
            NUM_DAG_POOL_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);

            {
                let mut node = MCSNode::new();
                let mut task_info = task.task.info.lock(&mut node);

                if matches!(task_info.state, State::Terminated | State::Panicked) {
                    continue;
                }

                task_info.state = State::Running;
                set_current_task(cpu_id, task.task.id);
                // The run loop picked the entitled DAG's task up: the
                // successor of an idle-path switch (`dp_switch::measure`).
                dp_switch::measure::decided(cpu_id, task.task.id);
            }
            count_net_pickup(cpu_id, net_wake);

            return Some(task.task);
        }
    }

    fn get_next_if(&self, pred: &dyn Fn(PriorityValue) -> bool) -> ConditionalNext {
        // With per-node slots, only a switch takes a node from a CPU that
        // runs another task (`dp_switch::prepare_preemption_on_cpu`).
        if NODE_SLOTS {
            return ConditionalNext::Empty;
        }
        let (Some(dag_id), _) = own_slot() else {
            return ConditionalNext::Empty;
        };

        let mut node = MCSNode::new();
        let mut data = self.data.lock(&mut node);
        let Some(queue) = (*data)
            .as_mut()
            .and_then(|data| data.queues.get_mut(&dag_id))
        else {
            return ConditionalNext::Empty;
        };

        loop {
            let Some(head) = queue.peek() else {
                return ConditionalNext::Empty;
            };
            if !is_finished(&head.task) && !pred(head.task.priority.value()) {
                return ConditionalNext::Rejected;
            }
            let Some(DpWrapTask { task, .. }) = queue.pop() else {
                return ConditionalNext::Empty;
            };
            NUM_DAG_POOL_TASK_IN_QUEUE.fetch_sub(1, Ordering::Relaxed);

            {
                let mut node = MCSNode::new();
                let mut task_info = task.info.lock(&mut node);
                if matches!(task_info.state, State::Terminated | State::Panicked) {
                    continue;
                }
                start_running(&task, &mut task_info);
            }
            return ConditionalNext::Taken(task);
        }
    }

    fn leaves_task_to_idle_cpu(&self) -> bool {
        true
    }

    fn scheduler_name(&self) -> SchedulerType {
        SchedulerType::DpWrap(0)
    }

    fn priority(&self) -> u8 {
        self.priority
    }
}

pub static SCHEDULER: DpWrapScheduler = DpWrapScheduler {
    data: Mutex::new(None),
    priority: get_priority(&SchedulerType::DpWrap(0)),
};

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    /// Funk et al.'s own worked example (Fig. 7): seven tasks with
    /// densities `[0.3, 0.5, 0.5, 0.6, 0.5, 0.4, 0.2]` (summing to
    /// exactly `3 = m`) on 3 processors, lined up in that order. Hand
    /// re-derived from the paper's own algorithm description (Sect. 4.2)
    /// independently of the figure's pixels, then cross-checked against
    /// the figure's own textual claims: "Task 3 migrates from Processor 2
    /// to Processor 1" and "Task 5 migrates from Processor 3 to Processor
    /// 2" (1-indexed in the paper; tasks 3 and 5 are indices 2 and 4
    /// here) -- i.e. each migrating task runs at the *end* of its first
    /// processor's chunk and the *start* of its second, matching "tasks
    /// which migrate are run at the beginning of the slice on one
    /// processor, and at the end on the other" (Sect. 4.2).
    #[test]
    fn test_wrap_blocks_matches_paper_worked_example() {
        let densities: Vec<(usize, f64)> = vec![
            (0, 0.3),
            (1, 0.5),
            (2, 0.5),
            (3, 0.6),
            (4, 0.5),
            (5, 0.4),
            (6, 0.2),
        ];
        let result = wrap_blocks(&densities, 3);
        assert_eq!(result.len(), 3);

        // `f64` accumulation (`pos += take`) leaves the usual last-bit
        // rounding noise (e.g. `0.30000000000000004`), so compare with a
        // tolerance rather than `assert_eq!` on the tuples directly.
        fn assert_close(actual: &[(usize, f64, f64)], expected: &[(usize, f64, f64)]) {
            assert_eq!(actual.len(), expected.len());
            for (&(aid, astart, aend), &(eid, estart, eend)) in actual.iter().zip(expected) {
                assert_eq!(aid, eid);
                assert!((astart - estart).abs() < 1e-9, "{astart} vs {estart}");
                assert!((aend - eend).abs() < 1e-9, "{aend} vs {eend}");
            }
        }

        assert_close(&result[0], &[(0, 0.0, 0.3), (1, 0.3, 0.8), (2, 0.8, 1.0)]);
        assert_close(&result[1], &[(2, 0.0, 0.3), (3, 0.3, 0.9), (4, 0.9, 1.0)]);
        assert_close(&result[2], &[(4, 0.0, 0.4), (5, 0.4, 0.8), (6, 0.8, 1.0)]);

        // Every block's total assigned time (summed across whichever
        // processor(s) it landed on) equals its own density -- Sect. 4.2's
        // own invariant ("their total length will be no more than m").
        let mut totals = [0.0_f64; 7];
        for proc in &result {
            for &(id, start, end) in proc {
                totals[id] += end - start;
            }
        }
        for (id, &(_, expected_density)) in densities.iter().enumerate() {
            assert!((totals[id] - expected_density).abs() < 1e-9, "block {id}");
        }
    }

    /// A block that fits entirely within one processor's chunk (no
    /// migration) is a single `(id, 0.0, density)` entry there and
    /// nowhere else.
    #[test]
    fn test_wrap_blocks_single_task_no_migration() {
        let densities = vec![(0, 0.5)];
        let result = wrap_blocks(&densities, 2);
        assert_eq!(result[0], vec![(0, 0.0, 0.5)]);
        assert_eq!(result[1], vec![]);
    }

    /// Scaling step (the paper's own "multiply each length 1 segment by
    /// Lj"): with a DP of length `Lj = 10`, processor 0's chunk from the
    /// worked example above becomes absolute-within-DP offsets
    /// `[0, 3), [3, 8), [8, 10)`.
    #[test]
    fn test_scaling_by_slice_length() {
        let densities: Vec<(usize, f64)> = vec![(0, 0.3), (1, 0.5), (2, 0.5)];
        let result = wrap_blocks(&densities, 1);
        let l_j = 10.0_f64;
        let scaled: Vec<(usize, f64, f64)> = result[0]
            .iter()
            .map(|&(id, s, e)| (id, s * l_j, e * l_j))
            .collect();
        assert_eq!(scaled, vec![(0, 0.0, 3.0), (1, 3.0, 8.0), (2, 8.0, 10.0)]);
    }
}

/// Which overrun node a CPU in a no-DAG slot takes, through the scheduler
/// itself.
#[cfg(all(test, feature = "std", feature = "dagfluid_node"))]
mod overrun_node_tests {
    use super::*;
    use crate::{
        dag::create_dag,
        dag_sched::{
            job_table::{job_ring, register_dag_template, DagTemplate, SegmentTemplate},
            node_table::{note_job_done, register_node_task},
        },
        task::{get_task, spawn_with_dag_info, DagInfo},
    };
    use alloc::{borrow::Cow, format, vec};
    use awkernel_lib::time::Instant;
    use core::time::Duration;
    use std::sync::{Mutex as StdMutex, MutexGuard};

    /// The scheduler's ready nodes are shared by all tests.
    static READY_NODES: StdMutex<()> = StdMutex::new(());

    fn ms(ms: u64) -> Duration {
        Duration::from_millis(ms)
    }

    /// Node 0 is the source of nodes 1, 2 and 3, whose slots end 10, 20 and
    /// 30 ms after a release. The period is 100 ms. Node 2 goes before node
    /// 1, and node 1 before node 3, when they are woken in this order.
    struct TestDag {
        id: u32,
        /// The release of job 0.
        release: Instant,
        _ready_nodes: MutexGuard<'static, ()>,
    }

    impl TestDag {
        fn new() -> Self {
            let guard = READY_NODES.lock().unwrap();
            let dag = create_dag();
            let id = dag.get_id();
            let topic = |node: u32| Cow::from(format!("overrun_{id}_{node}"));
            dag.add_node_with_topic_edges(&[], &[topic(0)], None);
            for node_id in 1..=3 {
                let node = dag.add_node_with_topic_edges(&[topic(0)], &[topic(node_id)], None);
                dag.set_relative_deadline(node, ms(100)).unwrap();
            }
            // They count when the wakes are at the same time.
            for (node_id, priority) in [(2, 3), (1, 2), (3, 1)] {
                dag.set_node_priority(node_id, priority);
            }
            let segments = (1..=3).map(|node_id| SegmentTemplate {
                offset: ms(10) * (node_id - 1),
                relative_deadline: ms(10),
                concurrency: 1,
                rate: 1.0,
                gate_nodes: vec![],
                active_nodes: vec![node_id],
            });
            let template = DagTemplate::new(ms(100), segments.collect()).unwrap();
            register_dag_template(id, template).unwrap();
            let release = Instant::now();
            job_ring(id).unwrap().publish_release(release).unwrap();
            Self {
                id,
                release,
                _ready_nodes: guard,
            }
        }

        fn register(&self, node_id: u32) {
            // The task is not looked up here.
            register_node_task(self.id, node_id, u32::MAX);
        }

        /// Spawn a task of the node, which makes the node ready.
        fn make_ready(&self, node_id: u32) -> Arc<Task> {
            let task_id = spawn_with_dag_info(
                "overrun_node".into(),
                async { Ok(()) },
                SchedulerType::DpWrap(self.id),
                DagInfo::new(self.id, node_id),
            );
            get_task(task_id).unwrap()
        }

        /// The node that a CPU in a no-DAG slot takes `at` after the release.
        fn take(&self, at: Duration) -> Option<u32> {
            let mut node = MCSNode::new();
            let mut data = SCHEDULER.data.lock(&mut node);
            let task = data.as_mut()?.take_overrun(self.release + at)?;
            let mut node = MCSNode::new();
            let info = task.info.lock(&mut node);
            info.get_dag_info().map(|dag_info| dag_info.node_id)
        }

        fn is_ready(&self, node_id: u32) -> bool {
            let mut node = MCSNode::new();
            let data = SCHEDULER.data.lock(&mut node);
            data.as_ref()
                .is_some_and(|data| data.ready_nodes.contains_key(&(self.id, node_id)))
        }
    }

    #[test]
    fn overrun_nodes_are_taken_in_the_order_of_the_scheduler() {
        let dag = TestDag::new();
        for node_id in [2, 1, 3] {
            dag.register(node_id);
            dag.make_ready(node_id);
        }
        assert_eq!(dag.take(ms(9)), None);
        assert_eq!(dag.take(ms(20)), Some(2));
        assert_eq!(dag.take(ms(20)), Some(1));
        assert_eq!(dag.take(ms(20)), None);
        assert_eq!(dag.take(ms(30)), Some(3));
    }

    /// The tables are searched when a node becomes ready, not by every CPU
    /// that looks for an overrun node while it holds the scheduler's lock.
    #[test]
    fn the_overrun_time_is_kept_from_the_wake() {
        let dag = TestDag::new();
        dag.register(1);
        dag.make_ready(1);
        // A search from here on would find the node on job 1.
        note_job_done(dag.id, 1, 0);
        assert_eq!(dag.take(ms(9)), None);
        assert_eq!(dag.take(ms(10)), Some(1));
    }

    #[test]
    fn a_new_wake_gets_the_overrun_time_of_the_next_job() {
        let dag = TestDag::new();
        dag.register(1);
        dag.make_ready(1);
        assert_eq!(dag.take(ms(10)), Some(1));
        note_job_done(dag.id, 1, 0);
        dag.make_ready(1);
        assert_eq!(dag.take(ms(109)), None);
        assert_eq!(dag.take(ms(110)), Some(1));
    }

    /// A node can become ready before its overrun time can be known.
    #[test]
    fn an_unknown_overrun_time_is_looked_up_again() {
        let dag = TestDag::new();
        dag.make_ready(1);
        assert_eq!(dag.take(ms(10)), None);
        dag.register(1);
        assert_eq!(dag.take(ms(9)), None);
        assert_eq!(dag.take(ms(10)), Some(1));
    }

    #[test]
    fn a_terminated_node_is_dropped() {
        let dag = TestDag::new();
        dag.register(2);
        let first = dag.make_ready(2);
        dag.register(1);
        dag.make_ready(1);
        {
            let mut node = MCSNode::new();
            first.info.lock(&mut node).state = State::Terminated;
        }
        assert_eq!(dag.take(ms(20)), Some(1));
        assert!(!dag.is_ready(2));
        assert_eq!(dag.take(ms(20)), None);
    }
}
