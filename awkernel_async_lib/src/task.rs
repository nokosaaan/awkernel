//! Task structure and functions.
//!
//! - `Task` represents a task. This is handled as `Arc<Task>`.
//!     - `Task::wake()` and `Task::wake_by_ref()` call `Task::scheduler::wake_task()` to wake the task up.
//!     - `Task::info`, which type is `TaskInfo`, contains information of the task.
//! - `TaskInfo` represents information of task.
//! - `Tasks` is a set of tasks.

#[cfg(not(feature = "no_preempt"))]
mod preempt;

#[cfg(feature = "cpu_time_work")]
pub mod cpu_time;

use crate::scheduler::{self, get_scheduler, Scheduler, SchedulerType};
use alloc::{
    borrow::Cow,
    collections::{btree_map, BTreeMap},
    sync::Arc,
};
use array_macro::array;
use awkernel_lib::{
    cpu::{all_workers, masked_workers, num_cpu, CpuSet, NUM_MAX_CPU},
    priority_queue::HIGHEST_PRIORITY,
    sync::mutex::{MCSNode, Mutex},
    unwind::catch_unwind,
};
#[cfg(target_pointer_width = "64")]
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

#[cfg(target_pointer_width = "32")]
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use core::task::{Context, Poll};
use futures::{
    future::{BoxFuture, Fuse, FusedFuture},
    task::{waker_ref, ArcWake},
    Future, FutureExt,
};

#[cfg(not(feature = "std"))]
use alloc::vec::Vec;

#[cfg(not(feature = "no_preempt"))]
pub use preempt::{preemption, thread::deallocate_thread_pool, voluntary_preemption};

#[cfg(not(feature = "no_preempt"))]
use preempt::thread::PtrWorkerThreadContext;

/// Return type of futures taken by `awkernel_async_lib::task::spawn`.
pub type TaskResult = Result<(), Cow<'static, str>>;

static TASKS: Mutex<Tasks> = Mutex::new(Tasks::new()); // Set of tasks.
static RUNNING: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(0); NUM_MAX_CPU]; // IDs of running tasks.
pub(crate) static MAX_TASK_PRIORITY: u64 = (1 << 56) - 1; // Maximum task priority.

/// Total number of tasks in the queues of the regular-pool schedulers
/// (GEDF/PrioritizedFIFO/RR/Panicked). Each of these schedulers increments it when
/// it pushes a task to its queue and decrements it when it pops one, so it
/// counts every path that calls `wake_task`, including the re-wakes that
/// bypass `ArcWake::wake`.
pub(crate) static NUM_TASK_IN_QUEUE: AtomicU32 = AtomicU32::new(0);

/// Total number of tasks in the queue of the DAG-pool scheduler (`DpWrap`),
/// counted at push and pop the same way as [`NUM_TASK_IN_QUEUE`]. Kept
/// separate so `wake_workers` can budget wakeups per pool: a woken DAG-pool
/// core can only ever dequeue a DAG-pool task, so counting it against a
/// combined budget could exhaust the budget on cores that cannot serve a
/// pending regular-pool task (see `scheduler::pool`).
pub(crate) static NUM_DAG_POOL_TASK_IN_QUEUE: AtomicU32 = AtomicU32::new(0);

/// Total number of tasks in the clustered schedulers' queues.
/// Which CPUs those tasks are runnable on is tracked exactly by the run
/// queues themselves; see `scheduler::clustered_queued_cpu_mask`.
pub(crate) static NUM_CLUSTERED_TASKS_IN_QUEUE: AtomicU32 = AtomicU32::new(0);

/// `NUM_CLUSTERED_TASKS_ALIVE[cpu]` is the number of live (spawned and not yet
/// terminated) clustered tasks whose `cpu_set` contains `cpu`.
///
/// While non-zero, `cpu` is *reserved* for clustered scheduling: the global
/// (non-clustered) schedulers neither dispatch tasks onto it in
/// `get_next_task` nor select it as a preemption victim, so a dedicated
/// cluster is exclusive in both directions (clustered tasks stay inside, and
/// other tasks stay outside).
pub(crate) static NUM_CLUSTERED_TASKS_ALIVE: [AtomicU32; NUM_MAX_CPU] =
    array![_ => AtomicU32::new(0); NUM_MAX_CPU];

/// The cores a clustered task falls back to when the cpu_set it was spawned
/// with has no usable core: the DAG-pool cores (see `scheduler::pool`), never
/// CPU 0 or the regular-pool core. Widening to every worker instead would let
/// a reserving scheduler (ActiveVp/PassiveVp/MixedVp) reserve the
/// regular-pool core, and then no regular-pool task (logger, shell, ...)
/// could ever run again.
fn fallback_workers() -> CpuSet {
    let n = num_cpu();
    let pool = (1..n)
        .filter(|&cpu| crate::scheduler::pool::is_dag_pool_core(cpu))
        .fold(CpuSet::empty(), |set, cpu| set.with(cpu));
    if pool.is_empty() {
        all_workers(n)
    } else {
        pool
    }
}

/// True if `cpu` is currently dedicated to clustered tasks.
/// See [`NUM_CLUSTERED_TASKS_ALIVE`].
#[inline(always)]
pub(crate) fn is_cpu_reserved(cpu_id: usize) -> bool {
    NUM_CLUSTERED_TASKS_ALIVE[cpu_id].load(Ordering::Relaxed) > 0
}

/// Reserve `cpu` for clustered scheduling ahead of any task actually being
/// spawned on it, e.g. when [`crate::dag_sched::resource`] claims a cluster's
/// cores for a DAG at admission time, before any of that DAG's node tasks
/// exist. Composes with the per-task reservation taken in [`Tasks::spawn`]
/// and released in [`Tasks::remove`]: `cpu` stays reserved until every
/// reservation on it — this one and each spawned task's — has been released,
/// so `is_cpu_reserved` reflects the admission decision immediately instead
/// of only once the DAG's first task is spawned.
#[inline(always)]
pub(crate) fn reserve_cpu(cpu_id: usize) {
    NUM_CLUSTERED_TASKS_ALIVE[cpu_id].fetch_add(1, Ordering::Relaxed);
}

/// Whether a clustered task running on `set` under `sched` reserves those
/// cores while it is alive (see [`NUM_CLUSTERED_TASKS_ALIVE`]). `EDF` tasks
/// do not: an `EDF` set is just as often a global one (`CpuSet::all()`, or
/// the DAG pool via `scheduler::pool::global_dag_cpu_set`), and reserving it
/// would shut the regular-pool tasks or DAG-Fluid's `DpWrap` out of those
/// cores. An exclusive `EDF` cluster (Federated, V-Fed's partitioned light
/// DAGs) is reserved at admission instead, by
/// `dag_sched::resource::allocate_cluster` ([`reserve_cpu`]).
fn reserves_cpus(sched: &SchedulerType, _set: CpuSet) -> bool {
    match sched {
        #[cfg(feature = "sched_edf")]
        SchedulerType::EDF(_, _) => false,
        _ => true,
    }
}

/// Undo one [`reserve_cpu`] call.
#[inline(always)]
pub(crate) fn release_cpu(cpu_id: usize) {
    NUM_CLUSTERED_TASKS_ALIVE[cpu_id].fetch_sub(1, Ordering::Relaxed);
}

static PREEMPTION_REQUEST: [AtomicBool; NUM_MAX_CPU] =
    array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// `POLLING[cpu]` is the id of the task whose future is being polled on `cpu`
/// right now (0 = none).
///
/// Unlike `RUNNING` (which stays set through the run loop's bookkeeping
/// before/after the poll), this brackets exactly the `poll_unpin` span plus
/// the preemption pause/resume boundaries.  The preemption path uses it to
/// tell whether an IPI interrupted the task itself (pause/resume must be
/// recorded) or only the kernel bookkeeping around it (recording a pause
/// there would emit spurious unpaired trace events and misattribute kernel
/// time to the task).
pub(crate) static POLLING: [AtomicU32; NUM_MAX_CPU] = array![_ => AtomicU32::new(0); NUM_MAX_CPU];

/// Per-CPU record of the idle-time frequency request. See `is_idle_min_freq_requested()`.
#[cfg(feature = "dvfs")]
static IDLE_MIN_FREQ_REQUESTED: [AtomicBool; NUM_MAX_CPU] =
    array![_ => AtomicBool::new(false); NUM_MAX_CPU];

/// Task has ID, future, information, and a reference to a scheduler.
pub struct Task {
    pub id: u32,
    pub name: Cow<'static, str>,
    future: Mutex<Fuse<BoxFuture<'static, TaskResult>>>,
    pub info: Mutex<TaskInfo>,
    scheduler: &'static dyn Scheduler,
    pub priority: PriorityInfo,
    pub cpu_set: Option<CpuSet>, // The set of cores on which the task may run in clustered scheduling. None if not assigned.
    /// CPU time this task has used so far, in nanoseconds (see `cpu_time`).
    #[cfg(feature = "cpu_time_work")]
    pub(crate) exec_ns: AtomicU64,

    /// Timestamps of the scheduling path (see `perf::report::DispatchStamps`).
    #[cfg(feature = "perf_report")]
    pub(crate) dispatch_stamps: perf::report::DispatchStamps,
}

impl Task {
    #[inline(always)]
    pub fn scheduler_name(&self) -> SchedulerType {
        self.scheduler.scheduler_name()
    }

    /// The DAG of a DAG-Fluid (`SchedulerType::DpWrap`) task, or `None` for
    /// any other scheduler.
    pub(crate) fn dpwrap_dag(&self) -> Option<u32> {
        let mut node = MCSNode::new();
        let info = self.info.lock(&mut node);
        match info.scheduler_type {
            SchedulerType::DpWrap(dag_id) => Some(dag_id),
            _ => None,
        }
    }
}

impl PartialEq for Task {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
    }
}

impl Eq for Task {}

unsafe impl Sync for Task {}
unsafe impl Send for Task {}

impl ArcWake for Task {
    fn wake_by_ref(arc_self: &Arc<Self>) {
        let cloned = arc_self.clone();
        cloned.wake();
    }

    fn wake(self: Arc<Self>) {
        let panicked;

        {
            use State::*;

            let mut node = MCSNode::new();
            let mut info = self.info.lock(&mut node);

            match info.state {
                Running | Runnable | Preempted => {
                    info.need_sched = true;
                    return;
                }
                Terminated | Panicked => {
                    return;
                }
                Initialized | Waiting => {
                    info.state = Runnable;

                    #[cfg(feature = "perf_report")]
                    self.dispatch_stamps.on_runnable();
                }
            }

            panicked = info.panicked;
        }

        if panicked {
            scheduler::panicked::SCHEDULER.wake_task(self);
        } else {
            self.scheduler.wake_task(self);
        }
    }
}

/// Information of task.
pub struct TaskInfo {
    pub(crate) state: State,
    pub(crate) scheduler_type: SchedulerType,
    pub(crate) num_preempt: u64,
    last_executed_time: awkernel_lib::time::Instant,
    absolute_deadline: Option<u64>,
    need_sched: bool,
    panicked: bool,

    /// Only the deadline-based schedulers read this.
    #[cfg_attr(
        not(any(feature = "sched_edf", feature = "sched_llft", feature = "sched_gedf")),
        allow(dead_code)
    )]
    pub(crate) dag_info: Option<DagInfo>,

    #[cfg(feature = "dvfs")]
    freq: Option<u64>,

    #[cfg(not(feature = "no_preempt"))]
    thread: Option<PtrWorkerThreadContext>,
}

impl TaskInfo {
    #[cfg(not(feature = "no_preempt"))]
    #[inline(always)]
    pub(crate) fn take_preempt_context(&mut self) -> Option<PtrWorkerThreadContext> {
        self.thread.take()
    }

    #[cfg(not(feature = "no_preempt"))]
    #[inline(always)]
    pub(crate) fn set_preempt_context(&mut self, ctx: PtrWorkerThreadContext) {
        assert!(self.thread.is_none());
        self.thread = Some(ctx)
    }

    #[inline(always)]
    pub fn get_state(&self) -> State {
        self.state
    }

    #[inline(always)]
    pub fn get_scheduler_type(&self) -> SchedulerType {
        if self.panicked {
            SchedulerType::Panicked
        } else {
            self.scheduler_type
        }
    }

    #[inline(always)]
    pub fn update_last_executed(&mut self) {
        self.last_executed_time = awkernel_lib::time::Instant::now();
    }

    #[inline(always)]
    pub fn get_last_executed(&self) -> awkernel_lib::time::Instant {
        self.last_executed_time
    }

    #[inline(always)]
    pub fn update_absolute_deadline(&mut self, deadline: u64) {
        self.absolute_deadline = Some(deadline);
    }

    #[inline(always)]
    pub fn get_absolute_deadline(&self) -> Option<u64> {
        self.absolute_deadline
    }

    #[inline(always)]
    pub fn get_num_preemption(&self) -> u64 {
        self.num_preempt
    }

    #[inline(always)]
    pub fn panicked(&self) -> bool {
        self.panicked
    }

    #[inline(always)]
    pub fn get_dag_info(&self) -> Option<DagInfo> {
        self.dag_info.clone()
    }

    #[cfg(feature = "dvfs")]
    pub fn update_freq(&mut self, freq: u64) {
        self.freq = Some(freq);
    }

    #[inline(always)]
    #[cfg(feature = "dvfs")]
    pub fn get_freq(&self) -> Option<u64> {
        self.freq
    }
}

/// State of task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum State {
    Initialized,
    Running,
    Runnable,
    Waiting,
    Preempted,
    Terminated,
    Panicked,
}

/// Tasks.
#[derive(Default)]
struct Tasks {
    candidate_id: u32, // Next candidate of task ID.
    id_to_task: BTreeMap<u32, Arc<Task>>,
}

/// Sentinel [`DagInfo::period_index`] value meaning "this node has not yet
/// released (as a source) or consumed (as an intermediate/sink) any job's
/// data." Distinct from every real period index (which starts at `0` and
/// only increases), so a freshly spawned node's first wake is never
/// indistinguishable from "period 0 was already processed".
pub(crate) const NO_PERIOD_YET: u32 = u32::MAX;

#[derive(Clone)]
pub struct DagInfo {
    pub dag_id: u32,
    pub node_id: u32,
    /// Which period (job) this node's *current* work belongs to, or
    /// [`NO_PERIOD_YET`] before the first one.
    ///
    /// Updated by the DAG reactor body (`dag::spawn_reactor`/
    /// `spawn_periodic_reactor`/`spawn_sink_reactor`) each time it learns the
    /// true value: the per-DAG release counter for a periodic (source) node,
    /// or the value carried on the received pubsub message for an
    /// intermediate/sink node (see the `period-index-propagation` feature).
    /// Read by the generic poll-boundary trace hook in [`inner_spawn`]'s
    /// caller so `TRACE_EV` can be labeled with the actual period a slice
    /// belongs to, instead of a host-side guess from release-marker timing.
    ///
    /// `Arc` so every clone of a task's `DagInfo` (e.g. from
    /// [`TaskInfo::get_dag_info`]) shares the same counter as the one stored
    /// in the task's own future.
    pub period_index: Arc<AtomicU32>,
}

impl DagInfo {
    pub(crate) fn new(dag_id: u32, node_id: u32) -> Self {
        Self {
            dag_id,
            node_id,
            period_index: Arc::new(AtomicU32::new(NO_PERIOD_YET)),
        }
    }
}

impl Tasks {
    const fn new() -> Self {
        Self {
            candidate_id: 1,
            id_to_task: BTreeMap::new(),
        }
    }

    fn spawn(
        &mut self,
        name: Cow<'static, str>,
        future: Fuse<BoxFuture<'static, TaskResult>>,
        scheduler: &'static dyn Scheduler,
        mut scheduler_type: SchedulerType,
        dag_info: Option<DagInfo>,
        #[cfg(feature = "dvfs")] freq: Option<u64>,
    ) -> u32 {
        let mut id = self.candidate_id;
        loop {
            if id == 0 {
                id += 1;
            }

            // Find an unused task ID.
            if let btree_map::Entry::Vacant(e) = self.id_to_task.entry(id) {
                // Validate and normalise the CPU set before creating TaskInfo so that
                // info.scheduler_type and task.cpu_set stay in sync.
                // Only EDF/LLFT take this generic path. `cpu_set()` is also
                // `Some` for the V-Fed schedulers below, which need their own
                // normalization (leading core, disjoint active/passive sets).
                let cpu_set = if let Some(set) = scheduler_type.plain_cpu_set() {
                    // CPU 0 is the primary core and cannot run clustered tasks.
                    let masked = masked_workers(set, num_cpu());
                    let normalized = if masked.is_empty() {
                        // `cpu::sanity_check()` guarantees num_cpu() >= 2 at boot,
                        // so `fallback_workers()` below is always non-empty.
                        log::warn!(
                            "The CPU set must contain at least one core between 1 and {}. Falling back to the DAG-pool cores. Given set: {:?}",
                            num_cpu() - 1,
                            set
                        );
                        fallback_workers()
                    } else {
                        masked
                    };
                    scheduler_type = scheduler_type.with_cpu_set(normalized);
                    Some(normalized)
                } else if let SchedulerType::ActiveVp(set, leading_cpu) = scheduler_type {
                    // Same normalization as EDF above; ActiveVp
                    // additionally carries a distinguished leading core, so
                    // re-derive it if normalization changed the set (only
                    // possible if the caller passed an invalid set to begin
                    // with — `dag_sched::policy::vfed`'s admission never
                    // does, since it only ever hands out cores it just
                    // claimed from `resource::allocate_cluster`).
                    let masked = masked_workers(set, num_cpu());
                    let normalized = if masked.is_empty() {
                        log::warn!(
                            "ActiveVp: CPU set must contain at least one core between 1 and {}. Falling back to the DAG-pool cores. Given set: {:?}",
                            num_cpu() - 1,
                            set
                        );
                        fallback_workers()
                    } else {
                        masked
                    };
                    let normalized_leading = if normalized.contains(leading_cpu) {
                        leading_cpu
                    } else {
                        log::warn!(
                            "ActiveVp: leading cpu {leading_cpu} not in normalized set {normalized:?}; picking an arbitrary member instead."
                        );
                        normalized.iter().next().unwrap_or(leading_cpu)
                    };
                    scheduler_type = SchedulerType::ActiveVp(normalized, normalized_leading);
                    Some(normalized)
                } else if let SchedulerType::PassiveVp(set) = scheduler_type {
                    // Same normalization as EDF/ActiveVp above; no
                    // leading core to re-derive.
                    let masked = masked_workers(set, num_cpu());
                    let normalized = if masked.is_empty() {
                        log::warn!(
                            "PassiveVp: CPU set must contain at least one core between 1 and {}. Falling back to the DAG-pool cores. Given set: {:?}",
                            num_cpu() - 1,
                            set
                        );
                        fallback_workers()
                    } else {
                        masked
                    };
                    scheduler_type = SchedulerType::PassiveVp(normalized);
                    Some(normalized)
                } else if let SchedulerType::MixedVp(active_set, leading_cpu, passive_set) =
                    scheduler_type
                {
                    // Same per-set normalization as ActiveVp/PassiveVp
                    // above, applied to each half of the union separately
                    // (they must stay disjoint — a DAG never borrows its
                    // own cores — so they cannot share one fallback).
                    let masked_active = masked_workers(active_set, num_cpu());
                    let masked_passive = masked_workers(passive_set, num_cpu());
                    // An empty active set with a non-empty passive one is a
                    // valid assignment (V-Fed Theorem 4: a heavy DAG covered
                    // entirely by other DAGs' passive-VPs, see
                    // `VFedAssignment::into_scheduler_type`); keep it empty
                    // rather than widening it to some fallback, which would
                    // reserve cores the DAG was never given.
                    let normalized_active = if masked_active.is_empty()
                        && !masked_passive.is_empty()
                    {
                        CpuSet::empty()
                    } else if masked_active.is_empty() {
                        log::warn!(
                            "MixedVp: active CPU set must contain at least one core between 1 and {}. Falling back to the DAG-pool cores. Given set: {:?}",
                            num_cpu() - 1,
                            active_set
                        );
                        fallback_workers()
                    } else {
                        masked_active
                    };
                    let normalized_leading = if normalized_active.contains(leading_cpu)
                        || normalized_active.is_empty()
                    {
                        // Nothing reads `leading` when the active set is
                        // empty (`MixedVpScheduler` only consults it for
                        // cores in the active set).
                        leading_cpu
                    } else {
                        log::warn!(
                            "MixedVp: leading cpu {leading_cpu} not in normalized active set {normalized_active:?}; picking an arbitrary member instead."
                        );
                        normalized_active.iter().next().unwrap_or(leading_cpu)
                    };
                    scheduler_type = SchedulerType::MixedVp(
                        normalized_active,
                        normalized_leading,
                        masked_passive,
                    );
                    Some(normalized_active.union(masked_passive))
                } else {
                    None
                };

                let info = Mutex::new(TaskInfo {
                    scheduler_type,
                    state: State::Initialized,
                    num_preempt: 0,
                    last_executed_time: awkernel_lib::time::Instant::now(),
                    absolute_deadline: None,
                    need_sched: false,
                    panicked: false,
                    dag_info,

                    #[cfg(feature = "dvfs")]
                    freq,

                    #[cfg(not(feature = "no_preempt"))]
                    thread: None,
                });

                // Set the task priority.
                // If the scheduler implements dynamic priority scheduling, the task priority will be updated later.
                let task_priority = scheduler_type
                    .fixed_priority()
                    .map_or(MAX_TASK_PRIORITY, u64::from);

                let task = Task {
                    name,
                    future: Mutex::new(future),
                    scheduler,
                    id,
                    info,
                    priority: PriorityInfo::new(scheduler.priority(), task_priority),
                    cpu_set,
                    #[cfg(feature = "cpu_time_work")]
                    exec_ns: AtomicU64::new(0),
                    #[cfg(feature = "perf_report")]
                    dispatch_stamps: perf::report::DispatchStamps::new(),
                };

                e.insert(Arc::new(task));
                self.candidate_id = id;

                // Reserve the cluster's CPUs for clustered scheduling until
                // this task terminates (released in `Tasks::remove`).
                if let Some(set) = cpu_set.filter(|set| reserves_cpus(&scheduler_type, *set)) {
                    for cpu_id in set.iter() {
                        NUM_CLUSTERED_TASKS_ALIVE[cpu_id].fetch_add(1, Ordering::Relaxed);
                    }

                    if (1..num_cpu()).all(is_cpu_reserved) {
                        log::warn!(
                            "All worker CPUs are now reserved by clustered tasks; \
                             non-clustered tasks (shell, services) cannot run until a cluster is released."
                        );
                    }
                }

                return id;
            } else {
                // The candidate task ID is already used.
                // Check next candidate.
                id += 1;
            }
        }
    }

    #[inline(always)]
    fn remove(&mut self, id: u32) {
        if let Some(task) = self.id_to_task.remove(&id) {
            // Release the CPU reservation taken in `Tasks::spawn`.
            let scheduler_type = {
                let mut node = MCSNode::new();
                let info = task.info.lock(&mut node);
                info.scheduler_type
            };
            if let Some(set) = task
                .cpu_set
                .filter(|set| reserves_cpus(&scheduler_type, *set))
            {
                for cpu_id in set.iter() {
                    NUM_CLUSTERED_TASKS_ALIVE[cpu_id].fetch_sub(1, Ordering::Relaxed);
                }
            }
        }
    }
}

/// Spawn a detached task.
/// If you want to spawn tasks in non async functions,
/// use this function.
/// This function takes only futures that return `TaskResult`.
///
/// Use `awkernel_async_lib::spawn` in async functions instead of this.
/// `awkernel_async_lib::spawn` can take any future and joinable.
///
/// # Example
///
/// ```
/// use awkernel_async_lib::{scheduler::SchedulerType, task};
/// let task_id = task::spawn("example task".into(), async { Ok(()) }, SchedulerType::PrioritizedFIFO(0));
/// ```
pub fn spawn(
    name: Cow<'static, str>,
    future: impl Future<Output = TaskResult> + 'static + Send,
    sched_type: SchedulerType,
) -> u32 {
    inner_spawn(
        name,
        future,
        sched_type,
        None,
        #[cfg(feature = "dvfs")]
        None,
    )
}

/// Spawn a detached task with DAG information.
/// This function is similar to `spawn` but automatically sets DAG information
/// for the task, which is useful for DAG-based schedulers like EDF.
///
/// # Example
///
/// ```ignore
/// use awkernel_async_lib::{scheduler::SchedulerType, task, dag::{create_dag, add_node_with_topic_edges_public, set_relative_deadline_public}};
/// use awkernel_lib::cpu::CpuSet;
/// use core::time::Duration;
/// let dag = create_dag();
/// let sink_node_idx = add_node_with_topic_edges_public(&dag, &[], &[]);
/// let deadline = Duration::from_millis(100);
/// set_relative_deadline_public(&dag, sink_node_idx, deadline);
/// let task_id = task::spawn_with_dag_info(
///     "dag task".into(),
///     async { Ok(()) },
///     SchedulerType::EDF(0, CpuSet::all()),
///     DagInfo { dag_id: 1, node_id: 0 }
/// );
/// ```
pub fn spawn_with_dag_info(
    name: Cow<'static, str>,
    future: impl Future<Output = TaskResult> + 'static + Send,
    sched_type: SchedulerType,
    dag_info: DagInfo,
) -> u32 {
    inner_spawn(
        name,
        future,
        sched_type,
        Some(dag_info),
        #[cfg(feature = "dvfs")]
        None,
    )
}

#[cfg(feature = "dvfs")]
pub fn spawn_with_freq(
    name: Cow<'static, str>,
    future: impl Future<Output = TaskResult> + 'static + Send,
    sched_type: SchedulerType,
    freq: u64,
) -> u32 {
    inner_spawn(name, future, sched_type, None, Some(freq))
}

pub fn inner_spawn(
    name: Cow<'static, str>,
    future: impl Future<Output = TaskResult> + 'static + Send,
    sched_type: SchedulerType,
    dag_info: Option<DagInfo>,
    #[cfg(feature = "dvfs")] freq: Option<u64>,
) -> u32 {
    if let Some(p) = sched_type.fixed_priority() {
        if p > HIGHEST_PRIORITY {
            log::warn!(
                "Task priority should be between 0 and {HIGHEST_PRIORITY}. It is addressed as {HIGHEST_PRIORITY}."
            );
        }
    }

    let future = future.boxed();

    let scheduler = get_scheduler(&sched_type);

    let mut node = MCSNode::new();
    let mut tasks = TASKS.lock(&mut node);
    let id = tasks.spawn(
        name,
        future.fuse(),
        scheduler,
        sched_type,
        dag_info,
        #[cfg(feature = "dvfs")]
        freq,
    );
    let task = tasks.id_to_task.get(&id).cloned();
    drop(tasks);

    if let Some(task) = task {
        task.wake();
    }

    id
}

/// Get the task ID currently running.
///
/// # Example
///
/// ```
/// if let Some(task_id) = awkernel_async_lib::task::get_current_task(1) { }
/// ```
#[inline(always)]
pub fn get_current_task(cpu_id: usize) -> Option<u32> {
    let id = RUNNING[cpu_id].load(Ordering::Relaxed);
    if id == 0 {
        None
    } else {
        Some(id)
    }
}

#[inline(always)]
pub fn set_current_task(cpu_id: usize, task_id: u32) {
    RUNNING[cpu_id].store(task_id, Ordering::Relaxed);
}

#[inline(always)]
fn get_next_task() -> Option<Arc<Task>> {
    #[cfg(not(feature = "no_preempt"))]
    {
        if let Some(next) = preempt::get_next_task() {
            // `do_preemption` has already marked this task as running.
            set_current_task(awkernel_lib::cpu::cpu_id(), next.id);
            return Some(next);
        }
    }

    scheduler::get_next_task()
}

#[cfg(feature = "perf")]
pub mod perf {
    //! Per-CPU time accounting by a state machine.
    //!
    //! Measurement definitions (agreed 2026-07-18):
    //! - `ContextSwitch` / `ContextSwitchMain` measure **only the exchange
    //!   itself** (from just before `context_switch()` on the yielding side to
    //!   the first hook after it returns on the resumed side). `ContextSwitch`
    //!   is the preemption route (`yield_preempted_and_wake_task`);
    //!   `ContextSwitchMain` is the queued-resume route (`yield_and_pool`).
    //!   The two are symmetric and directly comparable.
    //! - Preemption *decision* work (`do_preemption` bookkeeping) is covered
    //!   by `Interrupt` on the IPI route (`start_interrupt` already brackets
    //!   the handler) and leaks into `Task` on the voluntary-checkpoint route
    //!   (known, small). Dispatch bookkeeping in `run_main` stays in `Kernel`.
    //! - Switch aftermath on the resumed side (`set_current_context`,
    //!   `re_schedule`) is accounted to `Kernel`; `Task` starts only when the
    //!   resumed task returns to its own code, keeping per-task execution
    //!   times (measured WCET inputs) clean.

    #[cfg(feature = "perf_report")]
    pub mod report;
    /// The per-CPU execution timeline (`TRACE_*`), with the DAG-Fluid
    /// measurements (switches, slots, DAG job events). See `timeline`.
    #[cfg(feature = "perf_timeline")]
    pub mod timeline;

    use alloc::boxed::Box;
    use alloc::string::{String, ToString};
    use awkernel_lib::cpu::NUM_MAX_CPU;
    use core::ptr::{read_volatile, write_volatile};
    use core::sync::atomic::AtomicU32;

    #[derive(Debug, Clone, PartialEq, Eq)]
    #[repr(u8)]
    pub enum PerfState {
        Boot = 0,
        Kernel,
        Task,
        ContextSwitch,
        ContextSwitchMain,
        Interrupt,
        Idle,
    }

    impl From<u8> for PerfState {
        fn from(value: u8) -> Self {
            match value {
                0 => Self::Boot,
                1 => Self::Kernel,
                2 => Self::Task,
                3 => Self::ContextSwitch,
                4 => Self::ContextSwitchMain,
                5 => Self::Interrupt,
                6 => Self::Idle,
                _ => panic!("From<u8> for PerfState::from: invalid value"),
            }
        }
    }

    static mut PERF_STATES: [u8; NUM_MAX_CPU] = [0; NUM_MAX_CPU];

    static mut START_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];

    #[cfg(not(feature = "perf_report"))]
    static mut KERNEL_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut TASK_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut INTERRUPT_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_MAIN_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut IDLE_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut PERF_TIME: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];

    #[cfg(not(feature = "perf_report"))]
    static mut KERNEL_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut TASK_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut INTERRUPT_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_MAIN_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut IDLE_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut PERF_WCET: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];

    #[cfg(not(feature = "perf_report"))]
    static mut KERNEL_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut TASK_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut INTERRUPT_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut CONTEXT_SWITCH_MAIN_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut IDLE_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];
    #[cfg(not(feature = "perf_report"))]
    static mut PERF_COUNT: [u64; NUM_MAX_CPU] = [0; NUM_MAX_CPU];

    use alloc::{collections::BTreeMap, vec::Vec};
    use awkernel_lib::sync::{mcs::MCSNode, mutex::Mutex};
    // NOTE: When logging evaluation results, this value can be adjusted based on awkernel's execution time.
    // This value matches the one actually used in the awkernel evaluation branch, and it is a ring buffer.
    const MAX_LOGS: usize = 2048;

    type DagTimestampMap = BTreeMap<u32, u64>;
    type DagTimestampTable = [DagTimestampMap; MAX_LOGS];

    static SEND_OUTER_TIMESTAMP: Mutex<Option<Box<DagTimestampTable>>> = Mutex::new(None);
    static RECV_OUTER_TIMESTAMP: Mutex<Option<Box<DagTimestampTable>>> = Mutex::new(None);
    static ABSOLUTE_DEADLINE: Mutex<Option<Box<DagTimestampTable>>> = Mutex::new(None);
    static RELATIVE_DEADLINE: Mutex<Option<Box<DagTimestampTable>>> = Mutex::new(None);

    pub static PERIOD_INDEX: Mutex<BTreeMap<u32, AtomicU32>> = Mutex::new(BTreeMap::new());

    pub fn get_period_index(dag_id: u32) -> u32 {
        let mut node = MCSNode::new();
        let period_count = PERIOD_INDEX.lock(&mut node);
        period_count
            .get(&dag_id)
            .map(|count| count.load(core::sync::atomic::Ordering::Relaxed))
            .unwrap_or(0)
    }

    pub fn increment_period_index(dag_id: u32) -> u32 {
        let mut node = MCSNode::new();
        let mut period_count = PERIOD_INDEX.lock(&mut node);
        let count = period_count
            .entry(dag_id)
            .or_insert_with(|| AtomicU32::new(0));
        count.fetch_add(1, core::sync::atomic::Ordering::Relaxed) + 1
    }
    // This value represents the type of pubsub (publish only, subscribe only, or both publish and subscribe)
    // and is a fixed value.
    const MAX_PUBSUB: usize = 3;

    /// Hard cap on the number of distinct `(period_index, dag_id, node_id)`
    /// entries each [`PubSubTable`] slot will retain. Unlike the ring-buffer
    /// tables above, this one cannot bound itself by wrapping at `MAX_LOGS`
    /// (see the field doc below), so without a cap a recording window left
    /// running for long enough grows this table — and the heap allocations
    /// its inserts perform — without bound. `MAX_LOGS * 8` is a generous
    /// multiple of the other tables' ring depth, since this one must retain
    /// many periods at once rather than only the latest.
    const MAX_PUBSUB_ENTRIES_PER_ROLE: usize = MAX_LOGS * 8;

    #[derive(Clone)]
    struct PubSubTable {
        // Indexed by pub/sub role id (see `MAX_PUBSUB`), keyed by the DAG's
        // *absolute* (period_index, dag_id, node_id) — not a ring-buffer log
        // index. Unlike `SEND_OUTER_TIMESTAMP` etc. (which are fine to wrap
        // at `MAX_LOGS` since they only need the *latest* value per dag_id),
        // this table is read back as a per-period timeline: wrapping would
        // silently drop or misattribute periods once a DAG runs past
        // `MAX_LOGS` releases, with no signal that it happened. Bounded
        // instead by [`MAX_PUBSUB_ENTRIES_PER_ROLE`] (see
        // `record_publish_timestamp`/`record_subscribe_timestamp`), and reset
        // in `perf::timeline::start()` so it stays scoped to one recording window.
        timestamps: [BTreeMap<(u32, u32, u32), u64>; MAX_PUBSUB],
        /// Set once any slot has hit [`MAX_PUBSUB_ENTRIES_PER_ROLE`] and the
        /// resulting warning has been logged, so a long recording window
        /// logs it once instead of on every subsequent dropped insert.
        capacity_warned: bool,
    }

    impl Default for PubSubTable {
        fn default() -> Self {
            Self {
                timestamps: core::array::from_fn(|_| BTreeMap::new()),
                capacity_warned: false,
            }
        }
    }

    static PUBLISH: Mutex<Option<Box<PubSubTable>>> = Mutex::new(None);
    static SUBSCRIBE: Mutex<Option<Box<PubSubTable>>> = Mutex::new(None);

    /// Clear recorded pubsub timestamps. Called from `perf::timeline::start()` so a
    /// new recording window starts with an empty table instead of carrying
    /// over data (possibly stale, possibly from a different workload) from
    /// whenever recording last ran.
    #[cfg(all(feature = "period-index-propagation", feature = "perf_timeline"))]
    pub(crate) fn reset_pubsub_tables() {
        let mut node = MCSNode::new();
        *PUBLISH.lock(&mut node) = None;
        let mut node = MCSNode::new();
        *SUBSCRIBE.lock(&mut node) = None;
    }

    #[inline(always)]
    fn to_ring_buffer_index(period_index: usize) -> usize {
        period_index % MAX_LOGS
    }

    pub fn update_cycle_start_timestamp(period_index: usize, new_timestamp: u64, dag_id: u32) {
        let log_index = to_ring_buffer_index(period_index);

        let mut node = MCSNode::new();
        let mut recorder_opt = SEND_OUTER_TIMESTAMP.lock(&mut node);

        let recorder =
            recorder_opt.get_or_insert_with(|| Box::new(core::array::from_fn(|_| BTreeMap::new())));

        recorder[log_index].entry(dag_id).or_insert(new_timestamp);
    }

    pub fn update_cycle_end_timestamp(period_index: usize, new_timestamp: u64, dag_id: u32) {
        let log_index = to_ring_buffer_index(period_index);

        let mut node = MCSNode::new();
        let mut recorder_opt = RECV_OUTER_TIMESTAMP.lock(&mut node);

        let recorder =
            recorder_opt.get_or_insert_with(|| Box::new(core::array::from_fn(|_| BTreeMap::new())));

        recorder[log_index].insert(dag_id, new_timestamp);
    }

    pub fn update_absolute_deadline_timestamp(period_index: usize, deadline: u64, dag_id: u32) {
        let log_index = to_ring_buffer_index(period_index);

        let mut node = MCSNode::new();
        let mut recorder_opt = ABSOLUTE_DEADLINE.lock(&mut node);

        let recorder =
            recorder_opt.get_or_insert_with(|| Box::new(core::array::from_fn(|_| BTreeMap::new())));

        recorder[log_index].entry(dag_id).or_insert(deadline);
    }

    pub fn update_relative_deadline_timestamp(period_index: usize, deadline: u64, dag_id: u32) {
        let log_index = to_ring_buffer_index(period_index);

        let mut node = MCSNode::new();
        let mut recorder_opt = RELATIVE_DEADLINE.lock(&mut node);

        let recorder =
            recorder_opt.get_or_insert_with(|| Box::new(core::array::from_fn(|_| BTreeMap::new())));

        recorder[log_index].entry(dag_id).or_insert(deadline);
    }

    /// True while the timeline (`perf_timeline`) records: its pub/sub table
    /// (`TRACE_PUBSUB`) is filled only then.
    #[inline(always)]
    fn timeline_recording() -> bool {
        #[cfg(feature = "perf_timeline")]
        {
            timeline::is_enabled()
        }
        #[cfg(not(feature = "perf_timeline"))]
        {
            false
        }
    }

    /// Record the publish timestamp of node `node_id` of DAG `dag_id` for
    /// period `period_index`: in the table of the trace while it records,
    /// and with `perf_report` also in the report's table while its window is
    /// open (the two are independent).
    pub fn record_publish_timestamp(
        period_index: usize,
        new_timestamp: u64,
        pub_id: u32,
        dag_id: u32,
        node_id: u32,
    ) {
        #[cfg(feature = "perf_report")]
        report::record_pubsub(
            report::PubSub::Publish,
            period_index,
            new_timestamp,
            pub_id,
            dag_id,
            node_id,
        );

        if !timeline_recording() {
            return;
        }
        if (pub_id as usize) >= MAX_PUBSUB {
            log::warn!(
                "Publish ID out of bounds: {} (max {})",
                pub_id as usize,
                MAX_PUBSUB
            );
            return;
        }

        let mut node = MCSNode::new();
        let mut recorder_opt = PUBLISH.lock(&mut node);

        let recorder = recorder_opt.get_or_insert_with(|| Box::new(PubSubTable::default()));
        let pub_id = pub_id as usize;

        if recorder.timestamps[pub_id].len() >= MAX_PUBSUB_ENTRIES_PER_ROLE {
            if !recorder.capacity_warned {
                log::warn!(
                    "publish pubsub trace table reached its {MAX_PUBSUB_ENTRIES_PER_ROLE}-entry \
                     cap; further publish timestamps in this recording window will not be recorded"
                );
                recorder.capacity_warned = true;
            }
            return;
        }

        recorder.timestamps[pub_id]
            .entry((period_index as u32, dag_id, node_id))
            .or_insert(new_timestamp);
    }

    /// Record the subscribe timestamp of node `node_id` of DAG `dag_id` for
    /// period `period_index`: in the table of the trace while it records,
    /// and with `perf_report` also in the report's table while its window is
    /// open (the two are independent).
    pub fn record_subscribe_timestamp(
        period_index: usize,
        new_timestamp: u64,
        sub_id: u32,
        dag_id: u32,
        node_id: u32,
    ) {
        #[cfg(feature = "perf_report")]
        report::record_pubsub(
            report::PubSub::Subscribe,
            period_index,
            new_timestamp,
            sub_id,
            dag_id,
            node_id,
        );

        if !timeline_recording() {
            return;
        }
        if (sub_id as usize) >= MAX_PUBSUB {
            log::warn!(
                "Subscribe ID out of bounds: {} (max {})",
                sub_id as usize,
                MAX_PUBSUB
            );
            return;
        }

        let mut node = MCSNode::new();
        let mut recorder_opt = SUBSCRIBE.lock(&mut node);

        let recorder = recorder_opt.get_or_insert_with(|| Box::new(PubSubTable::default()));
        let sub_id = sub_id as usize;

        if recorder.timestamps[sub_id].len() >= MAX_PUBSUB_ENTRIES_PER_ROLE {
            if !recorder.capacity_warned {
                log::warn!(
                    "subscribe pubsub trace table reached its {MAX_PUBSUB_ENTRIES_PER_ROLE}-entry \
                     cap; further subscribe timestamps in this recording window will not be recorded"
                );
                recorder.capacity_warned = true;
            }
            return;
        }

        recorder.timestamps[sub_id]
            .entry((period_index as u32, dag_id, node_id))
            .or_insert(new_timestamp);
    }

    // For precision of the cycle
    pub fn print_timestamp_table() {
        let mut node1 = MCSNode::new();
        let mut node2 = MCSNode::new();
        let mut node3 = MCSNode::new();
        let mut node4 = MCSNode::new();
        const MAX_ROWS_TO_PRINT: usize = 256;

        let send_outer_opt = SEND_OUTER_TIMESTAMP.lock(&mut node1);
        let recv_outer_opt = RECV_OUTER_TIMESTAMP.lock(&mut node2);
        let absolute_deadline_opt = ABSOLUTE_DEADLINE.lock(&mut node3);
        let relative_deadline_opt = RELATIVE_DEADLINE.lock(&mut node4);

        let mut rows = Vec::new();
        let mut truncated = false;
        'collect_rows: for i in 0..MAX_LOGS {
            let mut dag_ids = Vec::new();
            if let Some(arr) = &*send_outer_opt {
                dag_ids.extend(arr[i].keys().copied());
            }
            if let Some(arr) = &*recv_outer_opt {
                dag_ids.extend(arr[i].keys().copied());
            }
            if let Some(arr) = &*absolute_deadline_opt {
                dag_ids.extend(arr[i].keys().copied());
            }
            if let Some(arr) = &*relative_deadline_opt {
                dag_ids.extend(arr[i].keys().copied());
            }

            dag_ids.sort_unstable();
            dag_ids.dedup();

            for dag_id in dag_ids {
                let pre_send_outer = match &*send_outer_opt {
                    Some(arr) => arr[i].get(&dag_id).copied().unwrap_or(0),
                    None => 0,
                };
                let fin_recv_outer = match &*recv_outer_opt {
                    Some(arr) => arr[i].get(&dag_id).copied().unwrap_or(0),
                    None => 0,
                };
                let absolute_deadline = match &*absolute_deadline_opt {
                    Some(arr) => arr[i].get(&dag_id).copied().unwrap_or(0),
                    None => 0,
                };
                let relative_deadline = match &*relative_deadline_opt {
                    Some(arr) => arr[i].get(&dag_id).copied().unwrap_or(0),
                    None => 0,
                };

                if pre_send_outer != 0
                    || fin_recv_outer != 0
                    || absolute_deadline != 0
                    || relative_deadline != 0
                {
                    if rows.len() >= MAX_ROWS_TO_PRINT {
                        truncated = true;
                        break 'collect_rows;
                    }
                    rows.push((
                        i,
                        dag_id,
                        pre_send_outer,
                        fin_recv_outer,
                        absolute_deadline,
                        relative_deadline,
                    ));
                }
            }
        }
        drop(relative_deadline_opt);
        drop(absolute_deadline_opt);
        drop(recv_outer_opt);
        drop(send_outer_opt);

        log::info!("--- Timestamp Summary (in nanoseconds) ---");
        log::info!(
            "{: ^5} | {: ^5} | {: ^14} | {: ^14} | {: ^14} | {: ^14} | {: ^14}",
            "Index",
            "DAG-ID",
            "Send-Outer",
            "Recv-Outer",
            "Latency",
            "Absolute Deadline",
            "Relative Deadline"
        );

        log::info!("-----|--------|----------------|----------------|----------------|--------------------|--------------------");

        for (i, dag_id, pre_send_outer, fin_recv_outer, absolute_deadline, relative_deadline) in
            rows
        {
            let format_ts = |ts: u64| -> String {
                if ts == 0 {
                    "-".to_string()
                } else {
                    ts.to_string()
                }
            };

            let latency_str = if pre_send_outer != 0 && fin_recv_outer != 0 {
                fin_recv_outer.saturating_sub(pre_send_outer).to_string()
            } else {
                "-".to_string()
            };

            log::info!(
                "{: >5} | {: >5} | {: >14} | {: >14} | {: >14} | {: >20} | {: >20}",
                i,
                format_ts(dag_id as u64),
                format_ts(pre_send_outer),
                format_ts(fin_recv_outer),
                latency_str,
                format_ts(absolute_deadline),
                format_ts(relative_deadline),
            );
        }
        if truncated {
            log::warn!(
                "Timestamp Summary truncated to {} rows; call print_timestamp_table() again to continue inspection",
                MAX_ROWS_TO_PRINT
            );
        }
        log::info!("----------------------------------------------------------");
    }

    // For pubsub communication latency
    pub fn print_pubsub_table() {
        let mut node1 = MCSNode::new();
        let mut node2 = MCSNode::new();

        let publish_opt = PUBLISH.lock(&mut node1);
        let subscribe_opt = SUBSCRIBE.lock(&mut node2);

        // (period_index, pub_id, dag_id, node_id)
        let mut keys: Vec<(u32, usize, u32, u32)> = Vec::new();
        for table_opt in [&publish_opt, &subscribe_opt] {
            if let Some(table) = table_opt.as_ref() {
                for (pub_id, map) in table.timestamps.iter().enumerate() {
                    keys.extend(map.keys().map(|&(period_index, dag_id, node_id)| {
                        (period_index, pub_id, dag_id, node_id)
                    }));
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();

        log::info!("--- Pub/Sub Timestamp Summary (in nanoseconds) ---");
        log::info!(
            "{: ^7} | {: ^10} | {: ^6} | {: ^7} | {: ^14} | {: ^14}",
            "Period",
            "Pub/Sub ID",
            "DAG ID",
            "Node ID",
            "Publish Time",
            "Subscribe Time"
        );
        log::info!("--------|------------|--------|---------|----------------|----------------");
        for (period_index, pub_id, dag_id, node_id) in keys {
            let key = (period_index, dag_id, node_id);
            let publish_time = match &*publish_opt {
                Some(table) => table.timestamps[pub_id].get(&key).copied().unwrap_or(0),
                None => 0,
            };
            let subscribe_time = match &*subscribe_opt {
                Some(table) => table.timestamps[pub_id].get(&key).copied().unwrap_or(0),
                None => 0,
            };

            if publish_time != 0 || subscribe_time != 0 {
                let format_ts = |ts: u64| -> String {
                    if ts == 0 {
                        "-".to_string()
                    } else {
                        ts.to_string()
                    }
                };

                log::info!(
                    "{: >7} | {: >10} | {: >6} | {: >7} | {: >14} | {: >14}",
                    period_index,
                    pub_id,
                    dag_id,
                    node_id,
                    format_ts(publish_time),
                    format_ts(subscribe_time),
                );
            }
        }
        log::info!("--------------------------------------------------------------");
    }

    /// Dump recorded pubsub timestamps in the `TRACE_PUBSUB` line format
    /// consumed by `awkernel_script`'s pubsub-latency tooling. Called from
    /// `perf::timeline::dump_to_console()`, alongside `TRACE_TASK`/`TRACE_DAG`, so a
    /// single serial capture carries both exec-time and pubsub data for the
    /// same recording window.
    ///
    /// `TRACE_PUBSUB,<dag_id>,<node_id>,<period>,<publish_ns|->,<subscribe_ns|->`
    /// Timestamps are already absolute uptime nanoseconds (`Instant::now()`),
    /// so unlike `TRACE_EV` no calibration conversion is needed on the host.
    #[cfg(all(feature = "period-index-propagation", feature = "perf_timeline"))]
    pub(crate) fn dump_pubsub_to_console() {
        use awkernel_lib::console;

        let mut node1 = MCSNode::new();
        let mut node2 = MCSNode::new();

        let publish_opt = PUBLISH.lock(&mut node1);
        let subscribe_opt = SUBSCRIBE.lock(&mut node2);

        // (dag_id, node_id, period_index)
        let mut keys: Vec<(u32, u32, u32)> = Vec::new();
        for table_opt in [&publish_opt, &subscribe_opt] {
            if let Some(table) = table_opt.as_ref() {
                for map in table.timestamps.iter() {
                    keys.extend(
                        map.keys().map(|&(period_index, dag_id, node_id)| {
                            (dag_id, node_id, period_index)
                        }),
                    );
                }
            }
        }
        keys.sort_unstable();
        keys.dedup();

        for (dag_id, node_id, period_index) in keys {
            let key = (period_index, dag_id, node_id);
            let lookup = |table_opt: &Option<Box<PubSubTable>>| -> Option<u64> {
                table_opt
                    .as_ref()
                    .and_then(|table| table.timestamps.iter().find_map(|m| m.get(&key).copied()))
            };

            let publish_ns = lookup(&publish_opt);
            let subscribe_ns = lookup(&subscribe_opt);

            let fmt = |ts: Option<u64>| match ts {
                Some(ts) => alloc::format!("{ts}"),
                None => "-".to_string(),
            };

            console::print(&alloc::format!(
                "TRACE_PUBSUB,{dag_id},{node_id},{period_index},{},{}\r\n",
                fmt(publish_ns),
                fmt(subscribe_ns)
            ));
        }
    }

    fn update_time_and_state(next_state: PerfState) {
        let end = awkernel_lib::delay::cpu_counter();
        let cpu_id = awkernel_lib::cpu::cpu_id();

        let state: PerfState = unsafe { read_volatile(&PERF_STATES[cpu_id]) }.into();
        if state == next_state {
            return;
        }

        let start = unsafe { read_volatile(&START_TIME[cpu_id]) };

        if start > 0 && start <= end {
            let diff = end - start;

            #[cfg(feature = "perf_report")]
            report::record_state(cpu_id, state as usize, diff);

            #[cfg(not(feature = "perf_report"))]
            match state {
                PerfState::Kernel => unsafe {
                    let t = read_volatile(&KERNEL_TIME[cpu_id]);
                    write_volatile(&mut KERNEL_TIME[cpu_id], t + diff);
                    let c = read_volatile(&KERNEL_COUNT[cpu_id]);
                    write_volatile(&mut KERNEL_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&KERNEL_WCET[cpu_id]);
                    write_volatile(&mut KERNEL_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::Task => unsafe {
                    let t = read_volatile(&TASK_TIME[cpu_id]);
                    write_volatile(&mut TASK_TIME[cpu_id], t + diff);
                    let c = read_volatile(&TASK_COUNT[cpu_id]);
                    write_volatile(&mut TASK_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&TASK_WCET[cpu_id]);
                    write_volatile(&mut TASK_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::Interrupt => unsafe {
                    let t = read_volatile(&INTERRUPT_TIME[cpu_id]);
                    write_volatile(&mut INTERRUPT_TIME[cpu_id], t + diff);
                    let c = read_volatile(&INTERRUPT_COUNT[cpu_id]);
                    write_volatile(&mut INTERRUPT_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&INTERRUPT_WCET[cpu_id]);
                    write_volatile(&mut INTERRUPT_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::ContextSwitch => unsafe {
                    let t = read_volatile(&CONTEXT_SWITCH_TIME[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_TIME[cpu_id], t + diff);
                    let c = read_volatile(&CONTEXT_SWITCH_COUNT[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&CONTEXT_SWITCH_WCET[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::ContextSwitchMain => unsafe {
                    let t = read_volatile(&CONTEXT_SWITCH_MAIN_TIME[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_MAIN_TIME[cpu_id], t + diff);
                    let c = read_volatile(&CONTEXT_SWITCH_MAIN_COUNT[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_MAIN_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&CONTEXT_SWITCH_MAIN_WCET[cpu_id]);
                    write_volatile(&mut CONTEXT_SWITCH_MAIN_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::Idle => unsafe {
                    let t = read_volatile(&IDLE_TIME[cpu_id]);
                    write_volatile(&mut IDLE_TIME[cpu_id], t + diff);
                    let c = read_volatile(&IDLE_COUNT[cpu_id]);
                    write_volatile(&mut IDLE_COUNT[cpu_id], c + 1);
                    let wcet = read_volatile(&IDLE_WCET[cpu_id]);
                    write_volatile(&mut IDLE_WCET[cpu_id], wcet.max(diff));
                },
                PerfState::Boot => (),
            }
        }

        let cnt = awkernel_lib::delay::cpu_counter();

        unsafe {
            #[cfg(not(feature = "perf_report"))]
            {
                // Overhead of this.
                let t = read_volatile(&PERF_TIME[cpu_id]);
                write_volatile(&mut PERF_TIME[cpu_id], t + (cnt - end));
                let c = read_volatile(&PERF_COUNT[cpu_id]);
                write_volatile(&mut PERF_COUNT[cpu_id], c + 1);
                let wcet = read_volatile(&PERF_WCET[cpu_id]);
                write_volatile(&mut PERF_WCET[cpu_id], wcet.max(cnt - end));
            }

            #[cfg(feature = "perf_report")]
            report::record_state(cpu_id, report::STATE_PERF, cnt - end);

            // State transition.
            write_volatile(&mut START_TIME[cpu_id], cnt);
            write_volatile(&mut PERF_STATES[cpu_id], next_state as u8);
        }
    }

    #[inline(always)]
    pub fn start_kernel() {
        update_time_and_state(PerfState::Kernel);
    }

    #[inline(always)]
    pub(crate) fn start_task() {
        update_time_and_state(PerfState::Task);
    }

    /// Return the previous state.
    #[inline(always)]
    pub fn start_interrupt() -> PerfState {
        let cpu_id = awkernel_lib::cpu::cpu_id();
        let previous: PerfState = unsafe { read_volatile(&PERF_STATES[cpu_id]) }.into();
        update_time_and_state(PerfState::Interrupt);
        previous
    }

    #[inline(always)]
    pub fn transition_to(next: PerfState) {
        match next {
            PerfState::Boot => unreachable!(),
            PerfState::Kernel => start_kernel(),
            PerfState::Task => start_task(),
            PerfState::ContextSwitch => start_context_switch(),
            PerfState::ContextSwitchMain => start_context_switch_main(),
            PerfState::Interrupt => {
                start_interrupt();
            }
            PerfState::Idle => start_idle(),
        }
    }

    #[inline(always)]
    pub(crate) fn start_context_switch() {
        update_time_and_state(PerfState::ContextSwitch);
    }

    #[inline(always)]
    pub(crate) fn start_context_switch_main() {
        update_time_and_state(PerfState::ContextSwitchMain);
    }

    #[inline(always)]
    pub fn start_idle() {
        update_time_and_state(PerfState::Idle);
    }

    #[cfg(feature = "perf_report")]
    #[inline(always)]
    fn report_avg(cpu_id: usize, state: usize) -> Option<f64> {
        let (count, total, _) = report::state_stat(cpu_id, state);
        (count != 0).then_some((total as f64) / (count as f64))
    }

    #[inline(always)]
    pub fn get_kernel_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Kernel as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&KERNEL_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_task_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Task as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&TASK_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_interrupt_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Interrupt as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&INTERRUPT_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_context_switch_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::ContextSwitch as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&CONTEXT_SWITCH_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_context_switch_main_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::ContextSwitchMain as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&CONTEXT_SWITCH_MAIN_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_idle_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Idle as usize).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&IDLE_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_perf_time(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, report::STATE_PERF).1;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&PERF_TIME[cpu_id])
        }
    }

    #[inline(always)]
    pub fn get_ave_kernel_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::Kernel as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_kernel_time(cpu_id);
            let count = unsafe { read_volatile(&KERNEL_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_task_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::Task as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_task_time(cpu_id);
            let count = unsafe { read_volatile(&TASK_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_interrupt_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::Interrupt as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_interrupt_time(cpu_id);
            let count = unsafe { read_volatile(&INTERRUPT_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_context_switch_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::ContextSwitch as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_context_switch_time(cpu_id);
            let count = unsafe { read_volatile(&CONTEXT_SWITCH_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_context_switch_main_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::ContextSwitchMain as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_context_switch_main_time(cpu_id);
            let count = unsafe { read_volatile(&CONTEXT_SWITCH_MAIN_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_idle_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, PerfState::Idle as usize);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_idle_time(cpu_id);
            let count = unsafe { read_volatile(&IDLE_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_ave_perf_time(cpu_id: usize) -> Option<f64> {
        #[cfg(feature = "perf_report")]
        return report_avg(cpu_id, report::STATE_PERF);
        #[cfg(not(feature = "perf_report"))]
        {
            let total = get_perf_time(cpu_id);
            let count = unsafe { read_volatile(&PERF_COUNT[cpu_id]) };
            (count != 0).then_some((total as f64) / (count as f64))
        }
    }

    #[inline(always)]
    pub fn get_kernel_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Kernel as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&KERNEL_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_task_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Task as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&TASK_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_idle_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Idle as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&IDLE_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_interrupt_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::Interrupt as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&INTERRUPT_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_context_switch_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::ContextSwitch as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&CONTEXT_SWITCH_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_context_switch_main_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, PerfState::ContextSwitchMain as usize).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&CONTEXT_SWITCH_MAIN_WCET[cpu_id])
        }
    }
    #[inline(always)]
    pub fn get_perf_wcet(cpu_id: usize) -> u64 {
        #[cfg(feature = "perf_report")]
        return report::state_stat(cpu_id, report::STATE_PERF).2;
        #[cfg(not(feature = "perf_report"))]
        unsafe {
            read_volatile(&PERF_WCET[cpu_id])
        }
    }
}

/// Return `true` if `cpu_id` succeeded in requesting the minimum frequency
/// when it last went idle and has not run a task since then.
#[cfg(feature = "dvfs")]
pub fn is_idle_min_freq_requested(cpu_id: usize) -> bool {
    IDLE_MIN_FREQ_REQUESTED[cpu_id].load(Ordering::Relaxed)
}

/// Set the CPU frequency requested by the task to run next.
/// A task without an explicit request runs at the maximum frequency.
/// This also resets the record of the idle-time request of this CPU.
#[cfg(feature = "dvfs")]
fn apply_task_freq(cpu_id: usize, freq: Option<u64>) {
    IDLE_MIN_FREQ_REQUESTED[cpu_id].store(false, Ordering::Relaxed);

    match freq {
        Some(f) => {
            if let Err(e) = awkernel_lib::dvfs::set_cpu_freq_clamped(f) {
                log::error!("CPU#{cpu_id}: failed to set the frequency to {f} Hz: {e}");
            }
        }
        None => {
            if let Err(e) = awkernel_lib::dvfs::set_max_cpu_freq() {
                log::error!("CPU#{cpu_id}: failed to set the frequency to max: {e}");
            }
        }
    }
}

/// The period of the DAG job that `task` processes, for the timeline's
/// events (`perf_timeline`). The task information is locked only while the
/// timeline records, so that a build without a recording timeline does not
/// pay for it on every poll. `None` for a non-DAG task.
#[cfg(feature = "perf_timeline")]
#[inline(always)]
pub(crate) fn timeline_period_index(task: &Task) -> Option<u32> {
    if !perf::timeline::is_enabled() {
        return None;
    }
    let mut node = MCSNode::new();
    let info = task.info.lock(&mut node);
    info.get_dag_info()
        .map(|d| d.period_index.load(Ordering::Acquire))
}

pub fn run_main() {
    loop {
        #[cfg(feature = "perf")]
        perf::start_kernel();

        #[cfg(feature = "dvfs")]
        let cpu_id = awkernel_lib::cpu::cpu_id();

        // A preemption requested for the previous task of this CPU needs no
        // handling here: the task that requested it is in the run queue, and
        // `scheduler::get_next_task()` withdraws the request when it
        // dequeues the best task for this CPU.
        if let Some(task) = get_next_task() {
            #[cfg(not(feature = "no_preempt"))]
            {
                // If the next task is a preempted task, then the current task will yield to the thread holding the next task.
                // After that, the current thread will be stored in the thread pool.
                // ContextSwitchMain starts here, so the dispatch bookkeeping
                // below (update_last_executed/drop) is accounted to the
                // exchange, not to Kernel; it closes in yield_and_pool().
                let mut node = MCSNode::new();
                let mut info = task.info.lock(&mut node);

                if let Some(ctx) = info.take_preempt_context() {
                    // [start] context_switch_main
                    #[cfg(feature = "perf")]
                    perf::start_context_switch_main();

                    info.update_last_executed();

                    #[cfg(feature = "dvfs")]
                    let freq = info.get_freq();

                    drop(info);

                    #[cfg(feature = "dvfs")]
                    apply_task_freq(cpu_id, freq);

                    unsafe { preempt::yield_and_pool(ctx) };

                    #[cfg(feature = "perf")]
                    perf::start_kernel();

                    continue;
                }
            }

            let w = waker_ref(&task);
            let mut ctx = Context::from_waker(&w);

            let result = {
                let cpu_id = awkernel_lib::cpu::cpu_id();
                let mut node = MCSNode::new();
                let Some(mut guard) = task.future.try_lock(&mut node) else {
                    // This task is running on another CPU,
                    // and re-schedule the task to avoid starvation just in case.
                    RUNNING[cpu_id].store(0, Ordering::Relaxed);
                    task.wake();
                    continue;
                };

                // Can remove this?
                if guard.is_terminated() {
                    RUNNING[cpu_id].store(0, Ordering::Relaxed);
                    continue;
                }

                #[cfg(feature = "dvfs")]
                let freq;

                {
                    let mut node = MCSNode::new();
                    let mut info = task.info.lock(&mut node);

                    if matches!(info.state, State::Terminated | State::Panicked) {
                        RUNNING[cpu_id].store(0, Ordering::Relaxed);
                        continue;
                    }

                    info.update_last_executed();

                    #[cfg(feature = "dvfs")]
                    {
                        freq = info.get_freq();
                    }
                }

                #[cfg(feature = "dvfs")]
                apply_task_freq(cpu_id, freq);

                // Use the primary memory allocator.
                #[cfg(not(feature = "std"))]
                unsafe {
                    awkernel_lib::heap::TALLOC.use_primary_cpu_id(cpu_id)
                };

                // `get_next_task()` has already stored the task ID.
                debug_assert_eq!(RUNNING[cpu_id].load(Ordering::Relaxed), task.id);

                #[cfg(feature = "perf_timeline")]
                let task_id = task.id;

                // The period this task is about to process, read once here
                // (not inside `perf::timeline::record`, which must stay lock-free)
                // for the START trace event. `None` for non-DAG tasks.
                //
                // This is a snapshot, not ground truth for what the poll
                // below actually ends up processing: for a DAG-Fluid/pub-
                // sub reactor (`dag::spawn_reactor`/`spawn_sink_reactor`),
                // the *real* period isn't known until `recv_all_with_
                // period_index().await` resolves partway through
                // `poll_unpin` itself, which then stores it into this same
                // task's own `DagInfo::period_index` -- strictly after this
                // read. Reusing this pre-poll value for the END event too
                // (the previous design, "read once... so both the start and
                // end trace events of this poll get the same, correct
                // label") was confirmed wrong in practice (2026-09-25): it
                // labels the slice doing a period's real work with the
                // *previous* period's index, and -- if that slice is also
                // preempted mid-poll -- `task::preempt::
                // yield_preempted_and_wake_task`'s own pause/resume events
                // (which DO re-read fresh at the moment of preemption) end
                // up correctly labeled while this stale value, reused by
                // this closure's own END record once the poll finally
                // returns, contradicts them -- two swapped-looking slices
                // for what was really one continuous span. See the END
                // record below for the fix. This start label can still be
                // one period behind; `perf::timeline::record` overwrites it with the
                // END's label when the slice closes (2026-11-03), so both
                // events of a slice end up with the same, correct period.
                #[cfg(feature = "perf_timeline")]
                let period_index_at_start = timeline_period_index(&task);

                // Set up the perf state, the trace START event, `POLLING`
                // and the CPU time of this poll while interrupts are still
                // disabled, so that an interrupt or a preemption cannot see
                // them half set, and the kernel's bookkeeping is not counted
                // as the task's (the interrupt-range fix of the JSA
                // evaluation, eval/jsa-main).
                #[cfg(feature = "perf")]
                perf::start_task();

                #[cfg(feature = "perf_timeline")]
                perf::timeline::record(task_id, perf::timeline::KIND_START, period_index_at_start);

                #[cfg(feature = "perf_report")]
                task.dispatch_stamps.on_dispatch();

                // Set strictly inside the trace S/E bracket so the
                // preemption path never records a pause without a
                // matching recorded start (see `POLLING`).
                POLLING[cpu_id].store(task.id, Ordering::Relaxed);

                #[cfg(feature = "cpu_time_work")]
                cpu_time::slice_start(task.exec_ns.load(Ordering::Relaxed));

                // Invoke a task. Only the poll runs with interrupts enabled.
                let result = catch_unwind(|| {
                    #[cfg(all(
                        any(target_arch = "aarch64", target_arch = "x86_64"),
                        not(feature = "std")
                    ))]
                    {
                        awkernel_lib::interrupt::enable();
                    }

                    guard.poll_unpin(&mut ctx)
                });

                #[cfg(all(
                    any(target_arch = "aarch64", target_arch = "x86_64"),
                    not(feature = "std")
                ))]
                {
                    awkernel_lib::interrupt::disable();
                }

                #[cfg(feature = "cpu_time_work")]
                task.exec_ns.store(cpu_time::slice_end(), Ordering::Relaxed);

                // The poll may resume on a different CPU than it started
                // on; clear the flag where it actually ends.
                POLLING[awkernel_lib::cpu::cpu_id()].store(0, Ordering::Relaxed);

                // Re-read fresh here, rather than reusing
                // `period_index_at_start`: by the time `poll_unpin` has
                // returned, any `DagInfo::period_index` store the
                // reactor body itself made during this exact poll (see
                // this function's own doc above) has already happened,
                // so this reflects the period this slice's real work
                // actually belongs to -- matching the same pattern
                // `task::perf`'s own `record_publish_timestamp`/
                // `record_subscribe_timestamp` already use (a
                // `period_index` threaded directly from the reactor's
                // own local variable at the point it's known, never
                // read back from this shared cell later) and matching
                // what `task::preempt::yield_preempted_and_wake_task`
                // already does for its own pause/resume pair. A non-DAG
                // task has no `DagInfo` either way, so this is `None`
                // for it same as `period_index_at_start`.
                #[cfg(feature = "perf_timeline")]
                let period_index_at_end = timeline_period_index(&task);

                #[cfg(feature = "perf_timeline")]
                perf::timeline::record(task_id, perf::timeline::KIND_END, period_index_at_end);

                #[cfg(feature = "perf")]
                perf::start_kernel();

                result
            };

            let cpu_id = awkernel_lib::cpu::cpu_id();

            // If the primary memory allocator is available, it will be used.
            // If the primary memory allocator is exhausted, the backup allocator will be used.
            #[cfg(not(feature = "std"))]
            unsafe {
                awkernel_lib::heap::TALLOC.use_primary_then_backup_cpu_id(cpu_id)
            };

            let running_id = RUNNING[cpu_id].swap(0, Ordering::Relaxed);
            assert_eq!(running_id, task.id);

            let mut node = MCSNode::new();
            let mut info = task.info.lock(&mut node);

            match result {
                Ok(Poll::Pending) => {
                    // The task has not been terminated yet.
                    info.state = State::Waiting;

                    if info.need_sched {
                        info.need_sched = false;
                        drop(info);
                        task.clone().wake();
                    }
                }
                Ok(Poll::Ready(result)) => {
                    // The task has been terminated.

                    info.state = State::Terminated;
                    drop(info);

                    if let Err(msg) = result {
                        log::warn!("Task has been terminated but failed: {msg}");
                    }

                    let mut node = MCSNode::new();
                    let mut tasks = TASKS.lock(&mut node);

                    tasks.remove(task.id);
                }
                Err(_) => {
                    // Caught panic.
                    info.state = State::Panicked;
                    drop(info);

                    let mut node = MCSNode::new();
                    let mut tasks = TASKS.lock(&mut node);

                    tasks.remove(task.id);
                }
            }
        } else {
            // A woken task is always in a run queue, and every enqueue
            // notifies the primary CPU, which wakes this CPU. So nothing has
            // to be checked before sleeping, even if a waker read this CPU
            // as busy and requested a preemption on it.
            #[cfg(feature = "perf")]
            perf::start_idle();

            // No runnable task. Lower the frequency to the minimum while idle,
            // and record the result.
            #[cfg(feature = "dvfs")]
            {
                let result = awkernel_lib::dvfs::set_min_cpu_freq();
                if let Err(e) = &result {
                    log::error!("CPU#{cpu_id}: failed to set the frequency to min: {e}");
                }
                IDLE_MIN_FREQ_REQUESTED[cpu_id].store(result.is_ok(), Ordering::Relaxed);
            }

            awkernel_lib::cpu::sleep_cpu(None);
        }
    }
}

/// Execute runnable tasks.
///
/// # Safety
///
/// This function must be called from worker threads.
/// So, do not call this function in application code.
pub unsafe fn run() {
    #[cfg(not(feature = "std"))]
    preempt::init();

    run_main();
}

/// Wake `task_id` up.
#[inline(always)]
pub fn wake(task_id: u32) {
    // The lock of `TASKS` must be released before the task is woken, because
    // the schedulers lock `TASKS` again to examine the running tasks.
    if let Some(task) = get_task(task_id) {
        task.wake();
    }
}

pub fn get_tasks() -> Vec<Arc<Task>> {
    let mut result = Vec::new();

    let mut node = MCSNode::new();
    let tasks = TASKS.lock(&mut node);

    for task in tasks.id_to_task.values() {
        result.push(task.clone());
    }

    result
}

#[derive(Debug)]
pub struct RunningTask {
    pub cpu_id: usize,
    pub task_id: u32,
}

pub fn get_tasks_running() -> Vec<RunningTask> {
    let mut tasks = Vec::new();
    let num_cpus = awkernel_lib::cpu::num_cpu();

    for (cpu_id, task) in RUNNING.iter().enumerate() {
        if cpu_id >= num_cpus {
            break;
        }

        let task_id = task.load(Ordering::Relaxed);
        tasks.push(RunningTask { cpu_id, task_id });
    }

    tasks
}

/// Whether `task_id` is running on any CPU. Unlike [`get_tasks_running`],
/// it allocates nothing, so it is safe in interrupt context. Only the
/// DAG-Fluid slot record (`perf_timeline`) uses it.
#[cfg(feature = "perf_timeline")]
pub(crate) fn is_task_running(task_id: u32) -> bool {
    let num_cpus = awkernel_lib::cpu::num_cpu();
    RUNNING
        .iter()
        .take(num_cpus)
        .any(|running| running.load(Ordering::Relaxed) == task_id)
}

/// Get the running task for the given CPU.
///
/// `cpu_id` must be less than `awkernel_lib::cpu::num_cpu()`.
/// The returned [`RunningTask::task_id`] is `0` when the CPU is idle.
///
/// To get the running tasks for all CPUs at once, use [`get_tasks_running`].
pub fn get_task_running(cpu_id: usize) -> RunningTask {
    let task_id = RUNNING[cpu_id].load(Ordering::Relaxed);
    RunningTask { cpu_id, task_id }
}

#[inline(always)]
pub fn get_num_preemption() -> usize {
    #[cfg(not(feature = "no_preempt"))]
    {
        preempt::get_num_preemption()
    }

    #[cfg(feature = "no_preempt")]
    {
        0
    }
}

#[inline(always)]
pub fn get_task(task_id: u32) -> Option<Arc<Task>> {
    let mut node = MCSNode::new();
    let tasks = TASKS.lock(&mut node);
    tasks.id_to_task.get(&task_id).cloned()
}

#[inline(always)]
pub fn get_scheduler_type_by_task_id(task_id: u32) -> Option<SchedulerType> {
    let mut node = MCSNode::new();
    let tasks = TASKS.lock(&mut node);

    tasks.id_to_task.get(&task_id).map(|task| {
        let mut node = MCSNode::new();
        let info = task.info.lock(&mut node);
        info.get_scheduler_type()
    })
}

/// Request a preemption on `cpu_id`.
///
/// This must be called with `GLOBAL_WAKE_GET_MUTEX` held, as
/// `clear_preemption_request()` is, so that a request made after `cpu_id`
/// chose its task is not lost.
#[inline(always)]
pub(crate) fn set_need_preemption(cpu_id: usize) {
    PREEMPTION_REQUEST[cpu_id].store(true, Ordering::Release);
}

/// Withdraw the preemption request on `cpu_id`.
///
/// This must be called with `GLOBAL_WAKE_GET_MUTEX` held, as the wake paths
/// call `set_need_preemption()` with it held, so that a request made after
/// the calling CPU chose its task is not lost.
#[inline(always)]
pub(crate) fn clear_preemption_request(cpu_id: usize) {
    PREEMPTION_REQUEST[cpu_id].store(false, Ordering::Release);
}

/// Ask `cpu_id` to preempt at its next voluntary preemption point. Unlike
/// [`set_need_preemption`], this does not need `GLOBAL_WAKE_GET_MUTEX`, so it
/// is usable from interrupt context, but the request can be withdrawn by a
/// task choice made at the same time. A fallback for a preemption IPI that
/// might not be delivered (see `dp_wrap::dp_switch`).
pub(crate) fn request_preemption(cpu_id: usize) {
    if let Some(request) = PREEMPTION_REQUEST.get(cpu_id) {
        request.store(true, Ordering::Release);
    }
}

/// Mark the task running on the calling CPU as panicked. This is called by
/// the panic handler before the stack is unwound.
///
/// No preemption is performed here. The panic can have happened with the
/// mutex of the schedulers held, and the preemption locks that mutex, so it
/// would deadlock on the calling CPU. The mutex is released when the stack
/// is unwound, and the panicked task is preempted like other tasks after
/// that.
pub fn panicking() {
    let Some(task_id) = get_current_task(awkernel_lib::cpu::cpu_id()) else {
        return;
    };

    let mut node = MCSNode::new();
    let tasks = TASKS.lock(&mut node);

    if let Some(task) = tasks.id_to_task.get(&task_id) {
        let mut node = MCSNode::new();
        let mut info = task.info.lock(&mut node);
        info.scheduler_type = SchedulerType::Panicked;
        info.panicked = true;
    }
}

/// A snapshot of [`PriorityInfo`]: the scheduler priority in the upper bits
/// and the task priority in the lower bits. A larger value is a higher
/// priority.
#[cfg(target_pointer_width = "64")]
pub(crate) type PriorityValue = u64;

/// A snapshot of [`PriorityInfo`]: the scheduler priority in the upper bits
/// and the task priority in the lower bits. A larger value is a higher
/// priority.
#[cfg(target_pointer_width = "32")]
pub(crate) type PriorityValue = u32;

pub struct PriorityInfo {
    #[cfg(target_pointer_width = "64")]
    pub priority: AtomicU64,

    #[cfg(target_pointer_width = "32")]
    pub priority: AtomicU32,
}

impl PriorityInfo {
    fn new(scheduler_priority: u8, task_priority: u64) -> Self {
        PriorityInfo {
            #[cfg(target_pointer_width = "64")]
            priority: AtomicU64::new(Self::combine_priority(scheduler_priority, task_priority)),

            #[cfg(target_pointer_width = "32")]
            priority: AtomicU32::new(Self::combine_priority(scheduler_priority, task_priority)),
        }
    }

    /// Return the current priority as a plain value.
    #[inline(always)]
    pub(crate) fn value(&self) -> PriorityValue {
        self.priority.load(Ordering::Relaxed)
    }

    #[cfg(target_pointer_width = "64")]
    pub fn update_priority_info(&self, scheduler_priority: u8, task_priority: u64) {
        self.priority.store(
            Self::combine_priority(scheduler_priority, task_priority),
            Ordering::Relaxed,
        );
    }

    #[cfg(target_pointer_width = "32")]
    pub fn update_priority_info(&self, scheduler_priority: u8, task_priority: u64) {
        self.priority.store(
            Self::combine_priority(scheduler_priority, task_priority),
            Ordering::Relaxed,
        );
    }

    #[cfg(target_pointer_width = "64")]
    pub(crate) fn combine_priority(scheduler_priority: u8, task_priority: u64) -> u64 {
        assert!(task_priority < (1 << 56), "Task priority exceeds 56 bits");
        ((scheduler_priority as u64) << 56) | (task_priority & ((1 << 56) - 1))
    }

    #[cfg(target_pointer_width = "32")]
    pub(crate) fn combine_priority(scheduler_priority: u8, task_priority: u64) -> u32 {
        let task_priority_32 = task_priority as u32;
        assert!(
            task_priority_32 < (1 << 24),
            "Task priority exceeds 24 bits for 32-bit"
        );
        ((scheduler_priority as u32) << 24) | (task_priority_32 & ((1 << 24) - 1))
    }
}

impl Clone for PriorityInfo {
    fn clone(&self) -> Self {
        let value = self.priority.load(Ordering::Relaxed);
        PriorityInfo {
            #[cfg(target_pointer_width = "64")]
            priority: AtomicU64::new(value),

            #[cfg(target_pointer_width = "32")]
            priority: AtomicU32::new(value),
        }
    }
}

impl PartialEq for PriorityInfo {
    fn eq(&self, other: &Self) -> bool {
        self.priority.load(Ordering::Relaxed) == other.priority.load(Ordering::Relaxed)
    }
}

impl Eq for PriorityInfo {}

impl PartialOrd for PriorityInfo {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PriorityInfo {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.priority
            .load(Ordering::Relaxed)
            .cmp(&other.priority.load(Ordering::Relaxed))
    }
}

/// Wake workers up.
pub fn wake_workers() {
    let num_cpus = awkernel_lib::cpu::num_cpu();
    // With per-node slots, only the CPU holding a node's slot can take it, so
    // a queued node says nothing about which CPU to wake: waking idle CPUs in
    // turn only made them look, find nothing, and sleep again (each sleep
    // wakes this CPU, which woke them again), all under
    // `GLOBAL_WAKE_GET_MUTEX`. There the CPUs are woken by the slot timer,
    // `DpWrapScheduler::wake_task` and `dp_wrap::overrun` instead.
    let mut num_dag_pool_tasks = if crate::scheduler::dp_wrap::NODE_SLOTS {
        0
    } else {
        NUM_DAG_POOL_TASK_IN_QUEUE.load(Ordering::Relaxed)
    };
    let mut num_regular_pool_tasks = NUM_TASK_IN_QUEUE.load(Ordering::Relaxed);

    // The exact set of CPUs for which a clustered task is queued, read from
    // the clustered schedulers' run queues.
    let clustered_mask = crate::scheduler::clustered_queued_cpu_mask();

    for i in 1..num_cpus {
        if clustered_mask.contains(i) {
            awkernel_lib::cpu::wake_cpu(i);
            continue;
        }

        // A woken DAG-pool core can only ever dequeue a DAG-pool task, and
        // likewise for a regular-pool core (see
        // `scheduler::pool::is_dag_pool_core`/`is_regular_pool_core`),
        // so each pool's budget is only spent on a core eligible for it.
        let serves_dag_pool = crate::scheduler::pool::is_dag_pool_core(i) && num_dag_pool_tasks > 0;
        let serves_regular_pool =
            crate::scheduler::pool::is_regular_pool_core(i) && num_regular_pool_tasks > 0;

        // Even if neither budget currently applies to this CPU, keep
        // scanning: a higher-numbered CPU may still have clustered tasks
        // waiting and skipping the rest would leave it asleep (lost wakeup).
        if !serves_dag_pool && !serves_regular_pool {
            continue;
        }

        if awkernel_lib::cpu::wake_cpu(i) {
            if serves_dag_pool {
                num_dag_pool_tasks -= 1;
            }
            if serves_regular_pool {
                num_regular_pool_tasks -= 1;
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn poll_next_runnable_task() -> bool {
    let Some(task) = scheduler::get_next_fifo_task_for_test() else {
        return false;
    };

    let cpu_id = awkernel_lib::cpu::cpu_id();
    let w = waker_ref(&task);
    let mut ctx = Context::from_waker(&w);

    let result = {
        let mut node = MCSNode::new();
        let Some(mut guard) = task.future.try_lock(&mut node) else {
            RUNNING[cpu_id].store(0, Ordering::Relaxed);
            task.wake();
            return true;
        };

        if guard.is_terminated() {
            RUNNING[cpu_id].store(0, Ordering::Relaxed);
            return true;
        }

        {
            let mut node = MCSNode::new();
            let info = task.info.lock(&mut node);
            if matches!(info.state, State::Terminated | State::Panicked) {
                RUNNING[cpu_id].store(0, Ordering::Relaxed);
                return true;
            }
        }

        guard.poll_unpin(&mut ctx)
    };

    let running_id = RUNNING[cpu_id].swap(0, Ordering::Relaxed);
    assert_eq!(running_id, task.id);

    let mut node = MCSNode::new();
    let mut info = task.info.lock(&mut node);
    match result {
        Poll::Pending => {
            if !matches!(info.state, State::Terminated | State::Panicked) {
                info.state = State::Waiting;
                if info.need_sched {
                    info.need_sched = false;
                    drop(info);
                    task.clone().wake();
                }
            }
        }
        Poll::Ready(_) => {
            info.state = State::Terminated;
            drop(info);
            let mut node = MCSNode::new();
            let mut tasks = TASKS.lock(&mut node);
            tasks.remove(task.id);
        }
    }

    true
}

#[cfg(test)]
pub(crate) fn terminate_task_for_test(task_id: u32) {
    let task = {
        let mut node = MCSNode::new();
        let mut tasks = TASKS.lock(&mut node);
        let task = tasks.id_to_task.get(&task_id).cloned();
        tasks.remove(task_id);
        task
    };

    if let Some(task) = task {
        {
            let mut node = MCSNode::new();
            let mut info = task.info.lock(&mut node);
            info.state = State::Terminated;
            info.need_sched = false;
        }
        // Drop the reactor future immediately so any pending `Sleep` cancels cleanly
        // outside the sleep handler callback.
        let mut node = MCSNode::new();
        let mut future = task.future.lock(&mut node);
        *future = futures::future::ready(Ok(())).boxed().fuse();
    }
}
